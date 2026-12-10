//! Native image selection in the periodic Web Mercator display domain.
use std::collections::{BTreeMap, BTreeSet};

use cogzilla_proj::CrsModel;
use cogzilla_tiff::{CogIndex, IfdMeta};
use rg_core::mercator::{Bounds, CAP, EMPTY, MAX_LAT, WORLD, extend, wrap_near};
use rg_core::{PixelFormat, SourceId, TileCoord};
use rg_georef::{
    Footprint, GeoGrid, Point, SourceGrids, ViewProjection, contains, corners, coverage_scale, mix,
    source_grids,
};
use rg_georef::{InputBinding, NativeLevel, NativeTileSpec, PlanError};
use std::borrow::Cow;
use std::cell::Cell;

mod clip;
pub mod cover;
mod polar_clip;
pub use clip::{ClipMask, ClipRows, ClipRowsBuilder, clip_masks};
mod mesh;
pub use mesh::{GeometryKey, MeshTopology, MeshVertex, TileCoverage, TileMesh};
mod scene;
pub use scene::{SceneLevel, SceneMesh, plan_paged_scene, plan_scene_mesh};

#[derive(Clone, Copy, Debug)]
pub struct Camera3857 {
    pub bounds: [f64; 4],
    pub width: u32,
    pub height: u32,
}

impl Camera3857 {
    /// Test a conservative Mercator envelope against all periodic camera copies.
    pub fn intersects(self, b: [f64; 4]) -> Result<bool, PlanError> {
        if !b.iter().all(|x| x.is_finite()) || b[2] < b[0] || b[3] < b[1] {
            return Err(PlanError::InvalidCamera);
        }
        Ok(self.pieces()?.iter().any(|p| {
            b[1] <= p[3]
                && b[3] >= p[1]
                && ((p[0] - b[2]) / WORLD).ceil() <= ((p[2] - b[0]) / WORLD).floor()
        }))
    }

    pub(crate) fn resolution(self) -> Point {
        [
            (self.bounds[2] - self.bounds[0]) / f64::from(self.width),
            (self.bounds[3] - self.bounds[1]) / f64::from(self.height),
        ]
    }

    fn pieces(self) -> Result<Vec<Bounds>, PlanError> {
        let [x0, y0, x1, y1] = self.bounds;
        if self.width == 0
            || self.height == 0
            || !self.bounds.iter().all(|v| v.is_finite())
            || x0 >= x1
            || y0 >= y1
            || !self.resolution().iter().all(|s| s.is_finite() && *s > 0.)
        {
            return Err(PlanError::InvalidCamera);
        }
        let (lo, hi) = (y0.max(-CAP), y1.min(CAP));
        if lo >= hi {
            return Ok(vec![]);
        }
        if x1 - x0 >= WORLD {
            return Ok(vec![[-CAP, lo, CAP, hi]]);
        }
        // Reduce before shifting. Adding CAP to a distant world copy can
        // round a boundary past a pixel center that lay exactly on the edge.
        let x = x0 % WORLD;
        let x = if x >= CAP {
            x - WORLD
        } else if x < -CAP {
            x + WORLD
        } else {
            x
        };
        let end = x + (x1 - x0);
        let mut out = vec![[x, lo, end.min(CAP), hi]];
        if end > CAP {
            out.push([-CAP, lo, end - WORLD, hi]);
        }
        Ok(out)
    }
}

/// Display projection of one resolved IFD. Public so `rg-plan`'s occlusion pass can classify
/// pixel centres; fields stay private.
pub struct Projection<'a> {
    src: Cow<'a, CrsModel>,
    ifd: &'a IfdMeta,
    grid: Cow<'a, GeoGrid>,
    points: &'a Cell<u64>,
}
/// A source pixel-edge grid viewed through one display projection. Native

impl<'a> Projection<'a> {
    /// A self-contained projection of one resolved IFD, for analytics clipping.
    pub fn for_ifd(cog: &'a CogIndex, ifd: u16, points: &'a Cell<u64>) -> Result<Self, PlanError> {
        let src = CrsModel::from_geo_keys(&cog.geo_keys)?;
        let missing = || PlanError::InvalidNativeTile("missing resolved IFD for clipping");
        let grids = SourceGrids::new(cog);
        Ok(Self {
            src: Cow::Owned(src),
            ifd: cog.ifds.get(usize::from(ifd)).ok_or_else(missing)?,
            grid: Cow::Owned(grids.get(ifd).map_err(|_| missing())?.clone()),
            points,
        })
    }

    /// The general checked transform, without the display-band polar
    /// shortcut. Histogram clip masks classify pixel centers with it so their
    /// exact edge ties do not depend on the mesh's faster approximation.
    /// Uses the same GeoGrid pixel-edge mapping as `forward`.
    pub fn forward_exact(&self, p: Point) -> Option<Point> {
        self.points.set(self.points.get() + 1);
        let (x, y) = self.grid.project_edge(p[0], p[1]);
        self.src
            .transform_point(&CrsModel::Epsg3857, x, y)
            .map(|(x, y)| [x, y])
    }
}

impl ViewProjection for Projection<'_> {
    fn grid(&self) -> &GeoGrid {
        &self.grid
    }
    fn wrap_x(&self, x: f64, reference: f64) -> f64 {
        wrap_near(x, reference, WORLD)
    }
    fn forward(&self, p: Point) -> Option<Point> {
        self.points.set(self.points.get() + 1);
        let (x, y) = self.grid.project_edge(p[0], p[1]);
        if let CrsModel::PolarStereographic(ps) = &*self.src {
            if let Some(world) = mesh::polar_mercator(ps, x, y) {
                return Some(world);
            }
        }
        self.src
            .transform_point(&CrsModel::Epsg3857, x, y)
            .map(|(x, y)| [x, y])
    }
    fn concentric_polar_cap(&self) -> Option<(Point, f64)> {
        let CrsModel::PolarStereographic(ps) = self.src.unshifted() else {
            return None;
        };
        // A translated datum moves the WGS84 cap off the source pole.
        if matches!(*self.src, CrsModel::DatumShifted { .. }) {
            return None;
        }
        Some((
            [ps.false_easting, ps.false_northing],
            if ps.south { -CAP } else { CAP },
        ))
    }

    // Enclose the entire TM raster, including texel support, before asking the
    // inverse to trace screen edges. Interval bounds on the Krüger series avoid
    // mistaking the extrema of a sparse forward sample for a conservative box.
    fn tm_envelope(&self) -> Option<Bounds> {
        let CrsModel::TransverseMercator(tm) = self.src.unshifted() else {
            return None;
        };
        let [_, _, w, h] = self.rect();
        let mut b = EMPTY;
        for [u, v] in corners([-2., -2., w + 2., h + 2.]) {
            let (x, y) = self.grid.project_edge(u, v);
            let scale = tm.k0 * tm.rect_a;
            extend(
                &mut b,
                [
                    ((x - tm.false_easting) * tm.unit) / scale,
                    ((y - tm.false_northing) * tm.unit + tm.m0) / scale,
                ],
            );
        }
        let eta = b[0].abs().max(b[2].abs());
        let mut de = 0.;
        let mut dx = 0.;
        for (i, beta) in tm.beta.iter().enumerate() {
            let phase = (2 * (i + 1)) as f64 * eta;
            de += beta.abs() * phase.sinh();
            dx += beta.abs() * phase.cosh();
        }
        let xi = [b[1] - dx, b[3] + dx];
        let max_xi = xi[0].abs().max(xi[1].abs());
        if max_xi >= std::f64::consts::FRAC_PI_2 || !de.is_finite() {
            return None;
        }
        let eta = [b[0] - de, b[2] + de];
        let mut geo = EMPTY;
        // lon = lon0 + atan2(sinh(eta'), cos(xi')),
        // sin(chi) = sin(xi') / cosh(eta').  Each denominator is positive.
        for e in eta {
            for divisor in [1., max_xi.cos()] {
                let lon = tm.lon0 + e.sinh().atan2(divisor);
                geo[0] = geo[0].min(lon);
                geo[2] = geo[2].max(lon);
            }
        }
        let correction: f64 = tm.delta.iter().map(|d| d.abs()).sum();
        for x in xi {
            for divisor in [1., eta[0].abs().max(eta[1].abs()).cosh()] {
                let chi = (x.sin() / divisor).asin();
                geo[1] = geo[1].min(chi - correction);
                geo[3] = geo[3].max(chi + correction);
            }
        }
        let radius = WORLD / std::f64::consts::TAU;
        let max_lat = MAX_LAT.to_radians();
        if let CrsModel::DatumShifted { helmert, .. } = &*self.src {
            // Longitude is also the ECEF azimuth. Bound its change by the
            // Helmert translation and rotation relative to the smallest
            // horizontal radius in the TM latitude interval.
            let ellip = helmert.local_ellip;
            let lat = geo[1].abs().max(geo[3].abs());
            if lat >= std::f64::consts::FRAC_PI_2 {
                return None;
            }
            let radius_xy = helmert.scale * ellip.a * lat.cos();
            let rotation = helmert.rx.hypot(helmert.ry).hypot(helmert.rz);
            let movement = helmert.dx.hypot(helmert.dy) + helmert.scale * ellip.a * rotation;
            if movement >= radius_xy {
                return None;
            }
            let pad = (movement / radius_xy).asin();
            geo[0] -= pad;
            geo[2] += pad;
            // The TM latitude interval is on the local ellipsoid. Trace the
            // full display latitude range within the bounded longitude strip.
            geo[1] = -max_lat;
            geo[3] = max_lat;
        }
        let northing = |phi: f64| radius * phi.clamp(-max_lat, max_lat).tan().asinh();
        Some([
            geo[0] * radius,
            northing(geo[1]),
            geo[2] * radius,
            northing(geo[3]),
        ])
    }

    fn inverse(&self, p: Point) -> Option<Point> {
        self.points.set(self.points.get() + 1);
        let (x, y) = CrsModel::Epsg3857.transform_point(&self.src, p[0], p[1])?;
        // Unproject in the canonical pixel-edge grid, on the periodic copy
        // nearest the raster.
        let (x, y) = self.grid.unproject_in_crs(&self.src, x, y);
        let uv = [x, y];
        if !uv.iter().all(|v| v.is_finite()) {
            return None;
        }
        if matches!(self.src.unshifted(), CrsModel::TransverseMercator(_)) {
            let q = self.forward(uv)?;
            // Accept the local TM chart only if it closes in display space and
            // preserves the orientation of the raster affine.
            if (wrap_near(q[0], p[0], WORLD) - p[0]).hypot(q[1] - p[1]) > 0.01 {
                return None;
            }
            let [a, b] = self.jacobian(uv, q, f64::INFINITY)?;
            let t = self.grid.pixel_to_crs;
            let determinant = a[0] * b[1] - a[1] * b[0];
            if !determinant.is_finite()
                || determinant == 0.
                || determinant.signum() != (t.a * t.e - t.b * t.d).signum()
            {
                return None;
            }
        }
        Some(uv)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u32)]
pub enum MeshLevel {
    Fine = 0,
    Underlay = 1,
}

impl MeshLevel {
    /// Whether a data-dependent witness at `self` may stand in for `lower`
    /// ([`OcclusionRule::Witness`](cover::OcclusionRule::Witness)).
    pub fn may_cover(self, lower: Self) -> bool {
        cover::OcclusionRule::Witness.admits(self, lower)
    }
}

pub const DEFAULT_GPU_BYTES: u64 = 192 << 20;
/// "2MGR" little endian: a versioned mosaic manifest (the geometry blob inside
/// the Manifest v3 command-stream envelope).
pub const MOSAIC_MAGIC: u32 = 0x5247_4d32;
/// Mosaic manifest layout version (88-byte tile records with the gutter owner band).
pub const MOSAIC_VERSION: u32 = 3;

pub struct NativeView {
    pub tiles: Vec<TileMesh>,
    pub mesh_cells: u32,
    pub max_err_micro_px: u32,
    pub row_streaming: bool,
    pub resolved_ifd: u16,
    pub proj_points: u64,
}

pub fn plan_native_view(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
) -> Result<NativeView, PlanError> {
    plan_native_view_with_budget(sources, inputs, camera, DEFAULT_GPU_BYTES)
}

pub fn plan_native_view_with_budget(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
    gpu_bytes: u64,
) -> Result<NativeView, PlanError> {
    plan_native_view_with_residency(sources, inputs, camera, gpu_bytes, &[])
}

/// Prefer an already rendered underlay covering this camera when the adjacent level needs I/O.
pub fn plan_native_view_with_residency(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
    gpu_bytes: u64,
    have: &[TileCoord],
) -> Result<NativeView, PlanError> {
    let (mut view, _, _, _) = search_levels(sources, inputs, camera, gpu_bytes, have, None)?;
    view.assign_tile_ids();
    Ok(view)
}

/// Why upper mosaic layers hide a lower tile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Occlusion {
    /// Complete resident upper textures (rather than planned geometry) hide it.
    pub resident: bool,
    /// Only a proof padded in planned camera pixels hides it, which holds
    /// only while the host draws at least `MOSAIC_MIN_DRAW_FRACTION` of the
    /// planned camera size.
    pub screen: bool,
    /// A planned coarse upper tile on the same registration hides it, so the
    /// coarse level alone still paints this location.
    pub coarse: bool,
}

/// A bilinear gutter a kept tile could read from a hidden neighbour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gutter {
    /// The neighbour's texels are sampled by visible fragments.
    Needed,
    /// Every consumer lies inside upper coverage padded in camera pixels.
    Covered,
    /// No triangle of the kept tile touches the gutter band.
    Unused,
}

/// Lower tiles culled by resident pixels on the finally selected geometry,
/// whether a hidden one would still be a bilinear gutter donor, and which
/// proofs the omissions rest on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentSkips {
    pub tiles: usize,
    pub filter_donors: bool,
    /// Some tile, or a gutter it needs, is omitted only by a camera-pixel proof.
    pub screen: bool,
    /// Some coarse tile is omitted on evidence the coarse level does not paint.
    pub coarse_holes: bool,
}

impl ResidentSkips {
    pub fn merge(self, other: Self) -> Self {
        Self {
            tiles: self.tiles + other.tiles,
            filter_donors: self.filter_donors || other.filter_donors,
            screen: self.screen || other.screen,
            coarse_holes: self.coarse_holes || other.coarse_holes,
        }
    }
}

/// Upper mosaic layers which can hide, or still need gutter taps from, a lower tile.
pub trait MeshOcclusion {
    fn hidden(&self, tile: &TileMesh) -> Option<Occlusion>;
    /// Whether a tile hidden by resident pixels must still be planned as the
    /// gutter donor of a visible neighbour (the host samples bilinearly).
    fn resident_gutters(&self) -> bool {
        true
    }
    /// How kept tile `tile` reads the gutter of its neighbour at `(dx, dy)`.
    fn gutter(&self, tile: &TileMesh, dx: i32, dy: i32) -> Gutter;
}

/// Inclusive range of level ranks a scene may choose from.
#[derive(Clone, Copy, Debug)]
pub struct RankRange {
    pub min: usize,
    pub max_inclusive: usize,
}

impl RankRange {
    pub const ALL: Self = Self {
        min: 0,
        max_inclusive: usize::MAX,
    };
}

/// Result of meshing one IFD for the camera.
enum LevelOutcome {
    Fits {
        tiles: Vec<TileMesh>,
        cells: u32,
        skips: ResidentSkips,
    },
    /// The level needs more GPU bytes than were offered.
    OverBudget,
    /// No tile of this level intersects the camera.
    Empty,
}

/// Mesh grid reported for a level with no visible tiles.
const EMPTY_LEVEL_CELLS: u32 = 8;

impl LevelOutcome {
    /// `None` when over budget; an empty level is a fit with no tiles.
    fn fit(self) -> Option<(Vec<TileMesh>, u32, ResidentSkips)> {
        match self {
            Self::Fits {
                tiles,
                cells,
                skips,
            } => Some((tiles, cells, skips)),
            Self::OverBudget => None,
            Self::Empty => Some((vec![], EMPTY_LEVEL_CELLS, ResidentSkips::default())),
        }
    }
}

/// Tiles (underlay first), fine grid cells, and the fine and underlay resident skips.
type FineWithUnderlay = (Vec<TileMesh>, u32, ResidentSkips, ResidentSkips);

/// Result of the paired fine + underlay phase.
enum PairedOutcome {
    Paired(FineWithUnderlay),
    /// The underlay is unusable (over budget, or every tile hidden). The
    /// fine-only fallback must still report how a hidden underlay was hidden
    /// (a camera-pixel proof needs the floor; fine evidence is a hole in the
    /// coarse level).
    FineOnlyRequired {
        hidden_underlay: ResidentSkips,
    },
    /// The fine level alone exceeds the paired budget; try it unpaired.
    OverBudget,
}

struct LevelSearch<'a> {
    cog: &'a CogIndex,
    src: &'a CrsModel,
    cache: &'a SourceGrids<'a>,
    primary: SourceId,
    points: &'a Cell<u64>,
    camera: Camera3857,
    pieces: &'a [Bounds],
    footprints: &'a [Footprint],
    occlusion: Option<&'a dyn MeshOcclusion>,
    owner_bands: bool,
}

impl LevelSearch<'_> {
    fn projection(&self, idx: u16) -> Result<Projection<'_>, PlanError> {
        let grid = self.cache.require(self.primary, idx)?;
        Ok(Projection {
            src: Cow::Borrowed(self.src),
            ifd: &self.cog.ifds[usize::from(idx)],
            grid: Cow::Borrowed(grid),
            points: self.points,
        })
    }

    fn build(
        &self,
        idx: u16,
        role: MeshLevel,
        paired: bool,
        budget: u64,
    ) -> Result<LevelOutcome, PlanError> {
        level_meshes(
            &self.projection(idx)?,
            idx,
            self.camera,
            self.pieces,
            // Footprints were traced on IFD 0; other levels retrace.
            (idx == 0).then_some(self.footprints),
            role,
            paired,
            budget,
            self.occlusion,
            self.owner_bands,
        )
    }

    /// Phase 1: the fine level plus an underlay (from the next-coarser level)
    /// sharing the budget.
    fn fine_with_underlay(
        &self,
        fine_idx: u16,
        underlay_idx: u16,
        gpu_bytes: u64,
    ) -> Result<PairedOutcome, PlanError> {
        let Some((fine, cells, fine_skips)) = self
            .build(fine_idx, MeshLevel::Fine, true, gpu_bytes)?
            .fit()
        else {
            return Ok(PairedOutcome::OverBudget);
        };
        let remaining = gpu_bytes - fine.iter().map(TileMesh::gpu_bytes).sum::<u64>();
        let underlay = self.build(underlay_idx, MeshLevel::Underlay, true, remaining)?;
        let Some((mut tiles, _, underlay_skips)) = underlay.fit() else {
            return Ok(PairedOutcome::FineOnlyRequired {
                hidden_underlay: ResidentSkips::default(),
            });
        };
        if tiles.is_empty() {
            return Ok(PairedOutcome::FineOnlyRequired {
                hidden_underlay: ResidentSkips {
                    screen: underlay_skips.screen,
                    coarse_holes: underlay_skips.coarse_holes,
                    ..ResidentSkips::default()
                },
            });
        }
        tiles.extend(fine);
        Ok(PairedOutcome::Paired((
            tiles,
            cells,
            fine_skips,
            underlay_skips,
        )))
    }

    /// Phase 2: the fine level alone. `None` if it is over budget.
    fn fine_only(
        &self,
        fine_idx: u16,
        gpu_bytes: u64,
    ) -> Result<Option<(Vec<TileMesh>, u32, ResidentSkips)>, PlanError> {
        Ok(self
            .build(fine_idx, MeshLevel::Fine, false, gpu_bytes)?
            .fit())
    }

    /// Phase 3: preserve the fine plan and its GPU reservation. If the normal
    /// underlay would need I/O, a complete resident overview can cover it now.
    /// Returns the substitute's resident skips, if one was taken.
    fn substitute_resident_underlay(
        &self,
        tiles: &mut Vec<TileMesh>,
        coarser: &[(f64, u16, &NativeLevel)],
        resident: &BTreeSet<TileCoord>,
        gpu_bytes: u64,
    ) -> Option<ResidentSkips> {
        let underlay_len = tiles.partition_point(|m| m.level == MeshLevel::Underlay);
        let is_resident = |m: &TileMesh| resident.contains(&m.tile.coord());
        if resident.is_empty() || tiles[..underlay_len].iter().all(is_resident) {
            return None;
        }
        let used = tiles.iter().map(TileMesh::gpu_bytes).sum::<u64>();
        let underlay_budget = gpu_bytes - used
            + tiles[..underlay_len]
                .iter()
                .map(TileMesh::gpu_bytes)
                .sum::<u64>();
        for &(_, id, _) in coarser {
            let first = TileCoord {
                ifd: id,
                tx: 0,
                ty: 0,
            };
            let last = TileCoord {
                ifd: id,
                tx: u32::MAX,
                ty: u32::MAX,
            };
            if resident.range(first..=last).next().is_none() {
                continue;
            }
            if let Ok(outcome) = self.build(id, MeshLevel::Underlay, true, underlay_budget)
                && let Some((cached, _, skips)) = outcome.fit()
                && !cached.is_empty()
                && cached.iter().all(is_resident)
            {
                tiles.splice(..underlay_len, cached);
                return Some(skips);
            }
        }
        None
    }
}

// Ranks index compatible IFDs from fine to coarse. Return their actual
// decimation factors so a fixed IFD or missing intermediate overview keeps
// its physical scale. Tile IDs are left for the caller, which assembles the
// manifest.
pub fn plan_native_view_from_rank(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
    gpu_bytes: u64,
    have: &[TileCoord],
    ranks: RankRange,
    occlusion: Option<&dyn MeshOcclusion>,
) -> Result<(NativeView, usize, Vec<f64>, ResidentSkips), PlanError> {
    search_levels(
        sources,
        inputs,
        camera,
        gpu_bytes,
        have,
        Some((ranks, occlusion)),
    )
}

fn search_levels(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
    gpu_bytes: u64,
    have: &[TileCoord],
    mosaic: Option<(RankRange, Option<&dyn MeshOcclusion>)>,
) -> Result<(NativeView, usize, Vec<f64>, ResidentSkips), PlanError> {
    let (ranks, occlusion) = mosaic.unwrap_or((RankRange::ALL, None));
    let pieces = camera.pieces()?;
    let primary = inputs.first().ok_or(PlanError::NoInputs)?.source;
    let cog = sources
        .get(&primary)
        .ok_or(PlanError::MissingSource(primary))?;
    let src = CrsModel::from_geo_keys(&cog.geo_keys)?;
    let points = Cell::new(0);
    let grids = source_grids(sources, inputs)?;
    let cache = &grids[&primary];
    let base = LevelSearch {
        cog,
        src: &src,
        cache,
        primary,
        points: &points,
        camera,
        pieces: &pieces,
        footprints: &[],
        owner_bands: mosaic.is_some(),
        occlusion,
    };
    let (footprints, ratio) = {
        let proj = base.projection(0)?;
        let footprints: Vec<_> = pieces.iter().map(|&p| Footprint::new(&proj, p)).collect();
        let ratio = coverage_scale(&proj, &footprints, camera.resolution());
        (footprints, ratio)
    };
    let search = LevelSearch {
        footprints: &footprints,
        ..base
    };
    let mut levels = vec![];
    for i in 0..cog.ifds.len() {
        if let Ok(level) = rg_georef::resolve_cached_grid(&grids, inputs, i as u16) {
            let dec = cache.require(primary, i as u16)?.decimation();
            levels.push((dec, i as u16, level));
        }
    }
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    if levels.is_empty() {
        return Err(rg_georef::resolve_cached_grid(&grids, inputs, 0).unwrap_err());
    }
    // Only strictly coarser levels qualify as underlays or budget downgrades.
    levels.dedup_by(|a, b| a.0 == b.0);
    let target = levels
        .iter()
        .rposition(|l| l.0 <= ratio * 1.15)
        .unwrap_or(0);
    let resident: BTreeSet<_> = have.iter().copied().collect();
    let last = ranks.max_inclusive.min(levels.len() - 1);
    for i in target.min(last).max(ranks.min)..=last {
        let (_, idx, level) = &levels[i];
        // Optional geometry must never displace a fine level that fits alone.
        let paired = match levels.get(i + 1) {
            Some(&(_, underlay, _)) => search.fine_with_underlay(*idx, underlay, gpu_bytes),
            None => Ok(PairedOutcome::OverBudget),
        };
        let fine_only = |hidden_underlay| -> Result<_, PlanError> {
            Ok(search
                .fine_only(*idx, gpu_bytes)?
                .map(|(tiles, cells, skips)| (tiles, cells, skips, hidden_underlay)))
        };
        let (mut tiles, fine_cells, fine_skips, mut underlay_skips) = match paired {
            Ok(PairedOutcome::Paired(pair)) => pair,
            Ok(PairedOutcome::FineOnlyRequired { hidden_underlay }) => {
                match fine_only(hidden_underlay)? {
                    Some(plan) => plan,
                    None => continue,
                }
            }
            Ok(PairedOutcome::OverBudget) | Err(PlanError::GeometryLimit) => {
                match fine_only(ResidentSkips::default())? {
                    Some(plan) => plan,
                    None => continue,
                }
            }
            Err(err) => return Err(err),
        };
        let coarser: Vec<_> = levels
            .iter()
            .skip(i + 2)
            .map(|l| (l.0, l.1, &l.2))
            .collect();
        if let Some(skips) =
            search.substitute_resident_underlay(&mut tiles, &coarser, &resident, gpu_bytes)
        {
            underlay_skips = skips;
        }
        let err = tiles.iter().map(|m| m.error).fold(0., f64::max);
        return Ok((
            NativeView {
                tiles,
                mesh_cells: fine_cells,
                max_err_micro_px: (err * 1e6).ceil() as u32,
                row_streaming: level.row_streaming,
                resolved_ifd: *idx,
                proj_points: points.get(),
            },
            i,
            levels.iter().map(|l| l.0).collect(),
            fine_skips.merge(underlay_skips),
        ));
    }
    Err(PlanError::GpuBudget)
}

fn level_meshes(
    proj: &Projection,
    idx: u16,
    camera: Camera3857,
    pieces: &[Bounds],
    traced: Option<&[Footprint]>,
    role: MeshLevel,
    refine_perimeter: bool,
    budget: u64,
    occlusion: Option<&dyn MeshOcclusion>,
    owner_bands: bool,
) -> Result<LevelOutcome, PlanError> {
    let ifd = proj.ifd;
    let mut regions = Vec::with_capacity(pieces.len());
    for (i, &piece) in pieces.iter().enumerate() {
        let rect = proj.rect();
        let b = match traced {
            Some(footprints) => footprints[i].tile_bounds(rect),
            None => Footprint::new(proj, piece).tile_bounds(rect),
        };
        // Densification resolves edges to half a source pixel. Round outwards.
        let tile_range = |lo: f64, hi: f64, step: u32, n: u32| {
            (((lo - 2.) / f64::from(step)).floor() as u32).min(n)
                ..(((hi + 2.) / f64::from(step)).ceil() as u32).min(n)
        };
        regions.push((
            tile_range(b[0], b[2], ifd.tile_width, ifd.tiles_across),
            tile_range(b[1], b[3], ifd.tile_height, ifd.tiles_down),
        ));
    }
    // A wrapped viewport has at most two regions. Iterate their union lazily:
    // an uncertain whole-image footprint can exceed the budget after only a few tiles.
    let candidates = regions.iter().enumerate().flat_map(|(i, (xs, ys))| {
        let previous = &regions[..i];
        ys.clone().flat_map(move |ty| {
            xs.clone().filter_map(move |tx| {
                (!previous
                    .iter()
                    .any(|(x, y)| x.contains(&tx) && y.contains(&ty)))
                .then_some((ty, tx))
            })
        })
    });
    if regions
        .iter()
        .all(|(xs, ys)| xs.is_empty() || ys.is_empty())
    {
        return Ok(LevelOutcome::Empty);
    }
    let domain = mesh::Domain::for_ifd(proj);
    for cells in [8, 16, 32] {
        let config = mesh::MeshConfig {
            cells,
            role,
            refine_perimeter,
            owner_bands,
            camera,
            pieces,
        };
        let mut tiles = vec![];
        let mut err = 0f64;
        let mut bytes = 0;
        let mut resident_skips = BTreeSet::new();
        // Every hidden tile and the proof that hides it.
        let mut omitted = BTreeMap::new();
        // Hidden neighbours whose gutter consumers only a camera-pixel proof hides.
        let mut covered_gutters = BTreeSet::new();
        let mut filter_donors = false;
        let build = |tx: u32, ty: u32| {
            let tile = NativeTileSpec {
                tile_id: 0, // assigned at manifest assembly
                primary_ifd: idx,
                tx,
                ty,
                valid_rect: NativeTileSpec::physical(ifd, tx, ty),
            };
            mesh::build(proj, tile, &domain, config)
        };
        for (ty, tx) in candidates.clone() {
            if let Some((m, refinement_error)) = build(tx, ty)? {
                // Cull and charge only after accounting for the projection
                // tolerance of this tessellation, including hidden tiles.
                err = err.max(refinement_error);
                if let Some(reason) = occlusion.and_then(|c| c.hidden(&m)) {
                    if reason.resident {
                        resident_skips.insert((tx, ty));
                    }
                    omitted.insert((tx, ty), reason);
                    continue;
                }
                bytes += m.gpu_bytes();
                if bytes > budget {
                    return Ok(LevelOutcome::OverBudget);
                }
                tiles.push(m);
            }
        }
        // Only neighbours of visible tiles can contribute bilinear taps.
        // Rebuild those on demand instead of storing all hidden geometry.
        if let Some(c) = occlusion {
            let mut kept: BTreeSet<_> = tiles.iter().map(|t| (t.tile.tx, t.tile.ty)).collect();
            let mut gutters = BTreeSet::new();
            for t in &tiles {
                for (dx, dy, x, y) in cover::neighbours(t.tile.tx, t.tile.ty) {
                    if !c.resident_gutters()
                        && resident_skips.contains(&(x, y))
                        && regions
                            .iter()
                            .any(|(xs, ys)| xs.contains(&x) && ys.contains(&y))
                        && c.gutter(t, dx, dy) != Gutter::Unused
                    {
                        // The resident cover owns every visible fragment, but a
                        // later bilinear restyle may need this tile's edge texels.
                        filter_donors = true;
                        continue;
                    }
                    if kept.contains(&(x, y))
                        || !regions
                            .iter()
                            .any(|(xs, ys)| xs.contains(&x) && ys.contains(&y))
                    {
                        continue;
                    }
                    match c.gutter(t, dx, dy) {
                        Gutter::Needed => {
                            kept.insert((x, y));
                            gutters.insert((x, y));
                        }
                        Gutter::Covered => {
                            covered_gutters.insert((x, y));
                        }
                        Gutter::Unused => {}
                    }
                }
            }
            for (x, y) in gutters {
                resident_skips.remove(&(x, y));
                omitted.remove(&(x, y));
                if let Some((m, refinement_error)) = build(x, y)? {
                    bytes += m.gpu_bytes();
                    if bytes > budget {
                        return Ok(LevelOutcome::OverBudget);
                    }
                    err = err.max(refinement_error);
                    tiles.push(m);
                }
            }
        }
        // Prefer the tighter refinement target while preserving the public
        // quarter-pixel contract at the finest supported shared grid.
        if err <= mesh::TARGET_ERROR_PX || (cells == 32 && err <= 0.25) {
            // A kept tile's gutter consumers are hidden only by upper fine
            // coverage padded in camera pixels, and its neighbour is omitted.
            let covered_gap = covered_gutters.iter().any(|k| omitted.contains_key(k));
            let [cx, cy] = mix(
                [camera.bounds[0], camera.bounds[1]],
                [camera.bounds[2], camera.bounds[3]],
                0.5,
            );
            let [rx, ry] = camera.resolution();
            // Order by the world-space bounds center: a regular tile's origin
            // is a shared anchor, not its location.
            let distance = |m: &TileMesh| {
                let center: Point = std::array::from_fn(|i| {
                    m.origin[i] + (f64::from(m.bounds[i]) + f64::from(m.bounds[i + 2])) * 0.5
                });
                ((wrap_near(center[0], cx, WORLD) - cx) / rx).hypot((center[1] - cy) / ry)
            };
            tiles.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
            return Ok(LevelOutcome::Fits {
                tiles,
                cells: u32::from(cells),
                skips: ResidentSkips {
                    tiles: resident_skips.len(),
                    filter_donors,
                    screen: omitted.values().any(|o: &Occlusion| o.screen) || covered_gap,
                    // A coarse preview paints no fine coverage: a gutter only
                    // it hides would expose a missing bilinear tap.
                    coarse_holes: role == MeshLevel::Underlay
                        && (omitted.values().any(|o: &Occlusion| !o.coarse) || covered_gap),
                },
            });
        }
    }
    Err(PlanError::GeometryLimit)
}

impl NativeView {
    /// A view with no tiles, resolved to the finest IFD.
    pub fn empty() -> Self {
        Self {
            tiles: vec![],
            mesh_cells: 0,
            max_err_micro_px: 0,
            row_streaming: true,
            resolved_ifd: 0,
            proj_points: 0,
        }
    }

    /// Number the tiles of an assembled manifest in painter order.
    pub fn assign_tile_ids(&mut self) {
        for (id, mesh) in self.tiles.iter_mut().enumerate() {
            mesh.tile.tile_id = id as u32;
        }
    }

    /// Little endian. Six u32 header words (last = total vertex count), 80-byte
    /// records, 24-byte vertices (offset hi.xy, offset lo.xy, pixel.xy) and
    /// tile-local u16 indices. Record offsets count vertices and indices
    /// respectively. Bounds are relative to the f64 tile origin.
    pub fn pack(&self) -> Vec<u8> {
        pack_records(
            &self.tiles,
            PackHeader {
                mesh_cells: self.mesh_cells,
                max_err_micro_px: self.max_err_micro_px,
                row_streaming: self.row_streaming,
                resolved_ifd: self.resolved_ifd,
            },
            None,
        )
    }
}

/// Wire header of a manifest; `resolved_ifd` is 0 for a merged mosaic.
pub struct PackHeader {
    pub mesh_cells: u32,
    pub max_err_micro_px: u32,
    pub row_streaming: bool,
    pub resolved_ifd: u16,
}

pub fn pack_records(tiles: &[TileMesh], header: PackHeader, scenes: Option<&[usize]>) -> Vec<u8> {
    let mut out = vec![];
    if scenes.is_some() {
        out.extend(MOSAIC_MAGIC.to_le_bytes());
        out.extend(MOSAIC_VERSION.to_le_bytes());
    }
    let mut vert_start = 0;
    let mut idx_start = 0;
    for v in [
        tiles.len() as u32,
        header.mesh_cells,
        header.max_err_micro_px,
        header.row_streaming as u32,
        u32::from(header.resolved_ifd),
        tiles.iter().map(|m| m.vertices.len() as u32).sum(),
    ] {
        out.extend(v.to_le_bytes());
    }
    for (i, m) in tiles.iter().enumerate() {
        let t = m.tile;
        for v in [
            t.tile_id,
            u32::from(t.primary_ifd),
            t.tx,
            t.ty,
            t.valid_rect.width(),
            t.valid_rect.height(),
        ] {
            out.extend(v.to_le_bytes());
        }
        for v in m.origin {
            out.extend(v.to_le_bytes());
        }
        for v in [
            vert_start,
            m.vertices.len() as u32,
            idx_start,
            m.indices.len() as u32,
        ] {
            out.extend(v.to_le_bytes());
        }
        for v in m.bounds {
            out.extend(v.to_le_bytes());
        }
        out.extend((m.level as u32).to_le_bytes());
        out.extend(m.topology.to_wire().to_le_bytes());
        if let Some(ids) = scenes {
            out.extend((ids[i] as u32).to_le_bytes());
            let [bx, by] = m.gutter_band.map(u32::from);
            out.extend((bx | by << 16).to_le_bytes());
        }
        vert_start += m.vertices.len() as u32;
        idx_start += m.indices.len() as u32;
    }
    for m in tiles {
        for v in &m.vertices {
            for word in v.off_hi.into_iter().chain(v.off_lo).chain(v.px) {
                out.extend(word.to_le_bytes());
            }
        }
    }
    for m in tiles {
        for v in &m.indices {
            out.extend(v.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_raster::Affine2D;
    use rg_georef::Trace;

    #[test]
    fn direct_polar_mercator_matches_checked_projection_on_display_band() {
        for epsg in [3031, 3413] {
            let CrsModel::PolarStereographic(mut ps) = CrsModel::from_epsg(epsg).unwrap() else {
                unreachable!()
            };
            ps.false_easting = 48_000.;
            ps.false_northing = -31_000.;
            ps.unit = 0.3048;
            let src = CrsModel::PolarStereographic(ps);
            for j in -50i32..=50 {
                let t = 2f64.powf(f64::from(j) / 10.);
                let r = t * ps.scale_factor / ps.unit;
                for i in 0..32 {
                    let (s, c) = (f64::from(i) * std::f64::consts::TAU / 32.).sin_cos();
                    let (x, y) = (ps.false_easting + r * c, ps.false_northing + r * s);
                    let Some(q) = mesh::polar_mercator(&ps, x, y) else {
                        assert_eq!(j.abs(), 50);
                        continue;
                    };
                    let (ex, ey) = src.transform_point(&CrsModel::Epsg3857, x, y).unwrap();
                    assert!((wrap_near(q[0], ex, WORLD) - ex).hypot(q[1] - ey) < 1e-6);
                }
            }
            assert!(mesh::polar_mercator(&ps, ps.false_easting, ps.false_northing).is_none());
        }
    }
    #[test]
    fn continuous_footprint_edge_resolves_beyond_eight_bisections() {
        let bytes = include_bytes!("../../../js/demo/fixtures/svalbard_deflate_3413.tif");
        let mut cog = cogzilla_tiff::parse_cog(bytes).unwrap();
        let ifd = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
        // A continuous Mercator meridian sampled in a high-resolution
        // geographic image. At depth eight its chord still misses by pixels.
        ifd.pixel_to_crs = Affine2D::from_gdal([0., 1e-5, 0., 60., 0., -1e-5]);
        ifd.crs_to_pixel = ifd.pixel_to_crs.invert().unwrap();
        let grids = SourceGrids::new(&cog);
        let points = Cell::new(0);
        let proj = Projection {
            src: Cow::Borrowed(&CrsModel::Geographic),
            ifd: &cog.ifds[0],
            grid: Cow::Borrowed(grids.get(0).unwrap()),
            points: &points,
        };
        let screen = [[0., 0.], [0., CAP]];
        let start = mix(screen[0], screen[1], 64. / 256.);
        let end = mix(screen[0], screen[1], 65. / 256.);
        let chord = mix(
            proj.inverse(start).unwrap(),
            proj.inverse(end).unwrap(),
            0.5,
        );
        let actual = proj.inverse(mix(start, end, 0.5)).unwrap();
        assert!((actual[1] - chord[1]).abs() > 0.5);

        let mut footprint = Trace {
            bounds: EMPTY,
            covered: vec![],
            uncertain: false,
        };
        footprint.edge(
            &proj,
            screen,
            screen.map(|p| proj.inverse(p)),
            0,
            proj.rect(),
        );
        assert!(!footprint.uncertain);
        assert!(!footprint.covered.is_empty());
    }
}

//! Header-only probes, `EPSG:3857` source footprints, and exact `value @ cursor` inspection
//! served from the engine's warm decoded block cache (no fetches, no re-render).

use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_4;

use cogzilla_codec::PlanarConfig;
use cogzilla_proj::CrsModel;
use cogzilla_tiff::{CogIndex, TileLocation};
use rg_core::{BlockKey, PixelFormat, QueryId, SourceId};
use rg_expr::{Expr, Program};
use rg_format::tile_block_index;
use rg_kernel::{Frame, ResampleMode, RowView, decode_sample_f64};
use rg_plan::{IfdChoice, InputBinding};

use crate::{CachedBlock, Engine, OutputSpec, Target};

/// Spherical Web Mercator half-extent (`π · 6378137` m); `EPSG:3857` is periodic in `x` by twice this.
pub const MERCATOR_CAP: f64 = 20_037_508.342_789_244;
/// Latitude (degrees) at which spherical Web Mercator reaches `±MERCATOR_CAP`.
pub const MERCATOR_MAX_LAT: f64 = 85.051_128_779_806_59;
const WORLD: f64 = 2.0 * MERCATOR_CAP;
const EARTH_RADIUS: f64 = 6_378_137.0;
/// Pixel-edge samples per raster edge. Polar and UTM edges are curves in Web Mercator, so the
/// extremes generally lie between the corners.
const EDGE_SAMPLES: u32 = 256;

/// Geographic footprint of a source's full-resolution grid in `EPSG:3857`.
///
/// `min_x`/`max_x` are unwrapped across the antimeridian and shifted so the footprint's center
/// lies in `[-MERCATOR_CAP, MERCATOR_CAP)`; `min_x` may therefore be `< -MERCATOR_CAP` or `max_x`
/// `> MERCATOR_CAP` for footprints straddling `±180°`. A footprint containing a pole spans the
/// whole world in `x` and reaches the clamped Web Mercator edge in `y`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceBounds3857 {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
    /// Full-resolution (IFD 0) raster width in pixels.
    pub width: u32,
    /// Full-resolution (IFD 0) raster height in pixels.
    pub height: u32,
}

impl SourceBounds3857 {
    /// `[min_x, min_y, max_x, max_y, width, height]`, the `rg_source_bounds_3857` ABI layout.
    pub fn to_array(self) -> [f64; 6] {
        [
            self.min_x,
            self.min_y,
            self.max_x,
            self.max_y,
            f64::from(self.width),
            f64::from(self.height),
        ]
    }
}

/// Exact readout of the active expression at one `EPSG:3857` point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointInspection {
    /// The expression produced a finite value with a valid mask (`false` for nodata).
    pub valid: bool,
    /// Expression output (the same `f32` the renderer receives) widened to `f64`; `NaN` if invalid.
    pub value: f64,
    /// Column of the primary input's covering pixel in the selected IFD.
    pub src_x: u32,
    /// Row of the primary input's covering pixel in the selected IFD.
    pub src_y: u32,
    /// Primary input IFD the readout came from (the finest level whose blocks are resident).
    pub ifd: u16,
    /// Primary input's raw decoded sample at full `f64` precision. Equals the nodata sentinel when
    /// that pixel is nodata; `NaN` when its block is sparse.
    pub raw: f64,
}

impl PointInspection {
    /// `[valid (1.0 | 0.0), value, src_x, src_y, ifd_idx, nodata_or_raw]`, the `rg_inspect_3857`
    /// ABI layout.
    pub fn to_array(self) -> [f64; 6] {
        [
            if self.valid { 1.0 } else { 0.0 },
            self.value,
            f64::from(self.src_x),
            f64::from(self.src_y),
            f64::from(self.ifd),
            self.raw,
        ]
    }
}

/// Latitudes at or beyond `±MERCATOR_MAX_LAT` map exactly onto the square domain edge.
fn mercator_y(lat_deg: f64) -> f64 {
    if lat_deg.abs() >= MERCATOR_MAX_LAT {
        return MERCATOR_CAP.copysign(lat_deg);
    }
    let phi = lat_deg.to_radians();
    (EARTH_RADIUS * (FRAC_PI_4 + phi * 0.5).tan().ln()).clamp(-MERCATOR_CAP, MERCATOR_CAP)
}

/// Move `x` by whole periods to the copy nearest `reference`.
fn near(x: f64, reference: f64, period: f64) -> f64 {
    x + ((reference - x) / period).round() * period
}

/// Project the IFD 0 pixel-edge perimeter (plus pole containment) into `EPSG:3857`.
///
/// Returns `None` without an affine/GCP geotransform, a recognized CRS, a non-empty grid, or any
/// part of the footprint inside the Web Mercator domain.
pub fn footprint_3857(cog: &CogIndex) -> Option<SourceBounds3857> {
    if !cog.has_geo_transform() {
        return None;
    }
    let ifd = cog.ifds.first()?;
    if ifd.width == 0 || ifd.height == 0 {
        return None;
    }
    let src = CrsModel::from_geo_keys(&cog.geo_keys).ok()?;
    let (w, h) = (f64::from(ifd.width), f64::from(ifd.height));
    let corners = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]];

    // Walk the closed perimeter, unwrapping longitude so antimeridian crossings stay continuous.
    let (mut lon_lo, mut lon_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut lat_lo, mut lat_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut first_lon = None;
    let mut prev_lon = None;
    let mut unwrap = 0.0;
    let step = |d: f64| {
        if d > 180.0 {
            -360.0
        } else if d < -180.0 {
            360.0
        } else {
            0.0
        }
    };
    for edge in 0..4 {
        let (a, b) = (corners[edge], corners[(edge + 1) % 4]);
        for i in 0..EDGE_SAMPLES {
            let t = f64::from(i) / f64::from(EDGE_SAMPLES);
            let (x, y) = ifd
                .pixel_to_crs
                .forward(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
            let (lon, lat) = src.to_lonlat_deg(x, y);
            if !lon.is_finite() || !lat.is_finite() || !(-90.0..=90.0).contains(&lat) {
                continue;
            }
            if let Some(p) = prev_lon {
                unwrap += step(lon - p);
            }
            first_lon.get_or_insert(lon);
            prev_lon = Some(lon);
            let u = lon + unwrap;
            lon_lo = lon_lo.min(u);
            lon_hi = lon_hi.max(u);
            lat_lo = lat_lo.min(lat);
            lat_hi = lat_hi.max(lat);
        }
    }
    let (first, last) = (first_lon?, prev_lon?);
    // A perimeter that winds once around the axis encloses a pole.
    let winding = unwrap + step(first - last);

    let pole_inside = |lat: f64| {
        CrsModel::Geographic
            .transform_point(&src, 0.0, lat)
            .is_some_and(|(x, y)| {
                let (u, v) = ifd.crs_to_pixel.forward(x, y);
                (0.0..=w).contains(&u) && (0.0..=h).contains(&v)
            })
    };
    let mut north = pole_inside(90.0);
    let mut south = pole_inside(-90.0);
    if winding.abs() > 180.0 && !north && !south {
        if lat_lo + lat_hi >= 0.0 {
            north = true;
        } else {
            south = true;
        }
    }
    if north {
        lat_hi = 90.0;
    }
    if south {
        lat_lo = -90.0;
    }

    let (min_x, max_x) = if north || south || lon_hi - lon_lo >= 360.0 {
        (-MERCATOR_CAP, MERCATOR_CAP)
    } else {
        let shift = (((lon_lo + lon_hi) * 0.5 + 180.0) / 360.0).floor() * 360.0;
        let to_x = |lon: f64| (lon - shift) * (MERCATOR_CAP / 180.0);
        (to_x(lon_lo), to_x(lon_hi))
    };
    let (min_y, max_y) = (mercator_y(lat_lo), mercator_y(lat_hi));
    let ok = [min_x, min_y, max_x, max_y].iter().all(|v| v.is_finite())
        && min_x < max_x
        && min_y < max_y;
    ok.then_some(SourceBounds3857 {
        min_x,
        min_y,
        max_x,
        max_y,
        width: ifd.width,
        height: ifd.height,
    })
}

/// Covering pixel of one input in one IFD. `block == None` means a sparse/missing block (the
/// input slot evaluates as invalid without any bytes).
#[derive(Clone, Copy)]
struct Located {
    ifd: u16,
    px: u32,
    py: u32,
    /// `(key, row in block, column in block, band offset within the pixel)`.
    block: Option<(BlockKey, u32, u32, u16)>,
}

fn locate(
    cog: &CogIndex,
    binding: &InputBinding,
    ifd_idx: u16,
    sx: f64,
    sy: f64,
) -> Option<Located> {
    let ifd = cog.ifds.get(usize::from(ifd_idx))?;
    let (u, v) = ifd.crs_to_pixel.forward(sx, sy);
    if !(u >= 0.0 && v >= 0.0 && u < f64::from(ifd.width) && v < f64::from(ifd.height)) {
        return None;
    }
    let (px, py) = (u as u32, v as u32);
    let (tw, th) = (ifd.tile_width.max(1), ifd.tile_height.max(1));
    let (tx, ty) = (px / tw, py / th);
    let block = if binding.band < ifd.samples_per_pixel {
        match tile_block_index(ifd, tx, ty, binding.band) {
            Some((block_idx, TileLocation::Data { .. })) => {
                let band_offset = match ifd.planar_config {
                    PlanarConfig::Chunky => binding.band,
                    PlanarConfig::Planar => 0,
                };
                let key = BlockKey {
                    source: binding.source,
                    ifd: ifd_idx,
                    block_idx,
                };
                Some((key, py - ty * th, px - tx * tw, band_offset))
            }
            _ => None,
        }
    } else {
        None
    };
    Some(Located {
        ifd: ifd_idx,
        px,
        py,
        block,
    })
}

fn resident(blocks: &BTreeMap<BlockKey, CachedBlock>, loc: &Located) -> bool {
    loc.block.is_none_or(|(key, row, ..)| {
        blocks
            .get(&key)
            .is_some_and(|cb| cb.state.watermark() > row)
    })
}

/// Projects into each input's CRS once, then walks the primary's IFDs finest-first and evaluates
/// the program at the first level whose covering rows are all decoded.
fn inspect(
    sources: &BTreeMap<SourceId, CogIndex>,
    blocks: &BTreeMap<BlockKey, CachedBlock>,
    crs_cache: &mut BTreeMap<SourceId, Option<CrsModel>>,
    frame: &mut Frame,
    inputs: &[InputBinding],
    program: &Program,
    x: f64,
    y: f64,
) -> Option<PointInspection> {
    if inputs.is_empty() || inputs.len() < usize::from(program.num_inputs) {
        return None;
    }
    // Each input's point in its own CRS (`None` when outside that projection's domain).
    let mut points = Vec::with_capacity(inputs.len());
    for b in inputs {
        let cog = sources.get(&b.source)?;
        let crs = crs_cache
            .entry(b.source)
            .or_insert_with(|| {
                cog.has_geo_transform()
                    .then(|| CrsModel::from_geo_keys(&cog.geo_keys).ok())
                    .flatten()
            })
            .as_ref();
        let point = crs.and_then(|crs| {
            let (mut sx, sy) = CrsModel::Epsg3857.transform_point(crs, x, y)?;
            let period = if crs.is_geographic() {
                360.0
            } else if crs.is_web_mercator() {
                WORLD
            } else {
                0.0
            };
            if period > 0.0 {
                let d = cog.full_res();
                let (cx, _) = d
                    .pixel_to_crs
                    .forward(f64::from(d.width) * 0.5, f64::from(d.height) * 0.5);
                sx = near(sx, cx, period);
            }
            Some((sx, sy))
        });
        points.push((cog, point));
    }
    let (primary_cog, primary_point) = points[0];
    let (psx, psy) = primary_point?;

    let levels: Vec<u16> = match inputs[0].ifd_choice {
        IfdChoice::Fixed(i) => vec![i],
        IfdChoice::Auto => (0..primary_cog.ifds.len() as u16).collect(),
    };
    'level: for k in levels {
        let Some(primary) = locate(primary_cog, &inputs[0], k, psx, psy) else {
            continue;
        };
        let pd = &primary_cog.ifds[usize::from(k)];
        let mut locs = Vec::with_capacity(inputs.len());
        locs.push(Some(primary));
        for (i, b) in inputs.iter().enumerate().skip(1) {
            let (cog, point) = points[i];
            // Same-grid bands pair by dimensions, as the native planner does; otherwise by index.
            let idx = match b.ifd_choice {
                IfdChoice::Fixed(f) => f,
                IfdChoice::Auto => cog
                    .ifds
                    .iter()
                    .position(|d| (d.width, d.height) == (pd.width, pd.height))
                    .map_or(k, |p| p as u16),
            };
            locs.push(point.and_then(|(sx, sy)| locate(cog, b, idx, sx, sy)));
        }
        if !locs.iter().flatten().all(|l| resident(blocks, l)) {
            continue 'level;
        }

        let mut views = vec![RowView::Invalid; inputs.len()];
        let mut raw = f64::NAN;
        for (i, loc) in locs.iter().enumerate() {
            let Some(Located {
                block: Some((key, row, col, band_offset)),
                ..
            }) = *loc
            else {
                continue;
            };
            let state = &blocks[&key].state;
            let spec = state.spec();
            let bps = spec.bytes_per_sample();
            let off = col as usize * usize::from(spec.samples_per_pixel) * bps;
            let bytes = &state.row_bytes(row)[off..];
            if i == 0 {
                let s = usize::from(band_offset) * bps;
                raw = decode_sample_f64(&bytes[s..s + bps], spec.sample_type, spec.byte_order);
            }
            views[i] = RowView::Raw {
                bytes,
                sample_type: spec.sample_type,
                byte_order: spec.byte_order,
                samples_per_pixel: spec.samples_per_pixel,
                band_offset,
                nodata: spec.nodata,
            };
        }
        let reg = frame.eval_chunk(program, &views, 0, 1);
        // Pack exactly as native strips are packed so the readout matches the rendered texel.
        let mut pair = [0u8; 8];
        frame.pack_rg32f(reg, 1, &mut pair);
        let valid = f32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]) == 1.0;
        let value = f32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
        return Some(PointInspection {
            valid,
            value: if valid { f64::from(value) } else { f64::NAN },
            src_x: primary.px,
            src_y: primary.py,
            ifd: primary.ifd,
            raw,
        });
    }
    None
}

impl Engine {
    /// Load TIFF headers for `sources` without planning or fetching any pixel blocks.
    ///
    /// Completes with `Action::Done` once every header is parsed (immediately for warm sources),
    /// or `Action::Failed` on network/format errors, after which `source_bounds_3857` can be read.
    /// Like any submission, this cancels the active query.
    pub fn submit_probe(&mut self, sources: &[SourceId]) -> QueryId {
        let inputs = sources
            .iter()
            .map(|&s| InputBinding::fixed(s, 0, 0))
            .collect();
        let program = Program::compile(&Expr::constant(0.0)).expect("constant program compiles");
        self.start_query(
            inputs,
            program,
            OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Probe,
        )
    }

    /// Whether `source`'s TIFF header has been parsed into the metadata cache.
    pub fn has_source_metadata(&self, source: SourceId) -> bool {
        self.sources.contains_key(&source)
    }

    /// `EPSG:3857` footprint of `source` (see [`footprint_3857`]); `None` until its metadata is
    /// loaded or if the CRS/geotransform is missing or unsupported.
    pub fn source_bounds_3857(&self, source: SourceId) -> Option<SourceBounds3857> {
        footprint_3857(self.sources.get(&source)?)
    }

    /// Evaluate the most recently submitted expression (or `b0` of the lowest loaded `SourceId`
    /// when nothing has been submitted) at an `EPSG:3857` point, using only resident blocks.
    ///
    /// `x` wraps periodically. Returns `None` when the point lies outside the primary input's
    /// footprint, its metadata is not loaded, or no IFD has every covering row decoded. A nodata
    /// pixel inside the footprint returns `Some` with `valid == false`. Never fetches, never
    /// touches pins/LRU order, and never emits output.
    pub fn inspect_point_3857(&mut self, x: f64, y: f64) -> Option<PointInspection> {
        if !x.is_finite() || !y.is_finite() || y.abs() >= MERCATOR_CAP {
            return None;
        }
        let x = (x + MERCATOR_CAP).rem_euclid(WORLD) - MERCATOR_CAP;
        let fallback;
        let (inputs, program) = match &self.inspect_ctx {
            Some((inputs, program)) => (inputs.as_slice(), program),
            None => {
                fallback = [InputBinding::auto(*self.sources.keys().next()?, 0)];
                (fallback.as_slice(), &self.identity_program)
            }
        };
        inspect(
            &self.sources,
            &self.blocks,
            &mut self.crs_cache,
            &mut self.frame,
            inputs,
            program,
            x,
            y,
        )
    }
}

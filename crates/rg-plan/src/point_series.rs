//! A temporal drill is a single independently ready point per submitted scene.
use super::*;
use rg_core::{SceneIndex, mercator};
use rg_georef::{PointBlock, PointRead, point_block};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeriesLevel {
    /// Use the active render's resolved bindings, or the finest level for a new stack.
    #[default]
    Render,
    Finest,
    Fixed(u16),
}

#[derive(Clone, Debug)]
pub enum SeriesSlot {
    /// One location per expression input, including uncovered secondary inputs.
    Covered(Vec<Option<PointBlock>>),
    Outside,
    MissingHeader,
    Error,
}

/// An internal-mask or alpha read paired with one input's covered value, exactly as
/// render planning pairs them per tile (see [`DepRole`]).
#[derive(Clone, Copy, Debug)]
pub struct PointCompanion {
    pub input_idx: u8,
    /// [`DepRole::ValidityMask`] or [`DepRole::Alpha`].
    pub role: DepRole,
    /// Pixel position inside the companion block, which may be tiled unlike the value's.
    pub read: PointRead,
    pub spec: BlockSpec,
}

impl SeriesSlot {
    /// Resolve the companions render pairs with each covered value, in the
    /// render's evaluation order (mask, then alpha). As in render, a value whose
    /// companion tile is sparse is invalid and becomes a sparse location. An
    /// undecodable internal mask makes the slot an `Error`.
    ///
    /// A single pixel addresses its mask tile directly, so unlike render tile rows
    /// a mask IFD tiled differently from its data IFD is still readable here.
    #[cfg_attr(feature = "pixel-grid", inline(never))]
    pub fn companions(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
    ) -> Vec<PointCompanion> {
        let Self::Covered(locs) = self else {
            return Vec::new();
        };
        if locs.len() > usize::from(u8::MAX) + 1 || inputs.len() > usize::from(u8::MAX) + 1 {
            *self = Self::Error;
            return Vec::new();
        }
        let mut out = Vec::new();
        for (i, (loc, binding)) in locs.iter_mut().zip(inputs).enumerate() {
            let Some(point) = loc else { continue };
            let Some(read) = point.block else { continue };
            let Some(cog) = sources.get(&read.key.source) else {
                continue;
            };
            let Some(dir) = cog.level(point.ifd) else {
                *self = Self::Error;
                return Vec::new();
            };
            if cog.mask(point.ifd).is_none() && cog.extras(point.ifd).is_empty() {
                continue;
            }
            let spec = cog
                .spec(point.ifd, read.key.block_idx)
                .expect("located block");
            let mask = if cog.mask(point.ifd).is_some() {
                let Some(m) = point_mask(cog, point.ifd, point.px, point.py) else {
                    *self = Self::Error;
                    return Vec::new();
                };
                Some((
                    DepRole::ValidityMask,
                    mask_companion(m.mask, read.key, m.idx, spec),
                    m.row,
                    m.col,
                ))
            } else {
                None
            };
            let alpha = alpha_companion(
                cog,
                ResolvedBinding {
                    source: binding.source,
                    band: binding.band,
                    ifd: point.ifd,
                },
                point.px / dir.tile_width.max(1),
                point.py / dir.tile_height.max(1),
            )
            .map(|(c, associated)| (DepRole::Alpha { associated }, c, read.row, read.col));
            let start = out.len();
            for (role, companion, row, col) in [mask, alpha].into_iter().flatten() {
                let Some(c) = companion.block() else {
                    out.truncate(start);
                    point.block = None;
                    break;
                };
                out.push(PointCompanion {
                    input_idx: i as u8,
                    role,
                    read: PointRead {
                        key: c.key,
                        row,
                        col,
                        band_offset: c.band_offset,
                        address: BlockAddress::Range {
                            object: rg_core::ObjectId::ROOT,
                            offset: c.offset,
                            len: c.len,
                        },
                    },
                    spec: c.spec,
                });
            }
        }
        out
    }

    pub fn locate(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        x: f64,
        y: f64,
        level: SeriesLevel,
    ) -> Self {
        if inputs.len() > usize::from(u8::MAX) + 1 {
            return Self::Error;
        }
        if !x.is_finite() || !y.is_finite() || y.abs() >= mercator::CAP {
            return Self::Outside;
        }
        let x = mercator::wrap_x(x);
        let mut locs = Vec::with_capacity(inputs.len());
        let mut dimensions = None;
        let mut primary_ifd = 0;
        for b in inputs {
            let Some(cog) = sources.get(&b.source) else {
                return Self::MissingHeader;
            };
            let idx = match (level, b.ifd) {
                (SeriesLevel::Fixed(k), _) => k,
                (SeriesLevel::Finest, _) => 0,
                (SeriesLevel::Render, IfdChoice::Fixed(k)) => k,
                (SeriesLevel::Render, IfdChoice::Auto) => dimensions
                    .and_then(|dims| cog.iter().position(|d| (d.width, d.height) == dims))
                    .map_or(primary_ifd, |i| i as u16),
            };
            let Some(dir) = cog.level(idx) else {
                return Self::Error;
            };
            if !cog.has_geo_transform() || b.band >= dir.samples_per_pixel {
                return Self::Error;
            }
            let Ok(crs) = rg_georef::crs_from_geo_keys(cog.geo_keys()) else {
                return Self::Error;
            };
            let loc = CrsModel::WEB_MERCATOR
                .transformer_to(&crs)
                .point(x, y)
                .ok()
                .and_then(|(sx, sy)| point_block(cog, &crs, b, idx, sx, sy));
            if locs.is_empty() {
                if loc.is_none() {
                    return Self::Outside;
                }
                dimensions = Some((dir.width, dir.height));
                primary_ifd = idx;
            }
            locs.push(loc);
        }
        if locs.is_empty() {
            Self::Error
        } else {
            Self::Covered(locs)
        }
    }
}

/// Mask tile and in-tile position of pixel `(px, py)` in its own (possibly distinct) tiling.
struct PointMask<'a> {
    mask: &'a rg_format::MaskIfdMeta,
    idx: u32,
    row: u32,
    col: u32,
}

fn point_mask(source: &SourceIndex, level: u16, px: u32, py: u32) -> Option<PointMask<'_>> {
    let mask = source.eligible_mask(level)?;
    let (tw, th) = (mask.tile_width, mask.tile_height);
    if tw == 0 || th == 0 || px / tw >= mask.tiles_across || py / th >= mask.tiles_down {
        return None;
    }
    let idx = (py / th)
        .checked_mul(mask.tiles_across)?
        .checked_add(px / tw)
        .filter(|&i| i < composite::MASK_INDEX)?;
    Some(PointMask {
        mask,
        idx,
        row: py % th,
        col: px % tw,
    })
}

impl Plan {
    pub fn build_point_series(
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[Vec<InputBinding>],
        x: f64,
        y: f64,
        level: SeriesLevel,
    ) -> Result<(Self, Vec<SeriesSlot>), PlanError> {
        Self::build_point_series_with_budget(sources, scenes, x, y, level, usize::MAX)
    }

    pub fn build_point_series_with_budget(
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[Vec<InputBinding>],
        x: f64,
        y: f64,
        level: SeriesLevel,
        budget: usize,
    ) -> Result<(Self, Vec<SeriesSlot>), PlanError> {
        if scenes.is_empty() || scenes.len() > u16::MAX as usize {
            return Err(PlanError::NoInputs);
        }
        let mut builder = PlanBuilder::default();
        let mut slots = Vec::with_capacity(scenes.len());
        for (t, inputs) in scenes.iter().enumerate() {
            if inputs.is_empty() || inputs.len() > 256 {
                return Err(PlanError::NoInputs);
            }
            let mut slot = SeriesSlot::locate(sources, inputs, x, y, level);
            if let SeriesSlot::Covered(locs) = &slot {
                for (input, loc) in inputs.iter().zip(locs) {
                    if let Some(point) = loc {
                        let level = sources[&input.source]
                            .level(point.ifd)
                            .ok_or(PlanError::InvalidIfd(input.source, point.ifd))?;
                        validate_scalar_type(input.source, point.ifd, level.sample_type)?;
                    }
                }
            }
            let companions = slot.companions(sources, inputs);
            if let SeriesSlot::Covered(locs) = &slot {
                let mut companions = companions.iter().peekable();
                for (i, loc) in locs.iter().enumerate() {
                    let Some((point, read)) = loc.and_then(|p| p.block.map(|r| (p, r))) else {
                        continue;
                    };
                    let cog = &sources[&read.key.source];

                    let spec = cog
                        .spec(point.ifd, read.key.block_idx)
                        .expect("located block");
                    builder.register(
                        BlockDep {
                            input_idx: i as u8,
                            role: DepRole::Value,
                            block: read.key,
                            tile_x_off: read.col,
                            row_start: read.row,
                            row_end: read.row + 1,
                            band_offset: read.band_offset,
                            block_origin_x: point.px - read.col,
                            block_origin_y: point.py - read.row,
                        },
                        read.address,
                        spec,
                        false,
                    );
                    while let Some(c) = companions.next_if(|c| usize::from(c.input_idx) == i) {
                        builder.register(
                            BlockDep {
                                input_idx: c.input_idx,
                                role: c.role,
                                block: c.read.key,
                                tile_x_off: c.read.col,
                                row_start: c.read.row,
                                row_end: c.read.row + 1,
                                band_offset: c.read.band_offset,
                                block_origin_x: point.px - c.read.col,
                                block_origin_y: point.py - c.read.row,
                            },
                            c.read.address,
                            c.spec,
                            false,
                        );
                    }
                }
            }
            let x = t as u32;
            builder.finish_unit(
                Rect::new(x, 0, x + 1, 1),
                UnitKind::Aligned,
                PixelFormat::R32ui,
                budget,
            )?;
            builder.units[t].scene = SceneIndex(t as u16);
            slots.push(slot);
        }
        let mut plan = builder.finish(Rect::new(0, 0, scenes.len() as u32, 1), PlanKind::Rows);
        plan.order = LoopOrder::PointSeries;
        Ok((plan, slots))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::SampleType;
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
    use rg_format::{Compression, Predictor};
    use rg_format::{MaskBlockLayout, MaskIfdMeta};

    const SIDE: u32 = 8;
    const TILE: u32 = 4;

    /// `SIDE`² raster with `TILE`² tiles whose pixel `(px, py)` covers EPSG:3857
    /// `[px, px + 1] x [SIDE - py - 1, SIDE - py]`.
    fn data(spp: u16, planar: bool, extra: Vec<u16>) -> IfdMetaBuilder {
        let tiles = (SIDE / TILE).pow(2) * if planar { u32::from(spp) } else { 1 };
        IfdMetaBuilder::new(SIDE, SIDE)
            .tile_size(TILE, TILE)
            .sample_type(SampleType::Uint8)
            .bands(spp)
            .planar(if planar {
                rg_format::PlanarConfig::Planar
            } else {
                rg_format::PlanarConfig::Chunky
            })
            .extra_samples(extra)
            .pixel_to_crs(Affine2D {
                a: 1.,
                b: 0.,
                c: 0.,
                d: 0.,
                e: -1.,
                f: f64::from(SIDE),
            })
            .offsets_and_counts(
                (0..tiles).map(|i| 1000 + 100 * u64::from(i)).collect(),
                vec![64; tiles as usize],
            )
    }

    fn mask(tw: u32, th: u32, bits: u16, offsets: Vec<u64>) -> Box<MaskIfdMeta> {
        let counts = offsets
            .iter()
            .map(|&o| if o == 0 { 0 } else { 9 })
            .collect();
        Box::new(MaskIfdMeta {
            width: SIDE,
            height: SIDE,
            tile_width: tw,
            tile_height: th,
            tiles_across: SIDE.div_ceil(tw),
            tiles_down: SIDE.div_ceil(th),
            bits_per_sample: bits,
            compression: Compression::None,
            predictor: Predictor::None,
            is_stripped: false,
            layout: MaskBlockLayout {
                tile_width: tw,
                tile_height: th,
                predictor: Predictor::None,
                compression: Compression::None,
                bits_per_sample: bits,
            },
            tile_offsets: offsets.into(),
            tile_byte_counts: counts,
        })
    }

    fn masked(mask: Box<MaskIfdMeta>) -> rg_format::CogIndex {
        let mut ifd = data(1, false, vec![]).build();
        ifd.mask_ifd = Some(mask);
        CogIndexBuilder::from_ifd(ifd).epsg(3857).build()
    }

    fn sources(cogs: Vec<rg_format::CogIndex>) -> BTreeMap<SourceId, SourceIndex> {
        cogs.into_iter()
            .enumerate()
            .map(|(i, c)| (SourceId(i as u32), c.into()))
            .collect()
    }

    fn center(px: u32, py: u32) -> (f64, f64) {
        (f64::from(px) + 0.5, f64::from(SIDE - py) - 0.5)
    }

    type Dep = (u8, DepRole, BlockKey, u16, u32, u32, u32, u32, u64, u32);

    fn shape(plan: &Plan, deps: &[BlockDep]) -> Vec<Dep> {
        let mut out: Vec<_> = deps
            .iter()
            .map(|d| {
                let b = &plan.blocks[&d.block];
                (
                    d.input_idx,
                    d.role,
                    d.block,
                    d.band_offset,
                    d.row_start,
                    d.tile_x_off,
                    d.block_origin_x,
                    d.block_origin_y,
                    b.offset,
                    b.compressed_len,
                )
            })
            .collect();
        out.sort_by_key(|d| (d.0, d.2, d.3, format!("{:?}", d.1)));
        out
    }

    fn series(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: Vec<InputBinding>,
        px: u32,
        py: u32,
    ) -> (Plan, SeriesSlot) {
        let (x, y) = center(px, py);
        let (plan, mut slots) =
            Plan::build_point_series(sources, &[inputs], x, y, SeriesLevel::Finest).unwrap();
        (plan, slots.remove(0))
    }

    fn series_deps(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: Vec<InputBinding>,
        px: u32,
        py: u32,
    ) -> Vec<Dep> {
        let (plan, _) = series(sources, inputs, px, py);
        shape(&plan, &plan.units[0].deps)
    }

    /// Dependencies the aligned render planner registers for the same single pixel.
    fn render_deps(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[ResolvedBinding],
        px: u32,
        py: u32,
    ) -> Result<Vec<Dep>, PlanError> {
        let plan = Plan::build(
            sources,
            inputs,
            Rect::new(px, py, px + 1, py + 1),
            1,
            usize::MAX,
        )?;
        let deps: Vec<_> = plan.units.iter().flat_map(|u| u.deps.clone()).collect();
        Ok(shape(&plan, &deps))
    }

    fn roles(deps: &[Dep]) -> Vec<(u8, DepRole)> {
        deps.iter().map(|d| (d.0, d.1)).collect()
    }

    fn resolved(source: u32, band: u16) -> ResolvedBinding {
        ResolvedBinding {
            source: SourceId(source),
            band,
            ifd: 0,
        }
    }

    #[test]
    fn internal_mask_dep_matches_render_registration() {
        let srcs = sources(vec![masked(mask(
            TILE,
            TILE,
            1,
            vec![2000, 2100, 2200, 2300],
        ))]);
        for (px, py) in [(0, 0), (5, 1), (2, 6), (7, 7)] {
            let deps = series_deps(&srcs, vec![InputBinding::fixed(SourceId(0), 0, 0)], px, py);
            assert_eq!(
                roles(&deps),
                [(0, DepRole::Value), (0, DepRole::ValidityMask)]
            );
            let spatial = (py / TILE) * 2 + px / TILE;
            assert_eq!(deps[1].2.block_idx, composite::MASK_INDEX | spatial);
            assert_eq!(deps[1].8, 2000 + 100 * u64::from(spatial));
            assert_eq!(deps, render_deps(&srcs, &[resolved(0, 0)], px, py).unwrap());
        }
        let (plan, _) = series(&srcs, vec![InputBinding::fixed(SourceId(0), 0, 0)], 5, 1);
        let mask = plan
            .blocks
            .values()
            .find(|b| b.key.block_idx & composite::MASK_INDEX != 0);
        let spec = mask.unwrap().spec;
        assert!(spec.packed_mask());
        assert_eq!((spec.width, spec.height), (TILE, TILE));
    }

    #[test]
    fn sparse_mask_tile_skips_the_value_like_render() {
        let srcs = sources(vec![masked(mask(TILE, TILE, 8, vec![2000, 0, 2200, 2300]))]);
        let (plan, slot) = series(&srcs, vec![InputBinding::fixed(SourceId(0), 0, 0)], 5, 1);
        assert!(plan.units[0].deps.is_empty());
        assert!(plan.blocks.is_empty());
        let SeriesSlot::Covered(locs) = slot else {
            panic!("{slot:?}")
        };
        let loc = locs[0].unwrap();
        assert!(loc.block.is_none(), "sparse mask makes the value sparse");
        assert_eq!((loc.px, loc.py), (5, 1));
        assert_eq!(render_deps(&srcs, &[resolved(0, 0)], 5, 1).unwrap(), []);
    }

    #[test]
    fn undecodable_mask_is_an_error_slot_and_a_render_error() {
        let srcs = sources(vec![masked(mask(TILE, TILE, 4, vec![2000; 4]))]);
        let (plan, slot) = series(&srcs, vec![InputBinding::fixed(SourceId(0), 0, 0)], 1, 1);
        assert!(matches!(slot, SeriesSlot::Error), "{slot:?}");
        assert!(plan.units[0].deps.is_empty());
        assert!(matches!(
            render_deps(&srcs, &[resolved(0, 0)], 1, 1),
            Err(PlanError::GridMismatch { .. })
        ));
    }

    #[test]
    fn differently_tiled_mask_is_addressed_in_its_own_grid() {
        // 8x2 mask strips under 4x4 data tiles: pixel (5, 6) is mask tile 3, row 0, col 5.
        let srcs = sources(vec![masked(mask(SIDE, 2, 1, vec![2000, 2100, 2200, 2300]))]);
        let deps = series_deps(&srcs, vec![InputBinding::fixed(SourceId(0), 0, 0)], 5, 6);
        assert_eq!(
            roles(&deps),
            [(0, DepRole::Value), (0, DepRole::ValidityMask)]
        );
        let (value, mask) = (deps[0], deps[1]);
        assert_eq!((value.4, value.5), (2, 1));
        assert_eq!(mask.2.block_idx, composite::MASK_INDEX | 3);
        assert_eq!((mask.4, mask.5, mask.6, mask.7, mask.8), (0, 5, 0, 6, 2300));
        let (plan, _) = series(&srcs, vec![InputBinding::fixed(SourceId(0), 0, 0)], 5, 6);
        let spec = plan.blocks[&mask.2].spec;
        assert_eq!((spec.width, spec.height), (SIDE, 2));
        // Render tile rows reuse the data rows for the mask, so they reject this layout.
        assert!(render_deps(&srcs, &[resolved(0, 0)], 5, 6).is_err());
    }

    #[test]
    fn mask_per_overview_level_follows_the_located_ifd() {
        let mut full = data(1, false, vec![]).build();
        full.mask_ifd = Some(mask(TILE, TILE, 1, vec![2000, 2100, 2200, 2300]));
        let mut half = IfdMetaBuilder::new(SIDE / 2, SIDE / 2)
            .tile_size(2, 2)
            .pixel_to_crs(Affine2D {
                a: 2.,
                b: 0.,
                c: 0.,
                d: 0.,
                e: -2.,
                f: f64::from(SIDE),
            })
            .offsets_and_counts(vec![5000, 5100, 5200, 5300], vec![16; 4])
            .build();
        let mut m = mask(2, 2, 1, vec![6000, 6100, 6200, 6300]);
        (m.width, m.height, m.tiles_across, m.tiles_down) = (4, 4, 2, 2);
        half.mask_ifd = Some(m);
        let srcs = sources(vec![
            CogIndexBuilder::from_ifds(vec![full, half])
                .epsg(3857)
                .build(),
        ]);
        let (x, y) = center(5, 6);
        let (plan, _) = Plan::build_point_series(
            &srcs,
            &[vec![InputBinding::auto(SourceId(0), 0)]],
            x,
            y,
            SeriesLevel::Fixed(1),
        )
        .unwrap();
        let deps = shape(&plan, &plan.units[0].deps);
        assert_eq!(
            roles(&deps),
            [(0, DepRole::Value), (0, DepRole::ValidityMask)]
        );
        // Overview pixel (2, 3) is tile 3 of the overview's own mask.
        assert_eq!(deps[1].2.ifd, 1);
        assert_eq!(deps[1].2.block_idx, composite::MASK_INDEX | 3);
        assert_eq!((deps[1].4, deps[1].5, deps[1].8), (1, 0, 6300));
    }

    #[test]
    fn alpha_dep_matches_render_for_chunky_and_planar_rgba() {
        for planar in [false, true] {
            for (tag, associated) in [(2, false), (1, true)] {
                let ifd = data(4, planar, vec![tag]).build();
                let srcs = sources(vec![CogIndexBuilder::from_ifd(ifd).epsg(3857).build()]);
                for band in 0..3 {
                    let deps =
                        series_deps(&srcs, vec![InputBinding::fixed(SourceId(0), 0, band)], 6, 2);
                    assert_eq!(
                        roles(&deps),
                        [(0, DepRole::Value), (0, DepRole::Alpha { associated })]
                    );
                    let alpha = deps[1];
                    if planar {
                        assert_eq!(alpha.3, 0);
                        assert_eq!(alpha.2.block_idx, 3 * 4 + 1, "alpha plane, tile 1");
                    } else {
                        assert_eq!(alpha.3, 3);
                        assert_eq!(alpha.2, deps[0].2, "chunky alpha shares the value tile");
                    }
                    assert_eq!(
                        deps,
                        render_deps(&srcs, &[resolved(0, band)], 6, 2).unwrap()
                    );
                }
                // An explicit read of the alpha sample itself keeps its raw values.
                let deps = series_deps(&srcs, vec![InputBinding::fixed(SourceId(0), 0, 3)], 6, 2);
                assert_eq!(roles(&deps), [(0, DepRole::Value)]);
            }
        }
        // ExtraSamples 0 (unspecified) is not opacity.
        let ifd = data(4, false, vec![0]).build();
        let srcs = sources(vec![CogIndexBuilder::from_ifd(ifd).epsg(3857).build()]);
        let deps = series_deps(&srcs, vec![InputBinding::fixed(SourceId(0), 0, 0)], 6, 2);
        assert_eq!(roles(&deps), [(0, DepRole::Value)]);
    }

    #[test]
    fn unspecified_extra_samples_pair_with_the_first_alpha() {
        // Per band of a four-band file: the alpha band and whether it premultiplies the value.
        let straight = |alpha| Some((alpha, false));
        for (extra, pairs) in [
            (vec![0, 0, 2], [straight(3), straight(3), straight(3), None]),
            (vec![0, 0, 1], [Some((3, true)), straight(3), straight(3), None]),
            (vec![2, 0], [straight(2), straight(2), None, straight(2)]),
            (vec![0, 1, 2], [Some((2, true)), straight(2), None, None]),
            (vec![0, 2, 2], [straight(2), straight(2), None, None]),
            (vec![0, 0, 0], [None; 4]),
        ] {
            for planar in [false, true] {
                let ifd = data(4, planar, extra.clone()).build();
                let srcs = sources(vec![CogIndexBuilder::from_ifd(ifd).epsg(3857).build()]);
                for (band, pair) in (0..).zip(pairs) {
                    let deps =
                        series_deps(&srcs, vec![InputBinding::fixed(SourceId(0), 0, band)], 6, 2);
                    let alpha = deps.iter().find_map(|d| {
                        let DepRole::Alpha { associated } = d.1 else {
                            return None;
                        };
                        let plane = if planar { d.2.block_idx / 4 } else { d.3.into() };
                        Some((plane, associated))
                    });
                    assert_eq!(deps.len(), 1 + usize::from(pair.is_some()));
                    assert_eq!(alpha, pair, "{extra:?} planar {planar} band {band}");
                    assert_eq!(
                        deps,
                        render_deps(&srcs, &[resolved(0, band)], 6, 2).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn sparse_planar_alpha_tile_skips_the_value_like_render() {
        let mut ifd = data(4, true, vec![2]).build();
        let mut counts = ifd.tile_byte_counts.to_vec();
        let mut offsets = ifd.tile_offsets.to_vec();
        (counts[3 * 4 + 1], offsets[3 * 4 + 1]) = (0, 0);
        ifd.tile_byte_counts = counts.into();
        ifd.tile_offsets = offsets.into();
        let srcs = sources(vec![CogIndexBuilder::from_ifd(ifd).epsg(3857).build()]);
        let (plan, slot) = series(&srcs, vec![InputBinding::fixed(SourceId(0), 0, 0)], 6, 2);
        assert!(plan.units[0].deps.is_empty());
        let SeriesSlot::Covered(locs) = slot else {
            panic!("{slot:?}")
        };
        assert!(locs[0].unwrap().block.is_none());
        assert_eq!(render_deps(&srcs, &[resolved(0, 0)], 6, 2).unwrap(), []);
        // Another tile of the same scene is unaffected.
        let deps = series_deps(&srcs, vec![InputBinding::fixed(SourceId(0), 0, 0)], 1, 1);
        assert_eq!(
            roles(&deps),
            [
                (0, DepRole::Value),
                (0, DepRole::Alpha { associated: false })
            ]
        );
    }

    #[test]
    fn multi_input_expression_pairs_companions_per_input() {
        let rgba = CogIndexBuilder::from_ifd(data(4, false, vec![2]).build())
            .epsg(3857)
            .build();
        let plain = CogIndexBuilder::from_ifd(data(1, false, vec![]).build())
            .epsg(3857)
            .build();
        let srcs = sources(vec![
            masked(mask(TILE, TILE, 1, vec![2000, 2100, 2200, 2300])),
            plain,
            rgba,
        ]);
        let inputs = [resolved(0, 0), resolved(1, 0), resolved(2, 1)];
        let deps = series_deps(
            &srcs,
            inputs
                .iter()
                .map(|b| InputBinding::fixed(b.source, 0, b.band))
                .collect(),
            3,
            5,
        );
        assert_eq!(
            roles(&deps),
            [
                (0, DepRole::Value),
                (0, DepRole::ValidityMask),
                (1, DepRole::Value),
                (2, DepRole::Value),
                (2, DepRole::Alpha { associated: false }),
            ]
        );
        assert_eq!(deps, render_deps(&srcs, &inputs, 3, 5).unwrap());
        // Chunky alpha is one physical block: liveness counts it once per unit.
        let (plan, _) = series(
            &srcs,
            inputs
                .iter()
                .map(|b| InputBinding::fixed(b.source, 0, b.band))
                .collect(),
            3,
            5,
        );
        assert_eq!(plan.blocks.len(), 4);
        assert!(plan.blocks.values().all(|b| b.total_uses == 1));
    }

    #[test]
    fn oversized_scene_inputs_reject_as_error_without_wrapping() {
        let srcs = sources(vec![masked(mask(
            TILE,
            TILE,
            1,
            vec![2000, 2100, 2200, 2300],
        ))]);
        let binding = InputBinding::fixed(SourceId(0), 0, 0);
        let inputs = vec![binding; usize::from(u8::MAX) + 2];
        let (x, y) = center(1, 1);

        let located = SeriesSlot::locate(&srcs, &inputs, x, y, SeriesLevel::Finest);
        assert!(matches!(located, SeriesSlot::Error), "{located:?}");

        let SeriesSlot::Covered(single) =
            SeriesSlot::locate(&srcs, &[binding], x, y, SeriesLevel::Finest)
        else {
            panic!("expected single input to be covered");
        };
        let mut slot = SeriesSlot::Covered(vec![single[0]; inputs.len()]);
        let companions = slot.companions(&srcs, &inputs);
        assert!(companions.is_empty());
        assert!(matches!(slot, SeriesSlot::Error), "{slot:?}");
    }

    #[test]
    fn out_of_bounds_ifd_in_companions_becomes_error_without_panicking() {
        let srcs = sources(vec![masked(mask(
            TILE,
            TILE,
            1,
            vec![2000, 2100, 2200, 2300],
        ))]);
        let binding = InputBinding::fixed(SourceId(0), 0, 0);
        let (x, y) = center(1, 1);
        let mut slot = SeriesSlot::locate(&srcs, &[binding], x, y, SeriesLevel::Finest);
        let SeriesSlot::Covered(locs) = &mut slot else {
            panic!("expected covered slot");
        };
        locs[0].as_mut().unwrap().ifd = 99;

        let companions = slot.companions(&srcs, &[binding]);
        assert!(companions.is_empty());
        assert!(matches!(slot, SeriesSlot::Error), "{slot:?}");
    }
}

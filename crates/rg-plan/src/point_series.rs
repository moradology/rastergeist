//! A temporal drill is a single independently ready point per submitted scene.
use super::*;
use rg_core::{SceneIndex, mercator};
use rg_georef::{PointBlock, point_block};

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

impl SeriesSlot {
    pub fn locate(
        sources: &BTreeMap<SourceId, CogIndex>,
        inputs: &[InputBinding],
        x: f64,
        y: f64,
        level: SeriesLevel,
    ) -> Self {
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
                    .and_then(|dims| cog.ifds.iter().position(|d| (d.width, d.height) == dims))
                    .map_or(primary_ifd, |i| i as u16),
            };
            let Some(dir) = cog.ifds.get(idx as usize) else {
                return Self::Error;
            };
            if !cog.has_geo_transform() || b.band >= dir.samples_per_pixel {
                return Self::Error;
            }
            let Ok(crs) = CrsModel::from_geo_keys(&cog.geo_keys) else {
                return Self::Error;
            };
            let loc = CrsModel::Epsg3857
                .transform_point(&crs, x, y)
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

impl Plan {
    pub fn build_point_series(
        sources: &BTreeMap<SourceId, CogIndex>,
        scenes: &[Vec<InputBinding>],
        x: f64,
        y: f64,
        level: SeriesLevel,
    ) -> Result<(Self, Vec<SeriesSlot>), PlanError> {
        Self::build_point_series_with_budget(sources, scenes, x, y, level, usize::MAX)
    }

    pub fn build_point_series_with_budget(
        sources: &BTreeMap<SourceId, CogIndex>,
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
            let slot = SeriesSlot::locate(sources, inputs, x, y, level);
            if let SeriesSlot::Covered(locs) = &slot {
                for (i, loc) in locs.iter().enumerate() {
                    let Some((point, read)) = loc.and_then(|p| p.block.map(|r| (p, r))) else {
                        continue;
                    };
                    let cog = &sources[&read.key.source];
                    let dir = &cog.ifds[point.ifd as usize];
                    let spec = BlockSpec::from_ifd(
                        dir,
                        read.key.block_idx,
                        cog.nodata_f64.or_else(|| cog.nodata.map(f64::from)),
                    );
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
                        read.offset,
                        read.len,
                        spec,
                        false,
                    );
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

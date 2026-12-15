//! Ordered EPSG:3857 patch assembly. Only the current horizontal band is admitted.
use super::*;
pub use rg_kernel::contour::VectorOp;
use rg_kernel::contour::{self, Features, Limits, Rows};

const PATCH: u32 = 16;
pub const MAX_LEVELS: usize = 256;
pub const MAX_VECTOR_BYTES: usize = 16 << 20;

#[derive(Clone, Copy, Debug)]
pub struct VectorGrid {
    pub bounds: [f64; 4],
    pub width: u32,
    pub height: u32,
    pub resample: ResampleMode,
}

#[derive(Debug, Clone)]
pub struct VectorSpec {
    pub operation: VectorOp,
    pub output: VectorOutput,
}

#[derive(Debug, Clone)]
pub enum VectorOutput {
    Geometry,
    Mvt {
        layer: String,
        tile_bbox: [f64; 4],
        extent: u32,
        buffer: u32,
    },
}

#[derive(Debug, Clone)]
pub enum VectorResult {
    Geometry(Features),
    Mvt(Vec<u8>),
}

fn valid_bounds([a, b, c, d]: [f64; 4]) -> bool {
    a < c && b < d && (c - a).is_finite() && (d - b).is_finite()
}

impl VectorSpec {
    pub fn validate(&self) -> Result<(), &'static str> {
        let (levels, min) = match &self.operation {
            VectorOp::Contours(v) => (v.as_slice(), 1),
            VectorOp::Isobands(v) => (v.as_slice(), 2),
            VectorOp::Polygonize => (&[][..], 0),
        };
        if !(min..=MAX_LEVELS).contains(&levels.len())
            || levels.iter().any(|z| !z.is_finite())
            || levels.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("expected finite, strictly increasing levels or breaks (max 256)");
        }
        if let VectorOutput::Mvt {
            layer,
            tile_bbox,
            extent,
            buffer,
        } = &self.output
        {
            if layer.len() > 256 || !valid_bounds(*tile_bbox) {
                return Err("invalid MVT layer or tile bounds");
            }
            contour::Layer::with_extent(layer, *extent, *buffer)
                .and_then(|mut l| l.in_world(*tile_bbox).map(|_| ()))
                .map_err(|_| "invalid MVT parameters")?;
        }
        Ok(())
    }

    pub fn validate_grid(&self, g: VectorGrid) -> Result<(), &'static str> {
        let classes = matches!(self.operation, VectorOp::Polygonize);
        let min = if classes { 1 } else { 2 };
        if !(min..=4096).contains(&g.width)
            || !(min..=4096).contains(&g.height)
            || !valid_bounds(g.bounds)
        {
            return Err("invalid vector bounds or dimensions (max 4096 per side)");
        }
        if classes && g.resample != ResampleMode::Nearest {
            return Err("polygonize requires nearest sampling");
        }
        Ok(())
    }
}

pub(crate) struct VectorPort {
    grid: VectorGrid,
    band: Vec<f32>,
    y: u32,
    pending: u32,
    classes: bool,
    rows: Rows,
    output: VectorOutput,
}

impl Analysis {
    pub(crate) fn admission_limit(&self, limit: usize) -> usize {
        match self {
            Self::Vector(p) => {
                limit.min(((p.y / PATCH + 1) * p.grid.width.div_ceil(PATCH)) as usize)
            }
            #[cfg(feature = "zonal-stats")]
            Self::Zonal { .. } => limit,
        }
    }
}

impl VectorPort {
    pub(super) fn plan(
        g: VectorGrid,
        spec: &VectorSpec,
        sources: &sources::SourceTable,
        inputs: &[InputBinding],
        budget: usize,
    ) -> Result<(Plan, Box<Analysis>, usize), PlanError> {
        let source_id = inputs.first().ok_or(PlanError::NoInputs)?.source;
        let invalid = |reason| PlanError::GridMismatch {
            source_id,
            primary_ifd: 0,
            reason,
        };
        spec.validate()
            .and_then(|_| spec.validate_grid(g))
            .map_err(invalid)?;
        let [x, y, right, top] = g.bounds;
        let target = ReprojTarget {
            dst_crs: CrsModel::WEB_MERCATOR,
            dst_pixel_to_crs: cogzilla_raster::Affine2D::from_gdal([
                x,
                (right - x) / g.width as f64,
                0.,
                top,
                0.,
                (y - top) / g.height as f64,
            ]),
            width: g.width,
            height: g.height,
            patch_size: PATCH,
            resample_halo: u32::from(g.resample == ResampleMode::Bilinear),
        };
        // Band plus isoline's sliding sample and validity windows. The graph
        // and terminal payload have independent edge, vertex and byte limits.
        let bytes = size_of::<Self>() + g.width as usize * ((PATCH as usize + 4) * 4 + 3);
        let available = budget
            .checked_sub(bytes)
            .ok_or(PlanError::BudgetInfeasible {
                needed: bytes,
                budget,
            })?;
        let plan = Plan::build_reprojected_with_format(
            sources.indices(),
            inputs,
            &target,
            PixelFormat::F32,
            available,
        )?;
        let rows = Rows::new(
            g.bounds.into(),
            g.width as usize,
            g.height as usize,
            spec.operation.clone(),
            Limits::vertices(250_000).with_max_edges(500_000),
        )
        .map_err(|_| invalid("invalid vector registration"))?;
        let port = Self {
            classes: matches!(spec.operation, VectorOp::Polygonize),
            grid: g,
            band: vec![0.; (g.width * PATCH) as usize],
            y: 0,
            pending: g.width.div_ceil(PATCH),
            rows,
            output: spec.output.clone(),
        };
        Ok((plan, Box::new(Analysis::Vector(port)), bytes))
    }

    pub(super) fn push(&mut self, rect: Rect, values: &[f32]) -> Result<(), ExecError> {
        let w = self.grid.width as usize;
        if rect.y0 != self.y
            || rect.y1 != (self.y + PATCH).min(self.grid.height)
            || rect.x1 > self.grid.width
            || rect.area() != values.len() as u64
        {
            return Err(ExecError::Analysis("unexpected vector patch".into()));
        }
        if self.classes
            && values.iter().any(|&v| {
                v.is_finite()
                    && (v.fract() != 0.
                        || (v as f64) < i64::MIN as f64
                        || v as f64 >= -(i64::MIN as f64))
            })
        {
            return Err(ExecError::Analysis(
                "polygonize requires integer i64 classes".into(),
            ));
        }
        for (i, row) in values.chunks_exact(rect.width() as usize).enumerate() {
            let start = i * w + rect.x0 as usize;
            self.band[start..start + row.len()].copy_from_slice(row);
        }
        self.pending -= 1;
        if self.pending == 0 {
            for row in self.band.chunks_exact(w).take(rect.height() as usize) {
                self.rows
                    .push(row)
                    .map_err(|e| ExecError::Analysis(e.to_string()))?;
            }
            self.y = rect.y1;
            self.pending = self.grid.width.div_ceil(PATCH);
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<VectorResult, ExecError> {
        let features = self
            .rows
            .finish()
            .map_err(|e| ExecError::Analysis(e.to_string()))?;
        let VectorOutput::Mvt {
            layer,
            tile_bbox,
            extent,
            buffer,
        } = self.output
        else {
            return Ok(VectorResult::Geometry(features));
        };
        let bytes = match features {
            Features::Contours(v) => {
                contour::encode_contours_mvt(&layer, tile_bbox, &v, extent, buffer)
            }
            Features::Isobands(v) => {
                contour::encode_isobands_mvt(&layer, tile_bbox, &v, extent, buffer)
            }
            Features::Classes(v) => {
                contour::encode_classes_mvt(&layer, tile_bbox, &v, extent, buffer)
            }
        }
        .map_err(|e| ExecError::Analysis(e.to_string()))?;
        if bytes.len() > MAX_VECTOR_BYTES {
            return Err(ExecError::Analysis("MVT exceeds 16 MiB".into()));
        }
        Ok(VectorResult::Mvt(bytes))
    }
}

pub(crate) fn mask_transparent(analyzing: bool, row: &mut [u8], alpha: Option<&[f32]>) {
    if analyzing && let Some(a) = alpha {
        for (px, &opacity) in row.chunks_exact_mut(4).zip(a) {
            if inspect::transparent(opacity) {
                px.copy_from_slice(&f32::NAN.to_le_bytes());
            }
        }
    }
}

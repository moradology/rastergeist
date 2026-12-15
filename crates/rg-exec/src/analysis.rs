//! Non-display scalar reductions. Only the immutable request survives replay.
use super::*;
#[cfg(feature = "contours")]
mod vector;
#[cfg(feature = "zonal-stats")]
use rg_kernel::zonal::{Affine2D, CellAreas, Grid, GridKind, PolygonMask, StripZonalPort, Window};
#[cfg(feature = "zonal-stats")]
pub use rg_kernel::zonal::{Weighting, ZoneGeometry};
#[cfg(feature = "contours")]
pub use vector::*;

#[derive(Debug, Clone)]
pub struct AnalysisSpec {
    pub inputs: Vec<InputBinding>,
    pub program: Program,
    pub grid: AnalysisGrid,
    pub operation: AnalysisOp,
}

#[derive(Debug, Clone, Copy)]
pub enum AnalysisGrid {
    #[cfg(feature = "contours")]
    WebMercator(VectorGrid),
    #[cfg(feature = "zonal-stats")]
    Source { ifd: u16 },
}

#[derive(Debug, Clone)]
pub enum AnalysisOp {
    #[cfg(feature = "contours")]
    Vector(VectorSpec),
    #[cfg(feature = "zonal-stats")]
    Zonal(ZonalSpec),
}

#[cfg(feature = "zonal-stats")]
#[derive(Debug, Clone, Copy)]
pub enum GeometryCrs {
    Source,
    Wgs84,
    WebMercator,
}

#[cfg(feature = "zonal-stats")]
#[derive(Debug, Clone)]
pub struct ZonalSpec {
    pub geometry: ZoneGeometry,
    pub crs: GeometryCrs,
    pub weighting: Weighting,
    pub quantiles: Vec<f64>,
}

#[derive(Debug, Clone)]
pub enum AnalysisResult {
    #[cfg(feature = "contours")]
    Vector(VectorResult),
    #[cfg(feature = "zonal-stats")]
    Zonal(ZonalResult),
}

#[cfg(feature = "zonal-stats")]
#[derive(Debug, Clone)]
pub struct ZonalResult {
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    pub std: Option<f64>,
    pub sum: f64,
    pub count: f64,
    /// Authalic area for geographic grids, map-plane area for projected grids.
    pub area_m2: Option<f64>,
    pub valid_pixels: f64,
    pub masked_pixels: f64,
    pub valid_percent: f64,
    pub quantiles: Vec<Option<f64>>,
}

#[derive(Debug)]
pub(crate) struct AnalysisRequest {
    grid: AnalysisGrid,
    operation: AnalysisOp,
}

pub(crate) enum Analysis {
    #[cfg(feature = "contours")]
    Vector(VectorPort),
    #[cfg(feature = "zonal-stats")]
    Zonal {
        port: StripZonalPort,
        origin: [u32; 2],
        quantiles: Vec<f64>,
    },
}

pub const MAX_QUANTILES: usize = 65_536;

impl AnalysisOp {
    pub fn validate(&self) -> Result<(), &'static str> {
        match self {
            #[cfg(feature = "contours")]
            Self::Vector(s) => s.validate(),
            #[cfg(feature = "zonal-stats")]
            Self::Zonal(s) => s.validate(),
        }
    }
}
#[cfg(feature = "zonal-stats")]
impl ZonalSpec {
    fn validate(&self) -> Result<(), &'static str> {
        let s = self;
        let polys = match &s.geometry {
            ZoneGeometry::Polygon(p) => std::slice::from_ref(p),
            ZoneGeometry::MultiPolygon(ps) => ps.as_slice(),
            _ => return Err("expected polygon geometry"),
        };
        if polys.is_empty() || polys.iter().any(Vec::is_empty) {
            return Err("empty polygon");
        }
        let mut total = 0;
        for (index, ring) in polys.iter().flatten().enumerate() {
            total += ring.len();
            if index >= PolygonMask::MAX_RINGS
                || total > PolygonMask::MAX_VERTICES
                || ring.len() < 4
                || ring.first() != ring.last()
                || !ring.iter().flatten().all(|v| v.is_finite())
            {
                return Err("invalid polygon ring");
            }
        }
        if s.quantiles.len() > MAX_QUANTILES || s.quantiles.iter().any(|q| !(0.0..=1.0).contains(q))
        {
            return Err("invalid quantiles");
        }
        Ok(())
    }
}

impl Engine {
    pub fn submit_analysis(&mut self, spec: AnalysisSpec) -> QueryId {
        let (inputs, resample) = match spec.grid {
            #[cfg(feature = "contours")]
            AnalysisGrid::WebMercator(g) => (spec.inputs, g.resample),
            #[cfg(feature = "zonal-stats")]
            AnalysisGrid::Source { ifd } => (
                spec.inputs
                    .into_iter()
                    .map(|b| InputBinding::fixed(b.source, ifd, b.band))
                    .collect(),
                ResampleMode::Nearest,
            ),
        };
        self.start_query(
            inputs,
            QueryProgram::Scalar(spec.program),
            OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
            resample,
            Target::Analysis(std::sync::Arc::new(AnalysisRequest {
                grid: spec.grid,
                operation: spec.operation,
            })),
        )
    }
}

impl AnalysisRequest {
    pub(crate) fn plan(
        &self,
        sources: &sources::SourceTable,
        inputs: &[InputBinding],
        _rows: u32,
        budget: usize,
    ) -> Result<(Plan, Box<Analysis>, usize), PlanError> {
        match (self.grid, &self.operation) {
            #[cfg(feature = "contours")]
            (AnalysisGrid::WebMercator(grid), AnalysisOp::Vector(spec)) => {
                VectorPort::plan(grid, spec, sources, inputs, budget)
            }
            #[cfg(feature = "zonal-stats")]
            (AnalysisGrid::Source { ifd }, AnalysisOp::Zonal(spec)) => {
                self.plan_zonal(ifd, spec, sources, inputs, _rows, budget)
            }
            #[cfg(all(feature = "contours", feature = "zonal-stats"))]
            _ => Err(PlanError::GridMismatch {
                source_id: inputs.first().ok_or(PlanError::NoInputs)?.source,
                primary_ifd: 0,
                reason: "invalid analysis grid",
            }),
        }
    }

    #[cfg(feature = "zonal-stats")]
    fn plan_zonal(
        &self,
        ifd: u16,
        spec: &ZonalSpec,
        sources: &sources::SourceTable,
        inputs: &[InputBinding],
        rows: u32,
        budget: usize,
    ) -> Result<(Plan, Box<Analysis>, usize), PlanError> {
        let bindings = inputs
            .iter()
            .map(InputBinding::resolved)
            .collect::<Result<Vec<_>, _>>()?;
        let source = bindings.first().ok_or(PlanError::NoInputs)?.source;
        let cog = sources
            .index(source)
            .ok_or(PlanError::MissingSource(source))?;
        let grids = rg_georef::SourceGrids::new(cog);
        let geo = grids.require(source, ifd)?;
        let crs = sources
            .crs(source)
            .flatten()
            .ok_or(PlanError::MissingSourceCrs(source))?;
        let invalid = |reason| PlanError::GridMismatch {
            source_id: source,
            primary_ifd: ifd,
            reason,
        };
        let a = geo.pixel_to_crs;
        let kind = if crs.is_geographic() {
            GridKind::Geographic
        } else {
            GridKind::Planar
        };
        let grid = Grid::new(
            Affine2D::from_matrix([a.a, a.b, a.c, a.d, a.e, a.f]),
            geo.width,
            geo.height,
            kind,
        )
        .map_err(|_| invalid("invalid analysis transform"))?;
        self.operation.validate().map_err(invalid)?;
        let input_crs = match spec.crs {
            GeometryCrs::Source => None,
            GeometryCrs::Wgs84 => Some(CrsModel::WGS84),
            GeometryCrs::WebMercator => Some(CrsModel::WEB_MERCATOR),
        };
        let transform = input_crs.as_ref().map(|from| from.transformer_to(&crs));
        let mut geometry = spec.geometry.clone();
        let polygons = match &mut geometry {
            ZoneGeometry::Polygon(p) => std::slice::from_mut(p),
            ZoneGeometry::MultiPolygon(p) => p.as_mut_slice(),
            _ => return Err(invalid("expected polygon geometry")),
        };
        for polygon in polygons {
            for ring in polygon {
                for point in ring {
                    if let Some(t) = &transform {
                        let (x, y) = t
                            .point(point[0], point[1])
                            .map_err(|_| invalid("polygon outside transform domain"))?;
                        *point = [x, y];
                    }
                    if !point.iter().all(|v| v.is_finite()) {
                        return Err(invalid("nonfinite polygon coordinate"));
                    }
                }
            }
        }
        let mask = PolygonMask::from_geometry(&geometry)
            .map_err(|_| invalid("invalid polygon"))?
            .project(&grid);
        let window = mask.window();
        // Validate the same bindings even for a disjoint zone. No blocks from
        // the validation plan enter the scheduler.
        let w = window.unwrap_or(Window::new(0, 0, 1, 1));
        let rect = Rect::new(
            w.col0 as u32,
            w.row0 as u32,
            (w.col0 + w.width) as u32,
            (w.row0 + w.height) as u32,
        );
        let mut plan = Plan::build_with_format(
            sources.indices(),
            &bindings,
            rect,
            rows,
            PixelFormat::F32,
            budget,
        )?;
        if window.is_none() {
            plan = Plan::empty();
        }
        let (width, height) = plan.units.iter().fold((0, 0), |(x, y), u| {
            (
                x.max(u.output_rect.width() as usize),
                y.max(u.output_rect.height() as usize),
            )
        });
        // exactcover for_window reserves two cell planes, a row delta
        // plane with one extra column, 64 breakpoints and 256 edge indices.
        // Reserve a further plane for geographic clipped areas.
        let planes = if kind == GridKind::Geographic { 4 } else { 3 };
        let bytes = width
            .saturating_mul(planes)
            .saturating_add(1)
            .saturating_mul(height)
            .saturating_mul(8)
            .saturating_add(64 * 8 + 256 * 4 + size_of::<Analysis>() + spec.quantiles.len() * 8);
        // Both pixel-set and residual sketches may grow before a strict
        // sample arrives. Bound by the clipped footprint and f32 key space.
        let bytes = if !spec.quantiles.is_empty() && window.is_some() {
            bytes.saturating_add(2 * DdSketch::max_heap_bytes(w.width.saturating_mul(w.height)))
        } else {
            bytes
        };
        if bytes > budget {
            return Err(PlanError::BudgetInfeasible {
                needed: bytes,
                budget,
            });
        }
        let mut port = StripZonalPort::new(mask, width, height).with_weighting(spec.weighting);
        if kind == GridKind::Planar {
            port = CellAreas::equal_area(&grid, crs.linear_unit().metres())
                .and_then(|areas| port.with_cell_areas(areas))
                .map_err(|_| invalid("invalid analysis cell area"))?;
        }
        if !spec.quantiles.is_empty() {
            port = port.with_ddsketch();
        }
        let origin = [plan.window.x0, plan.window.y0];
        Ok((
            plan,
            Box::new(Analysis::Zonal {
                port,
                origin,
                quantiles: spec.quantiles.clone(),
            }),
            bytes,
        ))
    }
}

impl Analysis {
    pub(crate) fn push(&mut self, rect: Rect, values: &[f32]) -> Result<(), ExecError> {
        match self {
            #[cfg(feature = "contours")]
            Self::Vector(p) => p.push(rect, values),
            #[cfg(feature = "zonal-stats")]
            Self::Zonal { port, origin, .. } => {
                let w = Window::new(
                    (origin[0] + rect.x0) as usize,
                    (origin[1] + rect.y0) as usize,
                    rect.width() as usize,
                    rect.height() as usize,
                );
                port.push_strip(w, values, None)
                    .map_err(|e| ExecError::Analysis(e.to_string()))?;
                Ok(())
            }
        }
    }

    pub(crate) fn finish(self) -> Result<AnalysisResult, ExecError> {
        Ok(match self {
            #[cfg(feature = "contours")]
            Self::Vector(p) => AnalysisResult::Vector(p.finish()?),
            #[cfg(feature = "zonal-stats")]
            Self::Zonal {
                port, quantiles, ..
            } => {
                let s = port.into_pixel_summary();
                AnalysisResult::Zonal(ZonalResult {
                    min: s.min,
                    max: s.max,
                    mean: s.mean,
                    std: s.std,
                    sum: s.sum,
                    count: s.count,
                    area_m2: s.area_m2,
                    valid_pixels: s.valid_pixels,
                    masked_pixels: s.masked_pixels,
                    valid_percent: s.valid_percent,
                    quantiles: quantiles.into_iter().map(|q| s.quantile(q)).collect(),
                })
            }
        })
    }
}

#[cfg(all(test, feature = "zonal-stats"))]
mod tests;

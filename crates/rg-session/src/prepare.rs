//! Validation and lowering of [`Submit`] into engine submissions. Error strings match the
//! legacy `rg-wasm` `last_error` text so the shim can forward them unchanged.

use pure_proj::CrsModel;
use rg_core::Affine2D;
use rg_core::mercator::CAP;
use rg_core::{PixelFormat, Rect, SourceId, TileCoord};
use rg_exec::{MosaicResidency, MosaicScene, OutputSpec, QuerySpec};
use rg_expr::{Expr, Program};
use rg_kernel::{ColorRamp, ResampleMode, RgbStretch};
use rg_plan::{Camera3857, InputBinding, ReprojTarget};

use crate::cmd::Submit;
use crate::limits::{
    MAX_BINDINGS, MAX_INPUTS_PER_SCENE, MAX_MOSAIC_INPUTS, MAX_PROBE_SOURCES, MAX_SCENES,
};

type Histogram = Option<(f32, f32, usize)>;

/// Session state a submission may read.
pub(crate) struct Ctx {
    pub custom_palette: Option<ColorRamp>,
    pub native_histogram: Histogram,
}

/// A validated submission, ready for exactly one `Engine::submit_*` call.
pub(crate) enum Prepared {
    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    Analysis(Box<rg_exec::analysis::AnalysisSpec>),
    Window(Box<QuerySpec>),
    #[cfg(feature = "stencils")]
    WindowSpatial {
        inputs: Vec<InputBinding>,
        window: Rect,
        program: Box<rg_expr::SpatialProgram>,
        output: OutputSpec,
    },
    Rgb {
        inputs: Vec<InputBinding>,
        window: Rect,
        reproj: Option<ReprojTarget>,
        resample: ResampleMode,
        programs: [Program; 3],
        stretch: RgbStretch,
    },
    Camera {
        inputs: Vec<InputBinding>,
        camera: Camera3857,
        program: Program,
        have: Vec<TileCoord>,
        histogram: Histogram,
    },
    #[cfg(feature = "stencils")]
    CameraSpatial {
        inputs: Vec<InputBinding>,
        camera: Camera3857,
        program: Box<rg_expr::SpatialProgram>,
        have: Vec<TileCoord>,
        histogram: Histogram,
    },
    CameraRgb {
        inputs: Vec<InputBinding>,
        camera: Camera3857,
        programs: [Program; 3],
        stretch: RgbStretch,
        have: Vec<TileCoord>,
    },
    #[cfg(feature = "pixel-grid")]
    PixelCamera {
        inputs: Vec<InputBinding>,
        camera: rg_plan::PixelCamera,
        program: Program,
        have: Vec<TileCoord>,
        histogram: Histogram,
    },
    Mosaic {
        scenes: Vec<MosaicScene>,
        camera: Camera3857,
        program: rg_exec::QueryProgram,
        resident: MosaicResidency,
        histogram: Histogram,
    },
    PointSeries {
        scenes: Vec<MosaicScene>,
        x: f64,
        y: f64,
        level: rg_exec::SeriesLevel,
        program: Program,
    },
    Composite {
        scenes: Vec<MosaicScene>,
        camera: Camera3857,
        program: Program,
        op: rg_exec::CompositeOp,
        force_viewport: bool,
        histogram: Histogram,
    },
    Probe(Vec<SourceId>),
}

pub(crate) fn pick_ramp(kind: u32, vmin: f32, vmax: f32) -> ColorRamp {
    match kind {
        1 => ColorRamp::ndvi(vmin, vmax),
        2 => ColorRamp::viridis(vmin, vmax),
        3 => ColorRamp::magma(vmin, vmax),
        4 => ColorRamp::nlcd(),
        5 => ColorRamp::worldcover(),
        _ => ColorRamp::grayscale(vmin, vmax),
    }
}

fn rect(w: [u32; 4]) -> Rect {
    Rect::new(w[0], w[1], w[2], w[3])
}

fn window_spec(
    inputs: Vec<InputBinding>,
    window: [u32; 4],
    program: Program,
    (vmin, vmax, ramp): (f32, f32, u32),
) -> Prepared {
    Prepared::Window(Box::new(QuerySpec {
        inputs,
        window: rect(window),
        reproj: None,
        resample: ResampleMode::Nearest,
        program,
        output: OutputSpec {
            format: PixelFormat::Rgba8,
            ramp: Some(pick_ramp(ramp, vmin, vmax)),
            histogram: Some((vmin, vmax, 32)),
        },
    }))
}

fn band_u16(band: u32) -> Result<u16, String> {
    u16::try_from(band).map_err(|_| "invalid band".to_string())
}

fn bindings(pairs: &[(u32, u32)]) -> Result<Vec<InputBinding>, String> {
    pairs
        .iter()
        .map(|&(s, b)| Ok(InputBinding::auto(SourceId(s), band_u16(b)?)))
        .collect()
}

fn finite_bounds(b: [f64; 4]) -> bool {
    b.iter().all(|v| v.is_finite()) && b[2] > b[0] && b[3] > b[1]
}

fn mercator_target(
    bounds: [f64; 4],
    width: u32,
    height: u32,
    halo: u32,
) -> Result<ReprojTarget, String> {
    let [min_x, min_y, max_x, max_y] = bounds;
    let dst_crs = CrsModel::from_epsg(3857).map_err(|e| format!("EPSG:3857 init failed: {e}"))?;
    // Exact unclamped bounds keep partial polar viewports from stretching vertically.
    if min_y >= CAP || max_y <= -CAP {
        return Err("viewport Y completely outside Web Mercator domain".into());
    }
    let dst_affine = Affine2D::from_gdal([
        min_x,
        (max_x - min_x) / f64::from(width),
        0.0,
        max_y,
        0.0,
        -(max_y - min_y) / f64::from(height),
    ]);
    Ok(ReprojTarget {
        dst_crs,
        dst_pixel_to_crs: dst_affine,
        width,
        height,
        patch_size: 64,
        resample_halo: halo,
    })
}

fn compile_prefixed(ir: &[u8]) -> Result<Program, String> {
    if ir.is_empty() {
        return Err("empty expression IR".into());
    }
    Program::compile_ir(ir).map_err(|e| format!("IR compile error: {e}"))
}

pub(crate) fn compile_rgb(n: usize, irs: &[Vec<u8>; 3]) -> Result<[Program; 3], String> {
    if irs.iter().any(Vec::is_empty) {
        return Err("invalid RGB expression IR buffers".into());
    }
    let one = |ir: &Vec<u8>| -> Result<Program, String> {
        let p = Program::compile_ir(ir).map_err(|e| e.to_string())?;
        if p.num_inputs() as usize > n {
            return Err("IR reads an unbound input".into());
        }
        Ok(p)
    };
    Ok([one(&irs[0])?, one(&irs[1])?, one(&irs[2])?])
}

#[allow(clippy::too_many_arguments)]
fn viewport(
    ctx: &Ctx,
    sources: &[u32],
    bands: Option<&[u32]>,
    bounds: [f64; 4],
    (width, height): (u32, u32),
    resample_mode: u32,
    (vmin, vmax, ramp_kind): (f32, f32, u32),
    ir: &[u8],
) -> Result<Prepared, String> {
    if ir.is_empty() {
        return Err("empty expression IR".into());
    }
    if width == 0 || height == 0 || !finite_bounds(bounds) {
        return Err("invalid EPSG:3857 viewport bounds or dimensions".into());
    }
    let program = compile_prefixed(ir)?;
    let n_in = program.num_inputs() as usize;
    if sources.len() < n_in {
        return Err(format!(
            "IR requires {n_in} inputs but only {} source IDs were supplied",
            sources.len()
        ));
    }
    let mut inputs = Vec::with_capacity(n_in);
    for (i, &source) in sources.iter().enumerate().take(n_in) {
        let band = match bands {
            None => 0,
            Some(b) => *b.get(i).ok_or("band list shorter than IR inputs")?,
        };
        inputs.push(InputBinding::auto(SourceId(source), band_u16(band)?));
    }
    // A custom palette (kind 6) is honored for viewports only, as in the legacy ABI.
    let ramp = match (ramp_kind, ctx.custom_palette) {
        (6, Some(custom)) => custom,
        _ => pick_ramp(ramp_kind, vmin, vmax),
    };
    let (resample, halo) = if resample_mode == 1 && !ramp.discrete {
        (ResampleMode::Bilinear, 1)
    } else {
        (ResampleMode::Nearest, 0)
    };
    let reproj = mercator_target(bounds, width, height, halo)?;
    Ok(Prepared::Window(Box::new(QuerySpec {
        inputs,
        window: Rect::new(0, 0, width, height),
        reproj: Some(reproj),
        resample,
        program,
        output: OutputSpec {
            format: PixelFormat::Rgba8,
            ramp: Some(ramp),
            histogram: Some((vmin, vmax, 32)),
        },
    })))
}

fn scene_stack(
    pairs: Vec<(u32, u32)>,
    counts: Option<Vec<u32>>,
    n_scenes: u32,
    envelopes: Option<Vec<[f64; 4]>>,
    required: u32,
    max_scenes: u32,
) -> Result<Vec<MosaicScene>, String> {
    if !(1..=max_scenes).contains(&n_scenes)
        || pairs.len()
            > (n_scenes as usize * MAX_INPUTS_PER_SCENE as usize).min(MAX_MOSAIC_INPUTS as usize)
    {
        return Err("invalid mosaic size".into());
    }
    let counts = match counts {
        None => vec![1; n_scenes as usize],
        Some(c) if c.len() == n_scenes as usize => c,
        Some(_) => return Err("invalid mosaic size".into()),
    };

    if counts
        .iter()
        .any(|&n| !(1..=MAX_INPUTS_PER_SCENE).contains(&n) || n < required)
        || counts.iter().map(|&n| u64::from(n)).sum::<u64>() != pairs.len() as u64
    {
        return Err("invalid input count or unbound expression slot in mosaic scene".into());
    }
    if envelopes
        .as_ref()
        .is_some_and(|e| e.len() < n_scenes as usize)
    {
        return Err("invalid mosaic envelopes".into());
    }
    let all = bindings(&pairs)?;
    let mut rest = all.as_slice();
    let mut scenes = Vec::with_capacity(n_scenes as usize);
    for (i, &count) in counts.iter().enumerate() {
        let bounds = envelopes
            .as_ref()
            .map(|e| e[i])
            .filter(|b| !b.iter().all(|v| v.is_nan()));
        let (group, tail) = rest.split_at(count as usize);
        scenes.push(MosaicScene {
            inputs: group.to_vec(),
            bounds,
        });
        rest = tail;
    }
    Ok(scenes)
}

pub(crate) fn scene_programs(
    irs: &[Vec<u8>],
    scenes: &[MosaicScene],
) -> Result<Vec<Program>, String> {
    if irs.is_empty() {
        return Ok(vec![]);
    }
    if irs.len() != scenes.len() {
        return Err("scene program count differs from scene count".into());
    }
    irs.iter()
        .zip(scenes)
        .map(|(ir, scene)| {
            let p = compile_prefixed(ir)?;
            if p.num_inputs() as usize > scene.inputs.len() {
                return Err("unbound scene expression input".into());
            }
            Ok(p)
        })
        .collect()
}

pub(crate) fn series_level(level: u32) -> Result<rg_exec::SeriesLevel, String> {
    match level {
        u32::MAX => Ok(rg_exec::SeriesLevel::Render),
        0xffff_fffe => Ok(rg_exec::SeriesLevel::Finest),
        n => u16::try_from(n)
            .map(rg_exec::SeriesLevel::Fixed)
            .map_err(|_| "invalid series level".into()),
    }
}

pub(crate) fn prepare(ctx: &Ctx, submit: Submit) -> Result<Prepared, String> {
    match submit {
        Submit::SingleBand {
            source,
            ifd,
            band,
            window,
            vmin,
            vmax,
            ramp,
        } => Ok(window_spec(
            vec![InputBinding::fixed(
                SourceId(source),
                ifd as u16,
                band as u16,
            )],
            window,
            Program::compile(&Expr::band(0)).map_err(|e| e.to_string())?,
            (vmin, vmax, ramp),
        )),
        Submit::Ir {
            sources,
            num_inputs,
            ifd,
            window,
            vmin,
            vmax,
            ramp,
            ir,
        } => {
            if ir.is_empty() {
                return Err("empty expression IR".into());
            }
            #[cfg(feature = "stencils")]
            {
                let compiled = rg_expr::CompiledExpr::compile_ir(&ir)
                    .map_err(|e| format!("IR compile error: {e}"))?;
                let n_in = compiled.num_inputs() as u32;
                let ids: Vec<u32> = match sources {
                    Some(ids) => {
                        if (num_inputs as usize).min(ids.len()) < n_in as usize {
                            return Err(format!(
                                "IR requires {n_in} inputs but only {num_inputs} source IDs were supplied"
                            ));
                        }
                        ids.into_iter().take(num_inputs as usize).collect()
                    }
                    None => (0..num_inputs.max(n_in)).collect(),
                };
                let inputs = ids
                    .into_iter()
                    .map(|s| InputBinding::fixed(SourceId(s), ifd as u16, 0))
                    .collect();
                match compiled {
                    rg_expr::CompiledExpr::Pointwise(program) => {
                        Ok(window_spec(inputs, window, program, (vmin, vmax, ramp)))
                    }
                    rg_expr::CompiledExpr::Spatial(program) => Ok(Prepared::WindowSpatial {
                        inputs,
                        window: rect(window),
                        program,
                        output: OutputSpec {
                            format: PixelFormat::Rgba8,
                            ramp: Some(pick_ramp(ramp, vmin, vmax)),
                            histogram: Some((vmin, vmax, 32)),
                        },
                    }),
                }
            }
            #[cfg(not(feature = "stencils"))]
            {
                let program = compile_prefixed(&ir)?;
                let n_in = program.num_inputs() as u32;
                let ids: Vec<u32> = match sources {
                    Some(ids) => {
                        if (num_inputs as usize).min(ids.len()) < n_in as usize {
                            return Err(format!(
                                "IR requires {n_in} inputs but only {num_inputs} source IDs were supplied"
                            ));
                        }
                        ids.into_iter().take(num_inputs as usize).collect()
                    }
                    None => (0..num_inputs.max(n_in)).collect(),
                };
                let inputs = ids
                    .into_iter()
                    .map(|s| InputBinding::fixed(SourceId(s), ifd as u16, 0))
                    .collect();
                Ok(window_spec(inputs, window, program, (vmin, vmax, ramp)))
            }
        }
        Submit::Ndvi {
            src_a,
            src_b,
            ifd,
            window,
            vmin,
            vmax,
            ramp,
        } => {
            let expr = Expr::clamp(Expr::norm_diff(Expr::band(1), Expr::band(0)), -1.0, 1.0);
            Ok(window_spec(
                vec![
                    InputBinding::fixed(SourceId(src_a), ifd as u16, 0),
                    InputBinding::fixed(SourceId(src_b), ifd as u16, 0),
                ],
                window,
                Program::compile(&expr).map_err(|e| e.to_string())?,
                (vmin, vmax, ramp),
            ))
        }
        Submit::Viewport {
            sources,
            bands,
            bounds,
            width,
            height,
            resample,
            vmin,
            vmax,
            ramp,
            ir,
        } => viewport(
            ctx,
            &sources,
            bands.as_deref(),
            bounds,
            (width, height),
            resample,
            (vmin, vmax, ramp),
            &ir,
        ),
        Submit::XyzTile {
            sources,
            z,
            x,
            y,
            tms_flip,
            tile_size,
            resample,
            vmin,
            vmax,
            ramp,
            ir,
        } => {
            if z > 30 || tile_size == 0 {
                return Err(format!("invalid XYZ tile z={z}, tile_size={tile_size}"));
            }
            let max_coord = 1u64 << z;
            if u64::from(x) >= max_coord || u64::from(y) >= max_coord {
                return Err(format!("tile ({z}/{x}/{y}) out of range"));
            }
            let y_xyz = if tms_flip {
                ((max_coord - 1) - u64::from(y)) as u32
            } else {
                y
            };
            let (min_x, min_y, max_x, max_y) = xyz_tile_bounds_3857(z as u8, x, y_xyz);
            viewport(
                ctx,
                &sources,
                None,
                [min_x, min_y, max_x, max_y],
                (tile_size, tile_size),
                resample,
                (vmin, vmax, ramp),
                &ir,
            )
        }
        Submit::ViewportRgb {
            bindings: pairs,
            bounds,
            width,
            height,
            resample,
            ir,
            vmin,
            vmax,
            gamma,
        } => {
            if pairs.is_empty()
                || pairs.len() > MAX_BINDINGS as usize
                || width == 0
                || height == 0
                || !finite_bounds(bounds)
            {
                return Err(
                    "invalid RGB EPSG:3857 viewport bounds, dimensions, or bindings".into(),
                );
            }
            let programs = compile_rgb(pairs.len(), &ir)?;
            let inputs = bindings(&pairs)?;
            let (resample, halo) = if resample == 1 {
                (ResampleMode::Bilinear, 1)
            } else {
                (ResampleMode::Nearest, 0)
            };
            let target = mercator_target(bounds, width, height, halo)?;
            Ok(Prepared::Rgb {
                inputs,
                window: Rect::new(0, 0, width, height),
                reproj: Some(target),
                resample,
                programs,
                stretch: RgbStretch::uniform(vmin, vmax, gamma),
            })
        }
        Submit::NativeCamera {
            bindings: pairs,
            bounds,
            width,
            height,
            ir,
        } => {
            if pairs.is_empty() || pairs.len() > MAX_BINDINGS as usize || ir.is_empty() {
                return Err("invalid native bindings or expression".into());
            }
            #[cfg(feature = "stencils")]
            {
                let compiled = match rg_expr::CompiledExpr::compile_ir(&ir) {
                    Ok(c) if c.num_inputs() as usize <= pairs.len() => c,
                    Ok(_) => return Err("IR reads an unbound input".into()),
                    Err(e) => return Err(e.to_string()),
                };
                let inputs = bindings(&pairs)?;
                let camera = Camera3857 {
                    bounds,
                    width,
                    height,
                };
                match compiled {
                    rg_expr::CompiledExpr::Pointwise(program) => Ok(Prepared::Camera {
                        inputs,
                        camera,
                        program,
                        have: Vec::new(),
                        histogram: ctx.native_histogram,
                    }),
                    rg_expr::CompiledExpr::Spatial(program) => Ok(Prepared::CameraSpatial {
                        inputs,
                        camera,
                        program,
                        have: Vec::new(),
                        histogram: ctx.native_histogram,
                    }),
                }
            }
            #[cfg(not(feature = "stencils"))]
            {
                let program = match Program::compile_ir(&ir) {
                    Ok(p) if p.num_inputs() as usize <= pairs.len() => p,
                    Ok(_) => return Err("IR reads an unbound input".into()),
                    Err(e) => return Err(e.to_string()),
                };
                Ok(Prepared::Camera {
                    inputs: bindings(&pairs)?,
                    camera: Camera3857 {
                        bounds,
                        width,
                        height,
                    },
                    program,
                    have: Vec::new(),
                    histogram: ctx.native_histogram,
                })
            }
        }
        Submit::NativeCameraRgb {
            bindings: pairs,
            bounds,
            width,
            height,
            ir,
            vmin,
            vmax,
            gamma,
        } => {
            if pairs.is_empty() || pairs.len() > MAX_BINDINGS as usize {
                return Err("invalid native RGB bindings".into());
            }
            let programs = compile_rgb(pairs.len(), &ir)?;
            Ok(Prepared::CameraRgb {
                inputs: bindings(&pairs)?,
                camera: Camera3857 {
                    bounds,
                    width,
                    height,
                },
                programs,
                stretch: RgbStretch::uniform(vmin, vmax, gamma),
                have: Vec::new(),
            })
        }
        #[cfg(feature = "pixel-grid")]
        Submit::PixelCamera {
            bindings: pairs,
            bounds,
            width,
            height,
            ir,
        } => {
            if pairs.is_empty() || pairs.len() > MAX_BINDINGS as usize || ir.is_empty() {
                return Err("invalid native bindings or expression".into());
            }
            if width == 0 || height == 0 || !finite_bounds(bounds) {
                return Err("invalid pixel camera bounds or dimensions".into());
            }
            let program = match Program::compile_ir(&ir) {
                Ok(p) if p.num_inputs() as usize <= pairs.len() => p,
                Ok(_) => return Err("IR reads an unbound input".into()),
                Err(e) => return Err(e.to_string()),
            };
            Ok(Prepared::PixelCamera {
                inputs: bindings(&pairs)?,
                camera: rg_plan::PixelCamera {
                    bounds,
                    width,
                    height,
                },
                program,
                have: Vec::new(),
                histogram: ctx.native_histogram,
            })
        }
        mosaic @ (Submit::NativeMosaic { .. } | Submit::NativeMosaicRgb { .. }) => {
            let (pairs, counts, n_scenes, envelopes, bounds, width, height, program) = match mosaic
            {
                Submit::NativeMosaic {
                    bindings,
                    counts,
                    n_scenes,
                    envelopes,
                    bounds,
                    width,
                    height,
                    ir,
                } => (
                    bindings,
                    counts,
                    n_scenes,
                    envelopes,
                    bounds,
                    width,
                    height,
                    rg_exec::QueryProgram::Scalar(
                        Program::compile_ir(&ir).map_err(|e| e.to_string())?,
                    ),
                ),
                Submit::NativeMosaicRgb {
                    bindings,
                    counts,
                    n_scenes,
                    envelopes,
                    bounds,
                    width,
                    height,
                    ir,
                    vmin,
                    vmax,
                    gamma,
                } => (
                    bindings,
                    counts,
                    n_scenes,
                    envelopes,
                    bounds,
                    width,
                    height,
                    rg_exec::QueryProgram::Rgb {
                        programs: compile_rgb(MAX_INPUTS_PER_SCENE as usize, &ir)?,
                        stretch: RgbStretch::uniform(vmin, vmax, gamma),
                    },
                ),
                _ => unreachable!(),
            };
            let required = program
                .programs()
                .iter()
                .map(|p| u32::from(p.num_inputs()))
                .max()
                .unwrap_or(0);
            let scenes = scene_stack(pairs, counts, n_scenes, envelopes, required, MAX_SCENES)?;
            Ok(Prepared::Mosaic {
                scenes,
                camera: Camera3857 {
                    bounds,
                    width,
                    height,
                },
                program,
                resident: MosaicResidency::new(),
                histogram: ctx.native_histogram,
            })
        }
        Submit::PointSeries {
            bindings,
            counts,
            n_scenes,
            x,
            y,
            level,
            ir,
        } => {
            if !x.is_finite() || !y.is_finite() {
                return Err("invalid point coordinates".into());
            }
            let program = compile_prefixed(&ir)?;
            let scenes = scene_stack(
                bindings,
                counts,
                n_scenes,
                None,
                program.num_inputs().into(),
                crate::MAX_SERIES_SCENES,
            )?;
            Ok(Prepared::PointSeries {
                scenes,
                x,
                y,
                level: series_level(level)?,
                program,
            })
        }
        Submit::Composite {
            bindings,
            counts,
            n_scenes,
            envelopes,
            bounds,
            width,
            height,
            ir,
            op,
            q,
            key_ir,
            maximize,
            grid,
        } => {
            if !finite_bounds(bounds) || width == 0 || height == 0 || grid > 1 {
                return Err("invalid composite grid".into());
            }
            let program = compile_prefixed(&ir)?;
            let mut required = program.num_inputs();
            use rg_exec::CompositeOp as Op;
            let op = match op {
                0 => Op::FirstValid,
                1 => Op::Min,
                2 => Op::Max,
                3 => Op::Mean,
                4 => Op::Count,
                5 => {
                    let key_expr =
                        compile_prefixed(key_ir.as_deref().ok_or("missing composite key")?)?;
                    required = required.max(key_expr.num_inputs());
                    Op::BestByKey { key_expr, maximize }
                }
                6 => Op::Median,
                7 if (0.0..=1.0).contains(&q) => Op::Percentile(q),
                7 => return Err("percentile q must be in [0, 1]".into()),
                _ => return Err("unsupported composite operator".into()),
            };
            let scenes = scene_stack(
                bindings,
                counts,
                n_scenes,
                envelopes,
                required.into(),
                MAX_SCENES,
            )?;
            Ok(Prepared::Composite {
                scenes,
                camera: Camera3857 {
                    bounds,
                    width,
                    height,
                },
                program,
                op,
                force_viewport: grid == 1,
                histogram: ctx.native_histogram,
            })
        }
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        Submit::Analysis {
            bindings: pairs,
            ir,
            grid,
            operation,
        } => {
            let program = compile_prefixed(&ir)?;
            if pairs.is_empty()
                || pairs.len() > MAX_BINDINGS as usize
                || pairs.len() < program.num_inputs() as usize
            {
                return Err("invalid analysis input count".into());
            }
            operation.validate()?;
            #[cfg(feature = "contours")]
            match (&operation, grid) {
                (
                    rg_exec::analysis::AnalysisOp::Vector(s),
                    rg_exec::analysis::AnalysisGrid::WebMercator(g),
                ) => s.validate_grid(g)?,
                #[cfg(feature = "zonal-stats")]
                (
                    rg_exec::analysis::AnalysisOp::Zonal(_),
                    rg_exec::analysis::AnalysisGrid::Source { .. },
                ) => {}
                #[cfg(feature = "zonal-stats")]
                _ => return Err("invalid analysis grid".into()),
            }
            Ok(Prepared::Analysis(Box::new(
                rg_exec::analysis::AnalysisSpec {
                    inputs: bindings(&pairs)?,
                    program,
                    grid,
                    operation,
                },
            )))
        }
        Submit::Probe { sources } => {
            if sources.is_empty() || sources.len() > MAX_PROBE_SOURCES as usize {
                return Err("probe needs 1..=256 source IDs".into());
            }
            Ok(Prepared::Probe(sources.into_iter().map(SourceId).collect()))
        }
    }
}

/// `EPSG:3857` bounds `(min_x, min_y, max_x, max_y)` of XYZ tile `z/x/y`.
///
/// Same arithmetic as `cogzilla-raster` 0.15's `tile_bounds_3857` (`max_x = min_x + span`),
/// kept so XYZ requests render exactly as before the dependency moved.
fn xyz_tile_bounds_3857(z: u8, x: u32, y: u32) -> (f64, f64, f64, f64) {
    let origin_shift = std::f64::consts::PI * rg_core::mercator::EARTH_RADIUS;
    let n = (1u64 << z) as f64;
    let span = (2.0 * origin_shift) / n;
    let min_x = -origin_shift + (x as f64) * span;
    let max_x = min_x + span;
    let max_y = origin_shift - (y as f64) * span;
    let min_y = max_y - span;
    (min_x, min_y, max_x, max_y)
}

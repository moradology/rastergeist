//! Header-only probes, `EPSG:3857` source footprints, and exact `value @ cursor` inspection
//! served from the engine's warm decoded block cache (no fetches, no re-render).

use pure_proj::CrsModel;
use rg_core::mercator::wrap_x;
use rg_core::{F32Reg, Mask, PixelFormat, QueryId, SourceId, Summary, r32ui};
use rg_expr::{Expr, Program};
use rg_georef::{IfdChoice, InputBinding, PointBlock, PointRead, point_block};
pub use rg_georef::{SourceBounds3857, footprint_3857};
use rg_kernel::{Frame, ResampleMode, RowView, pack_rgb_rgba8};

use crate::{BlockRows, Engine, OutputSpec, QueryProgram, Target};

pub use rg_core::mercator::{CAP as MERCATOR_CAP, MAX_LAT as MERCATOR_MAX_LAT};
/// Exact readout of the active expression at one `EPSG:3857` point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointInspection {
    /// The expression produced a finite value with a valid mask (`false` for nodata). For RGB
    /// queries this is `true` only when all three channels are valid and finite, i.e. exactly
    /// when the rendered RGBA8 texel is opaque.
    pub valid: bool,
    /// Scalar expression output decoded from the same `R32UI` word the renderer uploads, widened
    /// to `f64`; `NaN` if invalid and always `NaN` for RGB queries (see `rgb`).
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
    /// Valid contributions used by the readout. A short-circuiting painter reports its winner.
    pub contributors: u16,
    /// Canonical winner, or u32::MAX for reductions without a winning scene.
    pub scene: u32,
    /// RGB queries only: the three channel expression outputs before the display stretch
    /// (`NaN` for an invalid channel).
    pub rgb: Option<[f64; 3]>,
    /// RGB queries only: the displayed RGBA8 texel after `[vmin, vmax]` + gamma stretch
    /// (`[0, 0, 0, 0]` when any channel is invalid).
    pub rgba: Option<[u8; 4]>,
}

impl PointInspection {
    /// `[valid (1.0 | 0.0), value, src_x, src_y, ifd_idx, nodata_or_raw]`.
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

    /// The `rg_inspect_3857` ABI layout: [`Self::to_array`] followed by `r, g, b` channel values
    /// and the displayed texel packed as `r | g << 8 | b << 16 | a << 24` (all four `NaN` for
    /// scalar queries).
    pub fn to_array_ex(self) -> [f64; 10] {
        let [a0, a1, a2, a3, a4, a5] = self.to_array();
        let [r, g, b] = self.rgb.unwrap_or([f64::NAN; 3]);
        let packed = self
            .rgba
            .map_or(f64::NAN, |px| f64::from(u32::from_le_bytes(px)));
        [a0, a1, a2, a3, a4, a5, r, g, b, packed]
    }
}

pub(super) fn resident(blocks: &impl BlockRows, loc: &PointBlock) -> bool {
    loc.block.is_none_or(|read| {
        blocks
            .retained_rows(&read.key)
            .is_some_and(|rows| rows.contains(&read.row))
    })
}

/// One lane of an evaluated register: `Some(value)` when valid and finite.
fn lane0(frame: &Frame, reg: usize) -> Option<f32> {
    let valid = match frame.s[reg] {
        Summary::NoneValid => false,
        Summary::AllValid => true,
        Summary::Mixed => frame.m[reg].0[0] != 0,
    };
    let v = frame.f[reg].0[0];
    (valid && v.is_finite()).then_some(v)
}

/// Projects into each input's CRS once, then walks the primary's IFDs finest-first and evaluates
/// the program at the first level whose covering rows are all decoded.
#[allow(clippy::too_many_arguments)]
fn inspect(
    sources: &crate::sources::SourceTable,

    blocks: &impl BlockRows,
    frame: &mut Frame,
    inputs: &[InputBinding],
    program: &QueryProgram,
    scene: usize,
    x: f64,
    y: f64,
    covered: &mut bool,
) -> Option<PointInspection> {
    if inputs.is_empty() || inputs.len() < program.max_inputs(scene) {
        return None;
    }
    // Each input's CRS model and point in that CRS (`None` outside the projection's domain).
    let mut points = Vec::with_capacity(inputs.len());
    for b in inputs {
        let cog = sources.index(b.source)?;
        let crs = sources.crs(b.source)?;
        let point = crs.and_then(|crs| {
            let p = CrsModel::WEB_MERCATOR
                .transformer_to(&crs)
                .point(x, y)
                .ok()?;
            Some((crs, p))
        });
        points.push((cog, point));
    }
    let (primary_cog, primary_point) = &points[0];
    let (primary_crs, (psx, psy)) = primary_point.as_ref()?;

    let levels: Vec<u16> = match inputs[0].ifd {
        IfdChoice::Fixed(i) => vec![i],
        IfdChoice::Auto => (0..primary_cog.levels() as u16).collect(),
    };
    'level: for k in levels {
        let Some(primary) = point_block(primary_cog, primary_crs, &inputs[0], k, *psx, *psy) else {
            continue;
        };
        *covered = true;
        let pd = primary_cog.level(k).unwrap();
        let mut locs = Vec::with_capacity(inputs.len());
        locs.push(Some(primary));
        for (i, b) in inputs.iter().enumerate().skip(1) {
            let (cog, point) = &points[i];
            // Same-grid bands pair by dimensions, as the native planner does; otherwise by index.
            let idx = match b.ifd {
                IfdChoice::Fixed(f) => f,
                IfdChoice::Auto => cog
                    .iter()
                    .position(|d| (d.width, d.height) == (pd.width, pd.height))
                    .map_or(k, |p| p as u16),
            };
            locs.push(
                point
                    .as_ref()
                    .and_then(|(crs, (sx, sy))| point_block(cog, crs, b, idx, *sx, *sy)),
            );
        }
        // The internal-mask and alpha reads the render pairs with each value,
        // resolved on the logical block grid as point-series drills do. A
        // composite's accumulators apply masks themselves and ignore alpha.
        let (companions, locs) = if matches!(program, QueryProgram::Composite { .. }) {
            (Vec::new(), locs)
        } else {
            let mut slot = rg_plan::SeriesSlot::Covered(locs);
            let companions = slot.companions(sources.indices(), inputs);
            match slot {
                rg_plan::SeriesSlot::Covered(locs) => (companions, locs),
                // An undecodable internal mask: no readout at this point.
                _ => return None,
            }
        };
        // Companion rows must be resident too, exactly as for a series drill.
        if !locs.iter().flatten().all(|l| resident(blocks, l))
            || !companions.iter().all(|c| {
                blocks
                    .retained_rows(&c.read.key)
                    .is_some_and(|rows| rows.contains(&c.read.row))
            })
        {
            continue 'level;
        }

        return evaluate_point_with(blocks, frame, &locs, &companions, primary, program, scene);
    }
    None
}

pub(super) fn evaluate_point(
    blocks: &impl BlockRows,
    frame: &mut Frame,
    locs: &[Option<PointBlock>],
    primary: PointBlock,
    program: &QueryProgram,
    scene: usize,
) -> Option<PointInspection> {
    evaluate_point_with(blocks, frame, locs, &[], primary, program, scene)
}

/// Decode one sample of a resident point read.
fn point_sample(blocks: &impl BlockRows, read: &PointRead) -> Option<(f64, rg_format::BlockSpec)> {
    let spec = blocks.spec(&read.key);
    let band = blocks.plane_rows(&read.key, read.row..read.row + 1, read.band_offset, spec);
    let raw = band.decode(read.col as usize, spec.sample_type, spec.byte_order).ok()?;
    Some((raw, spec))
}

/// Whether `opacity` hides an opaque texel, exactly as render's `apply_opacity` does.
pub(super) fn transparent(opacity: f32) -> bool {
    let mut texel = [0, 0, 0, 255];
    rg_kernel::apply_opacity(&mut texel, &[opacity]);
    texel[3] == 0
}

/// [`evaluate_point`] with the internal-mask and alpha reads the render pairs with
/// each value. With companions, every input is staged as one `f32` lane exactly as
/// the render's aligned companion path stages its windows: nodata and a mask sample
/// `<= 0` invalidate the input, associated alpha un-premultiplies it, and the
/// minimum opacity over the inputs that the expression reads hides the output
/// when the displayed texel would be fully transparent.
#[cfg_attr(feature = "pixel-grid", inline(never))]
pub(super) fn evaluate_point_with(
    blocks: &impl BlockRows,
    frame: &mut Frame,
    locs: &[Option<PointBlock>],
    companions: &[rg_plan::PointCompanion],
    primary: PointBlock,
    program: &QueryProgram,
    scene: usize,
) -> Option<PointInspection> {
    let mut views = vec![RowView::Invalid; locs.len()];
    let mut raw = f64::NAN;
    let mut values = Vec::new();
    let mut valid = Vec::new();
    let mut opacity = None::<f32>;
    if !companions.is_empty() {
        values.resize(locs.len(), 0f32);
        valid.resize(locs.len(), 0u8);
        for (i, loc) in locs.iter().enumerate() {
            let Some(read) = loc.and_then(|l| l.block) else {
                continue;
            };
            let (sample, spec) = point_sample(blocks, &read)?;
            if i == 0 {
                raw = sample;
            }
            values[i] = sample as f32;
            valid[i] = if rg_kernel::nodata_matches(spec.sample_type, spec.nodata, sample) {
                0
            } else {
                255
            };
        }
        for c in companions {
            let i = usize::from(c.input_idx);
            let (sample, spec) = point_sample(blocks, &c.read)?;
            match c.role {
                rg_plan::DepRole::Value => {}
                rg_plan::DepRole::ValidityMask => {
                    if !sample.is_finite() || sample <= 0. {
                        valid[i] = 0;
                    }
                }
                rg_plan::DepRole::Alpha { associated } => {
                    let a = rg_kernel::source_opacity(sample, spec.sample_type);
                    if program.reads(scene, c.input_idx) {
                        opacity = Some(opacity.map_or(a, |o| o.min(a)));
                    }
                    if associated && a > 0. {
                        values[i] /= a;
                    }
                }
            }
        }
        for (i, view) in views.iter_mut().enumerate() {
            *view = RowView::ResampledF32 {
                values: std::slice::from_ref(&values[i]),
                valid: std::slice::from_ref(&valid[i]),
            };
        }
    }
    // Without companions, inputs bind their native rows directly.
    let native = if companions.is_empty() { locs } else { &[] };
    for (i, loc) in native.iter().enumerate() {
        let Some(PointBlock {
            block:
                Some(PointRead {
                    key,
                    row,
                    col,
                    band_offset,
                    ..
                }),
            ..
        }) = *loc
        else {
            continue;
        };
        let spec = blocks.spec(&key);
        let bps = spec.bytes_per_sample();
        let mut band = blocks.plane_rows(&key, row..row + 1, band_offset, spec);
        let off = (col as usize).checked_mul(usize::from(band.stride) * bps)?;
        band.bytes = band.bytes.get(off..)?;
        if i == 0 {
            raw = band.decode(0, spec.sample_type, spec.byte_order).ok()?;
        }
        views[i] = band.view(spec.sample_type, spec.byte_order, spec.nodata);
    }
    let mut hit = PointInspection {
        valid: false,
        value: f64::NAN,
        src_x: primary.px,
        src_y: primary.py,
        ifd: primary.ifd,
        raw,
        contributors: 0,
        scene: 0,
        rgb: None,
        rgba: None,
    };
    match program {
        QueryProgram::Scalar(_)
        | QueryProgram::SceneScalar(_)
        | QueryProgram::Composite { .. } => {
            let reg = frame.eval_chunk(program.scalar(scene)?, &views, 0, 1).ok()?;
            // Pack exactly as native strips are packed so the readout is the rendered texel.
            let mut word = [0u8; 4];
            frame.pack_r32ui(reg, 1, &mut word);
            if let Some(v) = r32ui::decode(u32::from_le_bytes(word))
                && !opacity.is_some_and(transparent)
            {
                hit.valid = true;
                hit.value = f64::from(v);
            }
        }
        QueryProgram::Rgb { stretch, .. } | QueryProgram::SceneRgb { stretch, .. } => {
            let programs = program.rgb_at(scene).expect("validated RGB scene");
            let mut regs = [(F32Reg::default(), Mask::default(), Summary::NoneValid); 3];
            let mut channels = [f64::NAN; 3];
            for (c, prog) in programs.iter().enumerate() {
                let reg = frame.eval_chunk(prog, &views, 0, 1).ok()?;
                regs[c] = (frame.f[reg], frame.m[reg], frame.s[reg]);
                channels[c] = lane0(frame, reg).map_or(f64::NAN, f64::from);
            }
            let mut px = [0u8; 4];
            let [(rf, rm, rs), (gf, gm, gs), (bf, bm, bs)] = &regs;
            pack_rgb_rgba8(rf, rm, *rs, gf, gm, *gs, bf, bm, *bs, 1, stretch, &mut px);
            if let Some(a) = opacity {
                rg_kernel::apply_opacity(&mut px, &[a]);
            }
            hit.valid = channels.iter().all(|c| c.is_finite()) && px[3] != 0;
            hit.rgb = Some(channels);
            hit.rgba = Some(px);
        }
        #[cfg(feature = "stencils")]
        QueryProgram::Spatial(_) => {}
    }
    hit.contributors = u16::from(hit.valid);
    Some(hit)
}

impl Engine {
    /// Load TIFF headers for `sources` without planning or fetching any pixel blocks.
    ///
    /// Completes with `Action::Done` once every header is parsed (immediately for warm sources),
    /// or `Action::Failed` on network/format errors, after which `source_bounds_3857` can be read.
    /// Successful results stay pinned against eviction until the next submission.
    /// Like any submission, this cancels the active query.
    pub fn submit_probe(&mut self, sources: &[SourceId]) -> QueryId {
        let inputs = sources
            .iter()
            .map(|&s| InputBinding::fixed(s, 0, 0))
            .collect();
        let program = Program::compile(&Expr::constant(0.0)).expect("constant program compiles");
        self.start_query(
            inputs,
            QueryProgram::Scalar(program),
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
        self.sources.is_ready(source)
    }

    /// `EPSG:3857` footprint of `source` (see [`footprint_3857`]); `None` until its metadata is
    /// loaded or if the CRS/geotransform is missing or unsupported.
    pub fn source_bounds_3857(&self, source: SourceId) -> Option<SourceBounds3857> {
        footprint_3857(self.sources.index(source)?)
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
        if let Some(crate::Rendered {
            program: QueryProgram::Composite { op, .. },
            ..
        }) = &self.last_rendered
        {
            return self.inspect_composite(x, y, op.clone());
        }
        let x = wrap_x(x);
        // A cold, unfinished overview must not inspect the first decoded
        // source as though it represented the entire mosaic.
        if self.last_rendered.is_none() && self.query.as_ref().is_some_and(|q| q.overview.is_some())
        {
            return None;
        }
        let overview = self.last_rendered.as_ref().is_some_and(|r| r.overview);
        let fallback;
        let (groups, program, scene_programs) = match &self.last_rendered {
            Some(crate::Rendered {
                groups,
                levels,
                program,
                scene_programs,
                ..
            }) => (
                if overview {
                    levels.as_slice()
                } else {
                    groups.as_slice()
                },
                program,
                scene_programs.as_slice(),
            ),
            None => {
                fallback = (
                    [vec![InputBinding::auto(self.sources.first_ready()?, 0)]],
                    QueryProgram::Scalar(self.identity_program.clone()),
                );
                (fallback.0.as_slice(), &fallback.1, &[][..])
            }
        };
        // A mosaic draws the topmost scene with a valid value. Without one,
        // report the topmost scene covering the point (an invalid hit).
        let mut covering = None;
        for (scene, inputs) in groups.iter().enumerate().rev() {
            let calibrated = scene_programs
                .get(scene)
                .map(|p| QueryProgram::Scalar(p.clone()));
            if overview
                && inputs
                    .iter()
                    .any(|b| self.sources.index(b.source).is_none())
            {
                return None;
            }
            let mut covered = false;
            let Some(mut hit) = inspect(
                &self.sources,
                &self.blocks,
                &mut self.frame,
                inputs,
                calibrated.as_ref().unwrap_or(program),
                scene,
                x,
                y,
                &mut covered,
            ) else {
                // A missing upper row cannot certify nodata. Falling through
                // would silently attribute this pixel to a lower scene.
                if overview && covered {
                    return None;
                }
                continue;
            };
            hit.scene = scene as u32;
            if hit.valid {
                return Some(hit);
            }
            covering.get_or_insert(hit);
        }
        covering
    }

    /// Evaluate the most recently submitted expression (or `b0` of the lowest loaded `SourceId`
    /// when nothing has been submitted) at a canonical reference pixel-edge coordinate `(u, v)`,
    /// using only resident blocks. Zero CRS transforms, zero fetches, never touches pins/LRU.
    #[cfg(feature = "pixel-grid")]
    pub fn inspect_point_pixel(&mut self, u: f64, v: f64) -> Option<PointInspection> {
        if !u.is_finite() || !v.is_finite() {
            return None;
        }
        let fallback;
        let (groups, program, scene_programs) = match &self.last_rendered {
            Some(crate::Rendered {
                groups,
                program,
                scene_programs,
                ..
            }) => (groups.as_slice(), program, scene_programs.as_slice()),
            None => {
                fallback = (
                    [vec![InputBinding::auto(self.sources.first_ready()?, 0)]],
                    QueryProgram::Scalar(self.identity_program.clone()),
                );
                (fallback.0.as_slice(), &fallback.1, &[][..])
            }
        };
        let mut covering = None;
        for (scene, inputs) in groups.iter().enumerate().rev() {
            if inputs.is_empty() || inputs.len() < program.max_inputs(scene) {
                continue;
            }
            let calibrated = scene_programs
                .get(scene)
                .map(|p| QueryProgram::Scalar(p.clone()));
            let prog = calibrated.as_ref().unwrap_or(program);
            let primary_cog = self.sources.index(inputs[0].source)?;
            let base = primary_cog.level(0)?;
            if !(u >= 0.0
                && v >= 0.0
                && u < f64::from(base.width)
                && v < f64::from(base.height))
            {
                continue;
            }
            let (k_start, k_end) = match inputs[0].ifd {
                IfdChoice::Fixed(i) => (i, i.saturating_add(1)),
                IfdChoice::Auto => (0, primary_cog.levels() as u16),
            };
            'level: for k in k_start..k_end {
                let Ok(resolved) =
                    rg_georef::resolve_pixel_grid(self.sources.indices(), inputs, k)
                else {
                    continue 'level;
                };
                let Some(pd) = primary_cog.level(k) else {
                    continue;
                };
                let lu = rg_georef::rescale_pixel(u, base.width, pd.width);
                let lv = rg_georef::rescale_pixel(v, base.height, pd.height);
                let Some(primary) =
                    rg_georef::point_block_at_pixel(primary_cog, &inputs[0], k, lu, lv)
                else {
                    continue;
                };
                let mut locs = Vec::with_capacity(inputs.len());
                locs.push(Some(primary));
                for (b, rb) in inputs.iter().zip(&resolved.bindings).skip(1) {
                    let Some(cog) = self.sources.index(b.source) else {
                        continue 'level;
                    };
                    let idx = rb.ifd;
                    let loc = cog.level(idx).and_then(|d| {
                        let cu = rg_georef::rescale_pixel(u, base.width, d.width);
                        let cv = rg_georef::rescale_pixel(v, base.height, d.height);
                        rg_georef::point_block_at_pixel(cog, b, idx, cu, cv)
                    });
                    locs.push(loc);
                }
                let mut slot = rg_plan::SeriesSlot::Covered(locs);
                let companions = slot.companions(self.sources.indices(), inputs);
                let rg_plan::SeriesSlot::Covered(locs) = slot else {
                    return None;
                };
                if !locs.iter().flatten().all(|l| resident(&self.blocks, l))
                    || !companions.iter().all(|c| {
                        self.blocks
                            .retained_rows(&c.read.key)
                            .is_some_and(|rows| rows.contains(&c.read.row))
                    })
                {
                    continue 'level;
                }
                let mut hit = evaluate_point_with(
                    &self.blocks,
                    &mut self.frame,
                    &locs,
                    &companions,
                    primary,
                    prog,
                    scene,
                )?;
                hit.scene = scene as u32;
                if hit.valid {
                    return Some(hit);
                }
                covering.get_or_insert(hit);
                break 'level;
            }
        }
        covering
    }
}

#[test]
fn resident_point_rejects_unsupported_or_short_samples_without_a_nodata_hit() {
    use rg_core::{BlockKey, SampleType};
    use rg_format::{BlockAddress, BlockSpec, fixture::IfdMetaBuilder};

    struct Row(SampleType, &'static [u8]);
    impl BlockRows for Row {
        fn retained_rows(&self, _: &BlockKey) -> Option<std::ops::Range<u32>> {
            Some(0..1)
        }
        fn spec(&self, _: &BlockKey) -> BlockSpec {
            BlockSpec::from_ifd(
                &IfdMetaBuilder::new(1, 1).sample_type(self.0).build(),
                0,
                None,
            )
        }
        fn plane_rows_bytes(&self, _: &BlockKey, _: u16, _: std::ops::Range<u32>) -> &[u8] {
            self.1
        }
    }
    let point = PointBlock {
        px: 0,
        py: 0,
        ifd: 1,
        block: Some(PointRead {
            key: BlockKey {
                source: SourceId(1),
                ifd: 1,
                block_idx: 0,
            },
            row: 0,
            col: 0,
            band_offset: 0,
            address: BlockAddress::Fill { value: 0. },
        }),
    };
    let program = QueryProgram::Scalar(Program::compile(&Expr::band(0)).unwrap());
    let read = |row| evaluate_point(&row, &mut Frame::new(), &[Some(point)], point, &program, 0);
    assert_eq!(read(Row(SampleType::Uint16, &[7, 0])).unwrap().raw, 7.);
    assert!(read(Row(SampleType::Uint16, &[7])).is_none());
    assert!(read(Row(SampleType::Float16, &[7, 0])).is_none());
    assert!(read(Row(SampleType::CInt16, &[7, 0, 0, 0])).is_none());
}

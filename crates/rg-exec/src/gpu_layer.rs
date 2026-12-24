//! Native input negotiation, cursor evaluation and the expression section of Manifest v4.
use super::*;
use crate::manifest_v4 as v4;
use rg_core::SampleType;
use rg_expr::gpu::{self, BandInterval, GpuDtype, GpuInputSig, GpuProgram};
use rg_expr::gpu_ref::{self, Lane};
use rg_plan::SceneMesh;

pub(super) type BandKey = (SourceId, u16);

pub(crate) fn native_type(sample: SampleType) -> Option<(GpuDtype, PoolFormat)> {
    Some(match sample {
        SampleType::Uint8 => (GpuDtype::U8, PoolFormat::R8ui),
        SampleType::Uint16 => (GpuDtype::U16, PoolFormat::R16ui),
        SampleType::Int16 => (GpuDtype::I16, PoolFormat::R16i),
        SampleType::Uint32 => (GpuDtype::U32, PoolFormat::R32ui),
        SampleType::Float32 => (GpuDtype::F32, PoolFormat::R32f),
        _ => return None,
    })
}

#[derive(Clone)]
pub(super) struct Input {
    pub key: BandKey,
    pub sample: SampleType,
    pub dtype: GpuDtype,
    pub format: PoolFormat,
    pub nodata: Option<f64>,
    nearest: bool,
    pub levels: Vec<u16>,
}

fn native_lane(dtype: GpuDtype, nodata: Option<f64>, bits: u32) -> Lane {
    let raw = match dtype {
        GpuDtype::U8 => f64::from(bits as u8),
        GpuDtype::U16 => f64::from(bits as u16),
        GpuDtype::I16 => f64::from(bits as i16),
        GpuDtype::U32 => f64::from(bits),
        GpuDtype::F32 => f64::from(f32::from_bits(bits)),
        _ => unreachable!(),
    };
    let valid = !nodata.is_some_and(|nd| nd == raw || nd.is_nan() && raw.is_nan());
    Lane::new(raw as f32, valid)
}

fn output_words(segments: &[GpuProgram], lanes: &[Lane]) -> Vec<u32> {
    segments
        .iter()
        .flat_map(|p| gpu_ref::eval_lane(p, lanes))
        .map(|v| {
            if v.displayable() {
                rg_core::r32ui::encode(v.value())
            } else {
                0
            }
        })
        .collect()
}

/// An independent MapLibre context needs only the expression and binding metadata
/// to inspect its installed tiles, even after the worker advances to another query.
pub struct CursorExpression {
    inputs: Vec<(GpuDtype, Option<f64>)>,
    segments: Vec<GpuProgram>,
}

impl CursorExpression {
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let layer = v4::decode_layer(bytes)?;
        let inputs = layer
            .bindings
            .into_iter()
            .map(|b| (b.dtype, b.nodata))
            .collect();
        let segments = layer
            .segments
            .into_iter()
            .map(|s| GpuProgram::from_words(s.words).ok())
            .collect::<Option<_>>()?;
        Some(Self { inputs, segments })
    }
    pub fn lane(&self, samples: &[u32]) -> Option<Vec<u32>> {
        if samples.len() != self.inputs.len() {
            return None;
        }
        let lanes: Vec<_> = self
            .inputs
            .iter()
            .zip(samples)
            .map(|(&(dtype, nd), &bits)| native_lane(dtype, nd, bits))
            .collect();
        Some(output_words(&self.segments, &lanes))
    }
}

#[derive(Clone)]
pub(crate) struct Expression {
    pub inputs: Vec<Input>,
    segments: Vec<GpuProgram>,
    facts: Vec<Vec<gpu::Facts>>,
    stretch: Option<RgbStretch>,
    calibration: Vec<[u32; 2]>,
}

impl Expression {
    /// Negotiate once metadata and all the displayed common grids are known.
    pub fn resolve(
        source_table: &crate::sources::SourceTable,
        bindings: &[InputBinding],
        program: &QueryProgram,
        scene: usize,
        mesh: Option<&SceneMesh>,
        nearest: bool,
    ) -> Option<Self> {
        // Two texture units per binding (data + page table), plus the ramp.
        if bindings.is_empty() || bindings.len() > 7 {
            return None;
        }
        let sources = source_table.indices();
        let levels = mesh.map_or(&[][..], |m| m.levels.as_slice());
        let grids: Vec<_> = levels
            .iter()
            .map(|l| rg_plan::resolve_common_grid(sources, bindings, l.ifd).ok())
            .collect::<Option<_>>()?;
        let mut inputs = Vec::new();
        let mut domains = Vec::new();
        for (slot, b) in bindings.iter().enumerate() {
            let cog = sources.get(&b.source)?;
            let levels: Vec<_> = grids.iter().map(|g| g.bindings[slot].ifd).collect();
            let first = levels.first().copied().unwrap_or(0);
            let spec = cog.spec(first, 0)?;
            let sample = spec.sample_type;
            let (dtype, format) = native_type(sample)?;
            // Aliases may share slots but must address the same physical pyramid.
            if inputs
                .iter()
                .any(|other: &Input| other.key == (b.source, b.band) && other.levels != levels)
            {
                return None;
            }
            // Sparse blocks have no in-band sample. The evaluated port handles these
            // sources until a separate validity plane is negotiated.
            if levels.iter().any(|&l| {
                let ifd = cog.level(l).unwrap();
                ifd.sample_type != sample
                    || cog.mask(l).is_some()
                    || cog.alpha(l, b.band).is_some()
                    || !source_table.dense_level(b.source, l)
            }) {
                return None;
            }
            let nodata = spec.nodata.filter(|&nd| match dtype {
                GpuDtype::U8 => nd == f64::from(nd as u8),
                GpuDtype::U16 => nd == f64::from(nd as u16),
                GpuDtype::I16 => nd == f64::from(nd as i16),
                GpuDtype::U32 => nd == f64::from(nd as u32),
                GpuDtype::F32 => nd.is_nan() || nd == f64::from(nd as f32),
                _ => false,
            });
            let ifd = cog
                .level_at(usize::from(levels.first().copied().unwrap_or(0)))
                .unwrap();
            let extra = usize::from(ifd.samples_per_pixel).saturating_sub(cog.extras(first).len());
            let alpha = usize::from(b.band)
                .checked_sub(extra)
                .and_then(|i| cog.extras(first).get(i));
            let nearest = nearest
                || matches!(
                    spec.interpretation,
                    rg_format::SampleInterpretation::Palette
                        | rg_format::SampleInterpretation::Mask
                )
                || matches!(alpha, Some(1 | 2));
            let mut domain = BandInterval::from_sig(GpuInputSig {
                dtype,
                nearest,
                has_nodata: nodata.is_some(),
                nodata_nan: nodata.is_some_and(f64::is_nan),
            });
            if nodata.is_none() {
                domain.validity = gpu::ValidityFact::AllValid;
            }
            domains.push(domain);
            inputs.push(Input {
                key: (b.source, b.band),
                sample,
                dtype,
                format,
                nodata,
                nearest,
                levels,
            });
        }
        let mut segments = Vec::new();
        let mut facts = Vec::new();
        let mut calibration = vec![[1f32.to_bits(), 0]; bindings.len()];
        let rgb = program.rgb_at(scene);
        let shared = rgb.and_then(gpu::join_rgb);
        let channels = program.at(scene);
        for p in shared.as_ref().map_or(channels, std::slice::from_ref) {
            if usize::from(p.num_inputs()) > bindings.len() {
                return None;
            }
            for insn in p.insns() {
                if let rg_expr::Op::Band {
                    input_idx,
                    scale,
                    add_offset,
                } = insn.op
                {
                    calibration[usize::from(input_idx)] =
                        [scale.get().to_bits(), add_offset.get().to_bits()];
                }
            }
            segments.push(gpu::encode_gpu_with_bands(p, &domains).ok()?);
            facts.push(gpu::analyze(p, &domains).outputs);
        }
        let stretch = match program {
            QueryProgram::Rgb { stretch, .. } | QueryProgram::SceneRgb { stretch, .. } => {
                Some(*stretch)
            }
            QueryProgram::Scalar(_)
            | QueryProgram::SceneScalar(_)
            | QueryProgram::Composite { .. } => None,
            #[cfg(feature = "stencils")]
            QueryProgram::Spatial(_) => return None,
        };
        Some(Self {
            inputs,
            segments,
            facts,
            stretch,
            calibration,
        })
    }

    pub fn rgb(&self) -> bool {
        self.stretch.is_some()
    }

    pub fn opaque_by_domain(&self) -> bool {
        self.facts
            .iter()
            .flatten()
            .all(|f| f.validity == gpu::ValidityFact::AllValid && f.finite)
    }

    pub fn nearest_only(&self) -> bool {
        self.inputs.iter().all(|b| b.nearest)
    }

    pub fn opaque_sample(&self, samples: &[u32]) -> bool {
        let mut lanes = [Lane::new(0., false); 7];
        for ((lane, b), &bits) in lanes.iter_mut().zip(&self.inputs).zip(samples) {
            *lane = native_lane(b.dtype, b.nodata, bits);
        }
        self.segments
            .iter()
            .all(|p| gpu_ref::eval_lane(p, &lanes).all(|v| v.displayable()))
    }

    pub fn lane(&self, samples: &[u32]) -> Option<Vec<u32>> {
        if samples.len() != self.inputs.len() {
            return None;
        }
        let lanes: Vec<_> = self
            .inputs
            .iter()
            .zip(samples)
            .map(|(b, &bits)| native_lane(b.dtype, b.nodata, bits))
            .collect();
        Some(output_words(&self.segments, &lanes))
    }
    /// Binding records then PR 1 bytecode/parameter segments and channel facts.
    pub fn words<'a>(&self, binding: impl Fn(BandKey) -> (u32, &'a [Option<u16>])) -> Vec<u32> {
        let mut payload = vec![self.inputs.len() as u32, self.segments.len() as u32];
        for (slot, b) in self.inputs.iter().enumerate() {
            let nd = b.nodata.unwrap_or_default().to_bits();
            let (pool, wins) = binding(b.key);
            payload.extend([
                pool,
                b.key.0.0,
                u32::from(b.key.1),
                b.dtype as u32,
                u32::from(b.nearest) | u32::from(b.nodata.is_some()) << 1,
                nd as u32,
                (nd >> 32) as u32,
                self.calibration[slot][0],
                self.calibration[slot][1],
                wins.len() as u32,
            ]);
            for (&ifd, win) in b.levels.iter().zip(wins) {
                payload.extend([u32::from(ifd), win.map_or(v4::NO_WINDOW, u32::from)]);
            }
        }
        for (p, facts) in self.segments.iter().zip(&self.facts) {
            payload.extend([p.words().len() as u32, facts.len() as u32]);
            payload.extend_from_slice(p.words());
            for f in facts {
                payload.extend([
                    f.interval.lo.to_bits(),
                    f.interval.hi.to_bits(),
                    u32::from(f.may_nan) | u32::from(f.finite) << 1 | (f.validity as u32) << 2,
                ]);
            }
        }
        if let Some(stretch) = self.stretch {
            payload.extend(stretch.min.map(f32::to_bits));
            payload.extend(stretch.max.map(f32::to_bits));
            payload.push(stretch.gamma.to_bits());
        }
        payload
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};

    #[test]
    fn grayscale_stack_with_alpha_never_uses_raw_bands() {
        let level = rg_plan::SceneLevel {
            ifd: 0,
            dims: [8; 2],
            tile: [8; 2],
            anchor: [0; 2],
            phase: [0.; 2],
            scale: [1.; 2],
            octave: 0.,
        };
        let mesh = SceneMesh::from_parts(
            [0.; 2],
            rg_core::Rect::new(0, 0, 8, 8),
            vec![level],
            vec![],
            vec![],
        );
        for (extra, raw) in [
            ([0, 0, 2], [false, false, false, true]),
            ([0, 0, 0], [true; 4]),
        ] {
            let mut engine = crate::Engine::new(crate::Config::default());
            let ifd = IfdMetaBuilder::new(8, 8)
                .tile_size(8, 8)
                .bands(4)
                .extra_samples(extra.to_vec())
                .bbox([0., 0., 8., 8.])
                .offsets_and_counts(vec![4096], vec![256])
                .build();
            let id = rg_core::SourceId(1);
            engine.register_source_index(id, CogIndexBuilder::from_ifd(ifd).epsg(3857).build());
            let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
            let program = QueryProgram::Scalar(program);
            assert_eq!(
                [0, 1, 2, 3].map(|band| {
                    let binding = [InputBinding::fixed(id, 0, band)];
                    Expression::resolve(&engine.sources, &binding, &program, 0, Some(&mesh), true)
                        .is_some()
                }),
                raw,
                "{extra:?}"
            );
        }
    }
}

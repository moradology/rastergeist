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

impl Input {
    fn raw(&self, bits: u32) -> f64 {
        match self.dtype {
            GpuDtype::U8 => f64::from(bits as u8),
            GpuDtype::U16 => f64::from(bits as u16),
            GpuDtype::I16 => f64::from(bits as i16),
            GpuDtype::U32 => f64::from(bits),
            GpuDtype::F32 => f64::from(f32::from_bits(bits)),
            _ => unreachable!(),
        }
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
        mesh: Option<&SceneMesh>,
        nearest: bool,
    ) -> Option<Self> {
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
            let sample = cog
                .ifds
                .get(usize::from(levels.first().copied().unwrap_or(0)))?
                .sample_type;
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
                let ifd = &cog.ifds[l as usize];
                ifd.sample_type != sample || !source_table.dense_level(b.source, l)
            }) {
                return None;
            }
            let nodata = cog
                .nodata_f64
                .or_else(|| cog.nodata.map(f64::from))
                .filter(|&nd| match dtype {
                    GpuDtype::U8 => nd == f64::from(nd as u8),
                    GpuDtype::U16 => nd == f64::from(nd as u16),
                    GpuDtype::I16 => nd == f64::from(nd as i16),
                    GpuDtype::U32 => nd == f64::from(nd as u32),
                    GpuDtype::F32 => nd.is_nan() || nd == f64::from(nd as f32),
                    _ => false,
                });
            let nearest = nearest
                || cog.ifds[usize::from(levels.first().copied().unwrap_or(0))].photometric == 3;
            domains.push(BandInterval::from_sig(GpuInputSig {
                dtype,
                nearest,
                has_nodata: nodata.is_some(),
                nodata_nan: nodata.is_some_and(f64::is_nan),
            }));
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
        for p in program.programs() {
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
            QueryProgram::Rgb { stretch, .. } => Some(*stretch),
            QueryProgram::Scalar(_) => None,
        };
        Some(Self {
            inputs,
            segments,
            facts,
            stretch,
            calibration,
        })
    }

    pub fn lane(&self, samples: &[u32]) -> Option<Vec<u32>> {
        if samples.len() != self.inputs.len() {
            return None;
        }
        let lanes: Vec<_> = self
            .inputs
            .iter()
            .zip(samples)
            .map(|(b, &bits)| {
                let raw = b.raw(bits);
                let valid = !b
                    .nodata
                    .is_some_and(|nd| nd == raw || nd.is_nan() && raw.is_nan());
                Lane::new(raw as f32, valid)
            })
            .collect();
        Some(
            self.segments
                .iter()
                .flat_map(|p| gpu_ref::eval_lane(p, &lanes))
                .map(|v| {
                    if v.displayable() {
                        rg_core::r32ui::encode(v.value())
                    } else {
                        0
                    }
                })
                .collect(),
        )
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

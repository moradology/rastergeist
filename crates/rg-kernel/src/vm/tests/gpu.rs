//! Keep the concrete oracle here: rg-expr has no dependency on rg-kernel.
//! Export the two tests on wasm32 so a JS engine can execute the SIMD128
//! oracle directly. These symbols exist only in the libtest binary.
use super::{
    F32Bits, Frame, LANES, Op, PALETTE, Program, RowView, STATES, Summary, insn, lane, load,
};
use ValidityFact::{AllValid, Mixed, NoneValid};
use rg_expr::gpu::{BandInterval, Facts, Interval, ValidityFact, analyze, encode_gpu};
use rg_expr::gpu_ref::{Lane, eval_lane};

fn rows<'a>(values: &'a [[f32; LANES]], masks: &'a [[u8; LANES]]) -> Vec<RowView<'a>> {
    values
        .iter()
        .zip(masks)
        .map(|(values, valid)| RowView::ResampledF32 { values, valid })
        .collect()
}

fn differential(op: Op<u8>, arity: usize, palette: &[f32]) -> usize {
    let mut comparisons = 0;
    let mut frame = Frame::new();
    let mut values = [[0.; LANES]; 3];
    let mut masks = [[0; LANES]; 3];
    let mask_patterns = 1 << arity;
    let cases = palette.len().pow(arity as u32) * mask_patterns;
    for dst in 0..=arity as u8 {
        let mut code: Vec<_> = (0..arity as u8).map(|i| load(i, i)).collect();
        code.push(insn(dst, op));
        let p = Program::new(code, dst, arity as u8 + 1, arity as u16).unwrap();
        let gpu = encode_gpu(&p).unwrap();
        for states in 0..3_usize.pow(arity as u32) {
            for base in (0..cases).step_by(LANES) {
                let len = LANES.min(cases - base);
                for i in 0..len {
                    let mut digits = (base + i) / mask_patterns;
                    let mut summaries = states;
                    for r in 0..arity {
                        values[r][i] = palette[digits % palette.len()];
                        digits /= palette.len();
                        let valid = match STATES[summaries % 3] {
                            Summary::AllValid => true,
                            Summary::NoneValid => false,
                            Summary::Mixed => (base + i) & (1 << r) != 0,
                        };
                        masks[r][i] = if valid { 255 } else { 0 };
                        summaries /= 3;
                    }
                }
                let out = frame
                    .eval_chunk(&p, &rows(&values[..arity], &masks[..arity]), 0, len)
                    .unwrap();
                for i in 0..len {
                    let inputs: [_; 3] =
                        std::array::from_fn(|r| Lane::new(values[r][i], masks[r][i] != 0));
                    let got = eval_lane(&gpu, &inputs).next().unwrap();
                    let want = lane(&frame, out, i);
                    assert_eq!(got.valid, want.is_some(), "{op:?} dst={dst} at {inputs:?}");
                    if let Some(x) = want {
                        assert_eq!(
                            got.value().to_bits(),
                            x.to_bits(),
                            "{op:?} dst={dst} at {inputs:?}"
                        );
                        assert_eq!(got.nan_taint(), x.is_nan());
                    }
                    assert_eq!(got.displayable(), want.is_some_and(f32::is_finite));
                    comparisons += 1;
                }
            }
        }
    }
    comparisons
}

#[test]
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
fn every_opcode_palette_validity_and_destination_alias() {
    let f = F32Bits::new;
    let palette = [
        &PALETTE[..],
        &[f32::from_bits(1), -f32::from_bits(1), f32::MAX],
    ]
    .concat();
    let cases = [
        (Op::Const(f(f32::from_bits(0xffc01234))), 0),
        (load(0, 0).op, 1),
        (
            Op::Band {
                input_idx: 0,
                scale: f(-2.),
                add_offset: f(1.),
            },
            1,
        ),
        (
            Op::Band {
                input_idx: 0,
                scale: f(0.),
                add_offset: f(f32::INFINITY),
            },
            1,
        ),
        (Op::Add(0, 1), 2),
        (Op::Sub(0, 1), 2),
        (Op::Mul(0, 1), 2),
        (Op::Div(0, 1), 2),
        (Op::Abs(0), 1),
        (Op::Sqrt(0), 1),
        (Op::Log10(0), 1),
        (
            Op::Clamp {
                x: 0,
                lo: f(-1.),
                hi: f(2.),
            },
            1,
        ),
        (
            Op::Clamp {
                x: 0,
                lo: f(4.),
                hi: f(-1.),
            },
            1,
        ),
        (
            Op::Clamp {
                x: 0,
                lo: f(f32::NAN),
                hi: f(0.),
            },
            1,
        ),
        (
            Op::Clamp {
                x: 0,
                lo: f(-0.),
                hi: f(f32::NAN),
            },
            1,
        ),
        (Op::CmpGt(0, 1), 2),
        (Op::CmpLt(0, 1), 2),
        (
            Op::Select {
                cond: 0,
                then_v: 1,
                else_v: 2,
            },
            3,
        ),
        (Op::Coalesce(0, 1), 2),
        (Op::IsValid(0), 1),
    ];
    let comparisons: usize = cases
        .into_iter()
        .map(|(op, n)| differential(op, n, &palette))
        .sum();
    eprintln!("{comparisons} GPU vs VM lane comparisons");
}

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn pick(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn float(&mut self) -> f32 {
        match self.pick(5) {
            0 => PALETTE[self.pick(PALETTE.len() as u32) as usize],
            1 => {
                [f32::from_bits(1), -f32::from_bits(1), f32::MAX, -f32::MAX][self.pick(4) as usize]
            }
            2 => self.pick(21) as f32 - 10.,
            _ => f32::from_bits(self.next()),
        }
    }
    fn op(&mut self, last: u8) -> Op<u8> {
        let (a, b, c) = (last, self.pick(3) as u8, self.pick(3) as u8);
        let f = F32Bits::new;
        match self.pick(15) {
            0 => Op::Band {
                input_idx: b,
                scale: f(self.float()),
                add_offset: f(self.float()),
            },
            1 => Op::Const(f(self.float())),
            2 => Op::Add(a, b),
            3 => Op::Sub(a, b),
            4 => Op::Mul(a, b),
            5 => Op::Div(a, b),
            6 => Op::Abs(a),
            7 => Op::Sqrt(a),
            8 => Op::Log10(a),
            9 => Op::Clamp {
                x: a,
                lo: f(self.float()),
                hi: f(self.float()),
            },
            10 => Op::CmpGt(a, b),
            11 => Op::CmpLt(a, b),
            12 => Op::Select {
                cond: a,
                then_v: b,
                else_v: c,
            },
            13 => Op::Coalesce(a, b),
            _ => Op::IsValid(a),
        }
    }

    fn band(&mut self, values: &mut [f32], valid: &mut [u8]) -> BandInterval {
        let x = self.float();
        let y = if self.pick(4) == 0 { x } else { self.float() };
        let r = if x.is_nan() && y.is_nan() {
            Interval::EMPTY
        } else {
            Interval {
                lo: x.min(y),
                hi: x.max(y),
            }
        };
        let may_nan = r == Interval::EMPTY || self.pick(4) == 0;
        let validity = [AllValid, NoneValid, Mixed][self.pick(3) as usize];
        for (x, m) in values.iter_mut().zip(valid) {
            *m = if validity == AllValid || validity == Mixed && self.pick(3) != 0 {
                255
            } else {
                0
            };
            *x = if r == Interval::EMPTY || may_nan && self.pick(4) == 0 {
                f32::NAN
            } else {
                match self.pick(5) {
                    0 => r.lo,
                    1 => r.hi,
                    2 if r.lo.is_finite() && r.hi.is_finite() => {
                        let t = f64::from(self.next()) / f64::from(u32::MAX);
                        ((1. - t) * f64::from(r.lo) + t * f64::from(r.hi)) as f32
                    }
                    _ => {
                        let x = self.float();
                        if x.is_nan() {
                            r.lo
                        } else {
                            x.clamp(r.lo, r.hi)
                        }
                    }
                }
            };
            assert!(r.contains(*x) || may_nan && x.is_nan());
        }
        BandInterval {
            interval: r,
            may_nan,
            validity,
        }
    }
}

fn enclosed(f: Facts, x: Option<f32>) -> bool {
    if let Some(x) = x {
        f.validity != NoneValid
            && (!f.finite || x.is_finite())
            && (f.interval.contains(x) || x.is_nan() && f.may_nan)
    } else {
        f.validity != AllValid
    }
}

#[test]
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
fn randomized_facts_enclose_every_vm_definition() {
    const N: usize = 4096;
    const LEN: usize = 16;
    const STEPS: usize = 12;
    let mut rng = Rng(0x82471a5b);
    let mut frame = Frame::new();
    let mut values = [[0.; LANES]; 3];
    let mut masks = [[0; LANES]; 3];
    for trial in 0..N {
        let bands: [_; 3] =
            std::array::from_fn(|r| rng.band(&mut values[r][..LEN], &mut masks[r][..LEN]));
        let inputs = rows(&values, &masks);
        let mut code: Vec<_> = (0..3).map(|r| load(r, r)).collect();
        let mut last = rng.pick(3) as u8;
        for _ in 0..STEPS {
            let dst = rng.pick(3) as u8;
            code.push(insn(dst, rng.op(last)));
            last = dst;
        }
        let p = Program::new(code.clone(), last, 3, 3).unwrap();
        let facts = analyze(&p, &bands);
        for (pc, i) in code.iter().enumerate() {
            let prefix = Program::new(code[..=pc].to_vec(), i.dst, 3, 3).unwrap();
            let out = frame.eval_chunk(&prefix, &inputs, 0, LEN).unwrap();
            let f = facts.instructions[pc].result;
            for k in 0..LEN {
                let x = lane(&frame, out, k);
                assert!(
                    enclosed(f, x),
                    "trial={trial} pc={pc} vm={x:?} facts={f:?} bands={bands:?} code={code:?}"
                );
            }
        }
        assert_eq!(facts.outputs, [facts.instructions.last().unwrap().result]);
    }
    eprintln!(
        "{} soundness observations ({N} programs, {} definitions each, {LEN} lanes)",
        N * (STEPS + 3) * LEN,
        STEPS + 3
    );
}

#[test]
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
fn bilinear_outliers_survive_vm_and_signature_analysis() {
    use crate::{ResampleMode, SourceWindow, load::load_band_chunk};
    use rg_core::{ByteOrder, SampleType};
    use rg_expr::Expr;
    use rg_expr::gpu::{GpuDtype, GpuInputSig};

    let band = Expr::band(0);
    let cases = [
        (
            GpuDtype::U8,
            SampleType::Uint8,
            vec![255; 4],
            None,
            0.51,
            0.54,
            Expr::select(
                Expr::cmp_gt(band.clone(), Expr::constant(255.)),
                Expr::constant(f32::NAN),
                Expr::constant(0.),
            ),
        ),
        (
            GpuDtype::F32,
            SampleType::Float32,
            [f32::INFINITY, f32::NEG_INFINITY]
                .map(f32::to_le_bytes)
                .concat(),
            Some(f64::NAN),
            1.,
            0.5,
            Expr::clamp(band, -1., 1.),
        ),
    ];
    for (dtype, sample_type, bytes, nodata, u, v, expr) in cases {
        let raw = RowView::Raw {
            bytes: &bytes,
            sample_type,
            byte_order: ByteOrder::Little,
            samples_per_pixel: 1,
            band_offset: 0,
            nodata,
        };
        let taps = bytes.len() / sample_type.bytes_per_sample();
        let (mut decoded, mut masks) = ([0.; LANES], [255; LANES]);
        assert_eq!(
            load_band_chunk(raw, 0, taps, 1., 0., &mut decoded, &mut masks).unwrap(),
            Summary::AllValid
        );
        let mut window = SourceWindow::new(0, 0, 2, taps / 2);
        window.values.copy_from_slice(&decoded[..taps]);
        window.valid.copy_from_slice(&masks[..taps]);
        let sig = GpuInputSig {
            dtype,
            nearest: false,
            has_nodata: nodata.is_some(),
            nodata_nan: nodata.is_some_and(f64::is_nan),
        };
        let (mut values, mut valid) = ([0.], [0]);
        window.resample_row(ResampleMode::Bilinear, &[u], &[v], &mut values, &mut valid);
        let nearest = BandInterval::from_sig(GpuInputSig {
            nearest: true,
            ..sig
        });
        let sampled = BandInterval::from_sig(sig);
        if dtype == GpuDtype::U8 {
            assert_eq!(valid, [255]);
            assert_eq!(values[0].to_bits(), 0x437f0001);
            assert_eq!(nearest.interval, Interval { lo: 0., hi: 255. });
            assert!(sampled.interval.contains(values[0]));
            assert!(sampled.interval.lo <= (0..4).fold(0.0f32, |v, _| v.next_down()));
            assert!(sampled.interval.hi >= (0..4).fold(255.0f32, |v, _| v.next_up()));
        } else {
            // CPU sampling discards both infinite taps. GPU interval analysis
            // must still cover NaN from opposite infinities in shader arithmetic.
            assert_eq!(valid, [0]);
            assert!(!nearest.may_nan && sampled.may_nan);
        }
        let p = Program::compile(&expr).unwrap();
        let mut frame = Frame::new();
        let out = frame
            .eval_chunk(
                &p,
                &[RowView::ResampledF32 {
                    values: &values,
                    valid: &valid,
                }],
                0,
                1,
            )
            .unwrap();
        let observed = lane(&frame, out, 0);
        if dtype == GpuDtype::U8 {
            assert!(observed.is_some_and(f32::is_nan));
        } else {
            assert!(observed.is_none());
        }
        let facts = analyze(&p, &[sampled]).outputs[0];
        assert!(enclosed(facts, observed));
        assert!(!facts.finite && facts.may_nan);
    }
}

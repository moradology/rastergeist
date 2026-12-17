//! Compare both abstract interpreters to the concrete VM, including input
//! conversion, runtime sentinel changes, edge clipping and resampling.
use super::*;
use rg_expr::{AbsVal, Expr, Prune, Validity3, decide};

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
        match self.pick(4) {
            0 => self.pick(20001) as f32 / 997. - 10.,
            1 => f32::from_bits(self.next()),
            _ => f32::from_bits(
                r32ui_tests::FLOATS[self.pick(r32ui_tests::FLOATS.len() as u32) as usize],
            ),
        }
    }
    fn nodata(&mut self) -> Option<f64> {
        match self.pick(8) {
            0 => None,
            1 => Some(0.),
            2 => Some(-9999.),
            3 => Some(f64::NAN),
            4 => Some(16_777_217.),
            5 => Some(f64::INFINITY),
            6 => Some(3.5),
            _ => Some(f64::from(self.float())),
        }
    }
    fn expr(&mut self, depth: u32, bands: u32) -> Expr {
        if depth == 0 || self.pick(5) == 0 {
            return match self.pick(4) {
                0 => Expr::constant(self.float()),
                1 => Expr::band_scaled(self.pick(bands) as u8, self.float(), self.float()),
                _ => Expr::band(self.pick(bands) as u8),
            };
        }
        let a = self.expr(depth - 1, bands);
        match self.pick(15) {
            0 => Expr::add(a, self.expr(depth - 1, bands)),
            1 => Expr::sub(a, self.expr(depth - 1, bands)),
            2 => Expr::mul(a, self.expr(depth - 1, bands)),
            3 => Expr::div(a, self.expr(depth - 1, bands)),
            4 => Expr::div(a, Expr::constant(-0.)),
            5 => Expr::div(Expr::constant(0.), Expr::constant(0.)),
            6 => Expr::abs(a),
            7 => Expr::sqrt(a),
            8 => Expr::log10(a),
            9 => Expr::clamp(a, self.float(), self.float()),
            10 => Expr::cmp_gt(a, self.expr(depth - 1, bands)),
            11 => Expr::cmp_lt(a, self.expr(depth - 1, bands)),
            12 => Expr::select(a, self.expr(depth - 1, bands), self.expr(depth - 1, bands)),
            13 => Expr::coalesce(a, self.expr(depth - 1, bands)),
            _ => Expr::is_valid(a),
        }
    }
}

struct Block {
    ty: SampleType,
    bytes: Vec<u8>,
    runtime: Option<f64>,
    value: AbsVal,
    sampled: Option<(Vec<f32>, Vec<u8>)>,
}
impl Block {
    fn row(&self) -> RowView<'_> {
        if let Some((values, valid)) = &self.sampled {
            return RowView::ResampledF32 { values, valid };
        }
        RowView::Raw {
            bytes: &self.bytes,
            sample_type: self.ty,
            byte_order: ByteOrder::Little,
            samples_per_pixel: 1,
            band_offset: 0,
            nodata: self.runtime,
        }
    }
    fn generate(rng: &mut Rng, len: usize, bilinear: bool) -> Self {
        let ty = [
            SampleType::Uint8,
            SampleType::Int8,
            SampleType::Uint16,
            SampleType::Int16,
            SampleType::Uint32,
            SampleType::Int32,
            SampleType::Uint64,
            SampleType::Int64,
            SampleType::Float32,
            SampleType::Float64,
        ][rng.pick(10) as usize];
        let indexed = rng.nodata();
        let runtime = if rng.pick(2) == 0 {
            indexed
        } else {
            rng.nodata()
        };
        let mut bytes = Vec::new();
        let mut summary = RawBlockSummary::default();
        // A partially occupied rectangle exercises all four bilinear taps and
        // sparse edge padding with the same in-image count used by the indexer.
        let width = len.min(4);
        let height = len.div_ceil(width);
        let mut window = SourceWindow::new(0, 0, width, height);
        for lane in 0..len {
            let x = if rng.pick(3) == 0 {
                indexed.unwrap_or(0.)
            } else if rng.pick(8) == 0 {
                f64::from_bits((u64::from(rng.next()) << 32) | u64::from(rng.next()))
            } else {
                f64::from(rng.float())
            };
            let start = bytes.len();
            match ty {
                SampleType::Uint8 => bytes.push(x as u8),
                SampleType::Int8 => bytes.push(x as i8 as u8),
                SampleType::Uint16 => bytes.extend((x as u16).to_le_bytes()),
                SampleType::Int16 => bytes.extend((x as i16).to_le_bytes()),
                SampleType::Uint32 => bytes.extend((x as u32).to_le_bytes()),
                SampleType::Int32 => bytes.extend((x as i32).to_le_bytes()),
                SampleType::Uint64 => bytes.extend((x as u64).to_le_bytes()),
                SampleType::Int64 => bytes.extend((x as i64).to_le_bytes()),
                SampleType::Float32 => bytes.extend((x as f32).to_le_bytes()),
                SampleType::Float64 => bytes.extend(x.to_le_bytes()),
                _ => unreachable!("generator uses the ten scalar VM types"),
            }
            let raw = decode_sample_f64(&bytes[start..], ty, ByteOrder::Little).unwrap();
            summary.record(ty, indexed, raw);
            window.values[lane] = raw as f32;
            window.valid[lane] = if nodata_matches(ty, runtime, raw) {
                0
            } else {
                255
            };
        }
        let mut value = reconcile_nodata(
            ty,
            summary.min,
            summary.max,
            summary.valid_count,
            len as u32,
            summary.sentinel_count,
            summary.has_valid_nan,
            indexed,
            runtime,
        );
        let sampled = bilinear.then(|| {
            let coords: Vec<_> = (0..len)
                .map(|_| rng.pick((width as u32 + 2) * 100) as f32 / 100. - 1.)
                .collect();
            let y: Vec<_> = (0..len)
                .map(|_| rng.pick((height as u32 + 2) * 100) as f32 / 100. - 1.)
                .collect();
            let (mut f, mut m) = (vec![0.; len], vec![0; len]);
            window.resample_row(ResampleMode::Bilinear, &coords, &y, &mut f, &mut m);
            value = value.bilinear();
            for (&x, &valid) in f.iter().zip(&m) {
                assert!(
                    contains(value, x, valid != 0),
                    "bilinear value {x:?} outside {value:?}"
                );
            }
            (f, m)
        });
        Self {
            ty,
            bytes,
            runtime,
            value,
            sampled,
        }
    }
}

fn contains(a: AbsVal, x: f32, valid: bool) -> bool {
    if !valid {
        return a.validity != Validity3::AllValid;
    }
    a.validity != Validity3::NoneValid
        && if x.is_nan() {
            a.nan
        } else {
            a.lo <= x && x <= a.hi
        }
}

fn ndvi_predicate(expr: Expr) -> Expr {
    Expr::where_gt(
        expr.clone(),
        Expr::constant(0.6),
        expr,
        Expr::div(Expr::constant(0.), Expr::constant(0.)),
    )
}

#[test]
fn twenty_thousand_interval_programs_enclose_vm_and_fused_words() {
    let mut rng = Rng(0x90f16a77);
    let mut frame = Frame::new();
    let mut fused = 0;
    let mut lanes = 0;
    let mut op_mask = 0u16;
    for trial in 0..20_000 {
        let seed = rng.0;
        let bands = 1 + rng.pick(4);
        let len = (1 + rng.pick(15)) as usize;
        let depth = 1 + rng.pick(7);
        let expr = match trial % 7 {
            0 | 1 if bands >= 2 => {
                let l = Expr::band_scaled(0, rng.float(), rng.float());
                let r = Expr::band_scaled(1, rng.float(), rng.float());
                let k = Expr::constant(rng.float());
                let w = Expr::constant(rng.float());
                let v = Expr::constant(rng.float());
                let bias = Expr::constant(rng.float());
                let z = Expr::div(
                    Expr::mul(k, Expr::sub(l.clone(), r.clone())),
                    Expr::add(Expr::add(Expr::mul(w, l), Expr::mul(v, r)), bias),
                );
                if trial % 7 == 0 { z } else { ndvi_predicate(z) }
            }
            2 if bands >= 2 => ndvi_predicate(Expr::norm_diff(Expr::band(0), Expr::band(1))),
            _ => rng.expr(depth, bands),
        };
        let p = Program::compile(&expr).unwrap();
        for insn in p.insns() {
            op_mask |= 1
                << match insn.op {
                    Op::Band { .. } => 0,
                    Op::Const(_) => 1,
                    Op::Add(..) => 2,
                    Op::Sub(..) => 3,
                    Op::Mul(..) => 4,
                    Op::Div(..) => 5,
                    Op::Abs(_) => 6,
                    Op::Sqrt(_) => 7,
                    Op::Log10(_) => 8,
                    Op::Clamp { .. } => 9,
                    Op::CmpGt(..) => 10,
                    Op::CmpLt(..) => 11,
                    Op::Select { .. } => 12,
                    Op::Coalesce(..) => 13,
                    Op::IsValid(_) => 14,
                };
        }
        let blocks: Vec<_> = (0..bands)
            .map(|_| Block::generate(&mut rng, len, trial % 5 == 0))
            .collect();
        let inputs: Vec<_> = blocks.iter().map(Block::row).collect();
        let bounds: Vec<_> = blocks.iter().map(|b| b.value).collect();
        let out = frame.eval_chunk(&p, &inputs, 0, len).unwrap();
        let abs = [p.eval_interval(&bounds), p.eval_interval_refined(&bounds)];
        for i in 0..len {
            let valid = match frame.validity(out) {
                Validity::None => false,
                Validity::All => true,
                Validity::Mixed(m) => m[i] != 0,
            };
            let x = frame.f[out].0[i];
            for a in abs {
                assert!(
                    contains(a, x, valid),
                    "trial {trial}, seed {seed:#x} lane {i}, {x:?}/{valid}, {a:?}, bounds {bounds:?}, {p:?}"
                );
                match decide(a) {
                    Prune::Nodata => assert!(!valid),
                    Prune::Const(c) => assert!(valid && x.to_bits() == c.to_bits()),
                    Prune::Fetch => {}
                }
            }
        }
        lanes += len;
        if let Some(plan) = R32uiPlan::compile(&p) {
            let mut words = vec![0; len * 4];
            if plan.write_row(&inputs, 0, &mut words) == WriteRowOutcome::Written {
                let mut vm = vec![0; len * 4];
                frame.pack_r32ui(out, len, &mut vm);
                assert_eq!(words, vm, "trial {trial}, seed {seed:#x} {p:?}");
                fused += 1;
            }
        }
    }
    assert_eq!(op_mask, 0x7fff);
    assert!(fused > 100);
    eprintln!("20,000 programs, {lanes} lanes, {fused} fused rows");
}

#[test]
fn ndvi_refinement_recovers_the_decoded_optimum() {
    let program = Program::compile(&ndvi_predicate(Expr::clamp(
        Expr::norm_diff(Expr::band(0), Expr::band(1)),
        -1.,
        1.,
    )))
    .unwrap();
    let mut frame = Frame::new();
    let mut rng = Rng(0x0a5ddf17);
    let (mut optimal, mut naive, mut refined) = (0, 0, 0);
    for i in 0..300 {
        // Reflectance boxes for water, mixed urban surfaces and vegetated blocks.
        // Include all four vertices plus 60 interior independent paired samples.
        let [(nl, nh), (rl, rh)] = match i % 3 {
            0 => [(0.01, 0.05), (0.03, 0.09)],
            1 => [(0.12, 0.5), (0.18, 0.5)],
            _ => [(0.42, 0.56), (0.03, 0.09)],
        };
        let delta = rng.pick(64) as f32 * 0.0001;
        let rows = [(nl + delta, nh + delta), (rl + delta, rh + delta)].map(|(lo, hi)| {
            (0..64)
                .map(|_| lo + (hi - lo) * rng.pick(10000) as f32 / 10000.)
                .collect::<Vec<_>>()
        });
        let [mut nir, mut red] = rows;
        nir[..4].copy_from_slice(&[nl + delta, nl + delta, nh + delta, nh + delta]);
        red[..4].copy_from_slice(&[rl + delta, rh + delta, rl + delta, rh + delta]);
        let bounds = [&nir, &red].map(|v| AbsVal {
            validity: Validity3::AllValid,
            lo: v.iter().copied().fold(f32::INFINITY, f32::min),
            hi: v.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            nan: false,
        });
        let inputs = [&nir, &red].map(|v| RowView::ResampledF32 {
            values: v,
            valid: &[255; 64],
        });
        let out = frame.eval_chunk(&program, &inputs, 0, 64).unwrap();
        let mut vm = [0; 256];
        frame.pack_r32ui(out, 64, &mut vm);
        let invalid = vm
            .chunks_exact(4)
            .all(|v| v == rg_core::r32ui::NODATA.to_le_bytes());
        optimal += usize::from(invalid);
        for (a, count) in [
            (program.eval_interval(&bounds), &mut naive),
            (program.eval_interval_refined(&bounds), &mut refined),
        ] {
            if decide(a) == Prune::Nodata {
                assert!(invalid);
                *count += 1;
            }
        }
    }
    eprintln!("NDVI > 0.6, 300 blocks: naive {naive}/{optimal}, refined {refined}/{optimal}");
    assert_eq!((naive, refined, optimal), (100, 200, 200));
}

#[test]
fn zero_and_nan_never_become_constant_fills() {
    for v in [-0., 0., f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        let p = Program::compile(&Expr::constant(v)).unwrap();
        assert_eq!(decide(p.eval_interval(&[])), Prune::Fetch);
    }
}

#[test]
fn f32_denominator_overflow_never_produces_false_const_fill() {
    // ((L - R) / (L + R)) > 0.25 on alternating Float32 lanes:
    // (2e38, 9e37) -> 1.1e38 / 2.9e38 ≈ 0.379 > 0.25 -> 1.0
    // (3e38, 1e38) -> L + R overflows f32 to +inf -> 2e38 / +inf = 0.0 -> 0.0
    let expr = Expr::cmp_gt(
        Expr::div(
            Expr::sub(Expr::band(0), Expr::band(1)),
            Expr::add(Expr::band(0), Expr::band(1)),
        ),
        Expr::constant(0.25),
    );
    let program = Program::compile(&expr).unwrap();
    let l_vals: Vec<f32> = [2e38f32, 3e38f32].into_iter().cycle().take(16).collect();
    let r_vals: Vec<f32> = [9e37f32, 1e38f32].into_iter().cycle().take(16).collect();
    let l_bytes: Vec<u8> = l_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let r_bytes: Vec<u8> = r_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let inputs = [
        RowView::Raw {
            bytes: &l_bytes,
            sample_type: SampleType::Float32,
            byte_order: ByteOrder::Little,
            samples_per_pixel: 1,
            band_offset: 0,
            nodata: None,
        },
        RowView::Raw {
            bytes: &r_bytes,
            sample_type: SampleType::Float32,
            byte_order: ByteOrder::Little,
            samples_per_pixel: 1,
            band_offset: 0,
            nodata: None,
        },
    ];
    let bounds = [
        AbsVal {
            validity: Validity3::AllValid,
            lo: 2e38,
            hi: 3e38,
            nan: false,
        },
        AbsVal {
            validity: Validity3::AllValid,
            lo: 9e37,
            hi: 1e38,
            nan: false,
        },
    ];

    let mut frame = Frame::new();
    let out = frame.eval_chunk(&program, &inputs, 0, 16).unwrap();
    let mut vm_words = vec![0u8; 16 * 4];
    frame.pack_r32ui(out, 16, &mut vm_words);
    for i in 0..16 {
        let expected = if i % 2 == 0 { 1.0f32 } else { 0.0f32 };
        assert_eq!(frame.f[out].0[i], expected, "lane {i}");
    }

    if let Some(plan) = R32uiPlan::compile(&program) {
        let mut fused_words = vec![0u8; 16 * 4];
        assert_eq!(
            plan.write_row(&inputs, 0, &mut fused_words),
            WriteRowOutcome::Written
        );
        assert_eq!(fused_words, vm_words);
    }

    let refined = program.eval_interval_refined(&bounds);
    assert_ne!(decide(refined), Prune::Const(1.0));
    assert_eq!(decide(refined), Prune::Fetch);
    for i in 0..16 {
        assert!(contains(refined, frame.f[out].0[i], true));
    }
}

#[test]
fn unrepresentable_runtime_nodata_preserves_all_valid_for_integer_blocks() {
    for nd in [0.5, -9999.0, 256.0, f64::NAN, f64::INFINITY] {
        let abs = reconcile_nodata(
            SampleType::Uint8,
            0.0,
            255.0,
            64,
            64,
            0,
            false,
            None,
            Some(nd),
        );
        assert_eq!(abs.validity, Validity3::AllValid, "Uint8 nodata={nd:?}");
    }
    let abs = reconcile_nodata(
        SampleType::Uint8,
        0.0,
        255.0,
        64,
        64,
        0,
        false,
        None,
        Some(128.0),
    );
    assert_eq!(abs.validity, Validity3::Mixed);
}

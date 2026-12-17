use super::*;
use rg_core::r32ui;
use rg_expr::Expr;

pub(super) const FLOATS: [u32; 18] = [
    0,
    0x8000_0000,
    1,
    0x8000_0001,
    0x007f_ffff,
    0x0080_0000,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_1234,
    0xff80_1234,
    0x7f80_0001,
    (-9999.0f32).to_bits(),
    1.0f32.to_bits(),
    1200.0f32.to_bits(),
    1201.0f32.to_bits(),
    f32::MAX.to_bits(),
    f32::MIN.to_bits(),
    16_777_216f32.to_bits(),
];

fn scalar_word(value: f32, valid: bool) -> [u8; 4] {
    let word = if valid {
        r32ui::encode(value)
    } else {
        r32ui::NODATA
    };
    word.to_le_bytes()
}

// Interpret the source expression one sample at a time. Option carries VM validity,
// including Some(NaN). Apply the port's finiteness rule only at the very end.
fn reference(expr: &Expr, inputs: &[RowView<'_>], x: usize) -> Option<f32> {
    use Op::*;
    let eval = |e: &Expr| reference(e, inputs, x);
    Some(match &expr.0 {
        Band {
            input_idx,
            scale,
            add_offset,
        } => {
            let raw = match inputs[*input_idx as usize] {
                RowView::Invalid => return None,
                RowView::ResampledF32 { values, valid } => {
                    if valid[x] == 0 {
                        return None;
                    }
                    values[x]
                }
                RowView::Raw {
                    bytes,
                    sample_type,
                    byte_order: ByteOrder::Little,
                    samples_per_pixel: 1,
                    band_offset: 0,
                    nodata,
                } => {
                    let raw = match sample_type {
                        SampleType::Uint8 => f32::from(bytes[x]),
                        SampleType::Uint16 => f32::from(u16::from_le_bytes(
                            bytes[2 * x..2 * x + 2].try_into().unwrap(),
                        )),
                        SampleType::Float32 => {
                            f32::from_le_bytes(bytes[4 * x..4 * x + 4].try_into().unwrap())
                        }
                        _ => panic!("unsupported fixture type"),
                    };
                    if nodata.is_some_and(|nd| nd == f64::from(raw) || nd.is_nan() && raw.is_nan())
                    {
                        return None;
                    }
                    raw
                }
                _ => panic!("unsupported fixture layout"),
            };
            // Like the VM loader, an identity band is a pure copy, so -0.0 survives.
            let (scale, add_offset) = (scale.get(), add_offset.get());
            if scale == 1. && add_offset == 0. {
                raw
            } else {
                (raw + add_offset) * scale
            }
        }
        Const(v) => v.get(),
        Add(a, b) => eval(a)? + eval(b)?,
        Sub(a, b) => eval(a)? - eval(b)?,
        Mul(a, b) => eval(a)? * eval(b)?,
        Div(a, b) => {
            let den = eval(b)?;
            if den == 0. {
                return None;
            }
            eval(a)? / den
        }
        Abs(a) => eval(a)?.abs(),
        Sqrt(a) => {
            let v = eval(a)?;
            if v < 0. {
                return None;
            }
            v.sqrt()
        }
        Log10(a) => {
            let v = eval(a)?;
            if v <= 0. {
                return None;
            }
            v.log10()
        }
        Clamp { x, lo, hi } => {
            let v = eval(x)?;
            let (lo, hi) = (lo.get(), hi.get());
            if v < lo {
                lo
            } else if v > hi {
                hi
            } else {
                v
            }
        }
        CmpGt(a, b) => f32::from(eval(a)? > eval(b)?),
        CmpLt(a, b) => f32::from(eval(a)? < eval(b)?),
        Select {
            cond,
            then_v,
            else_v,
        } => {
            if eval(cond)? != 0. {
                eval(then_v)?
            } else {
                eval(else_v)?
            }
        }
        Coalesce(a, b) => eval(a).or_else(|| eval(b))?,
        IsValid(a) => f32::from(eval(a).is_some()),
    })
}

fn check_row(expr: &Expr, inputs: &[RowView<'_>]) {
    let program = Program::compile(expr).unwrap();
    let plan = R32uiPlan::compile(&program);
    let mut frame = Frame::new();
    let reference: Vec<u8> = (1..=257)
        .flat_map(|x| {
            let v = reference(expr, inputs, x);
            scalar_word(v.unwrap_or(0.), v.is_some())
        })
        .collect();
    for len in 1..=257 {
        let start = 1 + len % 16;
        let end = start + 4 * len;
        let mut expected = vec![0xa5; end + 16];
        expected[start..end].copy_from_slice(&reference[..4 * len]);
        let mut got = vec![0xa5; expected.len()];
        for (chunk, dst) in got[start..end].chunks_mut(4 * LANES).enumerate() {
            let n = dst.len() / 4;
            let r = frame
                .eval_chunk(&program, inputs, 1 + chunk * LANES, n)
                .unwrap();
            frame.pack_r32ui(r, n, dst);
        }
        assert_eq!(got, expected, "VM len={len} {expr:?}");
        if let Some(p) = &plan {
            got[start..end].fill(0x5a);
            assert_eq!(
                p.write_row(inputs, 1, &mut got[start..end]),
                WriteRowOutcome::Written
            );
            assert_eq!(got, expected, "fused len={len} {expr:?}");
        }
    }
}

fn raw(bytes: &[u8], sample_type: SampleType, nodata: Option<f64>) -> RowView<'_> {
    RowView::Raw {
        bytes,
        sample_type,
        byte_order: ByteOrder::Little,
        samples_per_pixel: 1,
        band_offset: 0,
        nodata,
    }
}

#[test]
fn plans_match_register_dataflow_and_decline_unsupported_rows_before_writing() {
    let red = Expr::band(0);
    let nir = Expr::band(1);
    let ndvi = Expr::norm_diff(nir.clone(), red.clone());
    for expr in [
        red.clone(),
        Expr::clamp(red.clone(), -1., 1.),
        ndvi.clone(),
        Expr::clamp(ndvi.clone(), -1., 1.),
    ] {
        assert!(R32uiPlan::compile(&Program::compile(&expr).unwrap()).is_some());
    }
    let program = Program::compile(&ndvi).unwrap();
    // Destroy a live add operand: the subtraction overwrites it and the division
    // follows its result there. An opcode-only matcher would fuse this program.
    let mut insns = program.insns().to_vec();
    let Op::Sub(_, b) = insns[2].op else {
        panic!("expected the difference: {insns:?}");
    };
    let Op::Div(_, sum) = insns[4].op else {
        panic!("expected the ratio: {insns:?}");
    };
    insns[2].dst = b;
    insns[4].op = Op::Div(b, sum);
    let program = Program::new(insns, program.output_reg(), program.num_regs(), 2).unwrap();
    assert!(R32uiPlan::compile(&program).is_none());
    assert!(R32uiPlan::compile(&Program::compile(&Expr::add(red, nir)).unwrap()).is_some());

    // Sum first, then subtraction overwrites a source, the division overwrites
    // its numerator, and an unrelated instruction follows the output.
    let load = |dst, input_idx| Insn {
        dst,
        op: Op::Band {
            input_idx,
            scale: F32Bits::new(1.),
            add_offset: F32Bits::new(0.),
        },
    };
    let insns = vec![
        load(4, 1),
        load(2, 0),
        Insn {
            dst: 1,
            op: Op::Add(2, 4),
        },
        Insn {
            dst: 4,
            op: Op::Sub(4, 2),
        },
        Insn {
            dst: 4,
            op: Op::Div(4, 1),
        },
        Insn {
            dst: 2,
            op: Op::Abs(2),
        },
    ];
    let reordered = Program::new(insns, 4, 5, 2).unwrap();
    let plan = R32uiPlan::compile(&reordered).unwrap();
    let mut pair = [0; 4];
    assert_eq!(
        plan.write_row(
            &[
                raw(&[3], SampleType::Uint8, None),
                raw(&[7], SampleType::Uint8, None)
            ],
            0,
            &mut pair
        ),
        WriteRowOutcome::Written
    );
    assert_eq!(pair, scalar_word(0.4, true));

    let mut out = [0xac; 4];
    let program = Program::compile(&ndvi).unwrap();
    let plan = R32uiPlan::compile(&program).unwrap();
    let good = raw(&[0, 1], SampleType::Uint16, None);
    for bad in [
        raw(&[], SampleType::Uint16, None),
        raw(&[0; 8], SampleType::Float64, None),
    ] {
        assert_eq!(
            plan.write_row(&[good, bad], 0, &mut out),
            WriteRowOutcome::FallbackToVm
        );
        assert_eq!(out, [0xac; 4]);
    }
}

#[test]
fn f32_rows_match_reference_for_all_tails() {
    let mut bytes = vec![0xfe];
    for &bits in FLOATS.iter().cycle().take(258) {
        bytes.extend(bits.to_le_bytes());
    }
    for nd in [
        None,
        Some(f64::NAN),
        Some(-9999.),
        Some(-0.),
        Some(f64::INFINITY),
        Some(16_777_217.),
        Some(1e-300),
    ] {
        let input = [raw(&bytes[1..], SampleType::Float32, nd)];
        for expr in [
            Expr::band(0),
            Expr::clamp(Expr::band(0), 0., 1200.),
            Expr::band_scaled(0, -1.5, -0.),
            Expr::clamp(Expr::band(0), 1., -1.),
            Expr::clamp(Expr::band(0), -1., 1.),
            Expr::clamp(Expr::band(0), -2., -1.),
            Expr::clamp(Expr::band(0), -0., 0.),
            Expr::clamp(Expr::band(0), -1., -0.),
            Expr::clamp(Expr::band(0), f32::NEG_INFINITY, f32::INFINITY),
            Expr::clamp(Expr::band(0), f32::NAN, -0.),
            Expr::clamp(Expr::band(0), 0., f32::NAN),
            Expr::clamp(Expr::band_scaled(0, 1., -0.), -0., 0.),
            Expr::is_valid(Expr::band(0)),
            Expr::coalesce(Expr::log10(Expr::band(0)), Expr::constant(-0.)),
            Expr::cmp_lt(Expr::band(0), Expr::constant(3.)),
        ] {
            check_row(&expr, &input);
        }
    }
}

#[test]
fn ndvi_and_multiband_dags_match_reference_for_all_tails() {
    let red = Expr::band_scaled(0, 0.25, -1000.);
    let nir = Expr::band_scaled(1, 0.25, -1000.);
    let ndvi = Expr::norm_diff(nir.clone(), red.clone());
    let linear = Expr::add(Expr::mul(red.clone(), Expr::constant(6.)), nir.clone());
    let evi = Expr::div(
        Expr::mul(Expr::constant(2.5), Expr::sub(nir.clone(), red.clone())),
        Expr::add(linear.clone(), Expr::constant(1.)),
    );
    assert!(R32uiPlan::compile(&Program::compile(&evi).unwrap()).is_some());
    let repaired = Expr::coalesce(Expr::sqrt(ndvi.clone()), Expr::abs(red.clone()));
    let select = Expr::where_gt(nir, Expr::constant(0.5), repaired, Expr::constant(-0.));
    let r: Vec<_> = [0u16, 1000, 900, 1000, 1100, 1, 65535]
        .into_iter()
        .cycle()
        .take(258)
        .flat_map(u16::to_le_bytes)
        .collect();
    let n: Vec<_> = [1100u16, 1000, 1100, 1001, 0, 65535, 1]
        .into_iter()
        .cycle()
        .take(258)
        .flat_map(u16::to_le_bytes)
        .collect();
    for nd in [
        None,
        Some(0.),
        Some(65535.),
        Some(1000.000001),
        Some(-1.),
        Some(f64::NAN),
    ] {
        let inputs = [
            raw(&r, SampleType::Uint16, nd),
            raw(&n, SampleType::Uint16, Some(0.)),
        ];
        for expr in [
            &ndvi,
            &Expr::norm_diff(
                Expr::band_scaled(1, 1., -1000.),
                Expr::band_scaled(0, 1., -1000.),
            ),
            &Expr::clamp(ndvi.clone(), -1., 1.),
            &Expr::clamp(
                Expr::norm_diff(
                    Expr::band_scaled(1, -0.5, 90.),
                    Expr::band_scaled(0, 2., -1000.),
                ),
                f32::NAN,
                -0.,
            ),
            &Expr::clamp(ndvi.clone(), 1., -1.),
            &select,
            &linear,
            &evi,
            &Expr::clamp(evi.clone(), -1., 1.),
        ] {
            check_row(expr, &inputs);
        }
    }
    let u8s: Vec<_> = (0..=255u8).cycle().take(258).collect();
    let floats: Vec<_> = FLOATS
        .iter()
        .copied()
        .cycle()
        .take(258)
        .map(f32::from_bits)
        .collect();
    let valid: Vec<_> = [0, 1, 0x80, 0xff].into_iter().cycle().take(258).collect();
    let a = Expr::band(0);
    let b = Expr::band_scaled(1, -1., -0.);
    let ratio = Expr::div(a.clone(), b.clone());
    let expr = Expr::select(
        Expr::is_valid(ratio.clone()),
        Expr::add(Expr::mul(ratio, a.clone()), b.clone()),
        Expr::coalesce(b, Expr::constant(17.)),
    );
    for input0 in [
        raw(&u8s, SampleType::Uint8, Some(255.)),
        raw(&u8s, SampleType::Uint8, Some(0.25)),
        RowView::Invalid,
    ] {
        check_row(
            &expr,
            &[
                input0,
                RowView::ResampledF32 {
                    values: &floats,
                    valid: &valid,
                },
            ],
        );
    }
    check_row(&ndvi, &[RowView::Invalid, RowView::Invalid]);
}

#[test]
fn clamped_u16_ndvi_matches_scalar_at_calibration_extremes() {
    // Includes nonzero/zero, zero/zero, nodata, and a non-vector-width tail.
    let band = |samples: [u16; 5]| -> Vec<u8> {
        samples
            .into_iter()
            .cycle()
            .take(258)
            .flat_map(u16::to_le_bytes)
            .collect()
    };
    let left = band([999, 1000, 0, 1001, 65535]);
    let right = band([1001, 1000, 2000, 0, 65535]);
    let rows = [
        raw(&left, SampleType::Uint16, Some(0.)),
        raw(&right, SampleType::Uint16, None),
    ];
    for (scale, l, r) in [
        (1., -1000., -1000.),
        (1., -999.75, -1000.25),
        (0.0001, -1000., -1000.),
        (1., f32::MAX, -f32::MAX / 2.),
        (1., f32::INFINITY, f32::INFINITY),
    ] {
        let ndvi = Expr::norm_diff(
            Expr::band_scaled(0, scale, l),
            Expr::band_scaled(1, scale, r),
        );
        check_row(&Expr::clamp(ndvi, -1., 1.), &rows);
    }
}

#[test]
fn fused_sources_and_formulas_match_the_scalar_oracle() {
    let x = Expr::band_scaled(0, -0.5, -0.);
    let y = Expr::band_scaled(1, 0.75, -1.);
    let linear = Expr::add(
        Expr::add(
            Expr::mul(Expr::constant(-2.), x.clone()),
            Expr::mul(y.clone(), Expr::constant(0.125)),
        ),
        Expr::constant(3.),
    );
    let difference = Expr::norm_diff(x.clone(), y.clone());
    let affine = Expr::add(
        Expr::mul(x.clone(), Expr::constant(-0.)),
        Expr::constant(-0.),
    );
    let u8s: Vec<_> = (0..=255u8).cycle().take(258).collect();
    let u16s: Vec<_> = (0..258u16).flat_map(u16::to_le_bytes).collect();
    let floats: Vec<_> = FLOATS
        .iter()
        .copied()
        .cycle()
        .take(258)
        .map(f32::from_bits)
        .collect();
    let bytes: Vec<_> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
    let masks: Vec<_> = [0, 1, 128, 255].into_iter().cycle().take(258).collect();
    let rows = [
        raw(&u8s, SampleType::Uint8, Some(17.)),
        raw(&u16s, SampleType::Uint16, Some(0.)),
        raw(&bytes, SampleType::Float32, Some(f64::NAN)),
        RowView::ResampledF32 {
            values: &floats,
            valid: &masks,
        },
    ];
    for expr in [Expr::band(0), x, affine, linear, difference] {
        for expr in [expr.clone(), Expr::clamp(expr, -0., 15.)] {
            let program = Program::compile(&expr).unwrap();
            assert!(R32uiPlan::compile(&program).is_some());
            for left in rows {
                if program.num_inputs() == 1 {
                    check_row(&expr, &[left]);
                } else {
                    for right in rows {
                        check_row(&expr, &[left, right]);
                    }
                }
            }
        }
    }
}

#[test]
fn standalone_pack_all_lengths_and_alignments() {
    let mut frame = Frame::new();
    for i in 0..LANES {
        frame.f[0].0[i] = f32::from_bits(FLOATS[i % FLOATS.len()]);
        frame.m[0].0[i] = [0, 1, 0xfe, 0x80, 0xff][i % 5];
    }
    for s in [Summary::AllValid, Summary::NoneValid, Summary::Mixed] {
        frame.s[0] = s;
        for len in 1..=257 {
            let start = 1 + len % 16;
            let mut expected = vec![0xdb; start + len * 4 + 16];
            for i in 0..len {
                let j = i % LANES;
                let valid = s == Summary::AllValid || s == Summary::Mixed && frame.m[0].0[j] != 0;
                let off = start + i * 4;
                expected[off..off + 4].copy_from_slice(&scalar_word(frame.f[0].0[j], valid));
            }
            let mut got = vec![0xdb; expected.len()];
            for (i, chunk) in got[start..start + len * 4]
                .chunks_mut(LANES * 4)
                .enumerate()
            {
                frame.pack_r32ui(0, (len - i * LANES).min(LANES), chunk);
            }
            assert_eq!(got, expected, "len={len} summary={s:?}");
        }
    }
}

#[test]
fn fallback_clamp_and_div_match_scalar_with_aliased_registers() {
    for d in 0..=2 {
        for (lo, hi) in [(0., 1200.), (-0., 0.), (1., -1.), (f32::NAN, 0.)] {
            let mut frame = Frame::new();
            for i in 0..LANES {
                frame.f[0].0[i] = f32::from_bits(FLOATS[i % FLOATS.len()]);
            }
            let original = frame.f[0].0;
            quad::frame_clamp(&mut frame, d, 0, lo, hi, LANES);
            for (i, v) in original.into_iter().enumerate() {
                let expected = if v < lo {
                    lo
                } else if v > hi {
                    hi
                } else {
                    v
                };
                assert_eq!(frame.f[d].0[i].to_bits(), expected.to_bits());
            }
        }
        for len in 1..=LANES {
            let mut frame = Frame::new();
            for i in 0..len {
                frame.f[0].0[i] = (i as f32) - 17.;
                frame.f[1].0[i] = f32::from_bits(FLOATS[i % FLOATS.len()]);
                frame.m[0].0[i] = if i % 3 == 0 { 0 } else { 255 };
            }
            frame.s[0] = Summary::Mixed;
            // AllValid denominators can have stale mask bytes.
            frame.m[1].0.fill(0);
            quad::frame_div(&mut frame, d, 0, 1, len);
            let mut count = 0;
            for i in 0..len {
                let y = f32::from_bits(FLOATS[i % FLOATS.len()]);
                let expected = if y != 0. { (i as f32 - 17.) / y } else { 0. };
                let got = frame.f[d].0[i];
                if expected.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), expected.to_bits());
                }
                let valid = i % 3 != 0 && y != 0.;
                assert_eq!(frame.m[d].0[i] != 0, valid);
                count += usize::from(valid);
            }
            assert_eq!(frame.s[d], summary_from_counts(count, len));
        }
    }
}

#[test]
fn fast_path_is_taken_for_exactly_the_linear_forms() {
    let (x, y) = (Expr::band_scaled(0, 0.5, -3.), Expr::band_scaled(1, 2., 1.));
    let k = Expr::constant;
    let sum = Expr::add(Expr::mul(x.clone(), k(3.)), Expr::mul(k(-2.), y.clone()));
    let hits = [
        Expr::band(0),
        x.clone(),
        Expr::mul(x.clone(), k(4.)),
        Expr::add(x.clone(), k(1.)),
        Expr::add(k(1.), x.clone()),
        Expr::add(x.clone(), y.clone()),
        Expr::add(y.clone(), x.clone()),
        sum.clone(),
        Expr::add(sum.clone(), k(5.)),
        Expr::clamp(sum.clone(), 0., 10.),
        Expr::norm_diff(x.clone(), y.clone()),
        Expr::norm_diff(y.clone(), x.clone()),
        Expr::clamp(Expr::norm_diff(x.clone(), y.clone()), -1., 1.),
        Expr::div(
            Expr::mul(k(2.5), Expr::sub(y.clone(), x.clone())),
            Expr::add(Expr::add(x.clone(), Expr::mul(y.clone(), k(6.))), k(1.)),
        ),
    ];
    let misses = [
        k(1.),
        Expr::abs(x.clone()),
        Expr::sqrt(x.clone()),
        Expr::mul(x.clone(), y.clone()),
        Expr::sub(x.clone(), y.clone()),
        Expr::add(sum.clone(), x.clone()),
        Expr::add(Expr::add(x.clone(), y.clone()), Expr::band(2)),
        Expr::div(x.clone(), y.clone()),
        Expr::div(x.clone(), Expr::add(x.clone(), y.clone())),
        Expr::div(
            Expr::sub(x.clone(), y.clone()),
            Expr::mul(x.clone(), y.clone()),
        ),
        Expr::div(
            Expr::sub(x.clone(), y.clone()),
            Expr::add(x.clone(), Expr::band(2)),
        ),
        Expr::div(Expr::sub(x.clone(), y.clone()), x.clone()),
        Expr::clamp(Expr::abs(x.clone()), 0., 1.),
        Expr::clamp(Expr::clamp(x.clone(), 0., 1.), 0., 1.),
        Expr::is_valid(x.clone()),
        Expr::coalesce(x.clone(), y.clone()),
    ];
    for (hit, exprs) in [(true, &hits[..]), (false, &misses[..])] {
        for expr in exprs {
            let program = Program::compile(expr).unwrap();
            assert_eq!(program.linear_form().is_some(), hit, "{expr:?}");
            assert_eq!(R32uiPlan::compile(&program).is_some(), hit, "{expr:?}");
        }
    }
}

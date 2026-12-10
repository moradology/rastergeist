use ValidityFact::{AllValid, Mixed, NoneValid};
use rg_expr::gpu::{BandInterval, Facts, Interval, ValidityFact, analyze, compile_multi};
use rg_expr::{Expr, Program};

fn band(lo: f32, hi: f32, validity: ValidityFact, may_nan: bool) -> BandInterval {
    BandInterval {
        interval: Interval { lo, hi },
        validity,
        may_nan,
    }
}

fn result(e: Expr, inputs: &[BandInterval]) -> Facts {
    analyze(&Program::compile(&e).unwrap(), inputs).outputs[0]
}

#[test]
fn div_and_unary_domains_distinguish_valid_nan_from_invalid_zero() {
    let b = Expr::band;
    let finite = band(2., 4., AllValid, false);
    let quotient = |den| result(Expr::div(b(0), b(1)), &[finite, den]);
    let safe = quotient(band(2., 4., AllValid, false));
    assert_eq!(
        safe,
        Facts {
            interval: Interval { lo: 0.5, hi: 2. },
            validity: AllValid,
            finite: true,
            may_nan: false
        }
    );
    assert_eq!(quotient(band(-0., 0., AllValid, false)).validity, NoneValid);
    let maybe = quotient(band(-0., 0., AllValid, true));
    assert_eq!(maybe.validity, Mixed);
    assert!(maybe.may_nan && !maybe.finite);
    let cross = quotient(band(-1., 1., AllValid, false));
    assert_eq!(cross.interval, Interval::ALL);
    assert_eq!(cross.validity, Mixed);
    assert!(!cross.finite && !cross.may_nan);
    for unary in [Expr::sqrt, Expr::log10] {
        assert_eq!(
            result(unary(b(0)), &[band(-2., -1., AllValid, false)]).validity,
            NoneValid
        );
        let partial = result(unary(b(0)), &[band(-2., -1., AllValid, true)]);
        assert_eq!(partial.validity, Mixed);
        assert!(partial.may_nan && !partial.finite);
    }
    assert_eq!(
        result(Expr::sqrt(b(0)), &[band(-0., 0., AllValid, false)]).validity,
        AllValid
    );
    assert_eq!(
        result(Expr::log10(b(0)), &[band(-0., 0., AllValid, false)]).validity,
        NoneValid
    );
}

#[test]
fn calibrate_clamp_select_and_coalesce_produce_usable_facts() {
    let b = Expr::band;
    let raw = band(-1., 4., AllValid, false);
    let scaled = result(Expr::band_scaled(0, -2., 1.), &[raw]);
    assert_eq!(scaled.interval, Interval { lo: -10., hi: 0. });
    assert!(scaled.finite);
    let inf = band(f32::NEG_INFINITY, f32::INFINITY, AllValid, false);
    let clamped = result(Expr::clamp(b(0), 4., -1.), &[inf]);
    assert_eq!(clamped.interval, Interval { lo: -1., hi: 4. });
    assert!(clamped.finite);
    let low = result(Expr::clamp(b(0), 4., -1.), &[band(0., 3., AllValid, false)]);
    assert_eq!(low.interval, Interval { lo: 4., hi: 4. });
    let product = result(Expr::mul(b(0), Expr::constant(0.)), &[inf]);
    assert!(product.may_nan && !product.finite);
    assert_eq!(product.interval, Interval { lo: 0., hi: 0. });
    let invalid = band(0., 1., NoneValid, false);
    let choose = |c| result(Expr::select(b(0), b(1), b(2)), &[c, raw, invalid]);
    assert_eq!(choose(band(0., 0., AllValid, false)).validity, NoneValid);
    assert_eq!(choose(band(0., 0., AllValid, true)).validity, Mixed);
    let nan_only = BandInterval {
        interval: Interval::EMPTY,
        may_nan: true,
        validity: AllValid,
    };
    assert_eq!(choose(nan_only).validity, AllValid);
    assert_eq!(choose(invalid).validity, NoneValid);
    let e = Expr::coalesce(b(0), b(1));
    assert_eq!(result(e.clone(), &[invalid, raw]).interval, raw.interval);
    assert_eq!(
        result(e, &[band(-5., -4., Mixed, true), raw]).validity,
        AllValid
    );
    assert_eq!(
        result(Expr::is_valid(b(0)), &[invalid]),
        Facts {
            interval: Interval { lo: 0., hi: 0. },
            validity: AllValid,
            finite: true,
            may_nan: false
        }
    );
    let rgb = compile_multi(&[b(0), b(1), Expr::is_valid(b(0))]).unwrap();
    let analysis = analyze(&rgb[0], &[invalid, raw]);
    assert_eq!(
        analysis
            .outputs
            .iter()
            .map(|f| f.validity)
            .collect::<Vec<_>>(),
        [NoneValid, AllValid, AllValid]
    );
    assert_eq!(analysis.outputs[1].interval, raw.interval);
}

#[test]
fn overflow_and_unknown_band_stats_cannot_certify_opacity() {
    let multiply = Expr::mul(Expr::band(0), Expr::constant(2.));
    let overflow = result(multiply, &[band(f32::MAX, f32::MAX, AllValid, false)]);
    assert_eq!(overflow.validity, AllValid);
    assert!(!overflow.finite);
    assert_eq!(
        overflow.interval,
        Interval {
            lo: f32::INFINITY,
            hi: f32::INFINITY
        }
    );
    let missing = result(Expr::band(0), &[]);
    assert_eq!(missing.validity, Mixed);
    assert!(missing.may_nan && !missing.finite);
}

#[test]
fn specialization_facts_follow_definitions_across_register_reuse() {
    use rg_expr::{F32Bits, Insn, Op};
    let f = F32Bits::new;
    let code = [
        Op::Band {
            input_idx: 0,
            scale: f(1.),
            add_offset: f(-0.),
        },
        Op::Mul(0, 0),
        Op::Add(0, 0),
        Op::Mul(0, 0),
        Op::Div(0, 0),
        Op::Clamp {
            x: 0,
            lo: f(f32::NAN),
            hi: f(1.),
        },
    ]
    .map(|op| Insn { dst: 0, op });
    let p = Program::new(code.to_vec(), 0, 1, 1).unwrap();
    let facts = analyze(&p, &[band(1., 2., AllValid, false)]).instructions;
    assert!(facts[0].identity_band);
    assert!(facts[1].round_barrier);
    assert!(!facts[3].round_barrier);
    assert!(facts[4].den_nonzero);
    assert!(!analyze(&p, &[band(-1., 2., AllValid, false)]).instructions[4].den_nonzero);
    assert!(facts[5].imm_nan);
}

#[test]
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
fn log10_encloses_native_wasm_and_glsl_results_at_both_endpoints() {
    let log = || Expr::log10(Expr::band(0));
    for (x, native_bits, alternate_bits) in [
        (f32::from_bits(0x3f28587f), 0xbe3a6829, 0xbe3a682a),
        (52.0, 0x3fdba5ff, 0x3fdba601),
    ] {
        for (lo, hi) in [(x, x), (x, x.next_up()), (x.next_down(), x)] {
            let bands = [band(lo, hi, AllValid, false)];
            let bounds = result(log(), &bands).interval;
            assert!(bounds.contains(f32::from_bits(native_bits)));
            assert!(bounds.contains(f32::from_bits(alternate_bits)));
            assert!(bounds.contains(x.log2() * std::f32::consts::LOG10_2));
            let lower = (0..4).fold(lo.log10(), |v, _| v.next_down());
            let upper = (0..4).fold(hi.log10(), |v, _| v.next_up());
            assert!(bounds.lo <= lower && bounds.hi >= upper);
            assert!(bounds.hi - bounds.lo < 0.00001);
            let den = Expr::sub(log(), Expr::constant(f32::from_bits(native_bits)));
            let valid = Expr::is_valid(Expr::div(Expr::constant(1.), den));
            assert_eq!(result(valid, &bands).interval, Interval { lo: 0., hi: 1. });
        }
    }
}

#[test]
fn calibrated_band_rounds_before_add_or_subtract() {
    use rg_expr::gpu::{GPU_FACTS_SHIFT, encode_gpu_with_bands, fact_bits};
    use rg_expr::gpu_ref::{Lane, eval_lane};
    let raw = 1. + f32::EPSILON;
    let scale = 1. - f32::EPSILON;
    assert_eq!(raw.mul_add(scale, -1.), -f32::EPSILON * f32::EPSILON);
    let bands = [band(raw, raw, AllValid, false)];
    for (s, offset) in [(scale, 0.), (1., 3.), (1., 0.)] {
        let calibrated = || Expr::band_scaled(0, s, offset);
        for expr in [
            Expr::sub(calibrated(), Expr::constant(1.)),
            Expr::add(Expr::constant(-1.), calibrated()),
        ] {
            let p = Program::compile(&expr).unwrap();
            let encoded = encode_gpu_with_bands(&p, &bands).unwrap();
            let pc = p
                .insns()
                .iter()
                .position(|i| matches!(i.op, rg_expr::Op::Band { .. }))
                .unwrap();
            let flags =
                (encoded.words()[rg_expr::gpu::GPU_HEADER_WORDS + pc] >> GPU_FACTS_SHIFT) as u8;
            assert_eq!(
                flags & fact_bits::ROUND_BARRIER != 0,
                s != 1. || offset != 0.
            );
            let output = eval_lane(&encoded, &[Lane::new(raw, true)]).next().unwrap();
            assert!(output.valid);
            assert_eq!(output.value(), ((raw + offset) * s) - 1.);
            if s == scale {
                assert_eq!(output.value().to_bits(), 0);
            }
        }
    }
}

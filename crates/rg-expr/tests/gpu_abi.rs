use rg_expr::gpu::{GPU_MAX_INSNS, compile_multi, decode_gpu, encode_gpu, gpu_shape};
use rg_expr::gpu_ref::{Lane, eval_lane};
use rg_expr::{CompileError, Dag, Expr, F32Bits, Insn, MAX_REGS, Op, Program};

fn insn(dst: u8, op: Op<u8>) -> Insn {
    Insn { dst, op }
}
fn bits(x: f32) -> F32Bits {
    F32Bits::new(x)
}

#[test]
fn golden_ubo_and_rejection() {
    let words: Vec<_> = include_str!("data/gpu-abi.hex")
        .split_whitespace()
        .map(|s| u32::from_str_radix(s, 16).unwrap())
        .collect();
    let p = decode_gpu(&words).unwrap();
    assert_eq!(p.outputs(), [0, 1, 2]);
    assert_eq!((p.num_regs(), p.num_inputs()), (3, 256));
    assert_eq!(
        p.insns(),
        [
            insn(
                0,
                Op::Band {
                    input_idx: 255,
                    scale: bits(1.),
                    add_offset: bits(-0.)
                }
            ),
            insn(1, Op::Const(bits(f32::from_bits(0x7fc01234)))),
            insn(
                2,
                Op::Clamp {
                    x: 1,
                    lo: bits(2.),
                    hi: bits(-1.)
                }
            ),
            insn(
                2,
                Op::Select {
                    cond: 0,
                    then_v: 1,
                    else_v: 2
                }
            ),
        ]
    );
    assert_eq!(encode_gpu(&p).unwrap().words(), words);
    for len in 0..words.len() {
        assert!(decode_gpu(&words[..len]).is_err());
    }
    for (i, bad) in [
        (0, 257),
        (1, 0x02ff00),
        (1, 0xffffff),
        (1, 0x01000000),
        (2, 2),
        (3, 0xff000003),
        (3, 0x10011),
        (4, 15),
        (4, 1 << 31),
        (5, 0x1001),
        (6, 0xf209),
        (8, 256),
        (15, 1),
    ] {
        let mut bytes = words.clone();
        bytes[i] = bad;
        assert!(decode_gpu(&bytes).is_err(), "accepted [{i}] = {bad:x}");
    }
    // The host runs the same mutations through its header/instruction decoders.
    for row in include_str!("data/gpu-reserved.hex").lines() {
        let (index, mask) = row.split_once(' ').unwrap();
        let mut bad = words.clone();
        bad[index.parse::<usize>().unwrap()] |= u32::from_str_radix(mask, 16).unwrap();
        assert!(decode_gpu(&bad).is_err(), "accepted reserved bits: {row}");
    }
    let mut longer = words;
    longer.extend([0; 4]);
    assert!(decode_gpu(&longer).is_err());
}

#[test]
fn shape_ignores_all_parameter_bits() {
    fn program(slot: u8, x: f32, swap: bool) -> Program {
        Program::new(
            vec![
                insn(
                    0,
                    Op::Band {
                        input_idx: slot,
                        scale: bits(x),
                        add_offset: bits(-x),
                    },
                ),
                insn(1, Op::Const(bits(x))),
                insn(
                    2,
                    if swap {
                        Op::CmpGt(1, 0)
                    } else {
                        Op::CmpGt(0, 1)
                    },
                ),
                insn(
                    2,
                    Op::Clamp {
                        x: 2,
                        lo: bits(-x),
                        hi: bits(x),
                    },
                ),
            ],
            2,
            3,
            u16::from(slot) + 1,
        )
        .unwrap()
    }
    let orig = program(0, 0., false);
    let shape = gpu_shape(&orig);
    for slider in 1..=120 {
        let p = program(slider, f32::from(slider) / 120., false);
        assert_eq!(gpu_shape(&p), shape);
        assert_ne!(encode_gpu(&p).unwrap(), encode_gpu(&orig).unwrap());
    }
    assert_eq!(gpu_shape(&program(255, f32::NAN, false)), shape);
    assert_ne!(gpu_shape(&program(0, 0., true)), shape);
}

#[test]
fn instruction_budget_and_padding() {
    let p = |n| {
        Program::new(
            vec![
                insn(
                    0,
                    Op::Band {
                        input_idx: 0,
                        scale: bits(1.),
                        add_offset: bits(0.)
                    }
                );
                n
            ],
            0,
            1,
            1,
        )
        .unwrap()
    };
    let full = p(GPU_MAX_INSNS);
    let encoded = encode_gpu(&full).unwrap();
    assert_eq!(encoded.words().len() * 4, 4112);
    assert_eq!(decode_gpu(encoded.words()).unwrap(), full);
    assert!(encode_gpu(&p(GPU_MAX_INSNS + 1)).is_err());
    let mut words = encode_gpu(&p(1)).unwrap().words().to_vec();
    words[5] = 1;
    assert!(decode_gpu(&words).is_err());
}

#[test]
fn shared_rgb_roots_and_overflow_segments() {
    let common = Expr::sub(Expr::band(0), Expr::band(1));
    let channels = [
        common.clone(),
        Expr::mul(common.clone(), Expr::constant(2.)),
        common,
    ];
    let segments = compile_multi(&channels).unwrap();
    assert_eq!(segments.len(), 1);
    let rgb = &segments[0];
    assert_eq!(rgb.insns().len(), 5);
    assert_eq!(rgb.outputs()[0], rgb.outputs()[2]);
    let code = encode_gpu(rgb).unwrap();
    assert_eq!(&decode_gpu(code.words()).unwrap(), rgb);
    let inputs = [Lane::new(8., true), Lane::new(3., true)];
    assert_eq!(
        eval_lane(&code, &inputs)
            .map(|l| l.value())
            .collect::<Vec<_>>(),
        [5., 10., 5.]
    );
    assert!(compile_multi(&channels[..0]).is_err());
    assert!(compile_multi(&channels[..2]).is_err());
    assert_eq!(
        compile_multi(&channels[..1]).unwrap(),
        [Program::compile(&channels[0]).unwrap()]
    );
    // Every leaf of the first sum stays live for the second, reversed sum.
    let sum = |xs: Vec<u8>| xs.into_iter().map(Expr::band).reduce(Expr::add).unwrap();
    let heavy = Expr::sub(sum((0..15).collect()), sum((0..15).rev().collect()));
    assert_eq!(
        usize::from(Program::compile(&heavy).unwrap().num_regs()),
        MAX_REGS
    );
    let channels = [Expr::band(15), Expr::band(16), heavy];
    let mut dag = Dag::new();
    let roots = channels.each_ref().map(|e| e.lower(&mut dag));
    assert!(matches!(
        dag.compile_multi(&roots),
        Err(CompileError::RegisterOverflow)
    ));
    let segments = compile_multi(&channels).unwrap();
    assert_eq!(segments.len(), 3);
    for (p, e) in segments.iter().zip(channels) {
        assert_eq!(p, &Program::compile(&e).unwrap());
        assert_eq!(decode_gpu(encode_gpu(p).unwrap().words()).unwrap(), *p);
    }
}

#[test]
fn ten_thousand_ir_streams_round_trip_through_gpu_words() {
    let mut state = 0xc984bf11u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..10_000 {
        let n = (3 + next() % 62) as u16;
        let mut bytes = n.to_le_bytes().to_vec();
        for i in 0..n {
            let tag = if i < 2 { i as u8 } else { (next() % 15) as u8 };
            bytes.push(tag);
            if tag == 0 {
                bytes.push(next() as u8);
            }
            let operands = match tag {
                0 | 1 => 0,
                6..=9 | 14 => 1,
                12 => 3,
                _ => 2,
            };
            for j in 0..operands {
                let node = if j == 0 {
                    i - 1
                } else {
                    i - 1 - (next() % u32::from(i.min(12))) as u16
                };
                bytes.extend(node.to_le_bytes());
            }
            let params = match tag {
                0 | 9 => 2,
                1 => 1,
                _ => 0,
            };
            for _ in 0..params {
                bytes.extend(next().to_le_bytes());
            }
        }
        let (dag, root) = Dag::decode_ir(&bytes).unwrap();
        let p = dag.compile(root).unwrap();
        let gpu = encode_gpu(&p).unwrap();
        let restored = decode_gpu(gpu.words()).unwrap();
        assert_eq!(restored, p);
        assert_eq!(encode_gpu(&restored).unwrap(), gpu);
    }
}

#[test]
fn twenty_band_rgb_overflow_recovers_each_scalar_schedule() {
    // Red introduces all the raw bands before any of green's abs nodes. On the
    // shared DAG even green alone would overflow; its original tree needs two regs.
    let red = (0..20).map(Expr::band).reduce(Expr::add).unwrap();
    let green = (0..20)
        .map(|i| Expr::abs(Expr::band(i)))
        .reduce(Expr::add)
        .unwrap();
    let channels = [red, green, Expr::constant(0.5)];
    let mut dag = Dag::new();
    let roots = channels.each_ref().map(|e| e.lower(&mut dag));
    assert!(matches!(
        dag.compile_multi(&roots),
        Err(CompileError::RegisterOverflow)
    ));
    assert_eq!(MAX_REGS, 16);
    let segments = compile_multi(&channels).unwrap();
    assert_eq!(segments.len(), 3);
    let inputs: [Lane; 20] = std::array::from_fn(|i| Lane::new(i as f32 - 10., true));
    for ((p, e), value) in segments.iter().zip(&channels).zip([-10., 100., 0.5]) {
        let segment = encode_gpu(p).unwrap();
        let output = eval_lane(&segment, &inputs).next().unwrap();
        assert!(output.valid);
        assert_eq!(output.value(), value);
        assert_eq!(p, &Program::compile(e).unwrap());
        assert!(p.num_regs() <= 2);
    }
}

#[test]
fn shape_survives_threshold_calibration_and_heterogeneous_rebinding() {
    use rg_expr::gpu::{
        BandInterval, GPU_FACTS_SHIFT, GPU_HEADER_WORDS, GpuDtype, GpuInputSig,
        encode_gpu_with_bands, fact_bits,
    };
    let bands = [GpuDtype::U8, GpuDtype::F32].map(|dtype| {
        BandInterval::from_sig(GpuInputSig {
            dtype,
            nearest: true,
            has_nodata: false,
            nodata_nan: false,
        })
    });
    let compile = |e| Program::compile(&e).unwrap();
    let threshold = |t| compile(Expr::cmp_gt(Expr::band(0), Expr::constant(t)));
    let shape = gpu_shape(&threshold(0.));
    for t in 1..=120 {
        assert_eq!(gpu_shape(&threshold(t as f32)), shape);
    }
    let shape = gpu_shape(&compile(Expr::band(0)));
    for scale in [1., 2., 3., 1.] {
        let p = compile(Expr::band_scaled(0, scale, 0.));
        let code = encode_gpu_with_bands(&p, &bands).unwrap();
        let flags = (code.words()[GPU_HEADER_WORDS] >> GPU_FACTS_SHIFT) as u8;
        assert_eq!(flags & fact_bits::IDENTITY_BAND != 0, scale == 1.);
        assert_eq!(gpu_shape(&p), shape);
    }
    let pair = |a, b| compile(Expr::sub(Expr::band(a), Expr::band(b)));
    let float_flags = fact_bits::IDENTITY_BAND | fact_bits::MAY_NAN | fact_bits::MAY_INF;
    let flags = |p| {
        let code = encode_gpu_with_bands(p, &bands).unwrap();
        [0, 1].map(|pc| (code.words()[GPU_HEADER_WORDS + pc] >> GPU_FACTS_SHIFT) as u8)
    };
    let original = pair(0, 1);
    let swapped = pair(1, 0);
    assert_eq!(flags(&original), [fact_bits::IDENTITY_BAND, float_flags]);
    assert_eq!(flags(&swapped), [float_flags, fact_bits::IDENTITY_BAND]);
    assert_eq!(gpu_shape(&original), gpu_shape(&swapped));
}

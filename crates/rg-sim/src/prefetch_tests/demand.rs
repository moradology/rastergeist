//! Repeatable demand-cache traces. Run with
//! cargo test -p rg-sim --lib demand_pressure -- --nocapture
//! No prediction, no GPU residency hints, and no network beyond TimedNet.
use super::*;

fn trace(name: &str, slots: usize, width: u32, path: Vec<u32>, max_requests: usize) {
    let fx = fixture();
    let level = &fx.index.ifds[0];
    let capacity = level.tile_byte_counts[0] as usize * slots;
    let mut engine = Engine::new(Config {
        demotion_tee: true,
        compressed_bytes: capacity,
        arena_bytes: (TILE * TILE * 6 * width) as usize,
        streaming_band_rows: TILE,
        ..Config::default()
    });
    let mut net = TimedNet::new(31);
    net.add_source(
        &mut engine,
        SOURCE,
        1,
        Profile::P1,
        Arc::clone(&fx.file),
        "\"v1\"",
    );
    engine.register_source_index(SOURCE, fx.index.clone());
    let mut frames = Frames::default();
    let mut reference = BTreeMap::new();
    for (i, left) in path.into_iter().enumerate() {
        frames.begin(i);
        frames.pixels.clear();
        let tiles = (left..left + width)
            .map(|tx| rg_plan::NativeTileSpec {
                tile_id: tx,
                primary_ifd: 0,
                tx,
                ty: 0,
                valid_rect: rg_plan::NativeTileSpec::physical(level, tx, 0),
            })
            .collect();
        engine.submit_native(rg_exec::NativeQuerySpec {
            tiles,
            inputs: vec![InputBinding::fixed(SOURCE, 0, 0)],
            program: Program::compile(&Expr::band(0)).unwrap(),
            output_format: rg_core::PixelFormat::R32ui,
            have: vec![],
            band_rows: TILE,
        });
        net.run_until(&mut engine, (i + 1) as f64 * 1500., |e, a| {
            assert!(e.prefetch_stats().compressed_bytes <= capacity as u64);
            frames.record(e, a)
        });
        assert!(frames.completed.contains_key(&i));
        assert_eq!(frames.pixels.len(), width as usize);
        for tx in left..left + width {
            let pixels = &frames.pixels[&TileCoord { ifd: 0, tx, ty: 0 }];
            let first = reference.entry(tx).or_insert_with(|| pixels.clone());
            assert!(
                pixels == first,
                "{name} changed pixels at view {i}, column {tx}"
            );
        }
    }
    assert_eq!(engine.prefetch_stats().issued_bytes, 0);
    let bytes = net.requests.iter().map(|r| r.len).sum::<u64>();
    println!("{name} requests={} bytes={bytes}", net.requests.len());
    assert!(
        net.requests.len() <= max_requests,
        "{name} exceeded {max_requests} GETs"
    );
}

#[test]
fn demand_pressure() {
    // The second field caps physical GETs at the measured cost.
    // Single-tile traces, then overlapping strips and changes of working set.
    let mut rng = Rng::new(15672);
    for (name, max_requests, slots, width, path) in [
        (
            "loop",
            8,
            8,
            1,
            (0..8).cycle().take(40).collect::<Vec<u32>>(),
        ),
        ("reverse", 36, 8, 1, (0..22).chain((0..22).rev()).collect()),
        (
            "hub",
            47,
            8,
            1,
            (1..45).flat_map(|n| [0, 1, 2, n + 3]).collect(),
        ),
        (
            "scan",
            60,
            8,
            1,
            (0..4)
                .flat_map(|i| (0..6).chain(8 + i * 12..20 + i * 12).chain(0..6))
                .collect(),
        ),
        ("stream", 55, 8, 1, (0..55).collect()),
        (
            "mix",
            58,
            8,
            1,
            (0..120)
                .map(|i| if i % 4 == 0 { i / 4 + 12 } else { (i * 7) % 10 })
                .collect(),
        ),
        (
            "pan",
            40,
            15,
            3,
            (0..26).chain((0..26).rev()).collect::<Vec<u32>>(),
        ),
        ("loopfit", 14, 15, 3, (0..13).cycle().take(55).collect()),
        ("slight", 48, 15, 3, (0..15).cycle().take(60).collect()),
        (
            "oscillate",
            48,
            13,
            3,
            (0..20).chain((0..20).rev()).cycle().take(85).collect(),
        ),
        (
            "rescan",
            82,
            16,
            3,
            (0..7).chain(30..53).cycle().take(90).collect(),
        ),
        (
            "phase",
            18,
            11,
            1,
            (0..7)
                .cycle()
                .take(28)
                .chain((30..41).cycle().take(77))
                .collect(),
        ),
        (
            "zipf",
            106,
            12,
            1,
            (0..160)
                .map(|_| {
                    let n = rng.next_u64() % 100;
                    (n * n / 240) as u32
                })
                .collect(),
        ),
        (
            "noise",
            75,
            11,
            1,
            (0..100).map(|_| (rng.next_u64() % 48) as u32).collect(),
        ),
        (
            "return",
            46,
            10,
            1,
            (0..6).chain(0..6).chain(12..52).chain(0..6).collect(),
        ),
        (
            "hill",
            21,
            24,
            4,
            (0..12)
                .chain((2..10).rev())
                .chain(4..20)
                .chain((5..15).rev())
                .cycle()
                .take(115)
                .collect::<Vec<u32>>(),
        ),
        (
            "stops",
            62,
            32,
            3,
            (0..110)
                .map(|i| [2, 12, 4, 19, 12, 35, 42, 2, 4, 38, 28][i % 11] + (i / 11) as u32)
                .collect(),
        ),
        (
            "sweep",
            128,
            16,
            1,
            (0..44).chain((0..44).rev()).cycle().take(176).collect(),
        ),
        (
            "grid",
            30,
            22,
            4,
            (0..14)
                .chain((3..23).rev())
                .chain(5..24)
                .chain((0..13).rev())
                .collect::<Vec<u32>>(),
        ),
        (
            "burst",
            77,
            9,
            1,
            (0..116)
                .map(|i| {
                    if i % 6 < 4 {
                        ((i / 12) * 4 + i % 4) % 14
                    } else {
                        20 + ((i * 13) % 36)
                    }
                })
                .collect(),
        ),
        (
            "bookmarks",
            67,
            18,
            2,
            (0..100)
                .map(|i| {
                    if i % 3 == 0 {
                        i / 3 + 20
                    } else {
                        2 * ((i * 7) % 8)
                    }
                })
                .collect(),
        ),
    ] {
        trace(name, slots, width, path, max_requests);
    }
}

#[test]
fn demand_pressure_hike() {
    let mut walk = Rng::new(298136);
    for (name, max_requests, slots, width, path) in [
        (
            "hike",
            39,
            17,
            3,
            (0..108)
                .scan(24i32, |x, _| {
                    *x = (*x + (walk.next_u64() % 11) as i32 - 5).clamp(0, 55);
                    Some(*x as u32)
                })
                .collect::<Vec<u32>>(),
        ),
        (
            "districts",
            71,
            23,
            2,
            (0..98)
                .map(|i| 14 * ((i / 17) % 4) + (walk.next_u64() % 13) as u32)
                .collect(),
        ),
        (
            "commute",
            95,
            19,
            2,
            (0..36)
                .chain((5..36).rev())
                .chain(5..43)
                .chain((0..43).rev())
                .collect(),
        ),
        (
            "inspect",
            48,
            12,
            1,
            (0..45).flat_map(|x| [x, x + 1, x + 3, x + 1, x]).collect(),
        ),
        (
            "shortcuts",
            71,
            13,
            1,
            (0..120)
                .map(|i| {
                    if i % 3 == 0 {
                        14 + (walk.next_u64() % 40) as u32
                    } else {
                        (walk.next_u64() % 12) as u32
                    }
                })
                .collect(),
        ),
        (
            "outskirts",
            82,
            16,
            1,
            (0..4)
                .flat_map(|i| (0..10).chain(10 + 12 * i..22 + 12 * i).chain((0..10).rev()))
                .collect(),
        ),
    ] {
        trace(name, slots, width, path, max_requests);
    }
}

#[test]
fn demand_pressure_valley() {
    let mut walk = Rng::new(862813);
    for (name, max_requests, slots, width, path) in [
        (
            "valley",
            35,
            26,
            4,
            (0..72)
                .scan(30i32, |x, _| {
                    *x = (*x + (walk.next_u64() % 17) as i32 - 8).clamp(0, 52);
                    Some(*x as u32)
                })
                .collect::<Vec<u32>>(),
        ),
        (
            "pages",
            75,
            14,
            2,
            (0..76)
                .map(|i| (if i % 12 < 9 { 0 } else { 30 }) + (walk.next_u64() % 14) as u32)
                .collect(),
        ),
        (
            "retrace",
            53,
            21,
            3,
            (0..39)
                .step_by(2)
                .chain((0..40).rev())
                .chain((0..36).step_by(3))
                .collect(),
        ),
        (
            "detail",
            51,
            8,
            1,
            (0..49).flat_map(|x| [x + 2, x, x + 1, x + 2]).collect(),
        ),
        (
            "places",
            64,
            10,
            1,
            (0..100)
                .map(|i| {
                    if i % 5 < 2 {
                        18 + (walk.next_u64() % 33) as u32
                    } else {
                        (walk.next_u64() % 9) as u32
                    }
                })
                .collect(),
        ),
        (
            "corridor",
            57,
            12,
            1,
            (0..3)
                .flat_map(|i| (0..9).chain(12 + 13 * i..25 + 13 * i).chain(0..9))
                .collect(),
        ),
    ] {
        trace(name, slots, width, path, max_requests);
    }
}

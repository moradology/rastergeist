//! Repeatable demand-cache traces. Run with
//! cargo test -p rg-sim --lib demand_pressure -- --nocapture
//! No prediction, no GPU residency hints, and no network beyond TimedNet.
use super::*;

fn trace(name: &str, slots: usize, width: u32, path: Vec<u32>) {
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
}

#[test]
fn demand_pressure() {
    // Single-tile traces, then overlapping strips and changes of working set.
    let mut rng = Rng::new(15672);
    for (name, slots, width, path) in [
        ("loop", 8, 1, (0..8).cycle().take(40).collect::<Vec<u32>>()),
        ("reverse", 8, 1, (0..22).chain((0..22).rev()).collect()),
        (
            "hub",
            8,
            1,
            (1..45).flat_map(|n| [0, 1, 2, n + 3]).collect(),
        ),
        (
            "scan",
            8,
            1,
            (0..4)
                .flat_map(|i| (0..6).chain(8 + i * 12..20 + i * 12).chain(0..6))
                .collect(),
        ),
        ("stream", 8, 1, (0..55).collect()),
        (
            "mix",
            8,
            1,
            (0..120)
                .map(|i| if i % 4 == 0 { i / 4 + 12 } else { (i * 7) % 10 })
                .collect(),
        ),
        (
            "pan",
            15,
            3,
            (0..26).chain((0..26).rev()).collect::<Vec<u32>>(),
        ),
        ("loopfit", 15, 3, (0..13).cycle().take(55).collect()),
        ("slight", 15, 3, (0..15).cycle().take(60).collect()),
        (
            "oscillate",
            13,
            3,
            (0..20).chain((0..20).rev()).cycle().take(85).collect(),
        ),
        (
            "rescan",
            16,
            3,
            (0..7).chain(30..53).cycle().take(90).collect(),
        ),
        (
            "phase",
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
            11,
            1,
            (0..100).map(|_| (rng.next_u64() % 48) as u32).collect(),
        ),
        (
            "return",
            10,
            1,
            (0..6).chain(0..6).chain(12..52).chain(0..6).collect(),
        ),
        (
            "hill",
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
            32,
            3,
            (0..110)
                .map(|i| [2, 12, 4, 19, 12, 35, 42, 2, 4, 38, 28][i % 11] + (i / 11) as u32)
                .collect(),
        ),
        (
            "sweep",
            16,
            1,
            (0..44).chain((0..44).rev()).cycle().take(176).collect(),
        ),
        (
            "grid",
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
        trace(name, slots, width, path);
    }
}

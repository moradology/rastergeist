use super::*;
use rg_core::{BlockKey, PixelFormat, Rect};
use rg_exec::{Config, OutputSpec, Transport};
use rg_expr::{Expr, Program};
use rg_kernel::ResampleMode;
use rg_plan::{CoalescedBlock, InputBinding, NetworkCost, optimize_block_ranges};

const H1: Transport = Transport::Http1 { connections: 6 };
const KIB: u64 = 1024;

fn link(transport: Transport, ms: u64, mbps: u64) -> NetworkCost {
    NetworkCost {
        transport,
        rtt_us: ms * 1000,
        throughput_bps: mbps * 1_000_000,
    }
}

fn row_blocks(gaps: &[u64]) -> Vec<CoalescedBlock> {
    let mut offset = 4096;
    (0..=gaps.len())
        .map(|i| {
            let block = CoalescedBlock {
                key: BlockKey {
                    source: SourceId(1),
                    ifd: 0,
                    block_idx: i as u32,
                },
                offset,
                len: 64 * 1024,
            };
            offset += u64::from(block.len) + gaps.get(i).copied().unwrap_or(0);
            block
        })
        .collect()
}

fn layout(blocks: Vec<CoalescedBlock>, net: NetworkCost, active: usize, cap: u64) -> Vec<Vec<u32>> {
    optimize_block_ranges(blocks, net, active, 0, cap, |_, _, _| false)
        .into_iter()
        .map(|span| span.blocks.into_iter().map(|b| b.key.block_idx).collect())
        .collect()
}

#[test]
fn h1_wave_savings_pay_for_two_cheapest_bridges_as_a_group() {
    let fiber = link(H1, 80, 200);
    let gaps = [640, 512, 620, 630, 516, 600, 610].map(|g| g * KIB);
    let blocks = row_blocks(&gaps);
    let expected = vec![vec![0], vec![1, 2], vec![3], vec![4, 5], vec![6], vec![7]];
    for seed in 1..=16 {
        let mut shuffled = blocks.clone();
        let mut rng = Rng::new(seed);
        for i in (1..shuffled.len()).rev() {
            shuffled.swap(i, rng.range(0, i + 1));
        }
        assert_eq!(layout(shuffled, fiber, 0, 2 << 20), expected);
    }
    // Still two RTT waves after one merge. The sum of two gaps must be affordable.
    assert_eq!(
        layout(row_blocks(&[1100 * KIB; 7]), fiber, 0, 2 << 20).len(),
        8
    );
    let six = row_blocks(&gaps[..5]);
    assert_eq!(layout(six.clone(), fiber, 0, 2 << 20).len(), 6);
    assert_eq!(layout(six, fiber, 1, 2 << 20).len(), 5);
}

#[test]
fn cellular_and_multiplexed_costs_preserve_useful_bytes() {
    let cellular = link(H1, 100, 5);
    let h2 = link(Transport::Multiplexed, 20, 100);
    assert_eq!(
        layout(row_blocks(&[175 * KIB; 3]), cellular, 0, 2 << 20).len(),
        4
    );
    assert_eq!(
        layout(row_blocks(&[175 * KIB; 6]), cellular, 0, 2 << 20).len(),
        7
    );
    for active in [0, 5, 6, 18] {
        assert_eq!(
            layout(row_blocks(&[85 * KIB; 5]), h2, active, 2 << 20).len(),
            6
        );
        assert_eq!(
            layout(row_blocks(&[8192, 16000]), h2, active, 2 << 20),
            [vec![0, 1], vec![2]]
        );
    }
}

#[test]
fn span_cap_source_boundaries_and_overlaps() {
    let fast = link(H1, 1000, 1000);
    assert_eq!(
        layout(row_blocks(&[1024; 3]), fast, 5, 129 * KIB),
        [vec![0, 1], vec![2, 3]]
    );
    let mut overlap = row_blocks(&[0; 2]);
    overlap[1].offset = overlap[0].offset;
    overlap[1].len /= 2;
    overlap[2].key.source = SourceId(0);
    assert_eq!(layout(overlap, fast, 5, 128 * KIB), [vec![2], vec![0, 1]]);
    let huge = link(H1, 1000, 10000);
    assert_eq!(layout(row_blocks(&[8 << 20]), huge, 5, 8 << 20).len(), 2);
    assert_eq!(layout(row_blocks(&[8 << 20]), huge, 5, 9 << 20).len(), 1);
}

fn submit_probe(engine: &mut Engine, source: SourceId) -> FetchId {
    engine.submit(QuerySpec {
        inputs: vec![InputBinding::fixed(source, 0, 0)],
        window: Rect::new(0, 0, 1, 1),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    });
    let Action::Fetch { id, .. } = engine.poll(WorkBudget::UNLIMITED) else {
        panic!("expected metadata probe")
    };
    engine
        .response_begin(
            id,
            &ResponseMeta {
                status: 206,
                content_range_start: Some(0),
                content_range_end_inclusive: None,
                content_length: None,
                validator: None,
            },
        )
        .unwrap();
    id
}

#[test]
fn ewma_cold_start_guards_clamping_and_pool_isolation() {
    let trace = || {
        let mut e = Engine::new(Config::default());
        let source = SourceId(1);
        e.set_transport(source, 1, H1);
        e.set_transport(SourceId(2), 1, H1);
        e.set_transport(SourceId(3), 2, Transport::Multiplexed);
        let prior = e.network_estimate(source).unwrap();
        let mut samples = vec![];
        let tiff = include_bytes!("../../../js/demo/fixtures/svalbard_deflate_3413.tif");
        for (bytes, rtt, start, end) in [
            (8192, 80, 10, 12),
            (65536, 0, 10, 12),
            (65536, 80, 10, 10),
            (65536, 80, 10, 9),
            (65536, 80, 10, 14),
            (65536, 9000, 10, 9010),
        ] {
            let id = submit_probe(&mut e, source);
            e.ingest_bytes(id, &tiff[..bytes]).unwrap();
            e.observe_fetch(id, rtt, start, end);
            e.fetch_end(id, Ok(()));
            e.observe_fetch(id, 3000, 0, 1); // Late observation must be inert.
            samples.push(e.network_estimate(source).unwrap());
            assert_eq!(e.network_estimate(SourceId(2)), samples.last().copied());
        }
        assert!(samples[..4].iter().all(|s| *s == prior));
        assert_eq!(samples[4].rtt_us, 80_000);
        assert_eq!(samples[4].throughput_bps, 131_072_000);
        assert_eq!(samples[5].rtt_us, 100_000);
        assert_eq!(samples[5].throughput_bps, 114_688_000);
        assert_eq!(
            e.network_estimate(SourceId(3)).unwrap().throughput_bps,
            prior.throughput_bps
        );
        e.set_coalescing(0, 65536, 1, 65536);
        e.set_transport(source, 1, H1); // Another runQuery cannot undo the override.
        assert_eq!(e.network_estimate(source), samples.last().copied());
        samples
    };
    assert_eq!(trace(), trace());
}

#[test]
fn dispatch_head_start_concurrency_cap_and_cancellation() {
    // Four separate 800 KiB bodies, each exceeding twice the 300 kB cold BDP.
    let mut index =
        cogzilla_tiff::parse_cog(include_bytes!("../../../js/demo/fixtures/seam_3857.tif"))
            .unwrap();
    let ifd = &mut std::sync::Arc::make_mut(&mut index.ifds)[0];
    ifd.tile_offsets = vec![4096, 1 << 20, 2 << 20, 3 << 20].into();
    ifd.tile_byte_counts = vec![800 * 1024; 4].into();
    let window = Rect::new(0, 0, ifd.width, ifd.height);
    let source = SourceId(1);
    for limit in [2, 4] {
        let mut e = Engine::new(Config {
            max_inflight_fetches: limit,
            ..Config::default()
        });
        e.set_transport(source, 1, Transport::Multiplexed);
        e.register_source_index(source, index.clone());
        let spec = QuerySpec {
            inputs: vec![InputBinding::fixed(source, 0, 0)],
            window,
            reproj: None,
            resample: ResampleMode::Nearest,
            program: Program::compile(&Expr::band(0)).unwrap(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };
        e.submit(spec.clone());
        let mut ids = Vec::new();
        for i in 0..limit {
            let Action::Fetch { id, offset, .. } = e.poll(WorkBudget::UNLIMITED) else {
                panic!("expected range {i} with limit {limit}")
            };
            ids.push(id);
            if limit == 4 && i == 0 {
                assert!(matches!(e.poll(WorkBudget::UNLIMITED), Action::Idle));
            }
            e.response_begin(
                id,
                &ResponseMeta {
                    status: 206,
                    content_range_start: Some(offset),
                    content_range_end_inclusive: None,
                    content_length: None,
                    validator: None,
                },
            )
            .unwrap();
        }
        assert!(matches!(e.poll(WorkBudget::UNLIMITED), Action::Idle));
        e.cancel_active();
        for expected in ids {
            assert!(
                matches!(e.poll(WorkBudget::UNLIMITED), Action::Cancel { id } if id == expected)
            );
        }
        assert!(matches!(e.poll(WorkBudget::UNLIMITED), Action::Idle));
        e.submit(spec);
        assert!(matches!(
            e.poll(WorkBudget::UNLIMITED),
            Action::Fetch { offset: 4096, .. }
        ));
    }
}

#[test]
fn h1_caps_metadata_across_sources_and_keeps_other_origins_moving() {
    let mut engine = Engine::new(Config {
        max_inflight_fetches: 8,
        ..Config::default()
    });
    let inputs = (0..9)
        .map(|n| {
            engine.set_transport(SourceId(n), u32::from(n == 8), H1);
            InputBinding::fixed(SourceId(n), 0, 0)
        })
        .collect();
    engine.submit(QuerySpec {
        inputs,
        window: Rect::new(0, 0, 1, 1),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    });
    let mut probes = vec![];
    while let Action::Fetch { id, source, .. } = engine.poll(WorkBudget::UNLIMITED) {
        probes.push((id, source.0));
    }
    assert_eq!(
        probes.iter().map(|&(_, s)| s).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4, 5, 8]
    );
    let tiff = include_bytes!("../../../js/demo/fixtures/seam_3857.tif");
    engine.ingest_bytes(probes[0].0, tiff).unwrap();
    engine.fetch_end(probes[0].0, Ok(()));
    assert!(matches!(
        engine.poll(WorkBudget::UNLIMITED),
        Action::Fetch {
            source: SourceId(6),
            ..
        }
    ));
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
}

#[test]
fn overlapping_body_intervals_use_only_verified_network_bytes() {
    let mut engine = Engine::new(Config::default());
    let mut inputs = vec![];
    for n in 0..3 {
        engine.set_transport(SourceId(n), 1, H1);
        inputs.push(InputBinding::fixed(SourceId(n), 0, 0));
    }
    engine.submit(QuerySpec {
        inputs,
        window: Rect::new(0, 0, 1, 1),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    });
    let mut ids = vec![];
    for _ in 0..3 {
        let Action::Fetch { id, .. } = engine.poll(WorkBudget::UNLIMITED) else {
            panic!()
        };
        engine
            .response_begin(
                id,
                &ResponseMeta {
                    status: 206,
                    content_range_start: Some(0),
                    content_range_end_inclusive: None,
                    content_length: None,
                    validator: None,
                },
            )
            .unwrap();
        ids.push(id);
    }
    for &id in &ids {
        engine.ingest_bytes(id, &[0; 65536]).unwrap();
    }
    engine.observe_fetch(ids[0], 20, 100, 108);
    engine.observe_fetch(ids[1], 20, 104, 110);
    // The third transfer was cached. Its size must not leak into either sample.
    for id in ids {
        engine.fetch_end(id, Ok(()));
    }
    let cost = engine.network_estimate(SourceId(0)).unwrap();
    assert_eq!(cost.throughput_bps, 2 * 65536 * 8000 / 10);
    assert_eq!(cost.rtt_us, 20_000);
}

#[test]
fn outstanding_payload_can_hide_a_queue_wave() {
    let fiber = link(H1, 80, 200);
    let blocks = row_blocks(&[512 * KIB; 5]);
    let layout = |pending| {
        optimize_block_ranges(blocks.clone(), fiber, 1, pending, 2 << 20, |_, _, _| false)
    };
    assert_eq!(layout(0).len(), 5);
    assert_eq!(layout(4 << 20).len(), 6);
}

#[test]
fn oversized_ranges_serve_all_contained_blocks_without_extending_the_span() {
    let mut blocks = row_blocks(&[0; 4]);
    let start = blocks[0].offset;
    let end = start + 64 * KIB;
    // A shorter same-start block sorts first by key. Include an exact alias,
    // an interior slice ending at the outer boundary, and an adjacent sibling.
    blocks[0].len = 32;
    blocks[1].offset = start;
    blocks[2].offset = start;
    blocks[3].offset = end - 32;
    blocks[3].len = 32;
    blocks[4].offset = end;
    for cap in [0, 32, 64 * KIB, 128 * KIB] {
        let adaptive =
            optimize_block_ranges(blocks.clone(), link(H1, 80, 200), 5, 0, cap, |_, _, _| {
                false
            });
        let fixed = rg_plan::coalesce_block_ranges(blocks.clone(), u64::MAX, cap);
        for spans in [adaptive, fixed] {
            assert_eq!(spans[0].start, start);
            assert_eq!(spans.last().unwrap().end, end + 64 * KIB);
            let (count, first_end) = if cap < 128 * KIB {
                (2, end)
            } else {
                (1, end + 64 * KIB)
            };
            assert_eq!(spans.len(), count);
            assert_eq!(spans[0].end, first_end);
            assert_eq!(spans[0].blocks.len(), if count == 2 { 4 } else { 5 });
            if count == 2 {
                assert_eq!(spans[1].start, end);
                assert_eq!(spans[1].blocks[0].key, blocks[4].key);
            }
        }
    }
}

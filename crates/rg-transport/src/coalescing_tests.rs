use super::*;

const H1: Transport = Transport::Http1 { connections: 6 };
const KIB: u64 = 1024;

fn link(transport: Transport, ms: u64, mbps: u64) -> NetworkCost {
    NetworkCost {
        transport,
        rtt_us: ms * 1000,
        decode_lanes: 1,
        decode_bps: 0,
        throughput_bps: mbps * 1_000_000,
    }
}

fn row_blocks(gaps: &[u64]) -> Vec<CoalescedBlock> {
    let mut offset = 4096;
    (0..=gaps.len())
        .map(|i| {
            let block = CoalescedBlock {
                object: rg_core::ObjectId::ROOT,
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
    optimize_block_ranges(blocks, net, active, 0, cap, |_, _, _, _| false)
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
fn identical_and_adjacent_offsets_are_local_to_one_object() {
    let mut blocks = row_blocks(&[0, 0, 0]);
    for (i, b) in blocks.iter_mut().enumerate() {
        b.object = rg_core::ObjectId((i % 2) as u32 + 1);
        b.offset = (i / 2) as u64 * u64::from(b.len);
    }
    assert_eq!(
        layout(blocks, link(H1, 1000, 1000), 5, 1 << 20),
        [vec![0, 2], vec![1, 3]]
    );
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

#[test]
fn outstanding_payload_can_hide_a_queue_wave() {
    let fiber = link(H1, 80, 200);
    let blocks = row_blocks(&[512 * KIB; 5]);
    let layout = |pending| {
        optimize_block_ranges(blocks.clone(), fiber, 1, pending, 2 << 20, |_, _, _, _| {
            false
        })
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
        let adaptive = optimize_block_ranges(
            blocks.clone(),
            link(H1, 80, 200),
            5,
            0,
            cap,
            |_, _, _, _| false,
        );
        let fixed = coalesce_block_ranges(blocks.clone(), u64::MAX, cap);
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

#[test]
fn multiplexed_spans_follow_batch_expansion_while_h1_stays_contiguous() {
    let blocks = row_blocks(&[0; 15]);
    for (rho, expected) in [(1, 2), (4, 6), (8, 16)] {
        for (transport, count) in [(Transport::Multiplexed, expected), (H1, 1)] {
            let cost = NetworkCost {
                decode_lanes: 4,
                decode_bps: 40_000_000 / rho,
                ..link(transport, 20, 400)
            };
            assert_eq!(layout(blocks.clone(), cost, 0, 2 << 20).len(), count);
        }
    }
}

/// Minimal deterministic xorshift64* PRNG (no external deps, bit-identical across OSes).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        if hi <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize) % (hi - lo)
    }
}

#[test]
fn decode_cap_prices_one_lane_rtt_only_on_multiplexed_links() {
    let mut blocks = row_blocks(&[0; 31]);
    let mut alias = blocks[3];
    alias.offset += 8;
    alias.len = 42;
    alias.key.block_idx = 32;
    blocks.push(alias);
    for (transport, lanes, rate, expected) in [
        (Transport::Multiplexed, 4, 2_621_440, 8),
        (Transport::Multiplexed, 1, 2_621_440, 1),
        (Transport::Multiplexed, 4, 0, 1),
        (H1, 4, 2_621_440, 1),
    ] {
        let network = NetworkCost {
            decode_lanes: lanes,
            decode_bps: rate,
            ..link(transport, 100, 100)
        };
        let spans = layout(blocks.clone(), network, 0, 2 << 20);
        assert_eq!(spans.len(), expected);
        assert!(
            spans
                .iter()
                .any(|span| span.contains(&3) && span.contains(&32))
        );
    }
}

#[test]
fn same_offsets_in_different_objects_have_independent_fences() {
    let mut blocks = row_blocks(&[8]);
    for mut b in blocks.clone() {
        b.object = rg_core::ObjectId(1);
        b.key.block_idx += 2;
        blocks.push(b);
    }
    let spans = crate::coalesce_block_ranges_where(blocks, 16, 1 << 20, 16, |_, object, _, _| {
        object.0 == 1
    });
    assert_eq!(spans.len(), 3);
    assert_eq!(
        spans.iter().find(|s| s.object.0 == 1).unwrap().blocks.len(),
        2
    );
}

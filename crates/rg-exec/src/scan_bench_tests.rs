//! Native release timings for the two scans of issue #92: replay selection
//! over the compressed store, and warm victim ranking under arena pressure.
//!
//! ```text
//! cargo test -p rg-exec --release --lib scan_bench -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Each line also prints a fingerprint of the outcome (surviving blocks, GETs,
//! pixels), which must not change with the implementation.
use super::prefetch_tests::{SOURCE, block, cached, index, moving, response, submit};
use super::*;
use cogzilla_codec::Compression;
use std::hint::black_box;
use std::time::Instant;

const SIZES: [u32; 3] = [1024, 4096, 16384];
const ROUNDS: usize = 9;

fn entry_bytes<'a>(e: &'a mut Engine, key: &BlockKey) -> &'a mut Vec<u8> {
    e.prefetch.store.entry_mut(key).unwrap().bytes_mut()
}

/// A replay whose producer has delivered nothing past the cursor yet.
fn stall_replay(e: &mut Engine, key: &BlockKey) {
    let at = e.prefetch.store.entries()[key].bytes.len();
    e.prefetch.store.set_replay(key, Some((u32::MAX, at)));
}

fn bench_engine() -> Engine {
    let mut e = Engine::new(Config {
        arena_bytes: 1 << 30,
        compressed_bytes: 1 << 30,
        ..Default::default()
    });
    e.set_prefetch(PrefetchPolicy {
        enabled: true,
        ..Default::default()
    });
    e.set_transport(SOURCE, 1, Transport::Multiplexed);
    e.set_clock_ms(0.);
    e
}

fn fnv(hash: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *hash = (*hash ^ u64::from(*b)).wrapping_mul(0x100000001b3);
    }
}

fn report(name: &str, n: u32, active: u32, mut ns: Vec<f64>, fingerprint: u64) {
    ns.sort_by(f64::total_cmp);
    println!(
        "BENCH {name} n={n} active={active} median_ns={:.0} min_ns={:.0} fp={fingerprint:016x}",
        ns[ns.len() / 2],
        ns[0],
    );
}

/// `entries` compressed entries in all. `active` of them belong to `SOURCE`
/// (tiles of `side` pixels); the rest never replay and sit, half each, before
/// and after them in key order.
fn store_engine(entries: u32, active: u32, side: u32) -> Engine {
    let mut e = bench_engine();
    let len = side * side;
    index(&mut e, side, active.max(1), len, Compression::None);
    for i in 0..entries - active {
        let mut b = block(i, 16);
        b.key.source = SourceId(if i % 2 == 0 { 1 } else { 9 });
        cached(&mut e, b);
    }
    for i in 0..active {
        let b = block(i, len);
        cached(&mut e, b);
        entry_bytes(&mut e, &b.key).fill(i as u8 + 1);
    }
    assert_eq!(e.prefetch.store.entries().len(), entries as usize);
    e
}

/// A poll with replay budget while no replay has bytes to feed: none active,
/// or every active one waiting on its producer.
#[test]
#[ignore = "benchmark: run in release with --ignored --nocapture"]
fn scan_bench_replay_poll_with_nothing_ready() {
    const CALLS: usize = 2000;
    for n in SIZES {
        for active in [0, 1, 16] {
            let mut e = store_engine(n, active, 4);
            for i in 0..active {
                stall_replay(&mut e, &block(i, 16).key);
            }
            let mut ns = Vec::new();
            for _ in 0..ROUNDS {
                let start = Instant::now();
                for _ in 0..CALLS {
                    assert!(!black_box(&mut e).replay_slab(black_box(u64::MAX)).unwrap());
                }
                ns.push(start.elapsed().as_nanos() as f64 / CALLS as f64);
            }
            report("replay_poll_idle", n, active, ns, 0);
        }
    }
}

/// A whole query whose tiles (256 KiB each, four slabs) all replay from the
/// compressed store, among `n` entries.
#[test]
#[ignore = "benchmark: run in release with --ignored --nocapture"]
fn scan_bench_replay_query() {
    const SIDE: u32 = 512;
    for n in SIZES {
        for active in [1, 16] {
            let (mut ns, mut fingerprint) = (Vec::new(), 0);
            for _ in 0..ROUNDS {
                let mut e = store_engine(n, active, SIDE);
                let mut hash = 0xcbf29ce484222325;
                let start = Instant::now();
                submit(&mut e, Rect::new(0, 0, SIDE * active, SIDE));
                let mut polls = 0u64;
                loop {
                    polls += 1;
                    match e.poll(WorkBudget::UNLIMITED) {
                        Action::Emit { token, data, .. } => {
                            fnv(&mut hash, &data[..64]);
                            e.release(token);
                        }
                        Action::Done { .. } => break,
                        other @ (Action::Fetch { .. } | Action::Failed { .. }) => {
                            panic!("unexpected action during replay benchmark: {other:?}");
                        }
                        _ => {}
                    }
                }
                ns.push(start.elapsed().as_nanos() as f64);
                let stats = e.prefetch_stats();
                fnv(&mut hash, &polls.to_le_bytes());
                fnv(&mut hash, &stats.hit_blocks.to_le_bytes());
                fnv(&mut hash, &stats.miss_bytes.to_le_bytes());
                assert_eq!(stats.hit_blocks, u64::from(active));
                fingerprint = hash;
            }
            report("replay_query", n, active, ns, fingerprint);
        }
    }
}

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state >> 33
}

/// `n` settled warm blocks. With `reversal` a turned-around camera spreads
/// them over several score buckets; otherwise only touch order ranks them.
fn warm_engine(n: u32, reversal: bool) -> Engine {
    let mut e = bench_engine();
    index(&mut e, 4, n, 16, Compression::None);
    submit(&mut e, Rect::new(0, 0, 4 * n, 4));
    loop {
        match e.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id, offset, len, ..
            } => {
                e.response_begin(id, &response(offset, len as usize, "v1"))
                    .unwrap();
                e.ingest_bytes(id, &vec![7; len as usize]).unwrap();
                e.fetch_end(id, Ok(()));
            }
            Action::Emit { token, .. } => e.release(token),
            Action::Done { .. } => break,
            _ => {}
        }
    }
    assert_eq!(e.blocks.len(), n as usize);
    let mut rng = 92;
    let keys: Vec<_> = e.blocks.keys().copied().collect();
    for k in &keys {
        e.blocks.get_mut(k).unwrap().last_touch = lcg(&mut rng) % 64;
    }
    if reversal {
        e.set_clock_ms(10_000.);
        e.set_forecast(Some(rg_plan::predict::CameraForecast {
            v: [-32., 0.],
            reversal_rate: 6.,
            intent: None,
            ..moving()
        }));
        e.prefetch.previous_complete = true;
        for k in &keys {
            let r = lcg(&mut rng);
            if r.is_multiple_of(3) {
                e.prefetch
                    .previous_view
                    .insert(*k, 10_000. - (r % 9_000) as f64);
            }
            if r.is_multiple_of(5) {
                e.prefetch.predicted.insert(*k, (r % 100) as f64 / 100.);
            }
            if r.is_multiple_of(7) {
                e.prefetch.recent.insert(*k, 9_000.);
            }
        }
    }
    e.trim_pools_for(e.arena.budget());
    e
}

fn survivors(e: &Engine) -> u64 {
    let mut hash = 0xcbf29ce484222325;
    for k in e.blocks.keys() {
        fnv(&mut hash, &k.block_idx.to_le_bytes());
    }
    hash
}

/// Evict 128 of `n` warm blocks in one call.
#[test]
#[ignore = "benchmark: run in release with --ignored --nocapture"]
fn scan_bench_warm_reclaim_128() {
    const VICTIMS: usize = 128;
    for n in SIZES {
        for reversal in [false, true] {
            let camera = if reversal { "reversal" } else { "idle" };
            let (mut reclaim, mut evict) = (Vec::new(), Vec::new());
            let (mut reclaim_fp, mut evict_fp) = (0, 0);
            for _ in 0..ROUNDS {
                let mut e = warm_engine(n, reversal);
                let block_bytes = e.arena.used() / n as usize;
                let limit = e.arena.used() - VICTIMS * block_bytes;
                let start = Instant::now();
                assert!(black_box(&mut e).reclaim_warm_for(black_box(limit), 0));
                reclaim.push(start.elapsed().as_nanos() as f64);
                assert_eq!(e.blocks.len(), n as usize - VICTIMS);
                reclaim_fp = survivors(&e);

                let mut e = warm_engine(n, reversal);
                let needed = e.arena.free() + VICTIMS * block_bytes;
                let protected = BTreeSet::new();
                let start = Instant::now();
                assert!(black_box(&mut e).evict_for(black_box(needed), 0, &protected));
                evict.push(start.elapsed().as_nanos() as f64);
                assert!(e.blocks.len() <= n as usize - VICTIMS);
                evict_fp = survivors(&e);
            }
            report(
                &format!("reclaim_warm_for_128_{camera}"),
                n,
                0,
                reclaim,
                reclaim_fp,
            );
            report(&format!("evict_for_128_{camera}"), n, 0, evict, evict_fp);
        }
    }
}

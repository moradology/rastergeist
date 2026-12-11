# Issue 73 · Predictive compressed-block prefetch

Base `c32b7d2`. The public library defaults to `prefetch: "off"`.

## Implementation

| Area | Files and behavior |
| --- | --- |
| Prediction | `rg-session/src/kinematics.rs` estimates pan, zoom, anchor and reversals in CSS pixels. `rg-plan/src/predict.rs`, the shared block resolver and `rg-mesh` project the distribution onto the same physical TIFF tiles and mask IFDs used for rendering. Each forecast tick limits scene and binding work. |
| Transport | `rg-transport/src/{fetch,link,network}.rs` separate compressed sinks, decoder generations and fetch ownership. Foreground accounting excludes speculative requests. Physical HTTP/1 accounting includes them and reserves capacity using the observed foreground wave distribution. |
| Storage and replay | `rg-exec/src/{compressed,prefetch,query,codec_headers,retention}.rs` reserve compressed bytes separately from the decoded arena, with a 16 MiB default. Admission can replay a complete block or subscribe to its existing producer. Replay advances under work and decoder credit in slabs up to 64 KiB. An epoch change invalidates affected source data. |
| Retention | `rg-exec/src/{evict_score,blocks}.rs` rank Warm and compressed candidates by quantized expected refetch time saved per retained byte. Live eviction still uses plan order. Warm scoring starts after a completed viewport supplies residency history. Idle and hard-off ties resolve by last touch and block key. |
| Host | `rg-session`, `rg-wasm`, `js/rastergeist.{js,d.ts}`, `js/host/{abi,prefetch,wheel,worker}.js` and the map demo carry motion samples, policy changes and proof counters. Workers park speculative readers during foreground bodies and track promotion, cancellation and host-handle replacement. |
| Verification | `rg-sim/src/{timed,trajectory,prefetch_tests}.rs` drive the engine with a seeded network clock. Rust planner, executor and transport tests cover physical keys, prefixes, epochs and accounting. `js/tests/prefetch.test.mjs` also drives the built worker and WASM. |

## Timed network results

The paired runs use identical TIFF bytes, camera scripts and packet seeds for each mode. Each of the twelve profile/trajectory combinations runs twenty seeds. Completion measures virtual elapsed time from submission to `Action::Done` for viewports completed in both runs. A fully resident view can complete in zero simulated milliseconds. These measurements exclude browser rendering and CPU wall time. Foreground byte counts attribute each received byte to its owner when ingested, including promoted suffixes.

T1 and T2 use a narrow three-level EPSG:3857 TIFF swath. T3 starts from a completed viewport on a two-dimensional survey with a 256 KiB compressed budget so unused predictions resolve during the five-second reversal run. T4 clears display textures between views so the decoded arena determines what survives the zoom-out. The eviction-only comparison also sets the compressed budget to zero in both runs.


### Oracle B

| Profile and motion | Median off → auto (ms) | Time saved | Foreground bytes off → auto | Bytes saved |
| --- | ---: | ---: | ---: | ---: |
| P1 pan | 145.447 → 64.922 | 55.4% | 10,335,780 → 2,132,780 | 79.4% |
| P1 diagonal zoom-out | 145.573 → 68.649 | 52.8% | 11,521,920 → 3,482,980 | 69.8% |
| P2 pan | 207.612 → 89.844 | 56.7% | 10,335,780 → 2,132,780 | 79.4% |
| P2 diagonal zoom-out | 194.804 → 101.705 | 47.8% | 12,800,306 → 9,683,166 | 24.4% |

P1 is a multiplexed 60 ms, 40 Mbit/s link. P2 has six HTTP/1 sockets, 80 ms RTT and 20 Mbit/s. All four meet the 30% time target. The HTTP/1 diagonal zoom-out misses the proposed 50% foreground-byte target. For seed 1, its first movement submission accounts for 385,851 of 650,233 baseline foreground bytes. At 100 ms a speculative request could use a socket, but a six-request foreground wave needs it before the first byte can arrive after the 80 ms RTT. The measured policy preserves foreground priority. The RFC permits this result with the library default off.

### Governor and eviction

| T3 profile | Runs disabled | Total miss bytes over 20 seeds | Maximum miss bytes in one run |
| --- | ---: | ---: | ---: |
| P1 | 20/20 | 14,724,385 | 771,082 |
| P2 | 20/20 | 14,502,904 | 771,082 |
| P3 | 20/20 | 15,052,505 | 771,082 |

Every T3 run stayed within the 1 MiB initial probation budget. The T1 calibration errors (mean absolute difference between predicted and measured hit rates) were 0.126, 0.091, 0.979 on P1, P2 and P3 respectively. P3 is the 250 ms, 5 Mbit/s multiplexed link. Its T1 forecast issued bytes without useful hits.

On T4 at equal 1 MiB decoded budgets, twenty seeds refetched **1,200 blocks with LRU and 560 with expected-cost eviction**, a 53.3% reduction. Both runs issued zero speculative bytes and rendered identical final pixels. The result depends on capacity. At 768 KiB the single-seed counts were 92 and 74, at 1,152 KiB they were 44 and 28, and at 1,536 KiB both were zero.

## Dispatch and body contention

Across 240 paired trials, the largest foreground dispatch and first-byte regressions were both 0 ms. The largest foreground body completion regression was 3.020 ms on P2/T1, below its 6.554 ms receive-window bound. Median body regression was zero in all twelve cells. The comparison includes byte ranges promoted from speculative ownership. The six-span HTTP/1 burst test verifies reconnect costs separately. Every compared final viewport was pixel-identical, and the simulator detected zero overlapping duplicate GETs for speculative keys.

## Controls

The hard-off control replays T1 on P1 with seed 31. The base engine and this branch produce the same 651-action digest, including output data. Both paced mode and per-source opt-out reproduce that trace. Browser tests exercise the public connection, requester-pays, cache and playback vetoes, and observe a parked reader with foreground traffic on another source.

The worker test requests a real 2,048-byte TIFF range, supplies its first half, submits foreground demand, and checks the resulting promotion and absence of a duplicate GET. Additional tests cover a cancelled sibling while a complete share is awaiting decoder replay, early row stop, corrupt compressed bytes, and a mid-run validator change.

## WASM size

Both measurements used the repository release build, wasm-opt and gzip -9n.

| Bytes | Base | This change | Delta |
| --- | ---: | ---: | ---: |
| Optimized WASM | 3,049,755 | 3,253,097 | +203,342 |
| gzip -9 | 1,163,673 | 1,233,498 | +69,825 |

## Verification

| Check | Result |
| --- | --- |
| `cargo test --workspace --locked` | 591 passed, 0 failed, 1 fixture exporter ignored by default. The exporter also passed when run explicitly. The frozen-source run used `CARGO_PROFILE_TEST_OPT_LEVEL=1`. |
| JS integration suites, including 15 prefetch tests | 364 passed, 0 failed, 0 skipped |
| JS host suites | 30 passed, 0 failed, 0 skipped |
| Pages build and SIMD128 verification | Passed on the same optimized WASM used for JS tests |
| Timed simulator prefetch suite | 7 passed, including the 240 paired trials |

The JS run used Node 24.15.0, TypeScript 5.9.3, hyparquet 1.35.0 and Chromium 159.0.8154.6 with SwiftShader. One existing MapLibre frame-budget test failed on the first full run under load, then passed alone and on the full rerun. The shipped WASM SHA-256 was `8eb06612ec72a7bd6ef5da0468649700e23b6a51daf6148577991cbbbd5e6ac9`.

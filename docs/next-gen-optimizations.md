# Next-generation optimization wave

Round 1 entry against `51022d7` for `feat/next-gen-optimizations`. Counts below use deterministic fixtures. Transfer sizes are compressed bytes.

| Optimization | Control | Enabled | Fixture |
|---|---:|---:|---|
| H2/H3 span cap | 1 × 2 MiB | 8 × 256 KiB | 32 contiguous blocks, 100 ms RTT, 2.5 MiB/s compressed per lane. The contained alias stays with its outer block. |
| Simulated H2/H3 transport | 2 GETs | 5 GETs | 1 vs 4 decode lanes, 4,096 B fetched in both cases including the first-paint request. H1 needs 1 GET. |
| Paged FirstValid mosaic | 17 blocks, 962 B | 16 blocks, 907 B | 34 lower strips cancelled before admission. Same manifest, pixels, validity, histogram and sketch with analytics enabled. |
| Legacy FirstValid mosaic | 20 blocks, 1,123 B | 20 blocks, 1,123 B | 32 lower strips cancelled before admission. The control catches up after decoding. |
| Six-scene BestByKey value reads | 6 blocks, 3,072 B | 2 blocks, 1,024 B | Two winners. Total block bytes fall from 4,608 to 2,560 on the aligned grid and from 3,456 to 1,408 on the 20 m key / 10 m value viewport. |
| Demotion tee on revisit | 1 GET, 8,203 B | 0 GETs, 0 B | A 24,576 B decoded arena and 16,406 B compressed budget. Speculative issue, hit, miss and pending counters stay at zero. |
| GPU eviction | 12 pages evicted | 12 pages evicted | A 16-slot pool retains the fine zoom-reversal anchor under motion. Off and Idle produce the same manifest as LRU. |
| Histogram cache on revisit | 1 block | 0 blocks | The predicted tile survives cache pressure with the same 180,000-bin histogram. |

## Implementation

1. **Range coalescing.** A multiplexed connection with multiple live decode lanes limits a join to one lane's compressed input for one RTT, with a floor of the largest indivisible block. The executor defaults to 100 MB/s decoded per lane and converts decoded throughput to compressed throughput using the batch expansion ratio. H1, one lane and a zero decode rate retain the network-only policy.
2. **Mosaic coverage.** The scalar interval pass can certify a whole output tile from consecutive full-width strips. It requires finite AllValid output, confirmed object identity and size, and codec-compatible statistics. FirstValid seeds the legacy frontier or checks funded page coverage in the paged renderer. Resumed donors and analytics-pinned work retain their existing handling. Stale identity, unconfirmed packs, a foreign lossy fingerprint and nodata pinholes all yielded zero initial cancellations.
3. **Key-first selection.** Each output region scans keys in canonical scene order and schedules values only for its winners. The planner checks physical disjointness, smaller key bytes, budget and guaranteed valid finite values. Masked or potentially invalid values use the single-phase reducer because a runner-up can win a hole. Telemetry counts each skipped physical value block once. Five SimNet seeds (7, 17, 123, 1093, 7751) matched every R32UI word and the full point readout on both grids, including ties and invalid keys. A separate shared-block fixture counts a 4,096 B losing block once across patches.
4. **Eviction and compressed replay.** Complete foreground TIFF shares decoded by the planner may tee into budgeted compressed storage under an active forecast. Tee entries have their own origin and validator lifecycle. Worker-owned, segmented and external JPEG decodes keep their existing ownership. GPU offscreen pages and the validity and histogram caches share a quantized expected-cost ordering, with recency and tile identity breaking ties. Off or Idle restores the existing order.
5. **Composite reduction.** Aligned rows and warped cell runs feed up to 256 lanes of values, keys and validity to the accumulator. Empty masks skip the chunk. Full masks use contiguous loops for Min, Max, Count, Mean and BestByKey. Mixed masks use the scalar validity rule. Signed zero, ties, nonfinite inputs, tail lanes and ordered f64 sums have a scalar differential test.
6. **Native JPEG upload.** The opt-in `decoders.jpegBitmap` path requires an unmasked, identity native RGB layer with no nodata, analytics or dynamic coverage. Rust validates the destination and generation. WebGL uploads the bitmap without flipping, premultiplication or color-space conversion. Manifest v4 stores gutterless array pages, so the FBO uses `copyTexSubImage3D` for each page intersection. Packed identity sRGB frames and eligible Blob bitmaps can use the path. Planar frames retain the existing WASM chroma conversion. Chromium/SwiftShader matched all 65,536 RGBA channels for both decoder backends. The Blob path used zero CPU readbacks against one for the byte path.
7. **Slim decoder and WASM.** Block layout stays available without TIFF metadata parsing. The default-on `rg-format/metadata` feature owns the parser and its TIFF dependency. The decoder-only build passes with default features disabled and has no `cogzilla-tiff` dependency. A named Twiggy audit identified the execution planner, admission loop and forecast scheduler among the largest functions. The WASM build uses size-oriented compilation for execution, planning, session and mosaic crates and Binaryen's similar-function merging and duplicate elimination. Kernel and codec crates retain their release optimization settings.

## Shipped WASM

| Build | Raw bytes | Gzip-9 bytes |
|---|---:|---:|
| Supplied baseline at `51022d7` | 3,258,789 | 1,235,124 |
| Local clean rebuild of `51022d7` | 3,259,153 | 1,235,146 |
| This entry | 2,825,135 | 1,100,820 |
| Delta from supplied baseline | −433,654 | −134,304 |
| Delta from local rebuild | −434,018 | −134,326 |

The shipped artifact has SHA-256 `6a1811fb40dd24064842003757aeb126cf71814705f3c4a4973f3466d3ce6658`. Both size measurements use the stripped Pages artifact and `gzip -9nc`. Disassembly of the named release shows packed integer comparisons, shifts, loads and stores inside `Reduction::fold_chunk`, including `i32x4.min_u`, `i32x4.max_u` and `v128.bitselect`. Twiggy's two largest code entries fell from 155,515 and 136,491 bytes in the local baseline to 107,856 and 88,463 bytes in this build.

## Verification

- `./scripts/build-pages.sh` and `python3 scripts/verify_simd.py dist/wasm/rg_wasm.wasm` passed. The named release also contains `f64x2.add` in the chunk reducer.
- `cargo check -p rg-decode --no-default-features --locked` passed. The corresponding Cargo dependency tree excludes the TIFF parser.
- `python tools/oracle/composite.py` matched 7,680 exact R32UI words against GDAL 3.12.2 and NumPy 2.5.5.
- The prefetch-off regression test preserved all 651 actions and the published digest `0x7fb1f20d3a25337e`, including the excluded-source and paced controls.
- The requested 16-file Node suite passed 365 tests, with zero failures and one optional skip. The TypeScript parity check ran. The `hyparquet` peer was unavailable locally and the registry could not be resolved. The host suite passed all 34 tests.
- The MapLibre context-restoration test forces uploads across frames and checks each sampled array texture, page table and LUT for liveness in the restored context. The original assertion could fail on `51022d7` when the renderer left the unused 2D binding empty between frames.
- `cargo test --workspace --locked` passed 619 tests, with zero failures and 1 ignored fixture exporter. The GDAL/NumPy oracle ran that exporter separately.

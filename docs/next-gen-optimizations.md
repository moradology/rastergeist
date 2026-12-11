# Next-Generation Optimizations

This document summarizes the seven performance and binary-size optimizations implemented on `feat/next-gen-optimizations`.

## 1. Parallel-Aware HTTP/2 & HTTP/3 Range Coalescing
- On multiplexed transports (`Transport::Multiplexed`) with more than one live decode lane and a non-zero `worker_decode_bytes_per_sec` (default 100 MB/s decoded per lane), the coalescer caps each joined byte range to one lane's compressed decode input per RTT, floored by the largest indivisible block.
- The executor converts decoded throughput to compressed throughput using each batch's exact compressed-to-decoded expansion ratio (clamped to at least 1 B/s when encoded bytes are non-zero so extreme ratios never disable the cap).
- HTTP/1.1, single-lane pools, and zero decode rates keep the existing network-only coalescing policy.

## 2. Pre-Decode Mosaic Occlusion Pruning
- The scalar interval pass (`Plan::prune_with_witnesses`) certifies whole native output tiles when consecutive full-width strips are proven `AllValid` and finite (`AbsVal::is_all_valid_finite()`), given confirmed source identity/size and codec-compatible block statistics.
- For `FirstValid` mosaics, certified upper tiles seed the legacy frontier or prune occluded lower strips in the paged renderer before admission, coalescing adjacent hidden strips into ranges.
- Resumed donors, analytics-pinned tiles, stale identity/size, unconfirmed packs, foreign lossy statistics, and nodata holes conservatively skip early pruning.

## 3. Two-Phase Key-First `BestByKey` Compositing
- `Plan::enable_key_first_with_stats` splits eligible `BestByKey` regions into a key-only ranking sweep followed by gated value reads only for winning scenes.
- Eligibility requires disjoint key and value inputs, smaller total key bytes than value bytes, sufficient arena budget (accounting for `retain_warm`), exact bit-identical native pixel grids when unwarped, and proven `AllValid` finite values on at least one scene.
- Losing value blocks whose final consumer is skipped are never fetched; telemetry counts each skipped physical block once (`key_first_value_blocks_skipped`, `key_first_bytes_saved`).
- Warm point inspection (`inspect_key_first`) limits its residency exemption strictly to value blocks skipped by the active render, evaluates uncovered value inputs through the expression (preserving `coalesce` semantics), and confirms out-of-view warm blocks against their local statistics or pixels.

## 4. Expected-Cost Cache Eviction & Foreground Compressed Tee
- Under an active motion forecast, complete foreground TIFF shares decoded by the planner can tee into the budgeted compressed cache (`CompressedOrigin::Tee`) with independent validator lifecycles and monotonic recency ticks, avoiding repeat GETs after decoded-arena eviction.
- GPU offscreen pages, the validity cache, and the histogram cache share a quantized expected-avoided-cost ordering (avoided transfer + decode microseconds per retained byte), breaking ties by recency and tile identity. Turning prefetch off or idle restores exact LRU/deterministic ordering.

## 5. Vectorized Composite Reductions (`Reduction::fold_chunk`)
- Aligned row runs and warped cell runs feed up to 256 lanes of values, keys, and validity masks directly into `Reduction::fold_chunk`, with a WASM SIMD128 backend (`rg-kernel/src/quad/composite.rs`) for `Min`, `Max`, `Count`, `Mean`, and `BestByKey`.
- Empty masks short-circuit immediately; all-valid chunks run contiguous SIMD loops (`i32x4.min_u`, `i32x4.max_u`, `f64x2.add`, `v128.bitselect`); mixed masks preserve exact scalar validity, signed-zero, non-finite, and tie-breaking semantics.

## 6. Direct Native JPEG Bitmap Upload
- The opt-in `decoders.jpegBitmap` path allows unmasked, identity 3-band `Uint8` JPEG native RGB layers (with no nodata, analytics, dynamic coverage, or EXIF/ICC metadata requiring color management) to upload decoded bitmaps directly into the WebGL paged array texture without CPU readback.
- Rust validates query eligibility (`bitmap_query_slots`, `bitmap_layer`, `bitmap_tile`), generation, and tile geometry before committing; WebGL uploads without flipping, premultiplication, or color-space conversion, using `copyTexSubImage3D` for padded page intersections.

## 7. Slim Decoder Feature Gate & WASM Release Profile
- `rg-format` gates TIFF metadata parsing and `cogzilla-tiff` behind the default-on `metadata` feature, allowing `rg-decode --no-default-features` to compile without any TIFF parser dependency.
- `[profile.wasm-release]` in `Cargo.toml` inherits `release` (`lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = "symbols"`) with default `opt-level = "s"` and targeted per-package overrides:
  - `opt-level = 3` for hot data-plane and codec crates: `rg-core`, `rg-kernel`, `rg-expr`, `rg-decode`, `rg-format`, `rg-transport`, `rg-wasm`, `cogzilla-codec`, `flate2`, `zlib-rs`, `zune-jpeg`, and `ruzstd`.
  - `opt-level = "z"` for the control-plane crates: `rg-exec` and `rg-session`.
  - `opt-level = "s"` (inherited) for the remaining planning/georef/index crates.
- `wasm-opt` runs with `-O3`, similar-function merging, code folding, and duplicate elimination.

# Shipping WASM size

`scripts/wasm-profiles.json` is the single source of truth for the shipped
WASM profiles: basenames, Cargo features, expected capability masks, baselines
and inclusive ceilings. `build-pages.sh`, `check-wasm-size.sh`, the demo server,
CI and the Pages workflow all read it; `js/host/wasm_profiles.js` is its runtime
mirror (sizes omitted), and `build-pages.sh` and `js/tests/wasm_profiles.test.mjs`
fail when the two disagree or when an opt-in `rg-wasm` Cargo feature is unmapped.

## Selecting a profile

`init(canvas, { features })` loads the first profile, in `display` ->
`analysis` -> `full` order, whose features cover the request. `analysis: true`
is an alias for `["zonal-stats", "contours", "stencils"]` and is unioned with
`features`. Unknown names reject `init()` before the canvas is transferred.

The worker checks the module before allocating an engine: `rg_abi_version()`
must be 6 and the analysis, source and target masks must equal the profile's
(an absent optional export reads as analysis 0, target 1). A swapped or
mis-built binary fails startup; the worker never retries with `display`.
`check-wasm-size.sh` applies the same check to every shipped binary.

| Feature | Mask bits | Capability |
|---|---|---|
| `zonal-stats` | analysis `1` | `zonalStats` |
| `contours` | analysis `2` | `contours` |
| `stencils` | analysis `4` | `stencils` |
| `format-virtual-zarr` | source `14` | `kerchunk` (`source & 3`), `icechunk` (`source & 13`) |
| `pixel-grid` | target `2` | `pixelGrid` |

`RG_WASM_FEATURES` no longer changes a shipped profile: `build-pages.sh` fails
when it is set. It still applies to an ad-hoc `build-wasm.sh OUT` without a
feature argument.

## Current shipping budget (baseline 27a3f53)

Rust 1.100.1, Binaryen `version_134.a`, `gzip -9nc` (no filename or timestamp).
Ceilings are inclusive. Both raw and gzip-9 must pass for every profile.

| Profile | Binary | Features | Baseline raw | Baseline gzip-9 | Ceiling raw | Ceiling gzip-9 |
|---|---|---|---:|---:|---:|---:|
| display | `rg_wasm.wasm` | none | 3,436,348 | 1,268,110 | 3,450,000 | 1,280,000 |
| analysis | `rg_analysis.wasm` | `zonal-stats`, `contours`, `stencils` | 3,966,481 | 1,467,406 | 4,000,000 | 1,485,000 |
| full | `rg_full.wasm` | `zonal-stats`, `contours`, `stencils`, `format-virtual-zarr`, `pixel-grid` | 4,497,184 | 1,674,292 | 4,520,000 | 1,692,000 |

The `full` baseline was measured at 80ceccd (`baselineRevision` in its profile)
with the same toolchain on macOS; the CI gate's step summary confirms the exact
Linux bytes.

### Leaf crates from crates.io, cogzilla removed (`deps/drop-cogzilla`)

Moving every moradology leaf crate to its crates.io release (cog-header 0.5,
exactcover 0.3.1, pure-proj 0.2, isoline 0.2, rastermath 0.3, deltiff 0.4, …)
and dropping `cogzilla-codec` / `cogzilla-raster`, measured against `main`
(aef9265) on the same machine and toolchain:

| Profile | `main` raw | Branch raw | Change | `main` gzip-9 | Branch gzip-9 | Change |
|---|---:|---:|---:|---:|---:|---:|
| display | 3,445,826 | 3,422,652 | −23,174 | 1,271,032 | 1,267,571 | −3,461 |
| analysis | 3,975,290 | 3,992,192 | +16,902 | 1,470,019 | 1,478,767 | +8,748 |
| full | 4,510,433 | 4,499,364 | −11,069 | 1,677,318 | 1,674,897 | −2,421 |

The analysis growth is upstream feature code on the zonal-stats path: exactcover
0.3's polygon even-odd repair and edge index (about 12 KB of named symbols),
cog-header's GDAL metadata item parsing, and exact streaming sums (about 1 KB,
exactcover 0.3.1). Building `cog-header` at `opt-level = "z"` (header parsing
runs once per source) recovered 7.7 KB on display but only 0.6 KB here, so the
analysis raw ceiling moved from 3,990,000 to 4,000,000. Its gzip-9 ceiling is
unchanged.

## Running the gate

```sh
RG_REQUIRE_WASM_OPT=1 ./scripts/build-pages.sh
./scripts/check-wasm-size.sh --dir dist/wasm          # whole shipped directory
./scripts/check-wasm-size.sh --profile display PATH   # one binary
./scripts/check-wasm-size.sh                          # build every profile, then check
node --test js/tests/wasm_size_gate.test.mjs
```

The directory check requires exactly the shipping binaries (missing, extra or
unbudgeted `.wasm` files fail), validates each with `WebAssembly.validate` and
`scripts/verify_simd.py`, and prints a markdown table with signed deltas from
the baseline and the ceiling. It also writes the table to `$GITHUB_STEP_SUMMARY`
when set, even on failure. `RG_REQUIRE_WASM_OPT=1` makes `build-wasm.sh` fail
instead of silently skipping optimization when `wasm-opt` is missing; CI and
Pages enable it and install the pinned Binaryen via `scripts/install-binaryen.sh`.

For intentional growth, compare both revisions in the same environment,
document the cost here, then update `scripts/wasm-profiles.json` and the table above.

## Historical measurements

The tables below are labeled by the revision they were measured at and are not
the current budget.

## Optional vector analysis (#197, PR 1 at 616358f)

The `contours` feature uses [moradology/isoline at `d7580c2`](https://github.com/moradology/isoline/tree/d7580c2)
directly.

The original comparison used PR 1 at `616358f` on the same machine with Rust 1.100.1,
Binaryen 134, Apple gzip 487.40.2 and the locked SIMD `wasm-release` build.
Both deltas compare the optimized modules from that run with the PR 1 display build.

| Features | Raw bytes | Raw delta | gzip-9 bytes | gzip-9 delta |
|---|---:|---:|---:|---:|
| Default | 3,391,982 | 0 | 1,252,421 | 0 |
| `zonal-stats` | 3,494,502 | +102,520 | 1,293,107 | +40,686 |
| `contours` | 3,695,601 | +303,619 | 1,364,824 | +112,403 |
| `zonal-stats,contours` | 3,793,353 | +401,371 | 1,402,108 | +149,687 |

The default module and the PR 1 display module in that run shared the SHA-256 hash
`d69f087669fc113cba06a70f91037772bdf56b6ba0738b7472ee35dc3801fd68`.
All four passed SIMD verification. The optional capability mask is respectively
0 (export absent), 1, 2 and 3. Pages ships the first and last rows.

```sh
./scripts/build-pages.sh
./scripts/build-wasm.sh /tmp/rg-contours.wasm contours
./scripts/build-wasm.sh /tmp/rg-zonal.wasm zonal-stats
./scripts/check-wasm-size.sh --profile display dist/wasm/rg_wasm.wasm
for file in dist/wasm/*.wasm /tmp/rg-contours.wasm /tmp/rg-zonal.wasm; do
  python3 scripts/verify_simd.py "$file"
  wc -c < "$file"
  gzip -9nc < "$file" | wc -c
done
node --test js/tests/{analysis_abi,analysis_worker,client_api,worker_run_state}.test.mjs
cargo test --offline -p rg-kernel --test streaming
cargo test --offline -p rg-exec --features contours --test vector_bench -- --nocapture
cargo test --offline --release -p rg-exec --features contours --test vector_bench -- --ignored --nocapture
```

The non-ignored regression measures peak heap growth for a 1024×1024
tiled U8 source without overviews sampled onto a 16×16 grid with 16 bindings.
It checks nearest and bilinear contours against a reference grid and limits
growth to 6 MiB including planning, decoded blocks and geometry.

The benchmark reports kernel timings in microseconds. It generates the input
before measuring, then times the first 16 rows, all rows including stitching,
and separate MVT encoding. Geometry bytes are calculated from the packed
wire layout. The heap meter estimates graph plus geometry growth above the
sliding raster window. The scratch column includes the executor band.
Only the separate engine replay includes planning, decode, scalar evaluation,
the largest poll and warm requests.

| 20-level ramp | Raster scratch | Peak graph + geometry | Geometry bytes | MVT bytes | Cold / warm GETs |
|---|---:|---:|---:|---:|---:|
| 256² | 21,248 | 1,073,052 | 82,340 | 10,865 | 2 / 0 |
| 512² | 42,496 | 2,138,268 | 164,260 | 21,106 | 4 / 0 |
| 1024² | 84,992 | 4,268,700 | 328,100 | 41,586 | 8 / 0 |

The 1024² 100-level terrain hit the vertex limit. All tested checkerboards
hit the edge limit. The largest observed checkerboard heap increase
was about 121 MB (256² with 100 levels). The decoded arena counter excludes this topology memory.
A limit error discards the partial result.

The six `bench_mosaic_first_paint.mjs` fixtures matched PR 1 on emitted
pixel bytes, fetch ranges, final counters, histograms and sketch summaries.
`bench_native_frame.mjs --json` produced identical GL counts. Paired timing
measurements on a loaded machine were inconclusive, including same-build
controls. In a 301-pair repeat, the upper bounds from `paired_ci.mjs`
were +1.32% for time to NativeView and +0.41% for planning on audit4,
+3.12% for strip ingestion and +2.02% for the full remote-strip pipeline
(two workers, 128 KiB slabs). Timing cannot establish a 2% bound across
all four metrics.

## Optional zonal statistics (#82, at 8d18128)

Measured on the same machine with Rust 1.100.1, Binaryen 134 and Apple
gzip 487.40.2 using the locked `wasm-release` profile at `8d18128`.
The default artifact has the same raw length as the unmodified build.
Its compressed size decreased by 17 bytes.

| Artifact | Raw bytes | gzip-9 bytes |
|---|---:|---:|
| Unmodified 8d18128 | 3,449,518 | 1,274,043 |
| Default display | 3,449,518 | 1,274,026 |
| With `zonal-stats` | 3,552,355 | 1,314,561 |
| Increment over default | +102,837 | +40,535 |

The display budget applies to `rg_wasm.wasm`. An analysis-enabled client
downloads `rg_analysis.wasm` in its place. To reproduce these historical
measurements at the revision above, run

```sh
./scripts/build-pages.sh
./scripts/check-wasm-size.sh --profile display dist/wasm/rg_wasm.wasm
for file in dist/wasm/*.wasm; do
  python3 scripts/verify_simd.py "$file"
  gzip -9nc < "$file" | wc -c
done
```

## Overview compositor size check (at 9aa6872)

The overview worktree produced the following byte counts with the same
locked Cargo dependencies and toolchain throughout. The first row is the
unmodified worktree supplied for the 9aa6872 comparison.

| Artifact | Raw bytes | gzip-9 bytes |
|---|---:|---:|
| Before overview | 3,449,631 | 1,274,371 |
| Overview with original Binaryen settings | 3,453,081 | 1,276,171 |
| Overview with shipping settings | 3,438,574 | 1,269,233 |
| Inclusive ceiling | 3,450,000 | 1,280,000 |

The original settings added 3,450 raw bytes and 1,800 gzip-9 bytes for
the feature. Lowering the one-caller inline limit from 256 to 192 and
reordering functions after `-Os` kept both outputs within budget. This
changes the optimization of the entire module. The size comparison does
not establish a runtime performance improvement.

## Earlier measurements and budget (baseline 9bdbefc)

Measured with rustc 1.100.1 (20ddd0171), Binaryen 134 and Apple gzip
487.40.2 on the same checkout and Cargo home. The build uses the locked
`wasm-release` profile for `wasm32-unknown-unknown` with SIMD128 and bulk
memory. The pre-Binaryen artifact was 6,083,905 raw and 1,493,562 gzip-9
bytes in both builds.

| Shipping artifact | Raw bytes | gzip-9 bytes |
|---|---:|---:|
| `origin/main` at `9bdbefcecfd5cbdad2eb88081e2c678ffd4bfc91` | 3,436,427 | 1,267,822 |
| After | 3,431,326 | 1,266,667 |
| Change | −5,101 (−0.15%) | −1,155 (−0.09%) |
| Inclusive ceiling | 3,450,000 | 1,280,000 |
| Remaining before ceiling | 18,674 | 13,333 |

The standalone check prints signed deltas from the baseline and each
ceiling. It exits 1 if either measurement exceeds its limit. The limits
allow roughly 0.5% raw and 1% compressed growth for toolchain, source
path and gzip implementation differences. For intentional growth,
compare both revisions in the same environment and document the cost
before changing a ceiling.

The extra Binaryen `-Os` pass after `-O3`, merging, folding and duplicate
elimination saved 5,021 raw and 1,086 gzip-9 bytes. Removing the
`producers` custom section saved another 80 raw and 69 compressed bytes.
The data section stayed byte-identical. Function and local reordering
alone saved 15,382 raw bytes but grew gzip-9 by 6,797, so it was omitted.
Explicit memory packing gave no further savings.

Verification compared module imports and exports and all 1,024 bytes of
each LUT through the JS ABI before and after the change, covering
`ColormapName::ALL`, grey, ndvi, nlcd, worldcover and all six numeric IDs.
The unknown-name case returned null. `scripts/verify_simd.py` also passed.
These checks do not measure runtime throughput.

## What stays in the bundle

The six numeric ramps in `rg-session/src/prepare.rs` are only one entry
point. The worker also calls `Abi.rampLutByName` (command 75), which reaches
`rg_session::ramp_lut_by_name` and `ColorRamp::from_name`. The STAC mosaic
demo offers `turbo` and `viridis_r`, and the session and JS client tests
exercise those names. Rust callers can also use the re-exported
`rg_kernel::ColormapName` directly.

The pinned `cmaps` revision `98d1eba` already has granular features.
Its default `catalog` includes matplotlib, scientific and rio, transitively
enabling core, colorbrewer and cmocean. The 211 canonical catalog names
plus grayscale make 212 entries. NDVI aliases ColorBrewer's RdYlGn.
The five embedded palette files total 82,018 bytes before linking and
already use delta coding and shared reversed tables. Trimming any family
would remove supported names. Keep the full catalog, including the
separate Rastergeist NLCD and WorldCover ramps alongside it.

The release profile already strips symbols and uses fat LTO, one codegen
unit and abort-on-panic. `cargo tree --locked -p rg-wasm --target
wasm32-unknown-unknown -d` reported no duplicate versions. The debug
formatting in the WASM boundary's payload comparison is test-only.
See the JPEG audit below for earlier measurements.

## Largest 15 items at 9bdbefc

The stripped module's code section payload is 3,079,166 bytes (89.60%),
and its data section payload is 347,550 (10.11%). The other 9,711 bytes
include the module header, section framing, types, exports and metadata.

| Rank | Shipping item | Twiggy shallow bytes | Attribution |
|---:|---|---:|---|
| 1 | code[3090] | 53,576 | `rg_exec::Engine::plan_step` |
| 2 | code[23] | 31,609 | `rg_exec::Engine` drop glue |
| 3 | data[0] | 28,463 | Mixed read-only data including TIFF errors and source paths |
| 4 | data[1481] | 26,980 | Numeric read-only data (`.rodata.1480`) |
| 5 | code[2991] | 25,680 | `rg_exec::Engine::execute_next_ready_unit` |
| 6 | code[4620] | 23,149 | `pure_proj::transform::batch::transform_points_soa` |
| 7 | code[5027] | 21,676 | `deltiff::predictor3::RowCodec::decode_row_chunky_in_place` |
| 8 | code[5062] | 20,075 | `deltiff::rows::decode_row_p2` |
| 9 | code[367] | 19,378 | `rg_session::Session::apply_command` |
| 10 | data[1480] | 18,965 | Numeric read-only data (`.rodata.1479`) |
| 11 | code[3237] | 18,392 | `rg_exec::band_pool::BandPools::plan` |
| 12 | code[4975] | 17,729 | `rg_format::zarr::meta::ZarrIndex::build` |
| 13 | code[3277] | 17,396 | `rg_exec::Engine::admit_units` |
| 14 | code[5301] | 16,880 | `zune_jpeg::JpegDecoder::parse_entropy_coded_data` |
| 15 | code[5604] | 16,847 | Unnamed helper called by `pure_proj::Projection::try_inverse_deg` variants |

At the baseline revision, run `./scripts/build-wasm.sh` followed by
`twiggy top -n 15 target/wasm32-unknown-unknown/release/rg_wasm.wasm`.
The table uses Twiggy 0.8.0's shallow accounting on that file. These
counts exclude callees and do not predict independent gzip savings.
Match the unique sizes and item kinds against `./scripts/wasm-size.sh`,
which retains names in a separate build. Indices can shift and name
subsections are absent from shipping. The last row uses
`twiggy paths -d 3 target/wasm-size/wasm32-unknown-unknown/wasm-release/rg_wasm.opt.wasm 'code[5605]'`
on the named baseline. The two numeric segments have no verified crate
owner.

## JPEG path audit (PR-46 era, `rg_wasm.wasm`)

Run `./scripts/wasm-size.sh` for a `twiggy top -n 30` / `twiggy dominators -d 4` report. It builds with
`CARGO_PROFILE_RELEASE_STRIP=none` and `+simd128`, then runs `wasm-opt -O3 -g`. The sizes it prints include
debug and name sections. Use it for attribution, not for shipped size.

### Shipped size (`scripts/build-pages.sh`, stripped, `wasm-opt -O3`)

| | raw | gzip-9 |
|---|---:|---:|
| before (PR-46) | 2,102,985 | 812,823 |
| after | 1,777,220 | 695,993 |
| delta | -325,765 (-15.5%) | -116,830 (-14.4%) |

### Report build (`wasm-size.sh`, symbols kept)

| | raw | gzip-9 |
|---|---:|---:|
| before | 4,084,836 | 1,189,346 |
| after | 3,702,157 | 1,064,226 |

### What was trimmed

Before, `rg-format`'s JPEG path called `cogzilla_codec::decode_tile_rows_exact_unmasked`. That function
branches on `BlockLayout.compression` at runtime, so the linker kept every arm even though `rg-format`
has its own streaming decoders for the other codecs. Top offenders in `twiggy top`:

- `cogzilla_codec::predictor::pred2::reconstruct_u8`: 19.1 KB
- `image_webp::lossy::Vp8Decoder::decode_frame_`: 11.7 KB, plus about 40 KB more of image-webp
  (loop filter, lossless transforms, yuv, alpha)
- `cogzilla_codec::predictor::pred3::reconstruct_complex_float_impl`: 10.0 KB, and further pred2/pred3/pred1 variants
- `cogzilla_codec::ThreadCodecState` and `decode_tile_rows_exact_impl`, plus LZW

`jpeg.rs` now calls `zune-jpeg` directly. It keeps the same JPEGTables splice, colorspace selection and
MCU-padding handling as the cogzilla helper. After the change there are no `image_webp` symbols and no
`cogzilla_codec::predictor::*` in the binary.

Features could not be trimmed instead. `cogzilla-tiff` hard-enables `cogzilla-codec/{deflate,zstd,jpeg,webp}`,
so `webp` stays unified in the feature graph. Removing the call site was the only way to drop the code.

### Remaining top items (after)

Debug sections aside, the largest code is `cogzilla_tiff::parser::parse_cog_inner` (26.5 KB),
`rg_mosaic::overlap::regions` (25.7 KB), `rg_exec::Engine` drop glue / `prepare_plan` / `poll`
(23 / 22 / 19 KB) and `zune_jpeg` entropy decoding (17 KB).

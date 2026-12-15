# Shipping WASM size

Run `./scripts/check-wasm-size.sh` to build and check the same stripped
`rg_wasm.wasm` that `scripts/build-pages.sh` copies to `dist/wasm/`. The
check requires Binaryen so it cannot silently measure the build script's
fallback without `wasm-opt`. To check an existing artifact, pass its path
as the only argument. Both measurements use bytes, with `gzip -9nc` for
the compressed stream to omit the filename and timestamp.

## Optional zonal statistics (#82)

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
downloads `rg_analysis.wasm` in its place. Reproduce both measurements with

```sh
./scripts/build-pages.sh
./scripts/check-wasm-size.sh dist/wasm/rg_wasm.wasm
for file in dist/wasm/*.wasm; do
  python3 scripts/verify_simd.py "$file"
  gzip -9nc < "$file" | wc -c
done
```

## Overview compositor size check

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

## Earlier measurements and budget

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
See the [earlier JPEG audit](wasm_size.md) for historical measurements.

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

# `rg_wasm.wasm` size footprint

Run `./scripts/wasm-size.sh` for a `twiggy top -n 30` / `twiggy dominators -d 4` report. It builds with
`CARGO_PROFILE_RELEASE_STRIP=none` and `+simd128`, then runs `wasm-opt -O3 -g`. The sizes it prints include
debug and name sections. Use it for attribution, not for shipped size.

## Shipped size (`scripts/build-pages.sh`, stripped, `wasm-opt -O3`)

| | raw | gzip-9 |
|---|---:|---:|
| before (PR-46) | 2,102,985 | 812,823 |
| after | 1,777,220 | 695,993 |
| delta | -325,765 (-15.5%) | -116,830 (-14.4%) |

## Report build (`wasm-size.sh`, symbols kept)

| | raw | gzip-9 |
|---|---:|---:|
| before | 4,084,836 | 1,189,346 |
| after | 3,702,157 | 1,064,226 |

## What was trimmed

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

## Remaining top items (after)

Debug sections aside, the largest code is `cogzilla_tiff::parser::parse_cog_inner` (26.5 KB),
`rg_mosaic::overlap::regions` (25.7 KB), `rg_exec::Engine` drop glue / `prepare_plan` / `poll`
(23 / 22 / 19 KB) and `zune_jpeg` entropy decoding (17 KB).

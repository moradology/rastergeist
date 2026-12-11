# Round 3 optimization finals

The submission starts at Player 4's `db16170`. All four entries contributed implementation or acceptance tests. The relative size and timing baseline is `51022d7`.

## Correctness and I/O

| Workload | Measured result |
| --- | --- |
| Warm cursor outside the new view | Warmed a 256×32 stack, narrowed it to the leftmost 32×32, then inspected source column 240. Both execution modes returned valid scene 0, raw value 17. The value block at the cursor supplies the proof. |
| Dense BestByKey | At 25,600 B, key-first and single-phase returned the same R32UI sample and D7 record, including scene 0, value 17 and three contributors. The native regression covers 40 arena budgets. An independent WASM sweep found zero lost valid records in 144 configurations. |
| NODATA holes and equal keys | With a 16,384 B arena, rendered words and complete point records matched the single-phase control with warm retention enabled and disabled. The independent WASM word oracle compared 28,672 outputs with zero mismatches. A separate Rasterio 1.5.2, GDAL 3.12.2 and NumPy 2.5.5 oracle matched all 7,680 R32UI words across native and cross-UTM grids. |
| Mixed value validity | Six scenes with four certified losing value blocks saved 2,048 physical bytes. Making three value scenes uncertain still saved 1,536 bytes. Shared physical blocks were counted once. |
| Repeated 64×64 paged FirstValid | The no-sidecar, confirmed lossless and foreign-lossy runs produced identical manifests. View 1 was 1,376 B with CRC32C `dcd98eba`. View 2 was 1,296 B with CRC32C `ed0f4d14`. All three retained the cold underlay and fetched zero blocks on repeat. |
| Positive strip savings | On the two-scene FirstValid fixture with holes in the upper overview, the strip witness reduced physical reads from 40 to 24 blocks and 20,480 to 12,288 B. It hid 32 strips and saved **8,192 B** in the legacy renderer. A per-source trace measured lower-scene reads of 10,240 B in the control and 2,048 B with the witness. Upper-scene reads were 10,240 B in both runs. The paged CRC fixture required all 16,384 cold bytes in both runs. Separate cases for stale identity, cold packs, foreign lossy fingerprints and `sqrt(b0 - 32)` rejected early pruning. |
| Compressed demotion | With the tee enabled, literal forecast-off emitted 651 actions with digest `0x7fb1f20d3a25337e`. With an active forecast, the local and worker-owned tests each fetched one 16-byte body, then replayed it with zero further GETs. The two-worker WASM integration retained 485,164 compressed bytes, evicted the decoded data, and replayed with zero new GETs. |
| Range coalescing | At expansion ratios 1, 4 and 8 the multiplexed fixture produced 2, 6 and 16 spans. H1 produced one span at every ratio. |
| Bitmap uploads | SwiftShader read back 9,216 channels from three uploads with zero mismatches. One aligned page used a direct array upload. Two padded uploads reused a single texture and FBO. After disposal both GL objects were dead, the byte ledger was zero and GL reported no error. Injected copy failure left the ready frontier and prefix untouched. |
| JPEG and expression eligibility | Full-range and limited-range planar I422 with photometric 2 both selected Zune. The metadata guard excludes EXIF and ICC from the bitmap path. Inverted RGB produced the expected 142 from source 113 in every color channel and 255 alpha. |
| Native mosaic | The real worker matched all 1,048,576 framebuffer pixels including 308,696 valid overlapping pixels. Its 8 MiB cap used 8,363,296 B and truncated 83 fine-page requests. All 48 logical tiles remained visible. |

## Composite throughput

Each timed sample made 12 calls with 40 composite passes per call. Baseline and candidate ran alternately in the same Node process using a Rust SIMD128 WASM harness at optimization level 3. Values are median milliseconds over the last 11 of 14 samples. The independent differential compared 160 cases × 270 words and 270 winner IDs, including tails, mixed validity and signed zero. All matched.

| Reducer | All valid baseline | All valid final | Mixed baseline | Mixed final |
| --- | ---: | ---: | ---: | ---: |
| Min | 27.241 | 2.433 | 24.195 | 3.121 |
| Max | 20.534 | 2.531 | 21.907 | 2.922 |
| Count | 21.158 | 2.522 | 19.419 | 3.268 |
| Mean | 22.553 | 4.119 | 19.373 | 6.167 |
| BestByKey maximum | 24.226 | 5.683 | 22.342 | 6.727 |
| BestByKey minimum | 25.984 | 6.192 | 18.906 | 10.669 |

## Decoder throughput

Each pair streamed 16 MiB of decoded UInt16 output through the exported decoder ABI in Node 24, using square Deflate tiles and the same synthetic source. Each module warmed up for three batches. Baseline and final then alternated order over 15 paired samples. A second process reversed module instantiation order for another 15 pairs. Times were measured on a shared arm64 Mac. The middle half of the ratios quantifies run-to-run variation.

| Tile side | Tiles per batch | Baseline MiB/s | Final MiB/s | Median final / baseline | Middle 50% of ratios |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 32,768 | 123.587 | 125.172 | 1.0129 | 1.0098–1.0158 |
| 64 | 2,048 | 315.336 | 315.827 | 1.0013 | 0.9984–1.0050 |
| 256 | 128 | 344.634 | 345.519 | 1.0021 | 0.9992–1.0050 |

An intermediate build measured 6.1% slower on 16×16 tiles. The shipping worker copies its 64-byte event header in one operation, caches each validated row stride and can finish a complete Deflate input without retaining another chunk’s history. Full optimization of the exported ABI and core types recovers small-tile throughput. Across 30 pairs per size, final median throughput improved by 1.29%, 0.13% and 0.21% respectively. The results apply to these three measured workloads.

## Build

The shipping profile uses size optimization by default and full optimization for the kernel, expression evaluator, format and decoder crates, transport, and all five requested codec packages. The exported ABI and core types also use full optimization. The executor and session use size level z. The native release profile stays at optimization level 3. Binaryen runs at O3 with similar-function merging, code folding, duplicate elimination and a 256-instruction single-caller inlining limit. All byte counts below use the stripped Pages artifact and `gzip -9nc`.

| Pages module | Raw bytes | gzip-9 bytes |
| --- | ---: | ---: |
| Clean local rebuild of `51022d7` | 3,259,153 | 1,235,146 |
| Supplied historical `51022d7` measurement | 3,258,789 | 1,235,124 |
| Round 3 | **2,691,716** | **1,019,667** |
| Savings against the local rebuild | 567,437 (17.41%) | 215,479 (17.45%) |
| Savings against the historical measurement | 567,073 | 215,457 |
| Headroom under the finals limits | 28,284 | 55,333 |

Rust 1.100.1 and Binaryen 134 built the module on arm64 macOS. The shipping SHA-256 is `7b3a08aedd4b75bff4c42863eb83672bf98802a4ab121bfa3828ccc91135d4b2`. `./scripts/build-pages.sh` and `python3 scripts/verify_simd.py dist/wasm/rg_wasm.wasm` both passed. The decoder-only no-default-features tree excludes `cogzilla-tiff`. The runtime JavaScript dependency set is unchanged. The composite kernels contain zero `mul_add` calls. An additional workspace formatting check reported identical pre-existing hunks on `db16170` and the final tree across 22 files.

## Browser validation

The headless browser used Chromium with SwiftShader. The sandbox denied loopback listening, so Playwright delivered requests to the existing demo server handler through request routing. The real worker, WASM, range responses, shader programs and framebuffer readbacks all ran.

All five standalone CI page scripts passed on SwiftShader. The existing numerical thresholds caught two raster-edge defects that also reproduced on the clean baseline.

| Standalone CI page | Result |
| --- | --- |
| `native_stage3.mjs` | Passed. The 65,536-pixel frame had the expected 64 holes. Resident pan used zero GETs and zero strip uploads. Context restore and auto-stretch passed. |
| `native_mosaic.mjs` | Passed after the budget assertion began checking truncated fine pages and exact CPU/GPU ledger agreement. |
| `native_raster.mjs` | Passed. The migrated v4 fixture used the original curved-seam, painter and twin-edge pixel oracles. SwiftShader returned 128 matching pixels, 15 exact or permitted edge samples and one owner at the exact tie. |
| `native_aniso.mjs` | Passed. On the near-parallel affine transform, all 14,234 reference samples retained their validity. PSNR was 53.77 dB, up from the bilinear control’s 20.46 dB. The five competition fixtures met their original PSNR floors. |
| `deep_zoom_precision.mjs` | Passed. All 12 combinations of tile span and zoom retained the correct edge coverage at both ±0.009 px phases. Maximum vertex error was 0.00000632 px, with zero frozen steps, additional GETs, strip uploads or pan geometry uploads. |

The anisotropic probe originally found 1,610 unexpected background pixels. The shader now caps the screen-coordinate correction at half a four-bit raster subpixel. For extreme magnification it uses the mesh edge to determine coverage when both the screen footprint and the distance outside the source raster fit within interpolation roundoff. That allowance is capped at 1/1,024 of a source texel. The anisotropy, raster and deep-zoom tests now exercise the actual v4 page pool and mesh. The scalar finite-value probe verifies that it is installed in the active program.

Two independently reproduced STAC test failures came from a three-pixel synthetic drag inside the click threshold and an expected worker message that omitted scene identity and radiometric fields. The updated tests exercise a four-pixel pan and assert the forwarded fields, including the scale and additive offset.

## Test totals

| Gate | Outcome |
| --- | --- |
| Locked Rust workspace | 626 passed, 0 failed, 1 ignored. The external GDAL run separately executed the ignored fixture exporter and passed. |
| Registered Node tests including SwiftShader | 629 passed, 0 failed, 1 skipped across 48 files in CI mode. The optional hyparquet peer was unavailable. TypeScript emission parity ran with the locally cached compiler. |
| Host tests | 36 of 36 passed against the shipping module, including real decode-worker eviction and inverted RGB. These are included in the registered total. |
| Standalone SwiftShader CI pages | 5 of 5 passed, including the anisotropy and deep-zoom pixel oracles. |
| Decoder dependency closure | The locked no-default-features check passed. The dependency tree contained zero cogzilla-tiff packages. |
| Source audit | The added production and test lines passed the requested checks for prohibited containers, shared buffers and placeholder implementations. |

The mobile stress test retained its five context-loss cycles, individual response deadlines and frame-time ratio requirement. Its macOS suite watchdog now permits five minutes for the shared browser lock and software rendering. The normal 90-second watchdog remains on Linux. The mobile test file passed all 61 cases on macOS. The measured 3× DPR frame time fell from 339.83 ms to 95.32 ms. On an isolated rerun with the stricter local timing limits, all seven first-paint checks passed. The slowest median planning poll was 2.24 ms, and all six scenarios matched their golden analytics.

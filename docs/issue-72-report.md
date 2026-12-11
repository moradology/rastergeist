# Issue 72 · Temporal drill and mosaic reductions

Base commit `321de85`. This change implements PR 1 and PR 2.

## Architecture and files

| Area | Implementation |
| --- | --- |
| Point series | `rg-georef/src/point.rs` resolves the same source pixel for inspection and planning. `rg-plan/src/point_series.rs` builds one scene-indexed 1×1 read per covered scene. Each block dependency ends at the clicked row. `rg-exec/src/series.rs` shares sampling between warm inspection and streamed reads, including calibration and per-scene statuses. |
| Compositing | `rg-core/src/composite.rs` classifies operators. `rg-kernel/src/composite.rs` folds exact ordered float keys, breaks best-key ties at the higher submitted scene index, and adds means in sequential f64. Render and warm composite inspection share these kernels. |
| Planning and memory | `rg-plan/src/composite.rs` models block, accumulator, reorder and output liveness. It chooses fused reads or a scene sweep and reports infeasible budgets. `rg-exec/src/composite.rs` admits one output region at a time, stages out-of-order mean inputs within the charged window, and gathers warped samples directly from admitted blocks in 16×16 cells. `rg-mosaic` and the executor gate painter omission, residency skips, frontiers and occlusion filtering on operator eligibility. |
| Outputs | Registered grids emit native strips for one derived layer. Mixed grids emit R32UI viewport patches. Histograms use the derived output. Internal mask blocks serve identity Count when integer source validity is fully determined by the mask. Other expressions and nodata-bearing inputs evaluate their actual values. |
| API and display | `rg-session`, `rg-wasm` and `js/host/{abi,worker}.js` carry ABI 4 series records and composites. `js/rastergeist.js`, the MapLibre layer and their declarations expose series and composite controls. `js/host/gl_native.js` restyles resident derived textures. The STAC helpers build dated or painter-order stacks, and the STAC demo plots click samples. A fetching drill supersedes the active render. A warm drill leaves it running. |

## Verification

| Gate | Result |
| --- | --- |
| `cargo test --workspace --locked` | 547 passed, 0 failed. One fixture exporter marked ignored ran separately through the Python oracle. |
| Requested JS integration suites plus `stack` and `composite_viewport` | 344 passed, 0 failed, 0 skipped. The run used the optional hyparquet 1.35.0 peer and TypeScript from external test tooling. |
| `node --test js/host/*.test.mjs` | 30 passed, 0 failed, 0 skipped. |
| Pages build and SIMD verification | Both passed against the shipped `dist/wasm/rg_wasm.wasm`. |
| Independent GDAL and NumPy oracle | 4,096 identical R32UI words. GDAL 3.12.2 performed nearest-neighbour reprojection via rasterio. NumPy 2.5.5 performed the reductions. |

The native and cross-UTM matrix runs all 256 network seeds for each of eight operator/key configurations. It checks complete output words, point-readout parity, the constant-key painter identity, arena bounds, and painter-only call counters. Seed 197 injects a truncated block response and explicitly resubmits the failed query on the same engine. A separate wrapped-viewport case checks cursor coordinates in another world copy. The GDAL fixture has three distinct winning scenes in each 16×16 block for both key directions.

The series tests cover mixed statuses, row cancellation, exact raw and calibrated values, plan-resolved overviews, zero-GET warm reuse, and streamed versus terminal ABI records. The 512² DEFLATE test cancels the outstanding range after reaching the requested row and consumes less than one quarter of the compressed tile. The SwiftShader test reads back the viewport texture after restyling.

## WASM size

Both builds used the repository release script and wasm-opt. All sizes are bytes.

| Artifact | Base | PR 1 + PR 2 | Delta |
| --- | ---: | ---: | ---: |
| Optimized WASM | 2,761,134 | 2,940,176 | +179,042 |
| gzip -9 | 1,053,691 | 1,124,442 | +70,751 |

## 50-scene memory measurement

Each scene contributes one 1024×1024 horizontally predicted DEFLATE uint16 tile. The output is 1024×1024 with a 32 MiB arena and warm retention enabled. The simulation reports the peak accumulator reservation. The executor measures the whole arena high-water mark.

| Operator | Measured arena peak | Peak accumulator reservation | Physical reads | Predicted refetches |
| --- | ---: | ---: | ---: | ---: |
| Min | 32 MiB | 4 MiB | 50 | 0 |
| Max | 32 MiB | 4 MiB | 50 | 0 |
| Mean | 32 MiB | 16 MiB | 50 | 0 |
| BestByKey | 32 MiB | 12 MiB | 50 | 0 |

Each run emitted 1,048,576 pixels. Issued block bytes equalled the sum of all 50 unique compressed tile lengths. Mean's reservation includes 4 MiB for one out-of-order input. Run `cargo test --locked -p rg-sim --lib fifty_scenes_fit -- --nocapture` to reproduce the measurements, and `python3 tools/oracle/composite.py` for the numerical comparison.

## Mean and scene permutation

For a fixed submitted order, Mean is bit-identical across network seeds. The tested scene permutation also produced identical words on both oracle grids. A universal one-ULP bound under scene permutation is incompatible with the required sequential f64 sum. For finite f32 inputs `[-1e30, 1e30, 1]` the mean rounds to approximately 0.33333334. Reordering the same values to `[-1e30, 1, 1e30]` yields zero.

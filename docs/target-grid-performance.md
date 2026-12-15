# Target-Grid Performance & Binary-Size Oracles (Issue #54)

This document defines the baseline commands, deterministic output oracles, WASM size budgets, and zero-regression acceptance gates for decoupling the display target grid from `EPSG:3857`.

## 1. Benchmark Suite & Commands

### A. Rust planning, mesh, projection & clipping microbenchmarks

```bash
# EPSG:3857 native view, paged scene (with/without masks), and clip masks (M01–M12 + 1024x1024)
cargo bench --locked -p rg-mesh --bench target_3857
cargo bench --locked -p rg-mesh --bench target_3857 -- --json --warmup 5 --batches 30 --batch-ms 100 > target_3857.json

# Orthographic, bearing-37°, and pitch-60°+bearing-37° page demand (nearest + bilinear)
cargo bench --locked -p rg-plan --bench page_camera
cargo bench --locked -p rg-plan --bench page_camera -- --json --warmup 5 --batches 30 --batch-ms 100 > page_camera.json
```

### B. Release-WASM COG query replay (`bench_target_3857.mjs`)

Replays the three local fixtures in `js/demo/fixtures/` (`seam_3857.tif`, `svalbard_deflate_3413.tif`, `landcover_nlcd_5070.tif`) through cold/warm renders, 80 px pan/return, 1.6x zoom/return/revisit, 20-request supersession, resident pixel inspection, 8 MiB GPU-budget constraint, and CPU-reprojected viewport queries:

```bash
./scripts/build-wasm.sh
node js/tests/bench_target_3857.mjs --wasm target/wasm32-unknown-unknown/release/rg_wasm.wasm --runs 16 --json > wasm_3857.json
```

The script auto-resolves `dist/wasm/rg_wasm.wasm` or `target/wasm32-unknown-unknown/release/rg_wasm.wasm` when `--wasm` is omitted.

### C. Existing release-WASM mosaic first-paint & size checks

```bash
./scripts/check-wasm-size.sh dist/wasm/rg_wasm.wasm
python3 scripts/verify_simd.py dist/wasm/rg_wasm.wasm
node js/tests/bench_mosaic_first_paint.mjs --wasm dist/wasm/rg_wasm.wasm --runs 30 --json
node --test js/tests/mosaic_first_paint.test.mjs
```

### D. Paired comparison (`compare-target-grid.py`)

```bash
# A/A control check (verifies exact fingerprints, zero alloc growth, no directional bias)
python3 scripts/compare-target-grid.py --baseline base.json --candidate cand.json --aa

# Strict candidate comparison (enforces median ratio <= 1.000, zero fingerprint/alloc/size regression, and sign-test power)
python3 scripts/compare-target-grid.py \
  --baseline base.json \
  --candidate cand.json \
  --baseline-wasm base.wasm \
  --candidate-wasm cand.wasm \
  --max-raw-delta 0 \
  --require-identical-wasm
```

## 2. Deterministic Oracle Fingerprints

Every benchmark emits a `rg-target-grid-bench-v1` JSON report containing both timing distributions and deterministic work/output fingerprints:

- **`rg-mesh/target_3857`**: `resolved_ifd`, ordered tile coordinates `(ifd, tx, ty, level)`, `fine_tiles`, `underlay_tiles`, `mesh_cells`, `proj_points`, `max_err_micro_px`, 64-bit FNV-1a `vertex_index_hash`, `clip_mask_hash`, `clip_proj_points`, paged scene rect/levels/anchors hash, `paged_geometry_key`, independent analytics-enabled paged view tile/geometry/clip-mask hashes, and per-op heap `allocs_per_op`.
- **`rg-plan/page_camera`**: `is_pitched`, `nearest`, `wanted_count`, per-level page counts, 64-bit FNV-1a `wanted_pages_hash` (ordered `(level, py, px)` + exact priority bits), `filter_reach_hash`, and per-op `allocs_per_op`.
- **`js/bench_target_3857`**: SHA-256 `manifest_hash`, `manifest_bytes`, ordered range-request `fetch_hash`, `get_count`, `get_bytes`, `strips`, `polls`, `plan_polls`, `native_stats`, `resident_stats`, 32-bin `histogram`, `valid`/`invalid` counts, resident `inspect` values, `peak_arena_bytes`, and `peak_wasm_bytes`.

## 3. WASM Size Budgets

| Build | Raw ceiling | Gzip-9 ceiling | Max delta vs paired baseline |
|---|---:|---:|---:|
| Default (`rg_wasm.wasm`) | 3,450,000 B | 1,280,000 B | **0 B** |
| Opt-in `pixel-grid` (PR 2/3) | 3,450,000 B | 1,280,000 B | ≤ +16,000 B (PR 2: ≤ +10,000 B) |

## 4. Three-Gate Acceptance Contract

1. **Gate 1 — Binary identity & size**: Default `rg_wasm.wasm` has `<= 0 B` growth (byte-for-byte identical under a pinned toolchain when default features are untouched) and stays under both raw and gzip-9 ceilings.
2. **Gate 2 — Deterministic work & allocations**: All oracle fingerprints match exactly across every case; `allocs_per_op` shows zero increase in existing Mercator planners; no new target-related indirect calls or per-point/per-vertex target branches in hot loops.
3. **Gate 3 — Paired timing**: No statistically significant slowdown (exact two-sided sign test with Bonferroni family-wise correction across all compared workloads at `alpha = 0.05`), candidate/baseline median ratio `<= 1.000` on changed hot code, and A/A controls show no directional system bias.

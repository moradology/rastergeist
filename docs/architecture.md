# Rastergeist ("Massless") — Unified Architectural Blueprint

Synthesized from independent architectural reviews and cross-examination across **`claude-fable-5-2`**, **`gpt-6.2-astra`**, and **`claude-opus-5-5` (high)**.

---

## 1. Core Thesis & The Four Load-Bearing Refinements

The original vision — organizing raster computation around the **flow and lifetime of data** so computation overlaps with network transfer inside a bounded working set — holds up strongly. All three reviewers independently converged on **four structural refinements** that turn it from a fragile streaming prototype into a rock-solid engine:

1. **Three granularities, nothing in between:**
   - **I/O unit = Block** (tile, strip, or chunk with its HTTP byte range).
   - **Scheduling unit = Output Unit / Patch** (compact output rectangle `[x0, x1) × [y0, y1)`, or row band for striped sources) — *not* full-width scanlines, which trigger up to a **512× LRU decode-amplification cliff** on wide tiled rasters.
   - **Compute unit = Scanline Chunk** (one row × 256–512 lanes, SoA, L1-resident) inside a unit.
2. **No whole-request or whole-block barriers — unified by a Monotone Row Watermark:**
   - Every `BlockDecoder` is **push-incremental** (`push_bytes(&[u8]) -> advances row watermark`).
   - Unit readiness is a single uniform rule: `∀ dep (block, rows): watermark(block) ≥ rows.end`.
   - Streaming codecs (uncompressed, DEFLATE/LZW/Zstd on tall strips or 1024² tiles, coalesced multi-tile GETs) advance the watermark mid-download; whole-blob codecs (LERC) jump `0 → H` on their final byte. No special-case scheduler paths.
3. **Decode throughput.** With one worker, network I/O overlaps the combined cost of decode, compute and packing. With independent decode workers, the steady-state model becomes
   $$T \approx \max(T_{\text{net}},\; T_{\text{decode}}/K_{\text{eff}} + T_{\text{xfer}},\; T_{\text{compute}} + T_{\text{pack}} + T_{\text{copy-in}}).$$
   Effective parallelism depends on admitted ranges, available worker memory and slab credits.
4. **Exact liveness & deterministic sans-IO core:**
   - A query compiles to a **static bipartite graph** of `source blocks ↔ output units` with exact dynamic pins (`pins(b)`) and static remaining uses (`uses(b)`).
   - Because the future block access order `π` is known before the first fetch, the engine can **simulate memory & I/O offline** and use **Belady's MIN** (optimal eviction) inside a query, backed by a **fixed, pre-grown WASM arena**.

---

## 2. Architecture Overview

```mermaid
flowchart LR
    Q["Declarative Query<br/>(Coverage, Grid, Expr, Sink)"] --> P["Spatial & I/O Planner<br/>(Units, Dep Graph, Order π, Budget Proof)"]
    P --> E["Sans-IO Engine<br/>(Fixed Arena, Atomic Admission, MIN Cache)"]
    JS["JS Worker Host<br/>(Fetch ReadableStream, OffscreenCanvas)"] <-->|"Raw C-ABI<br/>1 memcpy in / 0-copy out"| E
    E --> D["Incremental Block Decoders<br/>(Push bytes -> row watermarks)"]
    D --> W["Window Assembly<br/>(0-copy aligned view or halo copy)"]
    W --> VM["Chunked SIMD128 VM<br/>(256-lane SoA + 3-state validity)"]
    VM --> S["Typed Output Ports<br/>(RGBA8 / Scalar+Mask / Accumulate)"]
```

### The 5 Load-Bearing Abstractions

| Abstraction | Owns | Must NOT Know |
| :--- | :--- | :--- |
| **Plan (`rg-plan`)** | Coverage spans, output units, piecewise-affine footprints, `deps(u)`, order `π`, offline MIN simulation & feasibility proof | Codecs, expression opcodes (sees only halo radius & resampling support) |
| **BlockDecoder (`rg-format`)** | Resumable bytes → row watermark for one block (TIFF/COG IFD parser + streaming DEFLATE/LZW/Zstd) | Geography, other blocks |
| **Window & Chunk (`rg-core`)** | Contiguous SoA row views (`[f32; 256]` + `u8` byte masks + 3-state `Summary`) | Where bytes came from |
| **Kernel (`rg-expr`, `rg-kernel`)** | Typed SSA DAG, validity analysis, linear-scan regalloc, 8-byte bytecode + edge superinstructions | Geography, I/O |
| **Engine (`rg-exec`)** | Fixed pre-grown arena, engine-wide 3-tier cache (decoded → compressed → cold), atomic unit admission, work-budgeted `poll()`, telemetry ring | Pixel math, JS/browser APIs |

---

## 3. Deep-Dive Decisions

### 3.1 Expression Compilation & WASM SIMD128

Native WebGL2 views execute eligible expressions over resident band pages. Tier 1 interprets the packed register program in an aligned uniform-buffer ring. Tier 2 specializes the same instructions into GLSL and reads literals, calibration and band slots from that buffer. With `KHR_parallel_shader_compile`, the renderer polls completion and switches programs at a draw boundary. The cache holds up to 16 shapes per context. Slider updates reuse a shape when only parameters change.

- **Executor:** **Vectorized SSA bytecode VM** over `LANES = 256` (1 KiB per `f32` register, ~20 KiB total L1 working set — fits 32 KiB L1d on x86 and 128 KiB on Apple Silicon).
- **Why not runtime WASM emission (`wasm-encoder`) in v1?** Saves ~5–10% wall-clock at best (decode dominates), breaks native/WASM test parity, adds async compile latency + CSP risk + indirect table glue. Revisit *only* if a real workload spends >25% of wall-clock in VM compute (e.g., user-defined per-pixel functions).
- **Edge superinstructions (day one):**
  - Input: `load_u16_scale_offset` (critical for Sentinel-2 L2A `BOA_ADD_OFFSET = -1000`), predictor-undo + nodata sentinel → mask.
  - Core: `normdiff(a, b)`, `mul_add`, `clamp`, `select`, immediate-splat variants.
  - Output: `quantize_u8`, `lut_rgba` (SIMD quantize + scalar 256-entry gather ≈ 1 ns/px).
- **Stencils without special VM machinery:** Materialize producer windows per unit with `r`-pixel halo (only ~1.6% overhead for `r = 1` on 256² units); a 3×3 convolution is just 9 shifted `v128.load`s in the same pointwise VM.
- **Coverage masks the sink, never the sources:** A 3×3 slope on a polygon boundary must read pixels *outside* the polygon.

### 3.2 Numeric & Validity Semantics

The native shader first reconstructs each input at the fragment. The owning texel gates validity. Continuous inputs use normalized positive-weight neighbours or the footprint filter. Categorical inputs use nearest. Only absent pages can fall through to a coarser level. The program then applies calibration and arithmetic. RGB mosaic fragments claim stencil coverage only when all three outputs are displayable.

Class E covers binary32 add, subtract, multiply, comparisons, selection and validity operations on normal inputs. It requires exact bits, including signed zero. Both GPU tiers use bit classification, explicit NaN propagation and rounding barriers. Division, square root and logarithm have the bounded-error Class B contract. The CPU VM supplies cursor values, histograms and exports.

- **Explicit validity algebra (never NaN-as-nodata internally):**
  - Inside kernels: per-lane `u8` mask (`0x00`/`0xFF`) + per-chunk `Summary { AllValid, NoneValid, Mixed }`. `AllValid` skips all mask ops; `NoneValid` skips all value ops.
  - At boundaries (cache, export): 1-bit bitmaps.
  - Valid IEEE `NaN` stays valid unless declared as the source nodata sentinel.
  - Internal mask IFDs are modeled as ordinary source bands (`role: Mask`) in `deps(u)` — a unit cannot emit before its mask arrives.
- **Rules:** `a ∘ b` → `va & vb`; `where(c, a, b)` → `vc & select(c, va, vb)`; `coalesce(a, b)` → `va | vb`; `is_valid(a)` → all-valid.
- **Promotion & determinism:** Promote integer arithmetic to `f32` before ops (prevents `u16` NDVI wrap); coordinates always `f64`; **no relaxed-SIMD** (preserves bit-identical native vs WASM golden tests); merge streaming reductions in **unit-index order** (never completion order).
- **Resampling order:** Semantic default is **inputs resampled to output grid → expression runs** (because nonlinear ops like NDVI do not commute with averaging). Pin pixel-is-area vs pixel-is-point convention against GDAL from day one.

### 3.3 Memory, Deadlock Freedom, & Reprojection
- **Reserve on behalf of consumers, never producers:** Per-source bounded queues deadlock when Band A fills the pool waiting for Band B. Instead, unit `u` is admitted **atomically** (all-or-nothing) only when the arena can hold `deps(u) \ Resident + scratch(u) + fragment(u)`.
- **Six core invariants:**
  1. **Budget:** `resident + inflight + scratch + unreleased_fragments ≤ M` (enforced physically by a fixed, non-growing WASM arena).
  2. **Pin:** `pins(b) > 0 ⇒ b` is never evicted.
  3. **Release:** `uses(b) == 0 && pins(b) == 0 ⇒` moves to engine-wide warm LRU (counts as reclaimable space).
  4. **Atomic admission:** All-or-nothing per unit; coalescing happens *only* among admitted units.
  5. **Feasibility:** `M ≥ max_u footprint(u)`, enforced at plan time by recursively splitting units (or failing fast with a clear error).
  6. **Order:** Admission follows `π`; execution follows readiness; ordered sinks (PNG/GeoTIFF export) enforce a bounded reorder window `R`.
- **Three-tier engine-wide cache:** Decoded (hot) → Compressed (warm, 2–4× smaller, cheap re-decode) → Network (cold). Evict by **Belady's MIN** inside active queries, LRU for warm blocks across interactive pan/zoom/cancel.
- **Reprojection without PROJ bloat:** Approximate transforms per unit as piecewise-affine `T_u` (error ≤ 0.125 px, GDAL-style). Start with **affine-only (rotation/scale/offset)** in M1/M2 to prove splitting, MIN eviction, and resampling before adding hand-written UTM↔Web Mercator (and later optional `proj4rs`).

### 3.4 Browser Boundary & Object-Store Contract
- **No `wasm-bindgen`, no async Rust in core.** ~12 raw `extern "C"` exports + ~300 lines of TS in a dedicated Web Worker owning `OffscreenCanvas`.
- **Work-budgeted `poll(budget)`** (not wall-clock time): JS runs 2–5 ms slices and yields to the Worker task queue so `ReadableStream` callbacks and cancellation messages never starve.
- **Data movement:** One bulk `memcpy` in (`HEAPU8.set` into reserved arena slab — BYOB cannot detach `WebAssembly.Memory`); zero JS copies out (`texSubImage2D` directly from WASM linear memory view, followed by `release(token)`).
- **Strict HTTP Range contract enforced in Rust (`rg_response_begin`):**
  - Require `206` (immediately reject `200` to catch GCS decompressive transcoding / ignored ranges).
  - Verify `Content-Range` (or `Content-Length`) and delivered byte count; retry truncated `206` for the remainder.
  - Pin `ETag` (or `Last-Modified` / URL `versionId`) on the first metadata response; abort/restart on `SOURCE_CHANGED`.
- **Decode workers.** One planner owns the query, connection budget and residency ledger. Under sustained ingest load it can assign whole data ranges to dedicated workers. Each instantiates the planner's compiled module, fetches its range and transfers complete rows in recycled slabs. A slab returns after the planner copies its rows. Both topologies can decode JPEG through browser APIs, with per-IFD zune fallback. See [issue #70](https://github.com/moradology/rastergeist/issues/70).
- **Native output ports.** An atomic Manifest v4 assigns physical bands to typed array textures and carries their expression, parameters and physical level windows. Rust owns capacity, slots and eviction. The WebGL host executes the commands and uploads native strips. A successful typed-texture and UBO probe enables this path by default. Evaluated scalar and RGBA tiles serve fallback devices and expressions. The WASM accumulation port supplies numeric analytics.

---

## 4. Proposed Rust Workspace

```text
crates/
  rg-core     Ids, DType, Rect, GridSpec, Affine, Chunk/Window types (no_std + alloc, zero deps)
  rg-geo      Coverage span sets, polygon scan conversion, footprints, piecewise-affine approx
  rg-expr     Expression AST/IR, type & validity inference, optimizer, bytecode compiler
  rg-kernel   256-lane SIMD128 VM + edge superinstructions (only crate with arch intrinsics)
  rg-format   Sans-IO TIFF/COG parser (lazy TileOffsets), push-incremental BlockDecoder (DEFLATE)
  rg-plan     Query × Metadata -> static bipartite Plan, Hilbert/row-band ordering, MIN simulator
  rg-exec     Fixed arena, 3-tier cache, atomic admission, poll(budget), telemetry ring
  rg-wasm     cdylib, ~12 raw extern "C" exports (+simd128, +bulk-memory, panic=abort, LTO)
  rg-sim      Native deterministic simulation harness (SimNet) + GDAL oracle + benchmarks
js/
  host/       ~300-line TS Worker driver, Fetch manager, OffscreenCanvas WebGL2/2D renderer, builder API
  demo/       Interactive telemetry HUD (network / decode / compute / upload Chrome-trace lanes)
```

> [!TIP]
> **Determinism rule:** Never use `std::collections::HashMap` with `RandomState` inside `rg-core`/`rg-plan`/`rg-exec` (native uses random seeds, `wasm32-unknown-unknown` does not). Use `BTreeMap` or a fixed-seed hasher so native simulation tests and WASM builds are **bit-identical**.

---

## 5. Phased Roadmap

### M0 — Walking Skeleton & Deterministic Harness (~2–3 weeks)
- **Scope:** Single public Sentinel-2 COG band, native grid, DEFLATE + predictor 2, fixed arena, push-incremental decoder, `Rgba8` output to Worker `OffscreenCanvas`, telemetry ring + Chrome-trace HUD.
- **Day-1 Foundation:** Build `rg-sim` deterministic simulation harness (seeded chunk sizes, reordering, truncation, 5xx failures) + remote-read contract tests (`206` / `Content-Range` / `ETag` pinning) from week one.

### M1 — Proving the Distinguishing Idea (~4–5 weeks)
- **Scope:**
  - Two separate-file COGs (Sentinel-2 B04 + B08) → NDVI + palette via the 256-lane SIMD VM.
  - Patch-level atomic admission, range coalescing, coarse-first overview pass (with fine-never-overwritten-by-late-coarse guard), and histogram + preview dual output ports.
  - **Three M2-proofing contracts tested in M1** (no heavy algorithms yet): (1) delayed mask IFD arriving after both bands, (2) mid-flight cancellation reclaiming all leases, (3) same-CRS integer-shifted band crossing a source tile boundary.
- **Numeric Exit Criteria:**
  1. For every `rg-sim` seed: **bit-identical** output (native == WASM) and `peak_arena ≤ M`.
  2. First valid rendered fragment appears before **10% of total bytes** arrive.
  3. Full run ≤ **1.15×** `max(null-sink download, offline CPU replay)` on both throttled (20 Mbps) and fast links.
  4. Peak WASM memory stays **flat** across 1k², 4k², and full 10,980² Sentinel-2 windows (vs `geotiff.js` baseline).

### M2 — Spatial, Reprojection & Interactivity
- Affine-first reprojection (45° rotation/scale) → hand-written UTM ↔ Web Mercator via piecewise-affine `T_u`, nearest & bilinear resampling, Belady's MIN cache verification (≤1.1× predicted bytes, zero refetches when `M ≥ MIN_working_set`).
- 3×3+ stencils via halo-padded unit windows; LZW, Zstd, float predictor (3).
- Interactive pan/zoom with epoch cancellation + GPU shader restyling (`R32F` + `R8UI` port); shared-nothing multi-worker sharding.

### M3 — Ecosystem Breadth (Triggered by Evidence)
- Zarr chunks/shards, optional Rust HTTP range-aggregation gateway, streaming file-export sinks (with bounded reorder window `R`), two-pass global normalization, temporal stacks, and runtime WASM codegen *only* if VM compute exceeds 25% of wall-clock.

---

## 6. Key Founder Decisions Needed Before Scaffolding

1. **Primary killer workload:** Interactive map/viewport layer, **or** in-browser large-scale analytics/exports/temporal stacks (e.g., full-scene 10,980² NDVI, 50-scene median composites)? *(Viewport-only is ~32 MB materialized; large exports & temporal stacks are where the bounded-memory thesis shines 10–50×.)*
2. **Hosting / "no-server" stance:** Pure client-side direct object-store reads as a hard constraint, or is an optional Rust range-aggregation gateway a first-class planned component?
3. **Target deployment:** Standalone web app we control, or an embeddable JS/WASM library for third-party sites (which rules out requiring COOP/COEP `SharedArrayBuffer`)?
4. **First dataset & CRS:** Sentinel-2 L2A COGs (DEFLATE `u16`, UTM → Web Mercator), DEMs (`f32` / LERC / Zstd), or aerial RGB/NIR (JPEG/WebP)?
5. **Expression API surface:** TypeScript fluent builder emitting IR (recommended for M0/M1), a string DSL, or compatibility with an existing spec (openEO / TiTiler)?

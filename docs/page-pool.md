# GPU virtual page pool (Manifest v4)

The per-tile native path keeps one texture per resident tile and draws each tile with its
own draw call: a 48-tile view costs 48 draws, 48 texture binds and ~315 GL calls per
frame. The page pool replaces that, for single views, with one texture, one page table and
**one instanced draw per frame**, whatever the tile count.

Single views use the pool by default after the WebGL2 capability probe passes. Set
`pagedNative: false` to use the per-tile renderer. Mosaics continue to use Manifest v3.

```js
new RastergeistClient(canvas, { pagedNative: true });      // standalone worker renderer
new RastergeistLayer({ id, pagedNative: true, selfTest: true }); // MapLibre custom layer
```

Rust: `Config::paged_native`, `Cmd::SetPagedNative`, `Cmd::SetGpuLimits`. The pool is used
when the option is set **and** the WebGL2 probe verifies it (`capabilities.pagedNative`,
`capabilities.pagedReason` otherwise). Mosaics and devices that fail the probe keep
Manifest v3.

## Pieces

| Piece | Rust (decides) | JS (executes) |
|---|---|---|
| Pool: one immutable `TEXTURE_2D_ARRAY`, `R32UI` or `RGBA8`, `NEAREST` | `rg-exec/src/page_pool.rs` | `js/host/gl/page_pool.js` |
| Page table: one `R32UI` texture of per-level windows | `rg-exec/src/page_table.rs` | `js/host/gl/page_pool.js` |
| Residency: slots, eviction, budgets, row frontiers | `rg-exec/src/page_residency.rs` | none |
| Wire format | `rg-exec/src/manifest_v4.rs` | `js/host/gl/manifest_codec.js` (`readV4`) |
| Rollback of an undelivered or failed manifest | `rg-exec/src/pending.rs` (`Pending<S>`) | `manifestFailed(seq)` |
| One mesh per scene | `rg-mesh/src/scene.rs` | `js/host/gl/paged_view.js` |
| Sampling | none | `PAGED_SAMPLING_GLSL` in `js/host/gl/programs.js` |

**Page.** A `P × P` block of one IFD's texels on that IFD's own lattice, independent of
TIFF tiles: page `(px, py)` holds texels `[px·P, (px+1)·P) × [py·P, (py+1)·P)`. `P` is 256,
or 128 for small tiles or budgets.

**Slot.** Where a resident page lives: layer `slot >> 2a`, atlas cell `slot & (4^a − 1)`,
cell origin `((cell & (2^a − 1))·P, (cell >> a)·P)`. `a` is the smallest atlas exponent
whose layer count fits `MAX_ARRAY_TEXTURE_LAYERS`, so a device with 2048 layers gets one
page per layer and a device with 256 gets an atlas. Every sample is a `texelFetch`, so
cells need no padding and pages no gutters.

**Page table.** A dense table is impossible (a global DEM has millions of level-0 pages),
so each level with mapped pages gets a window of `W × W` pages at an origin page. The entry
of page `(px, py)` lives at `(px mod W, py mod W)` of the window's block; the shader
range-checks the page against the window origin, so an aliased texel can never be read as
another page. Moving a window unmaps only the pages that left. They stay resident
(*parked*) and map again with no upload.

```text
entry (zero = unmapped):  bits 0..14 slot · bits 15..23 ready rows · bit 24 VALID
```

The host keeps a CPU mirror of the table and flushes the dirty rows once per frame.

## Manifest v4

The full layout is the module doc of `crates/rg-exec/src/manifest_v4.rs`. In short: a 32 B
header, 20 B commands `[op, a, b, c, d]`, scene records (80 B + 56 B per level), then
vertices and indices. `seq` is shared with Manifest v3, so one engine can switch between
them and the host still rejects anything out of order.

Commands are applied in stream order:

```text
(CLEAR_LAYER | DROP_PAGES)?  POOL?  COMMIT*  EVICT*  UNMAP*  WIN_FREE*  WIN*  MAP*
```

`POOL` deletes the old pool and table before it allocates the new ones, so the peak is
`max(old, new)` and never their sum. A `MAP` into a slot that already holds the page is a
warm map: no upload, and `ready > 0` resumes its strips.

The strip descriptor is the v3 one. The host resolves `ifd` to a level of the installed
scene, cuts the strip at page boundaries and writes each segment with `texSubImage3D` into
the slot its page is mapped to. Only `UNPACK_ROW_LENGTH` is set; the segment start is a
subarray offset, because drivers reject `UNPACK_SKIP_ROWS` for 3D uploads.

## Sampling

One mesh covers the scene; the varying carries the reference-level texel `q`. Each level
maps it with `X_l = I_l + (phi_l + s_l · q)`, where the integer anchor `I_l` keeps the
float part small at any zoom. A texel is one of:

- **absent** — unmapped, outside the window, or its row has not arrived: fall back to the
  next coarser level;
- **nodata** — present and equal to the nodata value: authoritative, no fallback;
- **present**.

Bilinear and footprint taps cross page boundaries through the table, so seams between
pages, tiles and atlas cells are exact. Units: pool 0, colour ramp 1, page table 2.

The 2 × 2 taps of a bilinear sample that share a page with both rows arrived take a fast
path (one page-table fetch, four pool fetches); the others resolve tap by tap. Shader
compilers inline every call, so the centre, footprint and hillshade samples each loop over
a single call site of the sampler: the first SwiftShader frame of the paged pass takes
~180 ms, against ~255 ms for the per-tile pass (and ~915 ms with one call site per use).

For each fragment the shader takes both derivatives of the reference-coordinate varying
before any discard. It uses `log2(max(σmin, σmax / 16)) + lod_bias` to bracket the
desired resolution on the overview octaves derived from the IFD grids. Rust uses the
same `log2(1.15)` bias for page demand and writes it as an f32 at byte 76 of each
Manifest v4 scene. Earlier v4 records have zero in that field. Scalar and RGB reconstruction blend
in the last quarter of each interval. Nearest sampling rounds to one level. At every level
the owning texel determines availability and nodata before any filtering.

MapLibre sends the exact Mercator-to-clip matrix and drawable dimensions with each paged
query. Camera changes accumulate relative to the submitted view. Motion beyond half a
drawable pixel at any projected ground corner triggers a debounced replan.
Rust clips scene triangles in homogeneous coordinates, bounds the perspective-correct
Jacobian over screen regions and requests pages for the corresponding levels, plus the
coarse fallback. Under pool pressure the ledger reserves the root, then funds pitched
pages in nearest clip-space `w` order. For top-down views it first fits complete
coverage at a coarser level, then uses spare slots for already-resident detail. TIFF
tiles remain the units of I/O. A standalone bounds-only camera uses an orthographic
projection.

A cached pan tracks page-table changes within its sampled footprint. Ready rows entering
that footprint cause a repaint. Resident integer-pixel pans shade only the exposed strips.
Scalar lookup reads the finest resident source texel and preserves its original word.

## Invariants

- **Rust decides, host executes.** The host never chooses a slot, a page to drop or a pool
  size, and reports nothing back but strip acks and install failures.
  `js/tests/no_js_residency.test.mjs` scans the page-pool sources for residency logic.
- **Exact bytes.** `gpu_bytes = pool + page table + scene mesh`, computed in Rust from the
  same geometry the host passes to `texStorage3D`. `Cmd::PagePoolStats` /
  `counters().pagedLedger` expose the ledger's side; the tests compare it with the host's
  GL ledger after every step.
- **Rollback.** A manifest that is superseded, cancelled or reported failed restores the
  ledger bit for bit through `Pending<S>`. A manifest that fails on the host after its
  first mutation clears the renderer, and the worker resets the engine's residency.
- **Budget.** The planner's budget is `min(native_gpu_bytes, pool bytes)`, or
  `native_gpu_bytes` when the pool already holds every page of the layer, so a small layer
  never shrinks the view the planner asks for.
- **State hygiene.** `GLStateGuard` covers `TEXTURE_BINDING_2D_ARRAY` and unit 2. Context
  loss drops the pool; `relayResync` makes the engine emit `POOL` again.

## Limits of this stage

- Single views only. Mosaics stay on Manifest v3.
- One window per level: pages further apart than a window (8192 texels of that level at
  `P ≥ 128`) cannot be mapped together. A single view never needs that.
- Viewport analytics use the engine’s decoded data. The pool keeps no per-tile CPU value copy
  for analytics or lookup. HUD tile labels are off while the pool is active.
- Pixel lookup reads one texel back from the pool (`readPixels`, `RGBA_INTEGER`).
- The page table is 1 MiB for `P ≤ 128` and 256 KiB for `P = 256`.
- The MapLibre layer needs `selfTest` (the default) for `pagedNative`, since the probe is
  what verifies array-texture addressing.

## Measurements

`node js/tests/bench_native_frame.mjs`, 1920 × 1080, one frame of resident imagery:

| Scenario | Path | Draw calls | Instances | Textures | GL calls |
|---|---|---|---|---|---|
| 48 tiles | v3 | 48 | 48 | 49 | 314–315 |
| 48 tiles | v4 | 1 | 1 | 3 | 23–24 |
| 3 world copies | v3 | 4 | 12 | 5 | 50–51 |
| 3 world copies | v4 | 1 | 3 | 3 | 23–24 |
| 5 world copies | v3 | 16 | 84 | 17 | 137–138 |
| 5 world copies | v4 | 1 | 6 | 3 | 23–24 |

Tests: `js/tests/paged_manifest.test.mjs` (codec and executor),
`js/tests/paged_sampling.test.mjs` (SwiftShader oracles: seams, atlas, row frontier, absent
vs nodata, draw calls, end to end), `js/tests/worker_paged.test.mjs` (byte lockstep,
context loss), `crates/rg-sim/src/page_pool_tests.rs` (ledger against a simulated host).

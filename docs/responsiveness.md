# Responsiveness architecture

Rastergeist mosaics stay interactive from 2 to 64+ overlapping scenes because
responsiveness is enforced at every layer, not patched in a demo. The engine
bounds its planning work, the worker host bounds every synchronous stretch, the
client bounds how often work is submitted, and the catalog bounds network and
memory.

What an integration inherits, and what it opts into:

- **Automatic** for any use of `RastergeistClient`: the engine's bounded
  polls, the worker's frame slices, upload backpressure, network deadlines and
  quality governor. These run inside the worker, so no integration code is
  needed.
- **Opt-in by API choice:** submission dedup and coalescing apply to
  `requestRender` and `scheduleRender`. `render()` keeps its old
  always-post behaviour for compatibility.
- **Opt-in by component:** STAC coverage, request sharing and race-free UI
  state come from `LazyStacCatalog` and `StacViewportController`, exported as
  `rastergeist/stac` and `rastergeist/stac/viewport-controller`.

| Layer | Module | Guarantee |
| --- | --- | --- |
| Planning | `rg-plan` `MosaicFit`, `MosaicMasks`, `camera/occlusion.rs`; `rg-exec` staged planning | Every poll is bounded, even at 32+ scenes; first paint never waits on analytics masks; mask work scales with footprint edge length, not overlap area |
| Worker | `js/host/scheduler.js`, `js/host/worker.js` | No engine + GL stretch exceeds one frame slice; backpressure always has a release path; network waits are bounded |
| Client | `js/rastergeist.js` | Identical requests are not resubmitted; bursts coalesce to one trailing submission |
| Catalog / demo | `js/stac/mosaic.ts`, `js/stac/viewport-controller.js` | One search per region; abortable, time-limited, memory-bounded; UI state is race-free |

## 1. Engine: bounded polls, fast first paint and bounded overlap clipping

### Invariants

- **No poll grows with scene count.** Planning a mosaic is a sequence of
  bounded steps, and each `rg_poll` performs as many as its budget allows.
- **First paint is geometry only.** `NativeView` is published as soon as the
  layout is fitted, before any analytics mask is built.
- **Analytics stay exact.** Masks are built from the identical published
  layout and equal the per-pixel-center reference bit for bit.

### Incremental, budgeted planning (`rg-plan` `MosaicFit` / `MosaicMasks`, `rg-exec` `StagedView`)

| Stage | One step | Cost charged to the poll budget |
| --- | --- | --- |
| `MosaicFit` (geometry) | one scene view build, or one GPU-budget/scale repair, or one lower-layer re-evaluation after an opaque footprint changed | native pixels of the planned tiles |
| `NativeView` | pack and publish the manifest; the poll returns it | — |
| `MosaicMasks` (analytics) | camera clip + occlusion for 2 tiles | native pixels of those tiles |
| schedule | admission plan and arena simulation | — |

A poll's `WorkBudget` is measured in output pixels for decoding, and planning
steps are charged in the same unit. `WorkBudget::UNLIMITED` therefore plans a
query in one poll exactly as before, while the worker's 1M-pixel budget runs
about one scene fit per poll. When the budget runs out mid-plan, the poll
returns `Yield`. Driving `MosaicFit` to completion is how `MosaicLayout::build`
itself is implemented, and `MosaicLayout::clip_masks` drives `MosaicMasks`, so
the incremental and one-shot paths cannot diverge. A Rust test checks that
budgets of 1, 700 and unlimited produce the same manifest and analytics.

`poll(WorkBudget(0))` is a **dispatch-only** poll for a host whose frame
slice is spent. It returns an already built manifest, queued `Fetch`/`Cancel`
actions or the next already planned range, and otherwise `Yield`. It never
parses metadata, runs a planning step, admits units or decodes (tested by
`zero_budget_poll_dispatches_without_planning_and_staged_planning_is_incremental`).

Occluder and lower-tile footprints are padded by the mesh's measured
refinement error times the camera resolution (plus f32 rounding), so a
projected edge that bows outward between mesh vertices is never pruned.

### Bounded occlusion (`crates/rg-plan/src/camera/occlusion.rs`)

Mosaic analytics count each visible fine pixel center once: for the topmost
scene whose full-resolution raster footprint contains it. The old
implementation tested every center of every lower tile that an upper scene's
bounding box touched. That cost two checked projections per center, about
0.4 µs each in WASM, or hundreds of milliseconds per poll.

The new classifier is hierarchical:

1. **Model a block.** Over a block of lower pixel centers, the map
   lower pixel → Mercator → upper pixel is modelled bilinearly from the four
   corner centers. The exact values at the block center and the four edge
   midpoints measure the model residual. The error bound is
   `e = 4 · residual + 0.01 px`.
2. **Decide whole blocks in O(1).** The model lies in the convex hull of the
   corner values, so that hull widened by `e` encloses the true image of the
   block:
   - If the hull is inside the upper raster, the block is culled.
   - If the hull is outside, that occluder is dropped for the block and all of
     its children.
3. **Split the rest.** Undecided blocks split until they are 32 px or smaller on
   each side. Inside a leaf, each center is classified from the model.
4. **Exact tests only where ambiguous.** A center gets the exact per-center
   predicate only if it is within `e` of an upper raster edge, a stencil
   projection failed, or the residual is not finite.

Work is O(length of footprint edges inside the view). A discontinuity inside a
block, such as a branch cut or the antimeridian, shows up as a large midpoint
residual. That widens `e` until the affected centers are tested exactly.

The result is identical to the per-center reference. Differential tests in
`rg-plan` (`bounded_occlusion_matches_reference_*`) compare every tile mask bit
for bit against `exclude_occluded_reference` in these cases:

- across UTM 10N and 11N
- across the antimeridian (zones 60 and 1)
- polar stereographic
- geographic and Mercator uppers with non-square pixels, ragged tiles and
  tiles smaller than a leaf

An inside-test perturbed by 0.6 px makes them fail.

### Numbers

Run `node js/tests/bench_mosaic_first_paint.mjs` with Node 24 and the release
WASM. The setup is two-band NDVI, 512×512 tiles at 10 m, a 1024×1024 camera
and 32-bin analytics. "Slowest poll" is the slowest single `rg_poll` from
submit until planning completes (metadata, scene fits, `NativeView`, masks,
schedule). Medians over 7 runs on a macOS development machine (load average
about 4). The slowest single poll of a whole run, including 1M-pixel decode
polls, was at most 7.4 ms.

| Scenario | Before: the one planning poll | After: slowest poll | After: polls | After: submit → NativeView | Analytics |
| --- | --- | --- | --- | --- | --- |
| `audit4`: 4 overlapping single-tile scenes, UTM 10N/11N | 675 ms | 1.81 ms | 7 | 3.14 ms (NativeView poll 0.02 ms) | identical |
| `audit2`: 2 scenes, narrow cross-zone overlap | 199 ms | 0.54 ms | 4 | 1.53 ms (NativeView poll 0.54 ms) | identical |
| `heavy4`: 4 Sentinel-2-sized scenes, 25 visible tiles | 2340 ms | 1.82 ms | 15 | 7.29 ms | identical |
| `narrow2`: 2 Sentinel-2-sized scenes, 14 visible tiles | 357 ms | 1.62 ms | 9 | 4.14 ms | identical |
| `scenes16`: 16 overlapping 2×2-tile scenes | 10 370 ms | 1.23 ms | 49 | 20.1 ms | identical |
| `scenes32`: 32 overlapping 2×2-tile scenes | 14 062 ms | 1.35 ms | 97 | 40.3 ms | identical |

"Identical" means the full run's 32-bin histogram and sketch valid count equal
what the pre-change engine (06ffc56, brute-force per-pixel occlusion)
produced (`GOLDEN` in the bench; recompute them live with
`--reference <old.wasm>`). The audit measured 336 ms and 117 ms before the
change for its own `audit4`/`audit2` setups. `js/tests/mosaic_first_paint.test.mjs`
gates every planning poll at < 10 ms and the `NativeView` poll at the audit's
10 ms / 5 ms, for all six scenarios.

## 2. Worker: frame-slice scheduler and deadlock-free backpressure

All primitives are in `js/host/scheduler.js`, which has no dependencies and is
unit-tested in `js/tests/worker_scheduler.test.mjs`.

### `FrameSlice`: one wall-clock budget per event-loop turn

The default budget is 6 ms. All of this work is charged to it:

- every `rg_poll` and `rg_ingest_bytes` call (also accumulated as `wasmCpuMs`)
- strip and fragment uploads
- manifest geometry uploads

A turn ends at the next real macrotask (`MessageChannel`, which is not clamped
like nested `setTimeout`).

A message handler and an animation-frame callback are always fresh tasks, so
they also start a fresh slice (`newTurn()`).

While the slice has room, an engine `Yield` (another planning step or more
decoding ready) is polled again immediately. Once the slice is spent:

- `pumpOnce` polls with a **zero CPU budget** (dispatch-only, see above), so
  requests are never delayed, and resumes on the next macrotask.
- Readers park in `waitForSlice` before ingesting more bytes. This applies to
  foreground and retained background bytes alike.
- **Manifest installation is incremental too.**
  `NativeRenderer.manifestSteps()` is a generator that yields after the
  budget/eviction prelude and after each tile's geometry and texture. The
  worker advances it within the slice and continues on the next turn. Until it
  completes, no strip is uploaded and frames skip drawing; the drawing buffer
  is preserved, so the last frame stays on screen. Dispatch-only polls keep the
  network busy meanwhile. `manifest()` is the synchronous wrapper.

Between turns the thread runs `camera` messages and `requestAnimationFrame`. A
turn can overrun the budget by at most one unit of work.

### `PaceGate`: upload backpressure with three release paths

When a frame's upload budget is spent, the gate closes and readers park.

- **Frame.** The rAF callback opens the gate in a `finally` block, so a throwing
  `native.draw()` or an early return still releases it. `framePending` is cleared
  before drawing. A callback from a retired generation returns first and
  touches neither the new generation's `framePending` nor its gate.
- **Watchdog** (default 100 ms). A throttled or occluded worker rAF can slow
  ingestion but never park it.
- **Retirement.** A superseded run opens its gate.

Draw failures are posted as a non-fatal `renderError` event. Streaming continues
and the next frame retries.

### Network deadlines

- `headerMs` (default 20 s) bounds `fetch()` until the response headers arrive.
- `idleMs` (default 30 s) bounds each `reader.read()`. Time parked on the
  worker's own backpressure (pace gate, slices, step/throttle pacing) is never
  charged, because the clock only runs while awaiting the network.

When a deadline expires, the request is aborted and failed through
`Cmd::FetchFail { fetch, reason }` (`rg_command`). The query error then names the cause,
for example `…/scene.tif: timed out after 20000 ms waiting for response headers
from https://host`.

### Quality governor

- Bilinear tap count drops before backing resolution. The scales per level are
  `[1, 1, 0.7, 0.55]` for taps `[24, 12, 6, 1]`.
- A step that shrinks the drawing buffer needs 3 consecutive slow frames instead
  of 2.
- Backing sizes snap to an 8 px grid and only grow for a gain of at least 4% (or
  back to full size).
- Only changed axes are assigned.
- Recovery after 500 ms idle is a single jump to full quality, instead of one
  reallocation per level.

### Per-query knobs (all optional)

`sliceMs`, `paceWatchdogMs` and `fetchTimeouts: { headerMs, idleMs }`.

Telemetry is reported in `proof` as `sliceYields`, `maxTurnMs`, `resizes` and
`wasmCpuMs`. With `testHooks`, the worker also posts `sliceYield` and
`paceWatchdog` events.

## 3. Client: deduplication, coalescing and clearing (`RastergeistClient`)

| Call | Behaviour |
| --- | --- |
| `render(opts)` | Always posts; it is the backwards-compatible path. It also records the dedup key. |
| `requestRender(opts)` | Posts only if the canonical request changed. Returns `{ status: "submitted" \| "deduped" \| "queued" \| … , renderId }`. `force: true` bypasses dedup. |
| `scheduleRender(optsOrFactory, { delayMs, frame, force })` | Trailing-edge, latest-wins. A burst shares one promise that never rejects. `frame: true` fires on the next animation frame. |
| `cancel({ clear: true })` | Aborts the query and blanks the display and labels, keeping resident tiles warm, so showing the same area again needs no refetch. Plain `cancel()` is unchanged. |
| `invalidateRender()` | Forgets the key after external changes. |

The dedup key is the exact worker message without `viewportId`,
`forceReplay` and `coldReload`, serialized with sorted keys. Typed arrays are
compared by content. Style and the mesh overlay are applied live by the
worker, so `setStyle()` and `setMeshOverlay()` update the key in place instead
of dropping it. `cancel()`, `probe()`, worker errors and fallbacks drop it.

Camera moves (`setCamera`) are separate messages and never submit. A repeated
identical request therefore never restarts the worker query or resets
partially streamed tiles. `progress`, `nativeView` and `done` messages carry
the `viewportId` (`RenderResult.renderId`) of their render, so a UI can ignore
superseded ones.

## 4. STAC: production catalog and race-free controller

### `LazyStacCatalog` (`rastergeist/stac`: `js/stac/mosaic.ts`, compiled to `mosaic.js`/`mosaic.d.ts`)

- **Coverage is keyed by the search parameters** (collections, datetime, base
  query, cloud cap, limit). A covered region satisfies a request if it was
  searched with exactly the same parameters, or if its search was complete
  (`numberMatched <= returned`, or fewer than `limit` returned) with the same
  collections, datetime and base query and a cloud cap at least as loose. A
  stricter search never covers a looser one: widening `maxCloudCover` from 50
  to 80 queries again, while narrowing 80 to 50 is served from the cache.
  `isCovered(bounds, query)` and `visibleItems(bounds, query)` take the same
  query, and `visibleItems` filters cached items as the API would.
- **One POST per region.** Concurrent `ensureCoverage` calls inside an
  in-flight padded region with identical parameters share its promise.
- **Abort and timeout.** Callers can pass a `signal`, and `timeoutMs` defaults
  to 15000; the standalone `searchStac(..., { signal, timeoutMs })` has both
  too. A shared request is aborted only when every waiter has abandoned it.
  Errors are distinguishable with `isAbortError()` and `isTimeoutError()`.
- **Bounded memory.** The item cache is a true LRU with `maxItems` (default
  2000). Evicting an item invalidates every covered region whose search
  returned it, so coverage is never claimed falsely. `maxRegions` (default 256)
  bounds the region list, and contained regions merge only when the outer one
  covers the inner one's parameters.
- **Precomputed metadata.** The EPSG:3857 bbox and the numeric timestamp are
  computed once on insert. `visibleItems()` and sorting do no `Math.log`,
  `Math.tan` or `Date.parse`.

### `StacViewportController` (`rastergeist/stac/viewport-controller`, typed in `viewport-controller.d.ts`)

- **Preview first.** It renders the cached scenes before awaiting `/search`,
  then renders again with `searched: true`. Client dedup makes the second
  render free when nothing changed, and the UI still updates its status.
- **Latest wins.** Only the newest refresh renders. It reads the viewport and
  filters *after* its `await`, so slider moves made during a search are kept.
  `onDiscovery` reports `searching` / `settled`, so a UI can mark its scene
  list stale during a search.
- **Query button.** An in-flight counter keeps it disabled while any search is
  pending, so no settle order can leave it stuck.
- **Helpers.** `createStyleKeeper` keeps the last valid `vmin`/`vmax` while an
  input is transiently empty or invalid; the demo then posts no style and
  marks the input `aria-invalid`. `createFrameBatcher` coalesces pointer and
  wheel bursts to one update per animation frame. `declutterLabels` caps and
  de-overlaps tile labels at high tile counts.

## 5. Incremental pans and resident coverage (Track 16)

Rust's residency ledger assigns slots and table windows and emits ordered Manifest v4 commands. A page becomes drawable as its contributing TIFF blocks provide a continuous prefix of rows. The sampler can use a funded coarser level while finer pages stream.

**Resident coverage.** The planner checks registered upper-scene footprints at the levels the shader may sample. It includes the filter reach around a lower page. An upper page can certify coverage after all contributing rows arrive and every value is valid. A pending witness can defer a lower fetch. Missing coverage, nodata or uncertain registration leaves the lower data eligible for streaming.

**Analytics.** Native-center masks identify the exact pixels needed for viewport reductions. Display occlusion never removes an outstanding analytics dependency. A standalone R32UI pool can supply resident words in bounded readback strips. Rust computes the sketch and histogram.

**Context restore.** The worker resets the ledger and reinstalls the pool before sending page mappings and strips. See [page pool architecture and measurements](page-pool.md).

## Adopting it in a new demo

```js
import { RastergeistClient } from "rastergeist";
import { LazyStacCatalog } from "rastergeist/stac";
import { StacViewportController, createFrameBatcher } from "rastergeist/stac/viewport-controller";

const client = new RastergeistClient();
await client.init(canvas);
const catalog = new LazyStacCatalog({ timeoutMs: 15_000, maxItems: 2000 });
const formula = "(nir - red) / (nir + red)";
const controller = new StacViewportController({
  catalog,
  getBounds: () => camera.bounds3857(),
  getFilter: () => ({ maxCloudCover: Number(cloud.value), maxScenes: 32 }),
  render: ({ mosaic, scenes, formulaEnv }) => {
    if (!scenes.length) return client.cancel({ clear: true }); // nothing matches
    client.requestRender({ mosaic, formula, env: formulaEnv, bounds: camera.bounds3857(),
      width: view.width, height: view.height, vmin: -1, vmax: 1 });
  },
  queryButton,
  setStatus: (text) => { status.textContent = text; },
});
// Camera moves never submit; batch them per frame and refresh coverage after.
const moveCamera = createFrameBatcher(() => client.setCamera(camera.bounds3857(), view.width, view.height));
canvas.addEventListener("pointermove", (e) => { pan(e); moveCamera.request(); });
// Slider bursts: at most one refresh per frame (createFrameBatcher); a refresh whose
// mosaic is unchanged posts nothing, because requestRender dedups identical requests.
// (Or coalesce renders directly with client.scheduleRender(build, { frame: true }).)
const refresh = createFrameBatcher(() => void controller.refresh());
cloud.addEventListener("input", () => refresh.request());
for (const kind of ["context", "error", "renderError"]) client.on(kind, showAlert);
```

Checklist:

1. Drive the worker through `RastergeistClient`, never `new Worker`.
2. Submit from UI controls with `requestRender` or `scheduleRender(..., { frame: true })`.
   Keep `render()` for explicit refreshes.
3. Move the camera with `setCamera` on pointer and wheel events, batched with
   `createFrameBatcher`. Cache the view size with a `ResizeObserver`.
4. Surface the `context`, `error` and `renderError` events. Clear an empty
   result with `cancel({ clear: true })`.
5. For STAC, use `LazyStacCatalog` with `StacViewportController`. Move the
   camera for presets with `setCamera` immediately, then `refresh()`.

## Verifying

```sh
cargo test --workspace --locked
cargo build --release --target wasm32-unknown-unknown -p rg-wasm
./scripts/build-pages.sh && node --test js/tests/*.test.mjs
node js/tests/bench_mosaic_first_paint.mjs            # add --reference old.wasm to compare
RG_TYPESCRIPT=<path to a typescript package> node --test js/tests/stac_catalog.test.mjs   # exact tsc parity
```

## Measuring MapLibre raster coverage

Build with `./scripts/build-pages.sh`. With Playwright and Chromium installed,
run `node js/tests/nlcd_bench.mjs` from the repository root. Set `RG_DIST` to
compare an older built bundle with the same camera path. This opt-in benchmark
reads the public NLCD 2024 COG over the network.

The test uses the MapLibre camera harness and the real worker and WebGL2 layer.
It reads alpha from a transparent 1024 × 640 canvas each frame. Pixel readback
synchronizes the GPU and adds overhead. These timings exclude the basemap and
page startup. Nonzero alpha includes coarse overview coverage. The chosen
inland views should have data everywhere.

Each JSON line describes a camera step. For jumps, `frames` records changes
as [elapsed milliseconds, percent covered] rounded to 0.1 percentage points.
`ms` ends after worker completion and upload drain. Compare `sha256` between
builds on the same GPU to check final pixels. For 1.2 second drags, `min` and
`mean` measure coverage during motion, and `settle` measures the wait after
motion stops. `requests` counts browser requests including superseded work.
`repeats` counts identical Range headers across the run. Use `ranges` to
check partial overlaps too.

### NLCD results on macOS with Chromium and Metal

Six runs per build compared 10a6a0b with the HTTP cache change. Three runs
per build also recorded hashes for nine stationary views. All matched across
builds. Live network latency varies, so these medians are reference measurements.

| Metric | Before | After |
| --- | ---: | ---: |
| Cold coverage rounded to 100% | 1,394 ms | 842 ms |
| Cold completion, 13 GETs and 2,253,795 bytes | 2,290 ms | 1,185 ms |
| Three-degree pan completion, 3 GETs | 437 ms | 248 ms |
| Zoom from 6.31 to 8.8 completion, 6 GETs | 842 ms | 466 ms |

In a separate camera timing comparison the cached nine-degree sweep submitted
4 plans at 350 ms, 11 at 120 ms and 19 at 65 ms. Minimum coverage rose from
78.5% to 95.3% to 97.8% or better in two trials per setting. All three used
zero GETs. The 65 ms path trades more worker planning for better coverage.
It applies only after a fast zero-GET plan with no pending uploads, using
default timing. A long jump or fast drag into uncached territory can still
show gaps until new data arrives.

## Testing cache pressure and STAC revisits

Run `cargo test -p rg-sim --lib demand_pressure -- --nocapture` for the
deterministic comparison. Each trace has its own byte ceiling, holds the
decoded arena fixed and disables prediction. The simulator supplies real
Deflate blocks, checks every repeated tile against the first decoded bytes,
and reports physical GETs including any coalescing. These network cost
measurements exclude browser rendering time.

Compared with the demand cache at a4001c3, the admission policy reduced
requests from 1,295 to 1,144 across 21 traces. The first six traces went
from 2,821,832 to 2,165,592 bytes. The other 15 went from 8,014,331 to
7,407,309 bytes. The combined reduction was 11.7% by bytes. These traces
guided development, so results on other navigation paths may differ.
Three traces cost one extra 8,203-byte block each. Burst and bookmarks
each added one GET. Stops transferred more bytes in the same 61 GETs.

The policy keeps at most 4,096 recent keys and checks that enough victims
can be removed before discarding any. It protects frequently reused
blocks across scans, then temporarily favors recent use when quick
refetches or a reversal suggest that bias has become expensive.
The extra bookkeeping and lookups add work under cache pressure.

For a live test, start `node js/demo/server.mjs` and run
`node js/tests/stac_revisit_bench.mjs` with Playwright Chromium installed.
Pass the server origin as the first argument for a different port. The
benchmark counts STAC POSTs and raster range requests across a cold Tahoe
view, one zoom into finer imagery and three visits back to loaded views.
New detail can need new blocks. The demo reuses a successfully discovered
parent viewport for nested zooms while its catalog entry remains valid.
Query and Reset explicitly refresh discovery. They can reuse unchanged
imagery. This does not guarantee complete discovery of every scene under
a narrower search after a truncated result.

The STAC demo uses a 64 MiB decoded arena ceiling for its default eight-scene
stack. The competition used identical budgets across entries. All retention
is bounded, and eviction, source changes or a page reload can require more
network reads.

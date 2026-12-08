# Responsiveness architecture

Rastergeist mosaics stay interactive from 2 to 64+ overlapping scenes because
responsiveness is enforced at every layer, not patched in a demo. The engine
bounds its planning work, the worker host bounds every synchronous stretch, the
client bounds how often work is submitted, and the catalog bounds network and
memory. A new demo or integration that uses `RastergeistClient` (and, for STAC,
`LazyStacCatalog` + `StacViewportController`) gets all four by default.

| Layer | Module | Guarantee |
| --- | --- | --- |
| Planning | `rg-plan` `camera/occlusion.rs`, `rg-exec` two-phase planning | First paint never waits on analytics masks; mask work scales with footprint edge length, not overlap area |
| Worker | `js/host/scheduler.js`, `js/host/worker.js` | No engine + GL stretch exceeds one frame slice; backpressure always has a release path; network waits are bounded |
| Client | `js/rastergeist.js` | Identical requests are not resubmitted; bursts coalesce to one trailing submission |
| Catalog / demo | `js/stac/mosaic.ts`, `js/stac/viewport-controller.js` | One search per region; abortable, time-limited, memory-bounded; UI state is race-free |

## 1. Engine: fast first paint and bounded overlap clipping

### Invariant

The `rg_poll` that returns `NativeView` does geometry work only. Viewport
analytics (histogram and sketch) still converge to the exact per-pixel-center
result.

### Two-phase planning (`rg-exec`, `StagedView`)

An analytics query (`Target::Mosaic` or `Target::Camera` with a histogram) is
planned in two polls:

1. **Geometry.** Build the layout (`MosaicLayout::build` or
   `plan_native_view_with_residency`), record native stats and publish the
   manifest as `NativeView`. The layout is stashed in `ActiveQuery::staged`.
2. **Analytics and schedule.** On the next poll, build the clip masks from that
   same stashed layout, select histogram layers and schedule the execution plan.
   Execution then continues in that poll as usual.

The host can upload meshes and draw underlays immediately. The masks come from
the identical published geometry, so splitting the work changes latency but
never results. In-flight retained ranges are reconciled only once the plan
exists. `poll` always returns a pending manifest before starting phase 2.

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

Run `js/tests/bench_mosaic_first_paint.mjs` with Node 24 and the release WASM.
The setup is two-band NDVI, 512×512 tiles at 10 m, a 1024×1024 camera and
32-bin analytics. Each cell gives the median, with min–max in brackets.

| Scenario | Before: NativeView poll | After: NativeView poll | After: next poll (masks + schedule) | Analytics |
| --- | --- | --- | --- | --- |
| `audit4`: 4 overlapping single-tile scenes, UTM 10N/11N | 675 ms (641–1413) | 1.74 ms (1.58–2.76) | 2.94 ms | identical |
| `audit2`: 2 scenes, narrow cross-zone overlap | 199 ms (183–228) | 0.80 ms (0.69–1.02) | 0.69 ms | identical |
| `heavy4`: 4 Sentinel-2-sized scenes, 25 visible tiles | 2340 ms (2232–2980) | 8.23 ms (6.91–11.34) | 6.06 ms | identical |
| `narrow2`: 2 Sentinel-2-sized scenes, 14 visible tiles | 357 ms (339–378) | 4.80 ms (4.67–6.03) | 2.68 ms | identical |

These numbers are from a macOS development machine under background load
(load average about 15): 15 runs after the change, 7 before. An earlier run at
lower load gave similar medians (`audit4` 2.2 ms, `audit2` 0.84 ms). For the
same scenarios, the audit measured 336 ms and 117 ms before the change on its
own machine.

"Identical" means the full run's 32-bin histogram and sketch valid count equal
the values the pre-change engine produced (`GOLDEN` in the bench; recompute
them live with `--reference <old.wasm>`). In the stress scenarios, most of the
remaining NativeView time is mesh layout. That work was already there with
analytics off.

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

Once the slice is spent:

- `pumpOnce` keeps polling with a **zero CPU budget**. The engine still hands
  out queued `Fetch`/`Cancel` actions, so requests are never delayed, but it
  defers decoding. Pumping resumes on the next macrotask.
- Readers park in `waitForSlice` before ingesting more bytes. This applies to
  foreground and retained background bytes alike.

Between turns the thread runs `camera` messages and `requestAnimationFrame`. A
turn can overrun the budget by at most one unit of work.

### `PaceGate`: upload backpressure with three release paths

When a frame's upload budget is spent, the gate closes and readers park.

- **Frame.** The rAF callback opens the gate in a `finally` block, so a throwing
  `native.draw()` or an early return still releases it. `framePending` is cleared
  before anything can return.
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
`rg_fetch_fail(handle, id, msg, len)`. The query error then names the cause,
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

## 3. Client: deduplication and coalescing (`RastergeistClient`)

| Call | Behaviour |
| --- | --- |
| `render(opts)` | Always posts; it is the backwards-compatible path. It also records the dedup key. |
| `requestRender(opts)` | Posts only if the canonical request changed. Returns `{ status: "submitted" \| "deduped" \| "queued" \| … }`. `force: true` bypasses dedup. |
| `scheduleRender(optsOrFactory, { delayMs, frame, force })` | Trailing-edge, latest-wins. A burst shares one promise that never rejects. `frame: true` fires on the next animation frame. |
| `invalidateRender()` | Forgets the key after external changes. |

The dedup key is the exact worker message without `viewportId`,
`forceReplay` and `coldReload`, serialized with sorted keys. Typed arrays are
compared by content. Style is keyed separately, so a native `setStyle()`
updates the key in place.

Camera moves (`setCamera`) are separate messages and never submit. A repeated
identical request therefore never restarts the worker query or resets
partially streamed tiles.

## 4. STAC: production catalog and race-free controller

### `LazyStacCatalog` (`js/stac/mosaic.ts`, compiled to `mosaic.js`/`mosaic.d.ts`)

- **One POST per region.** Concurrent `ensureCoverage` calls inside an
  in-flight padded region share its promise.
- **Abort and timeout.** Callers can pass a `signal`, and `timeoutMs` defaults
  to 15000. A shared request is aborted only when every waiter has abandoned
  it. Errors are distinguishable with `isAbortError()` and `isTimeoutError()`.
- **Bounded memory.** The item cache is a true LRU with `maxItems` (default
  2000). Evicting an item invalidates every covered region whose search
  returned it, so coverage is never claimed falsely. `maxRegions` (default 256)
  bounds the region list, and contained regions merge.
- **Precomputed metadata.** The EPSG:3857 bbox and the numeric timestamp are
  computed once on insert. `visibleItems()` and sorting do no `Math.log`,
  `Math.tan` or `Date.parse`.

### `StacViewportController` (`js/stac/viewport-controller.js`)

- **Preview first.** It renders the cached scenes before awaiting `/search`,
  then re-renders. Client dedup makes the second render free when nothing
  changed.
- **Latest wins.** Only the newest refresh renders. It reads the viewport and
  filters *after* its `await`, so slider moves made during a search are kept.
- **Query button.** An in-flight counter keeps it disabled while any search is
  pending, so no settle order can leave it stuck.
- **Helpers.** `createStyleKeeper` keeps the last valid `vmin`/`vmax` while an
  input is transiently empty. `createFrameBatcher` coalesces pointer and wheel
  bursts to one update per animation frame.

## Adopting it in a new demo

1. Drive the worker through `RastergeistClient`, never `new Worker`.
2. Submit from UI controls with `scheduleRender(..., { frame: true })` or
   `requestRender`. Keep `render()` for explicit refreshes.
3. Move the camera with `setCamera` on every pointer or wheel event, batched with
   `createFrameBatcher`. Cache view size with a `ResizeObserver`.
4. Surface the `context`, `error` and `renderError` events in the UI.
5. For STAC, use `LazyStacCatalog` with `StacViewportController`. Pass presets
   through `setCamera` immediately, then `refresh()`.

## Verifying

```sh
cargo test --workspace --locked
cargo build --release --target wasm32-unknown-unknown -p rg-wasm
./scripts/build-pages.sh && node --test js/tests/*.test.mjs
node js/tests/bench_mosaic_first_paint.mjs            # add --reference old.wasm to compare
```

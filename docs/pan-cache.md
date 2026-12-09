# GPU pan cache

Panning over resident imagery used to re-run the full native fragment shader for
every canvas pixel on every frame, up to 24 bilinear taps of four `R32UI` fetches per
overlapping scene. With the pan cache, the standalone worker renderer
(`NativeRenderer` with `{ panCache: true }`) shades only the pixels a pan exposes. A
3-pixel drag on a 1920-pixel-wide view re-shades about 0.2% of it.

## Ring buffer

The cache is one `RGBA8` texture and framebuffer the size of the drawable. It works as
a ring: view pixel `(i, j)` is stored at texel `((ox + i) mod W, (oy + j) mod H)`.

- **Pan frame.** The integer shift `(dx, dy)` advances the ring origin `(ox, oy)`. The
  newly exposed pixels form at most one vertical strip (`|dx|` columns, full height)
  and one horizontal strip (`|dy|` rows, remaining columns). Each strip covers at most
  four ring pieces because of the wrap. For each piece, the renderer:
  - sets a viewport offset by whole ring sizes,
  - sets `SCISSOR_TEST` to the piece and clears it to the background,
  - narrows the scissor to the rows whose pixel centers lie inside the display cap
    (`|y| < CAP`),
  - draws only the resident tiles whose world copies meet the piece. A tile is
    culled before any binding happens.
  Interior pixels are never shaded again.
- **Present.** One full-screen triangle fetches the ring with integer `texelFetch` and
  wrap-around. It does no filtering, so the copy is exact.
- **Full frame.** The whole view is shaded into the ring at origin `(0, 0)` and then
  presented. The result is the legacy draw, written to the ring.
- **Direct frame.** The legacy path, drawing straight into the bound framebuffer. It is
  used while there is no ring and for bypasses.

The mesh overlay is drawn over the presented ring every frame, so its grid and row
frontier stay live.

## Snap while moving, settle exact

A blit can only move pixels by whole pixels. The renderer keeps a lattice anchored at
the f64 camera of the last full frame (`ax0, ay0, ax1, ay1`), plus the view's integer
offset `(kx, ky)` from that anchor. For each new camera `[x0, y0, x1, y1]`:

1. **Same zoom.** The spans must match the anchor to within `PAN_EPS` = 2⁻¹² pixels
   across the whole view.
2. **Shift from the anchor.** `fx = (x0 − ax0) · W / spanX`, and likewise `fy`, are
   computed from the anchor every frame and never accumulated. The ring moves to
   `(kx, ky) = (round(fx), round(fy))`.
3. **What is shown.** The frame shows the lattice camera `anchor + (kx, ky) · pixel`.
   Exposed strips are shaded for that same camera, so they continue the retained
   pixels exactly. Retained pixels are never resampled.
4. **Snapped frames.** If `|fx − kx|` or `|fy − ky|` exceeds `PAN_EPS`, the frame is
   `snapped`: during motion it sits at most half a device pixel from the request, and
   that offset is the current frame's own rounding, never a sum. DPR 1.25/1.5,
   trackpads and governor-scaled drawables all pan on the ring this way.
5. **Settle.** `draw(..., exact = true)` on a snapped view draws one full frame at the
   exact requested camera and re-anchors there. The worker sends it 100 ms after the
   last snapped frame. A new camera message restarts that clock, and the settle is
   skipped if an exact frame (for example a readback) has already settled the view.
   Whole-pixel pans are never snapped, so they need no settle.
6. **Unchanged camera.** A redraw of the same camera (label refresh, idle frame,
   readback) re-presents the ring with nothing shaded. Only `draw(..., { repaint: true })`
   shades it in full. The worker asks for that when a host re-sends the current camera,
   which keeps the frame-time governor's samples real.

Twenty noisy requests (each `+1e-4 px` off) stay `1e-4 px` from the lattice; they never
drift to `2e-3 px`.

## What the tests prove

`js/tests/gpu_pan_cache.test.mjs`, SwiftShader WebGL2 oracle: 261 frames over ten
scenarios. Two of them are steady drags (1.3 px per frame, and a 2.7 px per frame
diagonal); the others cover minified anisotropic, magnified, display cap, antimeridian,
RGBA8, mosaic with underlays, settled mosaic, and mesh overlay. Each is compared with a second renderer
that has no pan cache:

- every retained pixel of a ring frame is bit-identical to the previous frame shifted
  by the ring's whole-pixel step;
- every pixel shaded in a frame (exposed strips, and full or direct frames) is
  bit-identical to a cold draw at the camera the frame shows;
- every settle frame shows exactly the requested camera and equals its cold draw.

By induction, each cached pixel equals a cold draw at the camera that shaded it, moved
by whole pixels. After priming, the 1.3 px and 2.7 px drags stay on the ring for 34 of
34 and 24 of 24 frames.

Against a cold draw at the shown camera, a carried pixel can differ only where the
legacy renderer is not itself invariant under a whole-pixel translation. GPU vertex
snapping happens relative to the camera-relative float32 origin, so isolated mesh-edge
or nodata-boundary pixels can resolve differently. The oracle measures that as a
control: 42 such pixels out of 4.2 M compared, while the legacy renderer itself changed
30 pixels under the same translations.

A second oracle runs five `WEBGL_lose_context` / `webglcontextrestored` cycles on a
settled cache. Every WebGL object is counted at create and delete. Each cycle leaves 0
objects after `dispose()`, and each settled frame equals its cold draw and cycle 1.

## Invalidation and bypass

The ring is reused only when nothing it shows has changed. These events force the
next frame to be full:

| Event | Reason (`frame.miss`) |
| --- | --- |
| `style()` with a new range, resample, discrete flag or LUT (an unchanged resend is ignored) | `style` |
| `upload()` of any strip (its texels and neighbour gutters are not in the ring yet) | `upload` |
| `commit()` after strips arrived | `commit` |
| `clear()`, `layer()` change, `setScenes()` change (keys compared element-wise) | `clear`, `layer`, `scenes` |
| `manifest()`/`commit()`/`trim()` that changes the painter groups or tiles meeting the cached view | `drawList` |
| eviction or new geometry of a tile meeting the cached view | `evict`, `geometry` |
| zoom, drawable resize, `meshOverlay` toggle, quality governor tap change | `zoom`, `resize`, `meshOverlay`, `quality` |
| settle on a snapped view, shift ≥ view size, explicit repaint of an unchanged camera | `settle`, `jump`, `repaint` |
| a draw that threw mid-ring | `error` |

A tile remeshed in place counts as a change wherever it moves, old or new mesh. A warm
standalone mosaic refresh whose fine tiles are all resident and complete stays settled,
so its underlays do not flash in under the finished view. A resident pan re-inserts its
tiles in manifest order. That does not invalidate the
ring: the planner's meshes pair shared edges, so tiles of one painter group never
overlap, and only the group order matters.

These conditions bypass the ring and draw the legacy way:

- the overlay's amber strip flash is animating on a tile in view (`flashing`);
- the context is lost (`contextLost`: the ring is released and `draw()` returns
  without any GL work or frame counting);
- the ring does not fit the budget (`budget`);
- the drawing buffer is multisampled (`msaa`; the ring is single-sampled);
- the driver rejected the framebuffer (`failed`; permanent for that renderer);
- there is no ring yet and no pan (`idle`).

`RelayRenderer` and the MapLibre layer never draw through `NativeRenderer.draw`, never
enable the cache, and are unchanged.

## VRAM budget

The ring costs `width × height × 4` bytes, accounted in `GpuLedger` (so it is part of
`proof.gpuBytes`). Tiles always win:

- It is reserved when a view settles: `commit()` reserves it at the last drawn size,
  and the worker passes the drawable size at `done`. A ring released by a resize
  (window, DPR or governor scale) is re-reserved by the very next frame at the new
  size. The first pan frame is therefore a blit, not an allocation. Otherwise it is
  allocated on the first pan. Either way it only uses budget the tiles and the
  drawable leave free.
- `manifest()` budgets tiles as if the ring were gone. If tiles and ring do not both
  fit, the ring is released before the first tile allocation, so the peak never counts
  both. The release also happens before a `NativeBudgetError`.
- `draw()` releases a ring that finds the ledger over its cap.
- The worker sizes the drawable without the ring, and `resize()` releases the ring
  before the drawing buffer changes size, so the peak never holds the old ring and a
  larger buffer at once.
- `trim()` (the background `visibilitychange` trim), `clear()`,
  `cancel({ clear: true })`, context loss and `dispose()` release it.

On a 32 MiB mobile budget with an 1170 × 2532 drawable, the 11.3 MiB ring gives way to
a 24 MiB tile set and returns once the tiles shrink.

## Quality governor

A ring frame that shaded only edge strips can register a slow frame (and a slow one
resets the fast-frame streak), but never counts toward a quality upgrade, on both the
CPU-clock and GPU-timer paths. Otherwise cheap blits would raise taps or resolution, and the
next full frame (a zoom or a settle) would have to shed them again. Upgrades come from
full frames and the existing 500 ms idle restore.

## Telemetry

The worker's `proof` always carries these seven numeric counters (typed in
`rastergeist.d.ts`). `renderer.panStats` and `frame.miss` give per-reason detail.

| Counter | Meaning |
| --- | --- |
| `panBlits` | frames served by a ring shift and edge strips |
| `fullDraws` | frames whose data pass shaded the whole view |
| `panSavedRatio` | fraction of presented view pixels, over every frame, the data pass did not shade |
| `panCacheBytes` | ring bytes |
| `panInvalidations` | times a change made the cached view stale |
| `panBudgetEvictions` | times the ring was released so tiles fit the budget |
| `panSubpixelSnaps` | ring frames snapped to whole pixels (settled later) |

In the worker test, 24 pans of 2–3 px on a 192² view save 97.9% of ring-frame shading
(the all-frames `panSavedRatio` is 0.943). In SwiftShader at 640 × 480, a ring pan
frame takes about 0.6 ms, against 3.6 ms for a cold full draw.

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
  - draws only the resident tiles whose world copies meet the piece.
  Interior pixels are never shaded again.
- **Present.** One full-screen triangle fetches the ring with integer `texelFetch` and
  wrap-around. It does no filtering, so the copy is exact.
- **Full frame.** The whole view is shaded into the ring at origin `(0, 0)` and then
  presented. The result is the legacy draw, written to the ring.
- **Direct frame.** The legacy path, drawing straight into the bound framebuffer. It is
  used while there is no ring and for bypasses.

The mesh overlay is drawn over the presented ring every frame, so its grid and row
frontier stay live.

## Zero blur, zero drift

A blit can only move pixels by whole pixels. The renderer therefore keeps a lattice
anchored at the f64 camera of the last full frame (`ax0, ay0, ax1, ay1`), plus the
view's integer offset `(kx, ky)` from that anchor. For each new camera `[x0, y0, x1, y1]`:

1. **Same zoom.** The spans must match the anchor to within `PAN_EPS` = 2⁻¹² pixels
   across the whole view.
2. **Whole-pixel shift.** `fx = (x0 − ax0) · W / spanX`, and likewise `fy`, are computed
   from the anchor every frame and never accumulated. The ring is reused only when
   `|fx − round(fx)|` and `|fy − round(fy)|` are at most `PAN_EPS`.
3. The pixels then show the lattice camera `anchor + round(f) · pixel`. It is bit-identical
   to the anchor at offset 0 and lies within `PAN_EPS` of the request otherwise.
   Exposed strips are shaded for that same camera, so they continue the retained pixels
   exactly.

A fractional pan (for example 1.3 px) fails step 2. It draws a full frame at the exact
camera, which becomes the new anchor. Later whole-pixel pans from there reuse the ring
again. Because every frame measures its residual against the anchor, twenty `+1e-4 px`
noisy requests stay `1e-4 px` from the lattice; they never drift to `2e-3 px`.

## What the tests prove

`js/tests/gpu_pan_cache.test.mjs`, SwiftShader WebGL2 oracle: 95 frames over five
scenarios (minified anisotropic, magnified, display cap, antimeridian, mesh overlay),
compared with a second renderer that has no pan cache:

- every retained pixel of a pan frame is bit-identical to the previous frame shifted
  by the whole-pixel step;
- every pixel shaded in a frame (exposed strips, and full or direct frames) is
  bit-identical to the cold draw at that camera.

By induction, each cached pixel equals a cold draw at the camera that shaded it, moved
by whole pixels. Against a cold draw at the *final* camera, a carried pixel can differ
only where the legacy renderer is not itself invariant under a whole-pixel translation.
GPU vertex snapping happens relative to the camera-relative float32 origin, so isolated
mesh-edge or nodata-boundary pixels can resolve differently. The oracle measures that
as a control: 13 such pixels out of 1.67 M compared, while the legacy renderer itself
changed 20 pixels under the same translations.

## Invalidation and bypass

The ring is reused only when nothing it shows has changed. These events force the
next frame to be full:

| Event | Reason (`frame.miss`) |
| --- | --- |
| `style()` with a new range, resample, discrete flag or LUT (an unchanged resend is ignored) | `style` |
| `upload()` of any strip (its texels and neighbour gutters are not in the ring yet) | `upload` |
| `commit()` after strips arrived | `commit` |
| `clear()`, `layer()` change, `setScenes()` change | `clear`, `layer`, `scenes` |
| `manifest()`/`commit()`/`trim()` that changes the painter groups or tiles meeting the cached view | `drawList` |
| eviction or new geometry of a tile meeting the cached view | `evict`, `geometry` |
| zoom, drawable resize, `meshOverlay` toggle, quality governor tap change | `zoom`, `resize`, `meshOverlay`, `quality` |
| sub-pixel residual, shift ≥ view size, stationary repaint outside a pan | `subpixel`, `jump`, `repaint` |

A resident pan re-inserts its tiles in manifest order. That does not invalidate the
ring: the planner's meshes pair shared edges, so tiles of one painter group never
overlap, and only the group order matters.

These conditions bypass the ring and draw the legacy way:

- the overlay's amber strip flash is animating (`flashing`);
- the context is lost (`contextLost`; the ring is released);
- the ring does not fit the budget (`budget`);
- the driver rejected the framebuffer (`failed`; permanent for that renderer);
- there has been no pan since the ring was released (`idle`).

`RelayRenderer` and the MapLibre layer never draw through `NativeRenderer.draw`, never
enable the cache, and are unchanged.

## VRAM budget

The ring costs `width × height × 4` bytes, accounted in `GpuLedger` (so it is part of
`proof.gpuBytes`). Tiles always win:

- It is allocated only on the first pan, and only into budget the tiles and the drawable
  leave free. Static views, zooms, rotations and streaming never allocate it.
- `manifest()` budgets tiles as if the ring were gone. If tiles and ring do not both
  fit, the ring is released before the first tile allocation, so the peak never counts
  both. The release also happens before a `NativeBudgetError`.
- The worker sizes the drawable without the ring, so the ring never shrinks the canvas.
- `trim()` (the background `visibilitychange` trim), context loss and `dispose()`
  release it. On a 32 MiB mobile budget with an 1170 × 2532 drawable, the 11.3 MiB ring
  gives way to a 24 MiB tile set and returns once the tiles shrink.

## Telemetry

The worker's `proof` adds numeric counters. `renderer.panStats.misses` and `frame.miss`
give per-reason detail.

| Counter | Meaning |
| --- | --- |
| `panCache` | 1 when enabled (0 in relay mode or after a GL failure) |
| `panBlits` | frames served by a ring shift and edge strips |
| `fullDraws` | frames whose data pass shaded the whole view |
| `panBypassed` | flash, budget, context-loss or failure bypasses |
| `panShadedPx`, `panPx` | pixels re-shaded by, and presented by, ring frames |
| `panSavedRatio` | `1 − panShadedPx / panPx` |
| `shadeSavedRatio` | the same over all frames |
| `panCacheBytes` | ring bytes |
| `panInvalidations`, `panBudgetEvictions` | invalidations, and budget-forced releases |

In the worker test, 24 pans of 2–3 px on a 192² view give `panSavedRatio` 0.979. In
SwiftShader at 960 × 720, a ring pan frame takes about 1–2 ms, against 6–12 ms for a
cold full draw.

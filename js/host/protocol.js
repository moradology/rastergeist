// Engine <-> worker protocol constants shared by the worker host (`worker.js`). Zero dependencies.

/**
 * `rg_poll` return codes (crates/rg-wasm/src/lib.rs `rg_poll`). Negative codes are failures
 * (`rg_last_error_ptr`/`_len` hold the message).
 */
export const POLL = Object.freeze({
  /** No work ready. */
  IDLE: 0,
  /** Issue the HTTP range described by `rg_last_fetch_info`. */
  FETCH: 1,
  /** An emitted fragment (`rg_last_emit_rect`, `rg_last_emit_ptr`/`_len`). */
  EMIT_RECT: 2,
  /** The query finished (`rg_last_stats`, `rg_last_histogram`, ...). */
  DONE: 3,
  /** More CPU work is ready; poll again. */
  YIELD: 4,
  /** Abort the fetch whose id `rg_last_fetch_info` reports. */
  CANCEL: 5,
  /** A native manifest is ready (`rg_native_view_ptr`/`_len`). */
  NATIVE_VIEW: 6,
  /** A native tile strip is ready (`rg_last_native_strip`, `rg_last_emit_ptr`/`_len`). */
  NATIVE_STRIP: 7,
  /** The engine requests resident texels (`rg_resident_analytics_request`). */
  RESIDENT_ANALYTICS: 8,
  /** Generic failure. */
  FAILED: -1,
  /** No common IFD fits the native GPU budget / grid mismatch. */
  GRID_MISMATCH: -2,
});

// Mosaic coverage proofs pad by one planned camera pixel; each drawable pixel may span at
// most this many planned pixels while a manifest relying on such a proof is displayed.
// Keep in sync with rg_geo::MOSAIC_MIN_DRAW_FRACTION.
export const MOSAIC_MIN_DRAW_FRACTION = 8;
// rg_mosaic_draw_flags bits (crates/rg-wasm/src/lib.rs).
export const MOSAIC_NEEDS_DRAW_FLOOR = 1;
export const MOSAIC_COARSE_PREVIEW = 2;

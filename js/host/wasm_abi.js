// Typed readers for the fixed-layout structs `rg_wasm.wasm` writes into worker-owned scratch
// buffers (crates/rg-wasm/src/lib.rs). All multi-byte fields are little endian.
//
// Every reader takes the WASM `memory` and builds its view at call time: any rg_* call may grow
// (and detach) memory.buffer, so views must never be cached across calls. Zero dependencies.

/** Scratch buffer sizes (bytes) the worker allocates for each struct. */
export const FETCH_INFO_BYTES = 32; // u64[4]
export const RECT_BYTES = 40; // u32[10]: emit rect (4), native strip (10), analytics request (4)
export const STATS_BYTES = 96; // u64[12]: native stats; also last stats/early stop/timeline
export const HIST_BYTES = 256; // u32[64] histogram bins; also f64[10] sketch summary
export const F64_SCRATCH_BYTES = 80; // f64[10]

/** `rg_last_fetch_info`: `[fetch_id, source_id, offset, len]` as u64. */
export function readFetchInfo(memory, ptr) {
  const dv = new DataView(memory.buffer, ptr, FETCH_INFO_BYTES);
  return {
    fetchId: dv.getBigUint64(0, true),
    sourceId: Number(dv.getBigUint64(8, true)),
    offset: dv.getBigUint64(16, true),
    len: dv.getBigUint64(24, true),
  };
}

/** The fetch id (u64) of `rg_last_fetch_info` alone (a `Cancel` descriptor). */
export function readFetchId(memory, ptr) {
  return new DataView(memory.buffer, ptr, 8).getBigUint64(0, true);
}

/** `rg_last_emit_rect`: `[x, y, w, h]` as u32. */
export function readEmitRect(memory, ptr) {
  const r = new Uint32Array(memory.buffer, ptr, 4);
  return [r[0], r[1], r[2], r[3]];
}

/**
 * `rg_last_native_strip`: live u32[10] view `[query, tile_id, ifd, tx, ty, row_start,
 * row_count, tile_w, tile_h, format]`.
 */
export function nativeStripDescriptor(memory, ptr) {
  return new Uint32Array(memory.buffer, ptr, 10);
}

/** `rg_resident_analytics_request`: live u32[4] view `[tile, first row, row count, width]`. */
export function residentAnalyticsRequest(memory, ptr) {
  return new Uint32Array(memory.buffer, ptr, 4);
}

/** `rg_native_stats`: u64[12] as numbers. */
export function readNativeStats(memory, ptr) {
  return Array.from(new BigUint64Array(memory.buffer, ptr, 12), Number);
}

/** `rg_last_stats`: u64[8] run stats as numbers. */
export function readRunStats(memory, ptr) {
  const sv = new DataView(memory.buffer, ptr, 64);
  return {
    bytesMeta: Number(sv.getBigUint64(0, true)),
    bytesBlocks: Number(sv.getBigUint64(8, true)),
    totalPlannedBytes: Number(sv.getBigUint64(16, true)),
    firstEmitBlockBytes: Number(sv.getBigUint64(24, true)),
    unitsEmitted: Number(sv.getBigUint64(32, true)),
    blocksFetched: Number(sv.getBigUint64(40, true)),
    httpBlockFetches: Number(sv.getBigUint64(48, true)),
    peakArenaBytes: Number(sv.getBigUint64(56, true)),
  };
}

/** `rg_last_early_stop`: u64[6] row-horizon early-stop counters as numbers. */
export function readEarlyStop(memory, ptr) {
  const es = new BigUint64Array(memory.buffer, ptr, 6);
  return {
    earlyStopBlocks: Number(es[0]),
    rowsSaved: Number(es[1]),
    rowsDecoded: Number(es[2]),
    fetchesCancelled: Number(es[3]),
    bytesCancelled: Number(es[4]),
    partialRefetches: Number(es[5]),
  };
}

/** `rg_last_timeline`: f64[3] `[first emit, coarse coverage, complete]` ms (NaN = never). */
export function readTimeline(memory, ptr) {
  return new Float64Array(memory.buffer, ptr, 3);
}

/** `rg_last_sketch_summary`: f64[10] (`valid, invalid, min, max, mean, stddev, p2, p50, p98, _`). */
export function readSketchSummary(memory, ptr) {
  return new Float64Array(memory.buffer, ptr, 10);
}

/** Copy `n` u32 (histogram bins, completed tile ids, ...) out of WASM memory. */
export function readU32(memory, ptr, n) {
  return Array.from(new Uint32Array(memory.buffer, ptr, n));
}

/** Live u32[n] view (e.g. `rg_native_completed_tiles` ids); read it before the next rg_* call. */
export function u32View(memory, ptr, n) {
  return new Uint32Array(memory.buffer, ptr, n);
}

/** Copy `n` f64 out of WASM memory. */
export function readF64(memory, ptr, n) {
  return Array.from(new Float64Array(memory.buffer, ptr, n));
}

/** Write `values` as u32 at `ptr`. */
export function writeU32(memory, ptr, values) {
  new Uint32Array(memory.buffer, ptr, values.length).set(values);
}

/** The engine's last error message (`rg_last_error_ptr`/`_len`), or "" when there is none. */
export function lastErrorText(wasm, memory, handle) {
  const ep = wasm.rg_last_error_ptr(handle), el = wasm.rg_last_error_len(handle);
  return el > 0 ? new TextDecoder().decode(new Uint8Array(memory.buffer, ep, el)) : "";
}

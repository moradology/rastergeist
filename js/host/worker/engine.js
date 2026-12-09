// Worker host: the rg_wasm engine instance. Loads rg_wasm.wasm and checks its ABI
// version (ensureWasm), owns the engine handle and the fixed scratch allocations,
// assigns source IDs, and wraps the small read-only engine queries.

import { MAX_INPUTS } from "../../limits.js";
import {
  FETCH_INFO_BYTES, RECT_BYTES, STATS_BYTES, HIST_BYTES, F64_SCRATCH_BYTES, readU32, readSketchSummary,
  lastErrorText as engineErrorText, readF64 as readWasmF64,
} from "../wasm_abi.js";

export const INGEST_SLAB_BYTES = 65536;
// Keep in sync with `RG_ABI_VERSION` in `crates/rg-wasm/src/lib.rs`.
const EXPECTED_WASM_ABI_VERSION = 1;

// Install the engine on the worker runtime `rt`: rt.wasm, rt.memory, rt.handle,
// the scratch pointers and the source-ID map, plus the helpers below.
export function createEngine(rt) {
  // Copy `array` into a fresh WASM allocation for the duration of `use(ptr)`.
  function withWasmArray(Type, values, use) {
    const size = values.length * Type.BYTES_PER_ELEMENT;
    const ptr = size ? rt.wasm.rg_alloc(size) : 0;
    if (size && !ptr) throw Error("WASM allocation failed");
    try {
      if (size) new Type(rt.memory.buffer, ptr, values.length).set(values);
      return use(ptr);
    } finally {
      if (ptr) rt.wasm.rg_free(ptr, size);
    }
  }

  rt.wasm = null;
  rt.memory = null;
  rt.handle = 0;

  rt.ingestPtr = 0;
  rt.fetchInfoPtr = 0;
  rt.rectPtr = 0;
  rt.statsPtr = 0;
  rt.histPtr = 0;
  rt.srcIdsPtr = 0;
  rt.f64Ptr = 0; // 10 x f64 scratch for rg_inspect_3857 / rg_source_bounds_3857

  let nextSourceId = 1;
  const urlToSourceId = new Map();
  rt.sourceIdToUrl = new Map();

  function getOrAssignSourceId(url, revision) {
    const key = JSON.stringify([url, revision]);
    let id = urlToSourceId.get(key);
    if (id === undefined) {
      id = nextSourceId++;
      urlToSourceId.set(key, id);
      rt.sourceIdToUrl.set(id, url);
    }
    return id;
  }
  rt.wasmCpuMs = 0;
  let wasmPromise = null;
  function ensureWasm() {
    if (!wasmPromise) {
      wasmPromise = (async () => {
        const wasmUrl = new URL("../../wasm/rg_wasm.wasm", import.meta.url);
        const resp = await fetch(wasmUrl);
        const { instance } = await WebAssembly.instantiateStreaming(resp, {});
        const ex = instance.exports;
        const abi = ex.rg_abi_version?.();
        if (abi !== EXPECTED_WASM_ABI_VERSION) {
          throw new Error(
            `rg_wasm ABI mismatch: expected ${EXPECTED_WASM_ABI_VERSION}, got ${abi ?? "none"} (rebuild rg_wasm.wasm)`
          );
        }
        const iPtr = ex.rg_alloc(INGEST_SLAB_BYTES);
        const fPtr = ex.rg_alloc(FETCH_INFO_BYTES);
        const rPtr = ex.rg_alloc(RECT_BYTES);
        const sPtr = ex.rg_alloc(STATS_BYTES);
        const hPtr = ex.rg_alloc(HIST_BYTES);
        const idPtr = ex.rg_alloc(MAX_INPUTS * 8);
        const dPtr = ex.rg_alloc(F64_SCRATCH_BYTES);
        const eng = ex.rg_engine_new(16 * 1024 * 1024, 16);
        if (!iPtr || !fPtr || !rPtr || !sPtr || !hPtr || !idPtr || !dPtr || !eng) {
          throw new Error("WASM scratch allocation failed");
        }
        rt.wasm = ex;
        rt.memory = ex.memory;
        rt.ingestPtr = iPtr;
        rt.fetchInfoPtr = fPtr;
        rt.rectPtr = rPtr;
        rt.statsPtr = sPtr;
        rt.histPtr = hPtr;
        rt.srcIdsPtr = idPtr;
        rt.f64Ptr = dPtr;
        rt.handle = eng;
      })();
    }
    return wasmPromise;
  }

  function sketchBins({ vmin, vmax }) {
    const n = rt.wasm.rg_last_sketch_rebin(rt.handle, vmin, vmax, rt.histPtr, 64);
    return readU32(rt.memory, rt.histPtr, n);
  }

  function readSketch(style) {
    if (!rt.wasm.rg_last_sketch_summary(rt.handle, rt.histPtr)) return null;
    const [valid, invalid, min, max, mean, stddev, p2, p50, p98] = readSketchSummary(rt.memory, rt.histPtr);
    return { valid, invalid, min, max, mean, stddev, p2, p50, p98, bins: sketchBins(style) };
  }

  function lastErrorText() {
    return engineErrorText(rt.wasm, rt.memory, rt.handle);
  }
  // Read `n` f64 written by an rg_* call that succeeded. Views are created after the call
  // because the call may grow (and detach) WASM memory.
  function readF64(n) {
    return readWasmF64(rt.memory, rt.f64Ptr, n);
  }
  // Exact engine readout from the warm block cache (never fetches, never renders).
  // Scalar layers report `value`; True-Color layers report the `rgb` channel values before the
  // stretch plus the displayed `rgba` texel.
  function exactAt(x, y) {
    if (!rt.wasm || !rt.handle) return null;
    const kind = rt.wasm.rg_inspect_3857(rt.handle, x, y, rt.f64Ptr);
    if (!kind) return null;
    const r = readF64(10);
    const rgb = kind === 2;
    const packed = r[9];
    const mosaic = rt.lastQuery?.type === "nativeMosaic3857";
    return {
      // Painter index of the mosaic scene that answered (topmost valid, else topmost covering).
      ...(mosaic ? { scene: rt.wasm.rg_last_inspect_scene(rt.handle) } : {}),
      kind: rgb ? "rgb" : "scalar",
      valid: r[0] === 1,
      value: r[1],
      srcX: r[2],
      srcY: r[3],
      ifd: r[4],
      raw: r[5],
      rgb: rgb ? [r[6], r[7], r[8]] : null,
      rgba: rgb ? [packed & 255, (packed >>> 8) & 255, (packed >>> 16) & 255, (packed >>> 24) & 255] : null,
    };
  }

  Object.assign(rt, { exactAt, ensureWasm, getOrAssignSourceId, lastErrorText, readF64, sketchBins, withWasmArray, readSketch });
}

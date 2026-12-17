// Worker startup: WebAssembly feature preflight and a classified planner-binary load.
//
// Every startup failure carries a stable `code` (STARTUP_ERROR) so hosts can tell a browser
// that cannot run rastergeist (no WebAssembly, no SIMD128, CSP-blocked compilation) apart from
// a deployment fault (HTTP status, MIME type, corrupt bytes, ABI mismatch). The preflight runs
// before either binary is fetched, so an unsupported browser fails without downloading it.

export const STARTUP_ERROR = Object.freeze({
  WASM_UNAVAILABLE: "wasm-unavailable",
  SIMD_UNSUPPORTED: "wasm-simd-unsupported",
  COMPILE_BLOCKED: "wasm-compile-blocked",
  FETCH_FAILED: "wasm-fetch-failed",
  HTTP_STATUS: "wasm-http-status",
  MIME_TYPE: "wasm-mime-type",
  INVALID_MODULE: "wasm-invalid-module",
  ABI_MISMATCH: "wasm-abi-mismatch",
  NO_DRAWING_SURFACE: "no-drawing-surface",
  CANVAS_TRANSFER: "canvas-transfer-failed",
});

export class StartupError extends Error {
  constructor(code, message, { cause, status } = {}) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = "StartupError";
    this.code = code;
    if (status !== undefined) this.status = status;
  }
}

// `() -> i32 { i32.const 0 }`: valid in every WebAssembly MVP runtime.
export const CONTROL_MODULE = Uint8Array.of(
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x06, 0x01, 0x04, 0x00, 0x41, 0x00, 0x0b,
);
// `() -> v128 { i8x16.popcnt(i8x16.splat(i32.const 0)) }`: valid only with SIMD128.
export const SIMD_MODULE = Uint8Array.of(
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x0a, 0x01, 0x08, 0x00, 0x41, 0x00, 0xfd, 0x0f, 0xfd, 0x62, 0x0b,
);

function validates(W, bytes) {
  try {
    return W.validate(bytes) === true;
  } catch {
    return false;
  }
}

/**
 * Check that this runtime can run the planner before anything is downloaded. The non-SIMD
 * control module keeps a broken or stubbed runtime from being reported as "no SIMD128", and
 * compiling it (validation alone is never blocked by CSP) detects a policy that forbids
 * WebAssembly compilation.
 */
export async function preflightWasm(W = globalThis.WebAssembly) {
  if (!W || typeof W.validate !== "function" || typeof W.compile !== "function" ||
      (typeof W.instantiateStreaming !== "function" && typeof W.instantiate !== "function")) {
    throw new StartupError(STARTUP_ERROR.WASM_UNAVAILABLE,
      "WebAssembly is not available in this worker (disabled by the browser, a lockdown mode or an extension)");
  }
  if (!validates(W, CONTROL_MODULE)) {
    throw new StartupError(STARTUP_ERROR.WASM_UNAVAILABLE,
      "This WebAssembly runtime rejected a minimal valid module; WebAssembly is unusable here");
  }
  if (!validates(W, SIMD_MODULE)) {
    throw new StartupError(STARTUP_ERROR.SIMD_UNSUPPORTED,
      "This browser does not support WebAssembly SIMD128, which rastergeist requires " +
      "(Chrome/Edge 91+, Firefox 89+, Safari 16.4+)");
  }
  try {
    await W.compile(CONTROL_MODULE);
  } catch (cause) {
    throw new StartupError(STARTUP_ERROR.COMPILE_BLOCKED,
      "WebAssembly compilation is blocked; allow it with the Content-Security-Policy source " +
      `'wasm-unsafe-eval' (${cause?.message ?? cause})`, { cause });
  }
}

function mimeOf(resp) {
  const raw = resp?.headers?.get?.("content-type");
  return raw == null ? null : String(raw).split(";")[0].trim().toLowerCase();
}

/**
 * Fetch and instantiate the planner binary, classifying each way it can fail. `checkExports`
 * receives the instance exports and returns an error message for an ABI mismatch (or nothing).
 */
export async function loadWasmModule(url, {
  fetch: fetchImpl = globalThis.fetch,
  W = globalThis.WebAssembly,
  imports = {},
  checkExports,
} = {}) {
  let resp;
  try {
    resp = await fetchImpl(url);
  } catch (cause) {
    throw new StartupError(STARTUP_ERROR.FETCH_FAILED,
      `Could not fetch ${url}: ${cause?.message ?? cause}`, { cause });
  }
  if (resp && resp.ok === false) {
    throw new StartupError(STARTUP_ERROR.HTTP_STATUS,
      `Fetching ${url} returned HTTP ${resp.status}${resp.statusText ? " " + resp.statusText : ""}`,
      { status: resp.status });
  }
  const mime = mimeOf(resp);
  // The preflight admits a runtime with only the buffered `instantiate` (older WebKit, some
  // embedded runtimes): read the body and instantiate it. MIME type is not checked there.
  const streaming = typeof W.instantiateStreaming === "function";
  let bytes;
  if (!streaming) {
    try {
      bytes = await resp.arrayBuffer();
    } catch (cause) {
      throw new StartupError(STARTUP_ERROR.FETCH_FAILED,
        `Could not read ${url}: ${cause?.message ?? cause}`, { cause });
    }
  }
  let result;
  try {
    result = streaming ? await W.instantiateStreaming(resp, imports) : await W.instantiate(bytes, imports);
  } catch (cause) {
    // instantiateStreaming rejects a non-`application/wasm` response with a TypeError before
    // reading it; compile and link failures are WebAssembly errors of their own.
    if (typeof W.LinkError === "function" && cause instanceof W.LinkError) {
      throw new StartupError(STARTUP_ERROR.ABI_MISMATCH,
        `${url} does not match this host's imports (stale or mismatched build): ${cause.message}`, { cause });
    }
    if (typeof W.CompileError === "function" && cause instanceof W.CompileError) {
      throw new StartupError(STARTUP_ERROR.INVALID_MODULE,
        `${url} is not a valid WebAssembly module (corrupt, truncated or rewritten in transit): ${cause.message}`,
        { cause });
    }
    // A missing import module is a TypeError in every engine ("Import #0 \"env\": module is
    // not an object", "import object field ... is not an Object", "requires imports").
    if (cause instanceof TypeError && /\bimports?\b/i.test(cause.message ?? "")) {
      throw new StartupError(STARTUP_ERROR.ABI_MISMATCH,
        `${url} does not match this host's imports (stale or mismatched build): ${cause.message}`, { cause });
    }
    if (streaming && mime !== "application/wasm") {
      throw new StartupError(STARTUP_ERROR.MIME_TYPE,
        `${url} was served as ${mime ? `"${mime}"` : "no Content-Type"}; serve it as "application/wasm"`,
        { cause });
    }
    throw new StartupError(STARTUP_ERROR.FETCH_FAILED,
      `Could not read ${url}: ${cause?.message ?? cause}`, { cause });
  }
  const mismatch = checkExports?.(result.instance.exports);
  if (mismatch) throw new StartupError(STARTUP_ERROR.ABI_MISMATCH, mismatch);
  return result;
}

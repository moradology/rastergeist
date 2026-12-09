// Lazy, stateless codec modules (`blosc.wasm`, later `jpeg.wasm` / `jpeg2k.wasm`).
//
// Heavy or optional decoders live in their own tiny `.wasm` files so `rg_wasm.wasm` (geo)
// and `bio.wasm` never pay for them. A codec module is fetched + instantiated the first
// time a chunk needs it, then shared. Every module implements the same ABI (v1):
//
//   codec_abi_version() -> u32
//   codec_alloc(len) -> ptr            codec_free(ptr, len)
//   codec_decoded_len(src, len) -> i32 (>= 0 size, < 0 error)
//   codec_decode(src, len, dst, cap) -> i32 (>= 0 bytes written, < 0 error)
//
// The module keeps no state between calls (no handles, no owned outputs), so an instance
// can be dropped and re-created at any time and needs zero imports.

export const CODEC_ABI_VERSION = 1;

/** Error codes shared by all codec modules (`rg_codec_blosc::Error::code()`). */
export const CODEC_ERRORS = Object.freeze({
  [-1]: "Truncated",
  [-2]: "BadVersion",
  [-3]: "BadFlags",
  [-4]: "BadTypesize",
  [-5]: "BadBlocksize",
  [-6]: "DstTooSmall",
  [-7]: "BadCbytes",
  [-8]: "BadOffset",
  [-9]: "OverlappingBlocks",
  [-10]: "UnsupportedCodec",
  [-11]: "BloscLz",
  [-12]: "Lz4",
  [-13]: "Zlib",
  [-14]: "Zstd",
  [-15]: "SizeMismatch",
  [-16]: "TooLarge",
  [-17]: "OutOfMemory",
  [-100]: "BadArgs",
});

/** Default module locations, next to `rg_wasm.wasm`. */
export const DEFAULT_CODEC_URLS = Object.freeze({
  blosc: new URL("../wasm/blosc.wasm", import.meta.url).href,
});

const REQUIRED_EXPORTS = ["memory", "codec_abi_version", "codec_alloc", "codec_free", "codec_decoded_len", "codec_decode"];

export class CodecError extends Error {
  constructor(codec, code, detail) {
    const reason = CODEC_ERRORS[code] ?? (code < 0 ? `Error${code}` : "Invalid");
    super(`${codec}: ${reason}${detail ? ` (${detail})` : ""}`);
    this.name = "CodecError";
    this.codec = codec;
    this.code = code;
    this.reason = reason;
  }
}

/** Browser/worker transport: a streaming-compilable Response when served as application/wasm. */
export async function fetchModule(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw Error(`codec fetch ${url}: HTTP ${resp.status}`);
  if (typeof WebAssembly.instantiateStreaming === "function" &&
      resp.headers.get("content-type")?.startsWith("application/wasm")) {
    return resp; // compiled while downloading
  }
  return resp.arrayBuffer();
}

/** Default transport: `file:` URLs via node:fs (tests, CLIs), everything else via fetch. */
async function defaultLoad(url) {
  if (String(url).startsWith("file:")) {
    const { readFile } = await import("node:fs/promises");
    return readFile(new URL(url));
  }
  return fetchModule(url);
}

async function instantiate(source) {
  const imports = {};
  const out = typeof Response !== "undefined" && source instanceof Response
    ? await WebAssembly.instantiateStreaming(source, imports)
    : await WebAssembly.instantiate(source, imports);
  return out.instance;
}

/** One instantiated codec module. Calls are synchronous and self-contained. */
export class Codec {
  constructor(name, instance) {
    const ex = instance.exports;
    for (const k of REQUIRED_EXPORTS) {
      if (!(k in ex)) throw new CodecError(name, 0, `missing export ${k}`);
    }
    const abi = ex.codec_abi_version();
    if (abi !== CODEC_ABI_VERSION) throw new CodecError(name, 0, `ABI ${abi} != ${CODEC_ABI_VERSION}`);
    this.name = name;
    this.exports = ex;
  }

  /** Set once a call trapped: the instance's allocator may be inconsistent, so it is retired. */
  broken = false;

  #guard(fn) {
    if (this.broken) throw new CodecError(this.name, -17, "instance retired after a trap");
    try {
      return fn();
    } catch (err) {
      if (!(err instanceof CodecError)) this.broken = true;
      throw err;
    }
  }

  #withInput(src, use) {
    return this.#guard(() => {
      const ex = this.exports;
      const ptr = src.length ? ex.codec_alloc(src.length) : 0;
      if (src.length && !ptr) throw new CodecError(this.name, -17, "input allocation");
      try {
        if (src.length) new Uint8Array(ex.memory.buffer, ptr, src.length).set(src);
        return use(ptr);
      } finally {
        // Never re-enter an instance that just trapped.
        if (ptr && !this.broken) ex.codec_free(ptr, src.length);
      }
    });
  }

  /** Decoded size announced by `src` (validated header). */
  decodedLength(src) {
    const n = this.#withInput(src, (p) => this.exports.codec_decoded_len(p, src.length));
    if (n < 0) throw new CodecError(this.name, n);
    return n;
  }

  /**
   * Decode `src` (Uint8Array). Writes into `out` when given (must be large enough) and
   * returns the written subarray; otherwise returns a fresh Uint8Array of the exact size.
   * `maxBytes` caps the allocation a hostile header can request.
   */
  decode(src, { out, maxBytes = 1 << 30 } = {}) {
    const ex = this.exports;
    return this.#withInput(src, (sp) => {
      const need = ex.codec_decoded_len(sp, src.length);
      if (need < 0) throw new CodecError(this.name, need);
      const cap = out ? out.length : need;
      if (need > cap || need > maxBytes) throw new CodecError(this.name, -6, `${need} bytes`);
      const dp = need ? ex.codec_alloc(need) : 0;
      if (need && !dp) throw new CodecError(this.name, -17, "output allocation");
      try {
        let n;
        try {
          n = ex.codec_decode(sp, src.length, dp, need);
        } catch (err) {
          this.broken = true;
          throw err;
        }
        if (n < 0) throw new CodecError(this.name, n);
        // memory.buffer may have grown (detached) during the calls: view it afresh.
        const view = new Uint8Array(ex.memory.buffer, dp, n);
        if (out) {
          out.set(view);
          return out.subarray(0, n);
        }
        return view.slice();
      } finally {
        if (dp && !this.broken) ex.codec_free(dp, need);
      }
    });
  }
}

/**
 * Registry of lazily-loaded codec modules.
 *   const codecs = createCodecRegistry();            // browser / worker defaults
 *   const bytes = await codecs.decode("blosc", chunk);
 * Options: `urls` (name -> URL), `load(url)` -> bytes | Response, for custom transports.
 */
export function createCodecRegistry({ urls = DEFAULT_CODEC_URLS, load = defaultLoad } = {}) {
  const pending = new Map(); // name -> Promise<Codec>
  const ready = new Map(); // name -> Codec

  function get(name) {
    let p = pending.get(name);
    if (!p) {
      const url = urls[name];
      if (!url) return Promise.reject(new CodecError(name, 0, "unknown codec"));
      p = (async () => new Codec(name, await instantiate(await load(url))))();
      pending.set(name, p);
      // A failed load is forgotten so the next call retries (unless evicted/replaced meanwhile).
      p.then((c) => pending.get(name) === p && ready.set(name, c), () => pending.get(name) === p && pending.delete(name));
    }
    return p;
  }

  return {
    get,
    /** True once `name` is instantiated (no network / compile on the next decode). */
    isLoaded: (name) => ready.has(name),
    /** Names configured in this registry. */
    names: () => Object.keys(urls),
    async decode(name, src, opts) {
      const codec = ready.get(name) ?? (await get(name));
      try {
        return codec.decode(src, opts);
      } catch (err) {
        // A trapped instance is dropped so the next decode instantiates a fresh one.
        if (codec.broken && ready.get(name) === codec) {
          ready.delete(name);
          pending.delete(name);
        }
        throw err;
      }
    },
    /** Drop instances (their memory is released with them); the next decode reloads. */
    evict(name) {
      for (const n of name ? [name] : [...pending.keys()]) {
        pending.delete(n);
        ready.delete(n);
      }
    },
  };
}

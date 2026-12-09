// Lazy, stateless codec modules (`blosc.wasm`; ABI v1). See codecs.js.

export declare const CODEC_ABI_VERSION: 1;

/** Error code -> name table shared by all codec modules (`rg_codec_blosc::Error::code()`). */
export declare const CODEC_ERRORS: Readonly<Record<number, string | undefined>>;

/** Default module locations (`../wasm/<name>.wasm` next to `rg_wasm.wasm`). */
export declare const DEFAULT_CODEC_URLS: Readonly<{ blosc: string }>;

export declare class CodecError extends Error {
  constructor(codec: string, code: number, detail?: string);
  readonly name: "CodecError";
  /** Codec module name, e.g. `"blosc"`. */
  codec: string;
  /** Negative module error code, or 0 for host-side failures (missing export, ABI mismatch). */
  code: number;
  /** Symbolic reason from {@link CODEC_ERRORS}. */
  reason: string;
}

/** Fetch a module: a `Response` when it can be compiled while streaming, else its bytes. */
export declare function fetchModule(url: string | URL): Promise<Response | ArrayBuffer>;

export interface DecodeOptions {
  /** Destination buffer; must be at least the decoded length. */
  out?: Uint8Array;
  /** Upper bound on the decoded size a header may request (default 1 GiB). */
  maxBytes?: number;
}

/** One instantiated codec module. Calls are synchronous and self-contained. */
export declare class Codec {
  constructor(name: string, instance: WebAssembly.Instance);
  readonly name: string;
  readonly exports: WebAssembly.Exports;
  /** Set after a trap; a broken instance refuses further calls. */
  broken: boolean;
  /** Decoded size announced by the (validated) header of `src`. */
  decodedLength(src: Uint8Array): number;
  /** Decode into `out` (returns the written subarray) or into a fresh exact-size array. */
  decode(src: Uint8Array, options?: DecodeOptions): Uint8Array;
}

export type CodecSource = Response | BufferSource;

export interface CodecRegistryOptions {
  /** Codec name -> module URL (default {@link DEFAULT_CODEC_URLS}). */
  urls?: Record<string, string>;
  /** Custom transport; defaults to node:fs for `file:` URLs and `fetch` otherwise. */
  load?: (url: string) => Promise<CodecSource> | CodecSource;
}

export interface CodecRegistry {
  /** Load (once) and return the named codec. Failed loads are retried on the next call. */
  get(name: string): Promise<Codec>;
  /** True once `name` is instantiated. */
  isLoaded(name: string): boolean;
  /** Names configured in this registry. */
  names(): string[];
  /** Decode `src` with the named codec, loading it on first use. */
  decode(name: string, src: Uint8Array, options?: DecodeOptions): Promise<Uint8Array>;
  /** Drop one (or every) instance; the next decode reloads it. */
  evict(name?: string): void;
}

export declare function createCodecRegistry(options?: CodecRegistryOptions): CodecRegistry;

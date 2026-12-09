// Manifest v3 wire format of the native renderer (js/host/gl_native.js). Pure: no GL.
// The command stream header is decoded here; the renderer executes the commands and
// installs the geometry blob's records.

// The packed manifest is little endian. World-copy selection and camera-relative
// origins use JS doubles. Native texels stay integer words through upload and fetch.
// Low words cost 8 B/vertex: 648 B for an 8-cell grid, ~0.06% of a 512² R32UI texture.
export const VERTEX_BYTES = 24; // vec2 offset high, vec2 offset low, vec2 pixel

// Mosaic geometry (rg_mesh MOSAIC_MAGIC, MOSAIC_VERSION; the blob inside the Manifest v3
// envelope) prefixes the single-view header with [magic, version] and appends each record's
// painter scene index and gutter owner band (x | y << 16): 88-byte records.
export const MOSAIC_MAGIC = 0x52474d32;
export const MOSAIC_VERSION = 3;

// Manifest v3 (rg_exec::manifest_v3): [magic, seq, n, n x [op, a, b, c, d], ...geometry blob].
// Rust's residency ledger decides every evict/alloc/commit and owns the resident set; this
// renderer executes them in order and never searches, budgets or reports what it holds.
export const V3_MAGIC = 0x52474d33;
export const V3_HEADER_WORDS = 3, V3_COMMAND_WORDS = 5;
export const V3_COMMIT = 1, V3_EVICT = 2, V3_SKIP = 3, V3_ALLOC = 4, V3_RESUME = 5;
// CLEAR_LAYER: the layer identity changed, drop every tile. DROP_TEXTURES: the expression,
// stretch or format changed, drop every texture and keep geometry. Both head the stream.
export const V3_CLEAR_LAYER = 6, V3_DROP_TEXTURES = 7;

/** A v3 manifest arrived out of order (replayed, reordered or from a stale engine). */
export class ManifestSequenceError extends Error {}

// Parse a v3 header without mutating anything: `lastSeq` is the last applied sequence
// number. Returns the commands and the geometry blob.
export function readV3(bytes, lastSeq) {
  if (bytes.byteLength < 4 * V3_HEADER_WORDS || new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true) !== V3_MAGIC) {
    throw Error("Native manifests are Manifest v3: missing command stream header");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const seq = dv.getUint32(4, true), n = dv.getUint32(8, true);
  const body = 4 * (V3_HEADER_WORDS + V3_COMMAND_WORDS * n);
  if (body > bytes.byteLength) throw Error("Truncated Manifest v3 command stream");
  if (!(seq > lastSeq)) {
    throw new ManifestSequenceError(`Manifest v3 sequence ${seq} does not follow ${lastSeq}`);
  }
  const commands = [];
  for (let i = 0; i < n; i++) {
    const at = 4 * (V3_HEADER_WORDS + V3_COMMAND_WORDS * i);
    commands.push(Array.from({ length: V3_COMMAND_WORDS }, (_, j) => dv.getUint32(at + 4 * j, true)));
  }
  return { seq, commands, geometry: bytes.subarray(body) };
}

// Locate the single-view header of a geometry blob (the payload inside the v3 envelope).
// Header word offsets are relative to `head`; records (`stride` bytes) start at `first`.
export function geometryLayout(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const word = (i) => dv.getUint32(i, true);
  const mosaic = bytes.byteLength >= 8 && word(0) === MOSAIC_MAGIC;
  if (mosaic && word(4) !== MOSAIC_VERSION) throw Error("Unsupported mosaic manifest version " + word(4));
  const head = mosaic ? 8 : 0;
  return { dv, word, mosaic, head, stride: mosaic ? 88 : 80, first: head + 24 };
}

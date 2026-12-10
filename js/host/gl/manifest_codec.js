// Manifest v3 and v4 wire formats of the native renderer (js/host/gl_native.js). Pure: no GL.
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

// Manifest v4 (rg_exec::manifest_v4): the page-pool command stream and the scenes that sample
// it. Emitted for single views when the engine runs with `pagedNative`; see the Rust module
// for the full layout. Shares its sequence numbers with Manifest v3.
//
//   header (32 B)  [magic, seq, flags, n_cmd, n_scene, n_vertex, n_index, 0]
//   commands       n_cmd x [op, a, b, c, d]
//   scenes         80 B + 56 B per level each
//   vertices       24 B each (offset hi.xy, offset lo.xy, q.xy)
//   indices        u16 (u32 with V4_FLAG_U32_INDICES), scene-local
export const V4_MAGIC = 0x52474d34;
export const V4_HEADER_BYTES = 32, V4_SCENE_BYTES = 80, V4_LEVEL_BYTES = 56;
export const V4_FLAG_MOSAIC = 1, V4_FLAG_RGBA = 2, V4_FLAG_ROW_STREAMING = 4, V4_FLAG_U32_INDICES = 8;
// Applied in this order: (CLEAR_LAYER | DROP_PAGES)? POOL? COMMIT* EVICT* UNMAP* WIN_FREE* WIN* MAP*.
export const V4_POOL = 1, V4_CLEAR_LAYER = 2, V4_DROP_PAGES = 3, V4_COMMIT = 4, V4_EVICT = 5;
export const V4_UNMAP = 6, V4_WIN_FREE = 7, V4_WIN = 8, V4_MAP = 9;
export const V4_NO_WINDOW = 0xffffffff;

/** 4 for a Manifest v4 blob, 3 for Manifest v3, 0 for anything else. */
export function manifestVersion(bytes) {
  if (bytes.byteLength < 4) return 0;
  const magic = new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true);
  return magic === V4_MAGIC ? 4 : magic === V3_MAGIC ? 3 : 0;
}

/** The POOL command of a Manifest v4 blob (the one that allocates the pool and its page table), or null. */
export function poolCommand(bytes) {
  if (manifestVersion(bytes) !== 4 || bytes.byteLength < V4_HEADER_BYTES) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  // POOL follows at most one layer command.
  const n = Math.min(dv.getUint32(12, true), 2, Math.floor((bytes.byteLength - V4_HEADER_BYTES) / (4 * V3_COMMAND_WORDS)));
  for (let i = 0; i < n; i++) {
    const at = V4_HEADER_BYTES + 4 * V3_COMMAND_WORDS * i;
    if (dv.getUint32(at, true) === V4_POOL) return Array.from({ length: V3_COMMAND_WORDS }, (_, j) => dv.getUint32(at + 4 * j, true));
  }
  return null;
}

// Parse a Manifest v4 without mutating anything: `lastSeq` is the last applied sequence
// number. Scene meshes are returned as their own copies (the blob is released).
export function readV4(bytes, lastSeq) {
  if (manifestVersion(bytes) !== 4 || bytes.byteLength < V4_HEADER_BYTES) throw Error("Not a Manifest v4");
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const u32 = (at) => dv.getUint32(at, true), f32 = (at) => dv.getFloat32(at, true);
  const seq = u32(4), flags = u32(8), nCmd = u32(12), nScene = u32(16), nVertex = u32(20), nIndex = u32(24);
  if (!(seq > lastSeq)) throw new ManifestSequenceError(`Manifest v4 sequence ${seq} does not follow ${lastSeq}`);
  let at = V4_HEADER_BYTES;
  if (at + 4 * V3_COMMAND_WORDS * nCmd > bytes.byteLength) throw Error("Truncated Manifest v4 command stream");
  const commands = [];
  for (let i = 0; i < nCmd; i++, at += 4 * V3_COMMAND_WORDS) {
    commands.push([u32(at), u32(at + 4), u32(at + 8), u32(at + 12), u32(at + 16)]);
  }
  const records = [];
  for (let i = 0; i < nScene; i++) {
    if (at + V4_SCENE_BYTES > bytes.byteLength) throw Error("Truncated Manifest v4 scene record");
    const nLevels = u32(at + 8) & 0xffff;
    const scene = {
      index: u32(at), group: u32(at + 4), refLevel: u32(at + 8) >>> 16,
      firstVertex: u32(at + 12), vertexCount: u32(at + 16), firstIndex: u32(at + 20), indexCount: u32(at + 24),
      key: u32(at + 28),
      origin: [dv.getFloat64(at + 32, true), dv.getFloat64(at + 40, true)],
      bounds: [f32(at + 48), f32(at + 52), f32(at + 56), f32(at + 60)],
      size: [u32(at + 64), u32(at + 68)], cells: u32(at + 72), lodBias: f32(at + 76), levels: [],
    };
    if (!Number.isFinite(scene.lodBias)) throw Error("Non-finite Manifest v4 scene LOD bias");
    at += V4_SCENE_BYTES;
    if (at + V4_LEVEL_BYTES * nLevels > bytes.byteLength) throw Error("Truncated Manifest v4 level record");
    for (let l = 0; l < nLevels; l++, at += V4_LEVEL_BYTES) {
      const window = u32(at + 40);
      scene.levels.push({
        ifd: u32(at), dims: [u32(at + 4), u32(at + 8)],
        anchor: [dv.getInt32(at + 12, true), dv.getInt32(at + 16, true)],
        phase: [f32(at + 20), f32(at + 24)], scale: [f32(at + 28), f32(at + 32)], octave: f32(at + 36),
        window: window === V4_NO_WINDOW ? -1 : window, tile: [u32(at + 44), u32(at + 48)],
      });
    }
    records.push(scene);
  }
  const wide = Boolean(flags & V4_FLAG_U32_INDICES), indexBytes = wide ? 4 : 2;
  const vertexBase = at, indexBase = at + VERTEX_BYTES * nVertex;
  if (indexBase + indexBytes * nIndex !== bytes.byteLength) throw Error("Manifest v4 length differs from its header");
  const scenes = records.map((s) => {
    if (s.firstVertex + s.vertexCount > nVertex || s.firstIndex + s.indexCount > nIndex) {
      throw Error("Manifest v4 scene mesh out of range");
    }
    // Copy through a DataView-free path only when aligned; the blob offset is arbitrary.
    const vertices = new Float32Array(s.vertexCount * VERTEX_BYTES / 4);
    for (let i = 0; i < vertices.length; i++) vertices[i] = f32(vertexBase + VERTEX_BYTES * s.firstVertex + 4 * i);
    const indices = new (wide ? Uint32Array : Uint16Array)(s.indexCount);
    for (let i = 0; i < indices.length; i++) {
      const p = indexBase + indexBytes * (s.firstIndex + i);
      indices[i] = wide ? u32(p) : dv.getUint16(p, true);
    }
    return { ...s, vertices, indices };
  });
  return { seq, flags, rgba: Boolean(flags & V4_FLAG_RGBA), rowStreaming: Boolean(flags & V4_FLAG_ROW_STREAMING),
    mosaic: Boolean(flags & V4_FLAG_MOSAIC), commands, scenes };
}

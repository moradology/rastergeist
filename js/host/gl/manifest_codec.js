export const VERTEX_BYTES = 24; // vec2 offset high, vec2 offset low, vec2 pixel

export class ManifestSequenceError extends Error {}
const COMMAND_WORDS = 5;

// Manifest v4 (rg_exec::manifest_v4): the page-pool command stream and the scenes that sample
// it. The sequence number increases across single and multi-scene views.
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

/** Version of a supported manifest, or zero. */
export function manifestVersion(bytes) {
  if (bytes.byteLength < 4) return 0;
  const magic = new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true);
  return magic === V4_MAGIC ? 4 : 0;
}

/** The POOL command of a Manifest v4 blob (the one that allocates the pool and its page table), or null. */
export function poolCommand(bytes) {
  if (manifestVersion(bytes) !== 4 || bytes.byteLength < V4_HEADER_BYTES) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  // POOL follows at most one layer command.
  const n = Math.min(dv.getUint32(12, true), 2, Math.floor((bytes.byteLength - V4_HEADER_BYTES) / (4 * COMMAND_WORDS)));
  for (let i = 0; i < n; i++) {
    const at = V4_HEADER_BYTES + 4 * COMMAND_WORDS * i;
    if (dv.getUint32(at, true) === V4_POOL) return Array.from({ length: COMMAND_WORDS }, (_, j) => dv.getUint32(at + 4 * j, true));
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
  if (at + 4 * COMMAND_WORDS * nCmd > bytes.byteLength) throw Error("Truncated Manifest v4 command stream");
  const commands = [];
  for (let i = 0; i < nCmd; i++, at += 4 * COMMAND_WORDS) {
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

// Binary manifest decoder of the native renderer. Pure: no GL. Fields are read
// lazily from the little-endian buffer at each access, so a malformed manifest
// fails at the same field (and the same installation step) as a direct read.
//
// The packed manifest is little endian. World-copy selection and camera-relative
// origins use JS doubles. Native texels stay integer words through upload and fetch.
// Low words cost 8 B/vertex: 648 B for an 8-cell grid, ~0.06% of a 512² R32UI texture.
export const VERTEX_BYTES = 24; // vec2 offset high, vec2 offset low, vec2 pixel
// Mosaic manifests (rg_plan MOSAIC_MAGIC, MOSAIC_VERSION) prefix the single-view
// header with [magic, version] and append each record's painter scene index and
// gutter owner band (x | y << 16).
export const MOSAIC_MAGIC = 0x52474d32;
export const MOSAIC_VERSION = 3;

export class ManifestReader {
  /** Detects a mosaic (v3) manifest and rejects other mosaic versions. */
  constructor(bytes) {
    this.bytes = bytes;
    this.dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.mosaic = bytes.byteLength >= 8 && this.word(0) === MOSAIC_MAGIC;
    if (this.mosaic && this.word(4) !== MOSAIC_VERSION) throw Error("Unsupported mosaic manifest version " + this.word(4));
    // Header word offsets are relative to `head`; records start at `head + 24`.
    this.head = this.mosaic ? 8 : 0;
    this.stride = this.mosaic ? 88 : 80;
    this.first = this.head + 24;
  }

  word(i) { return this.dv.getUint32(i, true); }

  /** Read the tile count and locate the vertex and index tables. Returns the count. */
  layout() {
    this.count = this.word(this.head);
    this.vertexBase = this.first + this.stride * this.count;
    this.indexBase = this.vertexBase + VERTEX_BYTES * this.word(this.head + 20);
    return this.count;
  }

  /** Regular-grid cell count of the view. */
  get cells() { return this.word(this.head + 4); }
  get rowStreaming() { return !!this.word(this.head + 12); }
  /** The view's fine IFD. */
  get ifd() { return this.word(this.head + 16); }

  record(i) { return new ManifestRecord(this, this.first + i * this.stride); }

  /** The record's 24 B vertices [off_hi.xy, off_lo.xy, px.uv], viewing the manifest buffer. */
  vertices(rec) {
    const bytes = this.bytes;
    return new Float32Array(
      bytes.buffer,
      bytes.byteOffset + this.vertexBase + VERTEX_BYTES * rec.firstVertex,
      rec.nv * VERTEX_BYTES / Float32Array.BYTES_PER_ELEMENT,
    );
  }

  /** The record's u16 triangle indices, viewing the manifest buffer. */
  indices(rec) {
    const bytes = this.bytes;
    return new Uint16Array(bytes.buffer, bytes.byteOffset + this.indexBase + 2 * rec.firstIndex, rec.ni);
  }
}

// One tile record (80 B; 88 B in a mosaic manifest).
class ManifestRecord {
  constructor(reader, p) {
    this.m = reader;
    this.p = p;
  }
  word(offset) { return this.m.word(this.p + offset); }
  get id() { return this.word(0); }
  get ifd() { return this.word(4); }
  get tx() { return this.word(8); }
  get ty() { return this.word(12); }
  get w() { return this.word(16); }
  get h() { return this.word(20); }
  /** f64 EPSG:3857 origin the vertex offsets are relative to. */
  get origin() { return [this.m.dv.getFloat64(this.p + 24, true), this.m.dv.getFloat64(this.p + 32, true)]; }
  get firstVertex() { return this.word(40); }
  get nv() { return this.word(44); }
  get firstIndex() { return this.word(48); }
  get ni() { return this.word(52); }
  /** f32 [left, bottom, right, top] relative to the origin. */
  get bbox() { return Array.from({ length: 4 }, (_, j) => this.m.dv.getFloat32(this.p + 56 + j * 4, true)); }
  /** 0 for the fine level, 1 for a coarse underlay. */
  get level() { return this.word(72); }
  /** Regular grid cells, or 0x80000000 | n for an indexed mesh. */
  get cells() { return this.word(76); }
  /** Mosaic only: painter scene index. */
  get scene() { return this.word(80); }
  /** Mosaic only: gutter owner band, x | y << 16. */
  get band() { return this.word(84); }
}

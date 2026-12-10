// Scene geometry of the native renderer (js/host/gl_native.js): one vertex array per
// scene holding the merged meshes of its tiles, and the world-copy origins every scene
// draws its instances from. Pure GL bookkeeping: which tiles exist is Rust's decision.
import { A_OFF_HI, A_OFF_LO, A_PX, GpuAllocationError, I_ORIGIN_HI, I_ORIGIN_LO, bufferStore } from "./programs.js";
import { VERTEX_BYTES } from "./manifest_codec.js";

const VERTEX_FLOATS = VERTEX_BYTES / Float32Array.BYTES_PER_ELEMENT;
// WebGL2 always restarts primitives at the all-ones index, so 16-bit indices address
// vertices 0..65534.
const MAX_SHORT_VERTICES = 0xffff;

/**
 * GPU bytes of a scene's merged buffers: 24 B vertices plus one index per mesh index, 16-bit
 * while the scene's vertices fit. Mirrors `scene_geometry_bytes` in rg-exec's residency.rs.
 */
export function sceneGeometryBytes(vertices, indices) {
  return vertices * VERTEX_BYTES + indices * (vertices <= MAX_SHORT_VERTICES ? 2 : 4);
}

/** One world copy: vec2 origin high, vec2 origin low (the df64 words of DF64_GLSL). */
export const INSTANCE_BYTES = 16;
const INSTANCE_WORDS = INSTANCE_BYTES / Float32Array.BYTES_PER_ELEMENT;
export const MAX_INSTANCES = 256;
/** The origin buffer never resizes, so hosts and Rust's ledger count it as fixed bytes. */
export const INSTANCE_BUFFER_BYTES = MAX_INSTANCES * INSTANCE_BYTES;

function glObject(object, what) {
  if (!object) throw new GpuAllocationError("Cannot allocate GL " + what);
  return object;
}

/**
 * The camera-relative origins of every world copy one pass draws, one record per
 * instance. A pass stages its copies on the CPU in doubles, split into df64 words, as
 * runs (one per tile); the draws then read them from a fixed MAX_INSTANCES window of
 * the staged records. A pass that fits the window costs one bufferSubData, or none
 * when the buffer already holds the same origins (an unchanged camera, the overlay
 * pass after the data pass).
 */
export class InstanceOrigins {
  constructor(gl) {
    this.gl = gl;
    this.buffer = glObject(gl.createBuffer(), "buffer");
    try {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
      bufferStore(gl, gl.ARRAY_BUFFER, INSTANCE_BUFFER_BYTES, gl.DYNAMIC_DRAW);
    } catch (error) {
      gl.deleteBuffer(this.buffer);
      throw error;
    }
    // Staged records, as floats and as their bit patterns.
    this.words = new Float32Array(MAX_INSTANCES * INSTANCE_WORDS);
    this.bits = new Uint32Array(this.words.buffer);
    this.count = 0;
    // The previous run, for runs that repeat it (tiles sharing an origin and its copies).
    this.runFirst = this.runCount = 0;
    // Staged records [first, first + count) the buffer holds, and the buffer's bit patterns.
    this.windowFirst = this.windowCount = 0;
    this.held = new Uint32Array(MAX_INSTANCES * INSTANCE_WORDS);
  }

  /** Start staging a pass. */
  begin() {
    this.count = this.runFirst = this.runCount = this.windowCount = 0;
  }

  /** Stage one world copy of the current run. */
  push(hiX, hiY, loX, loY) {
    const at = this.count++ * INSTANCE_WORDS;
    if (at === this.words.length) {
      const grown = new Float32Array(2 * at);
      grown.set(this.words);
      this.words = grown;
      this.bits = new Uint32Array(grown.buffer);
    }
    const words = this.words;
    words[at] = hiX;
    words[at + 1] = hiY;
    words[at + 2] = loX;
    words[at + 3] = loY;
  }

  /**
   * Close the run staged since record `first` and return where its records start: a
   * run equal to the previous one shares that run's records.
   */
  run(first) {
    const count = this.count - first, bits = this.bits;
    if (count === this.runCount && first > this.runFirst) {
      const a = this.runFirst * INSTANCE_WORDS, b = first * INSTANCE_WORDS, n = count * INSTANCE_WORDS;
      let i = 0;
      while (i < n && bits[a + i] === bits[b + i]) i++;
      if (i === n) {
        this.count = first;
        return this.runFirst;
      }
    }
    this.runFirst = first;
    this.runCount = count;
    return first;
  }

  /** Bind the origin buffer: instance attribute pointers are set against it. */
  bind() {
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.buffer);
  }

  /**
   * Byte offset in the bound buffer of staged records [first, first + count), with
   * count <= MAX_INSTANCES; moves the window there when it does not hold them.
   */
  locate(first, count) {
    if (first < this.windowFirst || first + count > this.windowFirst + this.windowCount) {
      this.windowFirst = first;
      this.windowCount = Math.min(this.count - first, MAX_INSTANCES);
      const from = first * INSTANCE_WORDS, n = this.windowCount * INSTANCE_WORDS, { bits, held } = this;
      let changed = false;
      for (let i = 0; i < n; i++) {
        if (held[i] === bits[from + i]) continue;
        held[i] = bits[from + i];
        changed = true;
      }
      if (changed) this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, this.words, from, n);
    }
    return (first - this.windowFirst) * INSTANCE_BYTES;
  }

  /** Stage one df64 anchor for each consecutive group of world copies. */
  uploadAnchors(first, count, stride) {
    const anchors = Math.ceil(count / stride);
    for (let i = 0; i < anchors; i++) {
      const start = (first + i * stride) * INSTANCE_WORDS;
      this.held.set(this.bits.subarray(start, start + INSTANCE_WORDS), i * INSTANCE_WORDS);
    }
    this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, this.held, 0, anchors * INSTANCE_WORDS);
    this.windowCount = 0;
  }

  dispose() {
    this.gl.deleteBuffer(this.buffer);
    this.buffer = null;
  }
}

/**
 * One scene's tiles as a single vertex array: their vertices concatenated in one
 * buffer, their indices rebased onto it in another, each tile drawing its own index
 * range (`t.indexOffset`, `t.ni`), and the per-instance origin attributes read from
 * the renderer's InstanceOrigins.
 *
 * The buffers always fit the member tiles exactly, so their bytes are the sum Rust's
 * ledger charges: add() and remove() only change membership, and upload() re-packs
 * the scene once per manifest that changed it. `account(delta)` hears every byte.
 */
export class SceneGeometry {
  constructor(gl, origins, account) {
    this.gl = gl;
    this.account = account;
    this.tiles = new Set();
    this.vertices = this.indices = 0;
    this.vertexBytes = this.indexBytes = 0;
    this.indexType = gl.UNSIGNED_SHORT;
    // Whether the buffers still hold an earlier membership.
    this.stale = false;
    this.instanceOffset = -1;
    this.vao = this.vbo = this.ibo = null;
    try {
      this.vao = glObject(gl.createVertexArray(), "vertex array");
      this.vbo = glObject(gl.createBuffer(), "buffer");
      this.ibo = glObject(gl.createBuffer(), "buffer");
      gl.bindVertexArray(this.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      [A_OFF_HI, A_OFF_LO, A_PX].forEach((location, i) => {
        gl.enableVertexAttribArray(location);
        gl.vertexAttribPointer(location, 2, gl.FLOAT, false, VERTEX_BYTES, 8 * i);
      });
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
      origins.bind();
      for (const location of [I_ORIGIN_HI, I_ORIGIN_LO]) {
        gl.enableVertexAttribArray(location);
        gl.vertexAttribDivisor(location, 1);
      }
      this.pointInstances(0);
      gl.bindVertexArray(null);
    } catch (error) {
      this.dispose();
      throw error;
    }
  }

  get bytes() { return this.vertexBytes + this.indexBytes; }

  /** `t.vertices` (24 B words) and `t.indices` (tile-local) join the scene at the next upload(). */
  add(t) {
    this.tiles.add(t);
    this.vertices += t.vertices.length / VERTEX_FLOATS;
    this.indices += t.indices.length;
    this.stale = true;
    t.geometry = this;
  }

  remove(t) {
    this.tiles.delete(t);
    this.vertices -= t.vertices.length / VERTEX_FLOATS;
    this.indices -= t.indices.length;
    this.stale = true;
    t.geometry = null;
  }

  /** Re-pack the member tiles into exactly fitting buffers and hand each its index range. */
  upload() {
    const gl = this.gl, wide = this.vertices > MAX_SHORT_VERTICES;
    const vertices = new Float32Array(this.vertices * VERTEX_FLOATS);
    const indices = new (wide ? Uint32Array : Uint16Array)(this.indices);
    let base = 0, first = 0;
    for (const t of this.tiles) {
      vertices.set(t.vertices, base * VERTEX_FLOATS);
      for (let i = 0; i < t.indices.length; i++) indices[first + i] = base + t.indices[i];
      t.indexOffset = first * indices.BYTES_PER_ELEMENT;
      base += t.vertices.length / VERTEX_FLOATS;
      first += t.indices.length;
    }
    // The element buffer binding belongs to the vertex array.
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    try {
      bufferStore(gl, gl.ARRAY_BUFFER, vertices);
      this.account(vertices.byteLength - this.vertexBytes);
      this.vertexBytes = vertices.byteLength;
      bufferStore(gl, gl.ELEMENT_ARRAY_BUFFER, indices);
      this.account(indices.byteLength - this.indexBytes);
      this.indexBytes = indices.byteLength;
    } finally {
      gl.bindVertexArray(null);
    }
    this.indexType = wide ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
    this.stale = false;
  }

  /**
   * Read this scene's instances from byte `offset` of the bound InstanceOrigins buffer.
   * WebGL2 has no base instance, so the offset is this vertex array's pointer state;
   * the array must be bound.
   */
  pointInstances(offset) {
    if (offset === this.instanceOffset) return;
    const gl = this.gl;
    gl.vertexAttribPointer(I_ORIGIN_HI, 2, gl.FLOAT, false, INSTANCE_BYTES, offset);
    gl.vertexAttribPointer(I_ORIGIN_LO, 2, gl.FLOAT, false, INSTANCE_BYTES, offset + 8);
    this.instanceOffset = offset;
  }

  dispose() {
    const gl = this.gl;
    gl.deleteVertexArray(this.vao);
    gl.deleteBuffer(this.vbo);
    gl.deleteBuffer(this.ibo);
    this.vao = this.vbo = this.ibo = null;
    this.account(-this.bytes);
    this.vertexBytes = this.indexBytes = 0;
  }
}

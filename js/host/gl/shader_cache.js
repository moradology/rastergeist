// Pending programs own their attached shaders via GL deletion semantics. A
// shader is marked for deletion as soon as it is attached, including on error.
export class ShaderCache {
  constructor(gl, finish, limit = 16) {
    this.gl = gl;
    this.finish = finish;
    this.limit = limit;
    this.ext = gl.getExtension("KHR_parallel_shader_compile");
    this.entries = new Map();
    this.links = 0;
  }

  get(key, vertex, fragment) {
    if (!this.ext) return null;
    const gl = this.gl;
    let entry = this.entries.get(key);
    if (!entry) {
      if (this.entries.size === this.limit) this.remove(this.entries.keys().next().value);
      entry = { program: gl.createProgram(), ready: null };
      this.entries.set(key, entry);
      if (!entry.program) return null;
      try {
        for (const [type, source] of [
          [gl.VERTEX_SHADER, vertex],
          [gl.FRAGMENT_SHADER, fragment()],
        ]) {
          const shader = gl.createShader(type);
          if (!shader) throw Error("Cannot allocate expression shader");
          try {
            gl.shaderSource(shader, source);
            gl.compileShader(shader);
            gl.attachShader(entry.program, shader);
          } finally {
            gl.deleteShader(shader);
          }
        }
        gl.linkProgram(entry.program);
        this.links++;
      } catch {
        gl.deleteProgram(entry.program);
        entry.program = null;
      }
      return null;
    }
    this.entries.delete(key);
    this.entries.set(key, entry);
    if (
      !entry.ready &&
      entry.program &&
      gl.getProgramParameter(entry.program, this.ext.COMPLETION_STATUS_KHR)
    ) {
      try {
        if (gl.getProgramParameter(entry.program, gl.LINK_STATUS)) entry.ready = this.finish(entry.program);
      } catch {
        entry.ready = null;
      } finally {
        if (!entry.ready) {
          gl.deleteProgram(entry.program);
          entry.program = null;
        }
      }
    }
    return entry.ready;
  }

  remove(key) {
    const entry = this.entries.get(key);
    if (entry.program) this.gl.deleteProgram(entry.program);
    this.entries.delete(key);
  }

  dispose() {
    for (const key of this.entries.keys()) this.remove(key);
  }
}

export class ExpressionRing {
  static ringSize(gl, bytes) {
    const align = gl.getParameter(gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT) || 256;
    return Math.ceil(bytes / align) * align * 3;
  }

  constructor(gl, bytes) {
    this.gl = gl;
    this.bytes = bytes;
    this.words = new Uint32Array(bytes / 4);
    this.wordCount = 0;
    const align = gl.getParameter(gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT) || 256;
    this.stride = Math.ceil(bytes / align) * align;
    this.size = this.stride * 3;
    this.offset = -this.stride;
    this.buffer = gl.createBuffer();
    if (!this.buffer) throw Error("Cannot allocate expression UBO");
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.buffer);
    try {
      gl.bufferData(gl.UNIFORM_BUFFER, this.size, gl.DYNAMIC_DRAW);
    } finally {
      gl.bindBuffer(gl.UNIFORM_BUFFER, null);
    }
  }

  update(segments) {
    const gl = this.gl;
    const offsets = new Int32Array(3).fill(-1);
    let cursor = 0, dirty = this.offset < 0;
    for (const [i, { words }] of segments.entries()) {
      if (cursor + words.length > this.words.length) {
        throw Error(`Expression UBO overflow: ${cursor + words.length} words exceeds ${this.words.length}`);
      }
      offsets[i] = cursor;
      for (const word of words) {
        if (this.words[cursor] !== word) dirty = true;
        this.words[cursor++] = word;
      }
    }
    if (dirty || cursor > this.wordCount) {
      this.wordCount = cursor;
      this.offset = (this.offset + this.stride) % this.size;
      gl.bindBuffer(gl.UNIFORM_BUFFER, this.buffer);
      try {
        gl.bufferSubData(gl.UNIFORM_BUFFER, this.offset, this.words, 0, cursor);
      } finally {
        gl.bindBuffer(gl.UNIFORM_BUFFER, null);
      }
    }
    return offsets;
  }

  bind(point) {
    this.gl.bindBufferRange(this.gl.UNIFORM_BUFFER, point, this.buffer, this.offset, this.bytes);
  }
  dispose() {
    this.gl.deleteBuffer(this.buffer);
  }
}

// The packed manifest is little endian. Only vertex attributes and texture values
// cross into f32. World-copy selection and camera-relative origins use JS doubles.
const CAP = Math.PI * 6378137;
const WORLD = 2 * CAP;
const BG = [0.043, 0.059, 0.090];
const vertex = `#version 300 es
layout(location=0) in vec2 a_off;
layout(location=1) in vec2 a_px;
uniform vec2 u_origin, u_scale;
out vec2 v_px;
void main() {
  v_px = a_px;
  gl_Position = vec4((u_origin + a_off) * u_scale, 0., 1.);
}`;
const data = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 v_px;
uniform sampler2D u_tile, u_lut;
uniform vec2 u_size, u_ramp;
uniform vec3 u_bg;
uniform float u_ready;
out vec4 color;
void main() {
  ivec2 own = clamp(ivec2(floor(v_px)), ivec2(0), ivec2(u_size)-1);
  if (float(own.y) >= u_ready) discard;
  vec2 samplePair = texelFetch(u_tile, own+1, 0).rg;
  if (samplePair.g < 0.5) { color = vec4(u_bg, 1.); return; }
  int index = int(clamp((samplePair.r-u_ramp.x)*u_ramp.y, 0., 255.));
  vec4 c = texelFetch(u_lut, ivec2(index,0), 0);
  color = vec4(mix(u_bg,c.rgb,c.a),1.);
}`;
const overlay = `#version 300 es
precision highp float;
in vec2 v_px;
uniform vec2 u_size;
uniform float u_cells, u_ready;
uniform vec3 u_strip;
out vec4 color;
void over(vec3 rgb,float a) { color = vec4(rgb*a,a) + color*(1.-a); }
void main() {
  vec2 scale = 1. / max(vec2(length(vec2(dFdx(v_px.x),dFdy(v_px.x))),
                               length(vec2(dFdx(v_px.y),dFdy(v_px.y)))),vec2(1e-6));
  vec3 tint = vec3(.22,.74,.97), amber = vec3(.984,.749,.141);
  color = vec4(0.);
  if (v_px.y >= u_ready) over(tint,.07);
  if (v_px.y >= u_strip.x && v_px.y < u_strip.y) over(amber,.35*u_strip.z);
  vec2 cell = u_size/u_cells;
  vec2 grid = abs(fract(v_px/cell+.5)-.5)*cell*scale;
  over(vec3(1.),.12*(1.-smoothstep(.5,1.5,min(grid.x,grid.y))));
  vec2 edge = min(v_px,u_size-v_px)*scale;
  over(tint,.70*(1.-smoothstep(1.,2.,min(edge.x,edge.y))));
  if (u_ready>0. && u_ready<u_size.y)
    over(amber,.95*(1.-smoothstep(1.,2.,abs(v_px.y-u_ready)*scale.y)));
  if (color.a < .004) discard;
}`;

function program(gl, fragment) {
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
    gl.deleteShader(s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
  const uniforms = {};
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    const name = gl.getActiveUniform(p, i).name;
    uniforms[name] = gl.getUniformLocation(p, name);
  }
  return { p, ...uniforms };
}

function buffer(gl, target, bytes) {
  const buf = gl.createBuffer();
  gl.bindBuffer(target, buf);
  gl.bufferData(target, bytes, gl.STATIC_DRAW);
  return buf;
}

export class NativeRenderer {
  constructor(gl, createTexture) {
    this.gl = gl;
    this.texture = createTexture;
    this.data = program(gl, data);
    this.overlay = program(gl, overlay);
    this.lut = createTexture(gl.RGBA8, 256, 1);
    this.tiles = new Map();
    this.shared = new Map();
    this.visible = [];
    this.bytes = 0;
    this.byteCap = 192 * 1024 * 1024;
  }

  layer(sources, expr, min, max, lut) {
    const gl = this.gl;
    if (expr !== this.expr || sources !== this.sources) {
      this.visible = [];
      for (const [key, t] of this.tiles) {
        if (sources !== this.sources) this.evict(key, t);
        else this.dropTexture(t);
      }
    }
    this.sources = sources;
    this.expr = expr;
    const lo = Math.fround(min), hi = Math.fround(max);
    this.ramp = [lo, hi > lo ? Math.fround(255 / Math.fround(hi - lo)) : 0];
    gl.bindTexture(gl.TEXTURE_2D, this.lut);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 1, gl.RGBA, gl.UNSIGNED_BYTE, lut);
  }

  dropTexture(t) {
    if (!t.tex) return;
    this.gl.deleteTexture(t.tex);
    this.bytes -= t.textureBytes;
    t.tex = null;
    t.genRows = t.readyRows = 0;
    t.flash = -Infinity;
  }

  // An edge tile can produce every valid row before its compressed padding finishes.
  // A failed contributing range invalidates provisional uploads from this generation.
  invalidateVisible() {
    for (const t of this.visible) this.dropTexture(t);
    this.visible = [];
  }

  evict(key, t) {
    const gl = this.gl;
    gl.deleteTexture(t.tex);
    gl.deleteBuffer(t.vbo);
    gl.deleteBuffer(t.ebo);
    gl.deleteVertexArray(t.vao);
    this.bytes -= t.geometryBytes + (t.tex ? t.textureBytes : 0);
    this.tiles.delete(key);
  }

  grid(n) {
    if (!this.shared.has(n)) {
      const indices = [];
      for (let y = 0; y < n; y++) {
        for (let x = 0; x < n; x++) {
          const a = y * (n + 1) + x, b = a + 1, c = b + n + 1, d = c - 1;
          indices.push(a, b, c, a, c, d);
        }
      }
      const words = Uint16Array.from(indices);
      this.shared.set(n, { words, buffer: buffer(this.gl, this.gl.ELEMENT_ARRAY_BUFFER, words) });
    }
    return this.shared.get(n);
  }

  manifest(bytes) {
    const gl = this.gl, dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const word = (i) => dv.getUint32(i, true);
    const count = word(0), cells = word(4), vertexBase = 24 + 72 * count;
    const indexBase = vertexBase + 16 * word(20);
    // Reserve the new visible set before allocating. Evict offscreen results in
    // Map order so a pan never needs both full working sets at once.
    const wanted = new Set();
    let required = 0;
    for (let i = 0; i < count; i++) {
      const p = 24 + i * 72;
      const key = [word(p + 4), word(p + 8), word(p + 12)].join("/");
      wanted.add(key);
      required += (word(p + 16) + 2) * (word(p + 20) + 2) * 8 + word(p + 44) * 16 + word(p + 52) * 2;
    }
    if (required > this.byteCap) throw Error("Visible native tiles exceed the GPU cache budget");
    let retained = required;
    for (const [key, t] of this.tiles) {
      if (!wanted.has(key)) retained += t.geometryBytes + (t.tex ? t.textureBytes : 0);
    }
    for (const [key, t] of this.tiles) {
      if (retained <= this.byteCap) break;
      if (!wanted.has(key)) {
        retained -= t.geometryBytes + (t.tex ? t.textureBytes : 0);
        this.evict(key, t);
      }
    }
    this.cells = cells;
    this.rowStreaming = !!word(12);
    this.ifd = word(16);
    this.visible = [];
    for (let i = 0; i < count; i++) {
      const p = 24 + i * 72, id = word(p), ifd = word(p + 4), tx = word(p + 8), ty = word(p + 12);
      const w = word(p + 16), h = word(p + 20), key = [ifd, tx, ty].join("/");
      const nv = word(p + 44), ni = word(p + 52);
      let t = this.tiles.get(key);
      if (!t) {
        t = {
          key,
          ifd,
          w,
          h,
          genRows: 0,
          readyRows: 0,
          flash: -Infinity,
          geometryBytes: 0,
          textureBytes: (w + 2) * (h + 2) * 8,
        };
      }
      if (t.cells !== cells) {
        gl.deleteVertexArray(t.vao ?? null);
        gl.deleteBuffer(t.vbo ?? null);
        gl.deleteBuffer(t.ebo ?? null);
        this.bytes -= t.geometryBytes;
        t.origin = [dv.getFloat64(p + 24, true), dv.getFloat64(p + 32, true)];
        t.bbox = Array.from({ length: 4 }, (_, j) => dv.getFloat32(p + 56 + j * 4, true));
        const verts = new Float32Array(
          bytes.buffer,
          bytes.byteOffset + vertexBase + 16 * word(p + 40),
          nv * 4,
        );
        const idx = new Uint16Array(bytes.buffer, bytes.byteOffset + indexBase + 2 * word(p + 48), ni);
        t.vao = gl.createVertexArray();
        gl.bindVertexArray(t.vao);
        t.vbo = buffer(gl, gl.ARRAY_BUFFER, verts);
        for (const a of [0, 1]) {
          gl.enableVertexAttribArray(a);
          gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 16, 8 * a);
        }
        const grid = this.grid(cells);
        const regular = ni === grid.words.length && idx.every((v, j) => v === grid.words[j]);
        t.ebo = regular ? null : buffer(gl, gl.ELEMENT_ARRAY_BUFFER, idx);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, t.ebo ?? grid.buffer);
        gl.bindVertexArray(null);
        t.geometryBytes = verts.byteLength + (regular ? 0 : idx.byteLength);
        this.bytes += t.geometryBytes;
        t.ni = ni;
        t.cells = cells;
      }
      if (!t.tex) {
        t.tex = this.texture(gl.RG32F, w + 2, h + 2);
        this.bytes += t.textureBytes;
      }
      t.genRows = 0;
      this.tiles.delete(key);
      this.tiles.set(key, t);
      this.visible[id] = t;
    }
  }

  upload(desc, values) {
    const [, id, ifd, tx, ty, row, rows, w, h, format] = desc, t = this.visible[id];
    if (
      !t || t.key !== [ifd, tx, ty].join("/") || format !== 2 || w !== t.w || h !== t.h ||
      row !== t.genRows || !rows || row + rows > h || values.length !== rows * w * 2
    ) {
      throw Error("Native strip differs from manifest or row sequence");
    }
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, t.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 1, row + 1, w, rows, gl.RG, gl.FLOAT, values);
    t.genRows = row + rows;
    t.readyRows = Math.max(t.readyRows, t.genRows);
    t.row = row;
    t.flash = performance.now();
  }

  draw(bounds, width, height, showMesh) {
    const gl = this.gl, [x0, y0, x1, y1] = bounds, now = performance.now();
    gl.viewport(0, 0, width, height);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(...BG, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    // Include exactly the framebuffer pixel centers inside the display cap.
    const edge = (y) => Math.max(0, Math.min(height, Math.ceil((y - y0) / (y1 - y0) * height - 0.5)));
    gl.scissor(0, edge(-CAP), width, edge(CAP) - edge(-CAP));
    gl.enable(gl.SCISSOR_TEST);
    let flashing = false;
    const labels = [];
    for (const pass of showMesh ? [this.data, this.overlay] : [this.data]) {
      gl.useProgram(pass.p);
      gl.uniform2f(pass.u_scale, 2 / (x1 - x0), 2 / (y1 - y0));
      if (pass === this.data) {
        gl.uniform2fv(pass.u_ramp, this.ramp);
        gl.uniform3fv(pass.u_bg, BG);
        gl.uniform1i(pass.u_tile, 0);
        gl.uniform1i(pass.u_lut, 1);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.lut);
      } else {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      }
      for (const t of this.tiles.values()) {
        if (!t.tex || t.ifd !== this.ifd) continue;
        const [ox, oy] = t.origin, [left, bottom, right, top] = t.bbox;
        if (oy + top < y0 || oy + bottom > y1) continue;
        gl.bindVertexArray(t.vao);
        gl.uniform2f(pass.u_size, t.w, t.h);
        gl.uniform1f(pass.u_ready, t.readyRows);
        if (pass === this.data) {
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, t.tex);
        } else {
          const glow = Math.max(0, 1 - (now - t.flash) / 300);
          flashing ||= glow > 0;
          gl.uniform1f(pass.u_cells, t.cells);
          gl.uniform3f(pass.u_strip, t.row ?? 0, t.genRows, glow);
        }
        const last = Math.floor((x1 - ox - left) / WORLD);
        for (let k = Math.ceil((x0 - ox - right) / WORLD); k <= last; k++) {
          const x = ox + k * WORLD;
          gl.uniform2f(pass.u_origin, x - (x0 + x1) / 2, oy - (y0 + y1) / 2);
          gl.drawElements(gl.TRIANGLES, t.ni, gl.UNSIGNED_SHORT, 0);
          if (pass === this.data) labels.push({ key: t.key, x, y: oy, rows: t.readyRows, h: t.h });
        }
      }
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    return { labels, flashing };
  }
}

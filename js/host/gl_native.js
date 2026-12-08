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
uniform bool u_bilinear;
out vec4 color;
vec2 tap(ivec2 at, float weight) {
  vec2 pair = texelFetch(u_tile, at + 1, 0).rg;
  // Gutter validity comes from the neighbour's own arrived strip.
  bool interior = all(greaterThanEqual(at, ivec2(0))) && all(lessThan(at, ivec2(u_size)));
  if (pair.g < 0.5 || (interior && float(at.y) >= u_ready)) return vec2(0.);
  return vec2(pair.r * weight, weight);
}
void main() {
  ivec2 own = clamp(ivec2(floor(v_px)), ivec2(0), ivec2(u_size)-1);
  if (float(own.y) >= u_ready) discard;
  vec2 samplePair = texelFetch(u_tile, own+1, 0).rg;
  if (samplePair.g < 0.5) { color = vec4(u_bg, 1.); return; }
  float value = samplePair.r;
  if (u_bilinear) {
    vec2 q = clamp(v_px, vec2(0.), u_size) - 0.5;
    ivec2 i = ivec2(floor(q));
    vec2 f = fract(q);
    vec2 sum = tap(i, (1.-f.x)*(1.-f.y)) + tap(i+ivec2(1,0), f.x*(1.-f.y))
             + tap(i+ivec2(0,1), (1.-f.x)*f.y) + tap(i+1, f.x*f.y);
    value = sum.x / sum.y;
  }
  int index = int(clamp((value-u_ramp.x)*u_ramp.y, 0., 255.));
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

// Barycentric inverse of the tile mesh: origin-relative EPSG:3857 -> tile pixel coordinates.
function meshPixel(t, x, y) {
  const v = t.verts, idx = t.indices;
  for (let i = 0; i < t.ni; i += 3) {
    const a = 4 * idx[i], b = 4 * idx[i + 1], c = 4 * idx[i + 2];
    const dx = x - v[c], dy = y - v[c + 1];
    const det = (v[b + 1] - v[c + 1]) * (v[a] - v[c]) + (v[c] - v[b]) * (v[a + 1] - v[c + 1]);
    if (!det) continue;
    const l1 = ((v[b + 1] - v[c + 1]) * dx + (v[c] - v[b]) * dy) / det;
    const l2 = ((v[c + 1] - v[a + 1]) * dx + (v[a] - v[c]) * dy) / det;
    const l3 = 1 - l1 - l2;
    if (l1 >= -1e-6 && l2 >= -1e-6 && l3 >= -1e-6) {
      return [l1 * v[a + 2] + l2 * v[b + 2] + l3 * v[c + 2], l1 * v[a + 3] + l2 * v[b + 3] + l3 * v[c + 3]];
    }
  }
  return null;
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
    // CPU mirror for value @ cursor: per-tile f32 values (NaN = invalid) plus mesh copies.
    // Lifetime follows the GPU tile, so the GPU byte cap also bounds this memory.
    this.cpuBytes = 0;
    this.defaultByteCap = 192 * 1024 * 1024;
    this.byteCap = this.defaultByteCap;
  }

  layer(sources, expr) {
    if (expr !== this.expr || sources !== this.sources) {
      this.visible = [];
      for (const [key, t] of this.tiles) {
        if (sources !== this.sources) this.evict(key, t);
        else this.dropTexture(t);
      }
    }
    this.sources = sources;
    this.expr = expr;
  }

  style(min, max, bilinear, lut) {
    const gl = this.gl;
    this.bilinear = bilinear;
    const lo = Math.fround(min), hi = Math.fround(max);
    this.ramp = [lo, hi > lo ? Math.fround(255 / Math.fround(hi - lo)) : 0];
    if (!lut) return;
    gl.bindTexture(gl.TEXTURE_2D, this.lut);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 1, gl.RGBA, gl.UNSIGNED_BYTE, lut);
  }

  dropValues(t) {
    if (t.values) this.cpuBytes -= t.values.byteLength;
    t.values = null;
  }

  dropMesh(t) {
    if (t.verts) this.cpuBytes -= t.verts.byteLength + (t.ownIndices ? t.indices.byteLength : 0);
    t.verts = t.indices = null;
  }

  dropTexture(t) {
    this.dropValues(t);
    if (!t.tex) return;
    this.gl.deleteTexture(t.tex);
    this.bytes -= t.textureBytes;
    t.tex = t.edges = null;
    t.complete = false;
    t.genRows = t.readyRows = 0;
    t.flash = -Infinity;
  }

  // Only publish complete textures to the next query after the compressed
  // ranges finish successfully (edge-tile padding can still fail to decode).
  commit() {
    this.streaming = false;
    for (const t of this.visible) {
      if (t.genRows === t.h) t.complete = true;
    }
  }

  have() {
    const keys = [];
    for (const t of this.tiles.values()) {
      if (t.complete) keys.push(t.ifd, t.tx, t.ty);
    }
    return keys;
  }

  clear() {
    this.streaming = false;
    for (const [key, t] of this.tiles) this.evict(key, t);
    this.visible = [];
  }

  dispose() {
    this.clear();
    for (const g of this.shared.values()) this.gl.deleteBuffer(g.buffer);
    this.gl.deleteTexture(this.lut);
    this.gl.deleteProgram(this.data.p);
    this.gl.deleteProgram(this.overlay.p);
  }

  evict(key, t) {
    const gl = this.gl;
    gl.deleteTexture(t.tex);
    gl.deleteBuffer(t.vbo);
    gl.deleteBuffer(t.ebo);
    gl.deleteVertexArray(t.vao);
    this.bytes -= t.geometryBytes + (t.tex ? t.textureBytes : 0);
    this.dropValues(t);
    this.dropMesh(t);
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
    this.streaming = true;
    const gl = this.gl, dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const word = (i) => dv.getUint32(i, true);
    const count = word(0), vertexBase = 24 + 80 * count;
    const indexBase = vertexBase + 16 * word(20);
    // Reserve the new visible set before allocating. Evict offscreen results in
    // Map order so a pan never needs both full working sets at once.
    const wanted = new Set();
    let required = 0;
    for (let i = 0; i < count; i++) {
      const p = 24 + i * 80;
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
    this.cells = word(4);
    this.underlayIfd = null;
    this.rowStreaming = !!word(12);
    this.ifd = word(16);
    this.visible = [];
    for (let i = 0; i < count; i++) {
      const p = 24 + i * 80, id = word(p), ifd = word(p + 4), tx = word(p + 8), ty = word(p + 12);
      const w = word(p + 16), h = word(p + 20), key = [ifd, tx, ty].join("/");
      const nv = word(p + 44), ni = word(p + 52), cells = word(p + 76);
      if (word(p + 72) === 1) this.underlayIfd = ifd;
      let t = this.tiles.get(key);
      if (!t) {
        t = {
          key,
          ifd,
          tx,
          ty,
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
        // Own copies so the manifest blob can be released; regular grids share their indices.
        this.dropMesh(t);
        t.verts = verts.slice();
        t.ownIndices = !regular;
        t.indices = regular ? grid.words : idx.slice();
        this.cpuBytes += t.verts.byteLength + (regular ? 0 : t.indices.byteLength);
        t.geometryBytes = verts.byteLength + (regular ? 0 : idx.byteLength);
        this.bytes += t.geometryBytes;
        t.ni = ni;
        t.cells = cells;
      }
      if (!t.tex) {
        t.tex = this.texture(gl.RG32F, w + 2, h + 2);
        t.edges = {
          left: new Float32Array(2 * h),
          right: new Float32Array(2 * h),
          top: new Float32Array(2 * w),
          bottom: new Float32Array(2 * w),
        };
        this.neighbours(t, (other, dx, dy) => this.copyEdge(other, t, -dx, -dy, 0, other.readyRows));
        this.bytes += t.textureBytes;
      }
      t.genRows = 0;
      this.tiles.delete(key);
      this.tiles.set(key, t);
      this.visible[id] = t;
    }
  }

  neighbours(t, visit) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const other = this.tiles.get([t.ifd, t.tx + dx, t.ty + dy].join("/"));
        if (other?.tex) visit(other, dx, dy);
      }
    }
  }

  // dx,dy locate the destination relative to the source in TIFF tile space.
  copyEdge(src, dst, dx, dy, row, end) {
    if (end <= row || (dy < 0 && row !== 0) || (dy > 0 && end !== src.h)) return;
    const gl = this.gl;
    const x = dx < 0 ? dst.w + 1 : dx > 0 ? 0 : 1;
    const y = dy < 0 ? dst.h + 1 : dy > 0 ? 0 : row + 1;
    let bytes;
    if (dy) {
      bytes = dy < 0 ? src.edges.top : src.edges.bottom;
      if (dx) bytes = dx < 0 ? bytes.subarray(0, 2) : bytes.subarray(-2);
    } else {
      bytes = (dx < 0 ? src.edges.left : src.edges.right).subarray(2 * row, 2 * end);
    }
    gl.bindTexture(gl.TEXTURE_2D, dst.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, dx ? 1 : src.w, dy ? 1 : end - row, gl.RG, gl.FLOAT, bytes);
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
    const stride = w * 2;
    for (let i = 0; i < rows; i++) {
      const dst = 2 * (i + row), first = i * stride, last = first + stride - 2;
      t.edges.left[dst] = values[first];
      t.edges.left[dst + 1] = values[first + 1];
      t.edges.right[dst] = values[last];
      t.edges.right[dst + 1] = values[last + 1];
    }
    if (!t.values) {
      t.values = new Float32Array(w * h);
      this.cpuBytes += t.values.byteLength;
    }
    for (let i = 0, base = row * w, n = rows * w; i < n; i++) {
      t.values[base + i] = values[2 * i + 1] >= 0.5 ? values[2 * i] : NaN;
    }
    if (!row) t.edges.top.set(values.subarray(0, stride));
    if (row + rows === h) t.edges.bottom.set(values.subarray(-stride));
    this.neighbours(t, (other, dx, dy) => this.copyEdge(t, other, dx, dy, row, row + rows));
    const end = row + rows;
    t.genRows = end;
    if (end > t.readyRows) {
      t.row = Math.max(row, t.readyRows);
      t.stripEnd = end;
      t.readyRows = end;
      t.flash = performance.now();
    }
  }

  // Exact f32 value under an EPSG:3857 point, as drawn: the fine level wins over the underlay,
  // rows past the ready frontier fall through (the shader discards them), and nodata texels
  // are opaque. Inverts the drawn triangle mesh, so curved polar/UTM tiles resolve exactly.
  lookup(x, y) {
    if (!(Math.abs(y) < CAP)) return null;
    const levels = this.underlayIfd == null ? [this.ifd] : [this.ifd, this.underlayIfd];
    for (const ifd of levels) {
      for (const t of this.tiles.values()) {
        if (t.ifd !== ifd || !t.tex || !t.values || !t.verts || !t.readyRows) continue;
        const [left, bottom, right, top] = t.bbox;
        const ly = y - t.origin[1];
        if (ly < bottom || ly > top) continue;
        let lx = x - t.origin[0];
        lx -= Math.round((lx - (left + right) / 2) / WORLD) * WORLD;
        if (lx < left || lx > right) continue;
        const px = meshPixel(t, lx, ly);
        if (!px) continue;
        const col = Math.min(t.w - 1, Math.max(0, Math.floor(px[0])));
        const row = Math.min(t.h - 1, Math.max(0, Math.floor(px[1])));
        if (row >= t.readyRows) continue;
        const value = t.values[row * t.w + col];
        return { value, valid: !Number.isNaN(value), ifd: t.ifd, tx: t.tx, ty: t.ty, col, row };
      }
    }
    return null;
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
    // Include cached neighbours for immediate camera redraw before the next manifest.
    const levels = this.underlayIfd == null ? [this.ifd] : [this.underlayIfd, this.ifd];
    const drawTiles = levels.flatMap((ifd) =>
      Array.from(this.tiles.values()).filter((t) => t.tex && t.ifd === ifd)
    );
    for (const pass of showMesh ? [this.data, this.overlay] : [this.data]) {
      gl.useProgram(pass.p);
      gl.uniform2f(pass.u_scale, 2 / (x1 - x0), 2 / (y1 - y0));
      if (pass === this.data) {
        gl.uniform2fv(pass.u_ramp, this.ramp);
        gl.uniform3fv(pass.u_bg, BG);
        gl.uniform1i(pass.u_bilinear, +this.bilinear);
        gl.uniform1i(pass.u_tile, 0);
        gl.uniform1i(pass.u_lut, 1);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.lut);
      } else {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      }
      for (const t of drawTiles) {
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
          gl.uniform3f(pass.u_strip, t.row ?? 0, t.stripEnd ?? 0, glow);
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

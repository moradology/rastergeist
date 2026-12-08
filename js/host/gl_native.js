// The packed manifest is little endian. Only vertex attributes and texture values
// cross into f32. World-copy selection and camera-relative origins use JS doubles.
const CAP = Math.PI * 6378137;
const WORLD = 2 * CAP;
const BG = [0.043, 0.059, 0.090];
const vertex = `#version 300 es
precision highp float;
precision highp int;
layout(location=0) in uvec3 a_triangle;
layout(location=1) in float a_corner;
uniform highp sampler2D u_vertices;
uniform vec2 u_origin, u_originLow, u_scale, u_half;
flat out vec4 v_a, v_b, v_c;
vec4 vertexAt(uint i) {
  uint w = uint(textureSize(u_vertices, 0).x);
  vec4 v = texelFetch(u_vertices, ivec2(i % w, i / w), 0);
  // Recover the roundoff from adding a tile-local f32 offset to the high
  // part of its camera-relative f64 origin. Round the common endpoint once.
  vec2 sum = u_origin + v.xy;
  vec2 added = sum - u_origin;
  vec2 residual = (u_origin - (sum - added)) + (v.xy - added);
  vec2 relative = sum + (residual + u_originLow);
  return vec4(relative * u_scale, v.zw);
}
void main() {
  v_a = vertexAt(a_triangle.x);
  v_b = vertexAt(a_triangle.y);
  v_c = vertexAt(a_triangle.z);
  // Rasterize a conservative box. The fragment shader owns the unsnapped
  // triangle, so a hardware subpixel snap cannot lose a curved boundary pixel.
  vec2 lo = min(v_a.xy, min(v_b.xy, v_c.xy)) - .5;
  vec2 hi = max(v_a.xy, max(v_b.xy, v_c.xy)) + .5;
  int corner = int(a_corner);
  vec2 p = vec2((corner & 1) == 0 ? lo.x : hi.x,
                (corner & 2) == 0 ? lo.y : hi.y);
  gl_Position = vec4(p / u_half - 1., 0., 1.);
}`;
const ownership = `
flat in vec4 v_a, v_b, v_c;
uniform vec2 u_size;
float det2(vec2 a, vec2 b) { return a.x*b.y - a.y*b.x; }
// Use the same anchor when evaluating either orientation of a shared edge.
float edge(vec2 a, vec2 b, vec2 p) {
  bool forward = a.x < b.x || (a.x == b.x && a.y <= b.y);
  return forward ? det2(b-a, p-a) : -det2(a-b, p-b);
}
bool inside(float side, vec4 a, vec4 b, float winding) {
  if (side != 0.) return side * winding > 0.;
  // TIFF rectangles are half open on their right and lower pixel edges.
  if (a.z == b.z && (a.z == 0. || a.z == u_size.x)) return a.z == 0.;
  if (a.w == b.w && (a.w == 0. || a.w == u_size.y)) return a.w == 0.;
  vec2 d = (b.xy-a.xy) * winding;
  return d.y > 0. || (d.y == 0. && d.x < 0.);
}
vec2 tilePixel() {
  vec2 p = gl_FragCoord.xy;
  float area = edge(v_a.xy, v_b.xy, v_c.xy);
  float ab = edge(v_a.xy, v_b.xy, p);
  float bc = edge(v_b.xy, v_c.xy, p);
  float ca = edge(v_c.xy, v_a.xy, p);
  float winding = sign(area);
  if (area == 0. || !inside(ab, v_a, v_b, winding) ||
      !inside(bc, v_b, v_c, winding) || !inside(ca, v_c, v_a, winding)) discard;
  return v_a.zw + ((v_b.zw-v_a.zw)*ca + (v_c.zw-v_a.zw)*ab) / area;
}`;
const data = `#version 300 es
precision highp float;
precision highp sampler2D;
${ownership}
uniform sampler2D u_tile, u_lut;
uniform vec2 u_ramp;
uniform vec3 u_bg;
uniform float u_ready;
uniform bool u_bilinear, u_revealLower, u_coverage;
out vec4 color;
vec2 tap(ivec2 at, float weight) {
  vec2 pair = texelFetch(u_tile, at + 1, 0).rg;
  // Gutter validity comes from the neighbour's own arrived strip.
  bool interior = all(greaterThanEqual(at, ivec2(0))) && all(lessThan(at, ivec2(u_size)));
  if (pair.g < 0.5 || (interior && float(at.y) >= u_ready)) return vec2(0.);
  return vec2(pair.r * weight, weight);
}
void main() {
  vec2 v_px = tilePixel();
  ivec2 own = clamp(ivec2(floor(v_px)), ivec2(0), ivec2(u_size)-1);
  if (float(own.y) >= u_ready) discard;
  if (u_coverage) { color = vec4(0.); return; }
  vec2 samplePair = texelFetch(u_tile, own+1, 0).rg;
  if (samplePair.g < 0.5) { if (u_revealLower) discard; color = vec4(u_bg, 1.); return; }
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
${ownership}
uniform float u_cells, u_ready;
uniform vec3 u_strip;
out vec4 color;
void over(vec3 rgb,float a) { color = vec4(rgb*a,a) + color*(1.-a); }
void main() {
  vec2 v_px = tilePixel();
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
    this.mosaic = false;
    this.layers = [];
    this.tiles = new Map();
    this.shared = new Map();
    this.corners = buffer(gl, gl.ARRAY_BUFFER, Uint8Array.of(0, 1, 2, 3));
    this.visible = [];
    this.sceneLayers = [];
    this.bytes = 0;
    this.defaultByteCap = 192 * 1024 * 1024;
    this.byteCap = this.defaultByteCap;
  }

  layer(type, expr, bindings) {
    const layers = bindings.map(binding => JSON.stringify([binding, expr]));
    if (type !== this.type || layers.length !== this.layers.length ||
        layers.some((layer, i) => layer !== this.layers[i])) {
      this.visible = [];
      this.sceneLayers = [];
    }
    this.type = type;
    this.layers = layers;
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

  dropTexture(t) {
    if (!t.tex) return;
    this.gl.deleteTexture(t.tex);
    this.bytes -= t.textureBytes;
    t.tex = t.edges = null;
    t.complete = false;
    t.readyRows = 0;
    t.flash = -Infinity;
  }

  // Only publish complete textures to the next query after the compressed
  // ranges finish successfully (edge-tile padding can still fail to decode).
  commit() {
    this.streaming = false;
    for (const id of this.visible.keys()) this.commitTile(id);
  }

  commitTile(id) {
    const t = this.visible[id];
    if (t && this.streamRows[id] === t.h) t.complete = true;
  }

  key(layer, ifd, tx, ty) {
    return layer + "/" + [ifd, tx, ty].join("/");
  }

  have() {
    const byLayer = new Map();
    for (const t of this.tiles.values()) {
      if (!t.complete) continue;
      if (!byLayer.has(t.layer)) byLayer.set(t.layer, []);
      byLayer.get(t.layer).push(t);
    }
    const keys = [];
    this.layers.forEach((layer, scene) => {
      for (const t of byLayer.get(layer) ?? []) {
        if (this.mosaic) keys.push(scene);
        keys.push(t.ifd, t.tx, t.ty);
      }
    });
    return keys;
  }

  clear() {
    this.streaming = false;
    for (const [key, t] of this.tiles) this.evict(key, t);
    this.visible = [];
    this.sceneLayers = [];
  }

  dispose() {
    this.clear();
    for (const g of this.shared.values()) this.gl.deleteBuffer(g.buffer);
    this.gl.deleteBuffer(this.corners);
    this.gl.deleteTexture(this.lut);
    this.gl.deleteProgram(this.data.p);
    this.gl.deleteProgram(this.overlay.p);
  }

  dropGeometry(t) {
    const gl = this.gl;
    gl.deleteTexture(t.vertices ?? null);
    gl.deleteBuffer(t.ebo ?? null);
    gl.deleteVertexArray(t.vao ?? null);
    if (t.grid && --t.grid.refs === 0) {
      gl.deleteBuffer(t.grid.buffer);
      this.shared.delete(t.cells);
    }
    this.bytes -= t.geometryBytes;
    t.grid = t.vao = t.vertices = t.ebo = t.cells = null;
    t.geometryBytes = 0;
  }

  evict(key, t) {
    this.dropGeometry(t);
    this.dropTexture(t);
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
      this.shared.set(n, { words, refs: 0, buffer: buffer(this.gl, this.gl.ARRAY_BUFFER, words) });
    }
    return this.shared.get(n);
  }

  manifest(bytes) {
    this.streaming = false;
    const gl = this.gl, dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const word = (i) => dv.getUint32(i, true);
    const versioned = word(0) === 0x52474d32;
    if (versioned !== this.mosaic || (versioned && word(4) !== 2)) {
      throw Error("Unsupported native manifest version for this query");
    }
    const prefix = versioned ? 8 : 0, records = prefix + 24, stride = versioned ? 84 : 80;
    const sceneAt = p => versioned ? word(p + 80) : 0;
    const count = word(prefix), vertexBase = records + stride * count;
    const indexBase = vertexBase + 16 * word(prefix + 20);
    // At least 2048 texels per axis are guaranteed by WebGL2. Choose the
    // minimum rectangle with that row count (matches TileMesh::gpu_bytes).
    const vertexShape = nv => {
      const rows = Math.ceil(nv / 2048);
      return [Math.ceil(nv / rows), rows];
    };
    // Reserve the new visible set before allocating. Evict offscreen results in
    // Map order so a pan never needs both full working sets at once.
    const wanted = new Map();
    let required = 0;
    for (let i = 0; i < count; i++) {
      const p = records + i * stride;
      const layer = this.layers[sceneAt(p)];
      if (layer === undefined) throw Error("Unknown scene in native manifest");
      const key = this.key(layer, word(p + 4), word(p + 8), word(p + 12));
      if (wanted.has(key)) continue;
      wanted.set(key, word(p + 76));
      const [columns, rows] = vertexShape(word(p + 44));
      required += (word(p + 16) + 2) * (word(p + 20) + 2) * 8 + columns * rows * 16 + word(p + 52) * 2;
    }
    if (required > this.byteCap) throw Error("Visible native tiles exceed the GPU cache budget");
    let retained = required;
    for (const [key, t] of this.tiles) {
      if (!wanted.has(key)) retained += t.geometryBytes + (t.tex ? t.textureBytes : 0);
      else if (wanted.get(key) !== t.cells) this.dropGeometry(t);
    }
    for (const [key, t] of this.tiles) {
      if (retained <= this.byteCap) break;
      if (!wanted.has(key)) {
        retained -= t.geometryBytes + (t.tex ? t.textureBytes : 0);
        this.evict(key, t);
      }
    }
    this.cells = word(prefix + 4);
    this.underlayIfd = null;
    this.rowStreaming = !!word(prefix + 12);
    this.ifd = word(prefix + 16);
    this.visible = [];
    this.sceneLayers = [];
    this.streamRows = Array(count).fill(0);
    const sceneLayers = new Map();
    for (let i = 0; i < count; i++) {
      const p = records + i * stride, id = word(p), ifd = word(p + 4), tx = word(p + 8), ty = word(p + 12);
      const scene = sceneAt(p), coarse = word(p + 72) === 1, layer = this.layers[scene];
      const w = word(p + 16), h = word(p + 20), key = this.key(layer, ifd, tx, ty);
      const nv = word(p + 44), ni = word(p + 52), cells = word(p + 76);
      if (coarse) this.underlayIfd = ifd;
      let t = this.tiles.get(key);
      if (!t) {
        t = {
          key, layer, coord: [ifd, tx, ty].join("/"),
          ifd,
          tx,
          ty,
          w,
          h,
          readyRows: 0,
          flash: -Infinity,
          geometryBytes: 0,
          textureBytes: (w + 2) * (h + 2) * 8,
        };
      }
      if (t.cells !== cells) {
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
        const [columns, rows] = vertexShape(nv);
        t.vertices = this.texture(gl.RGBA32F, columns, rows);
        let pixels = verts;
        if (columns * rows !== nv) {
          pixels = new Float32Array(columns * rows * 4);
          pixels.set(verts);
        }
        gl.bindTexture(gl.TEXTURE_2D, t.vertices);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, columns, rows, gl.RGBA, gl.FLOAT, pixels);
        const grid = ni === cells * cells * 6 ? this.grid(cells) : null;
        const regular = grid && idx.every((v, j) => v === grid.words[j]);
        if (regular) {
          t.grid = grid;
          grid.refs++;
        } else if (grid && !grid.refs) {
          gl.deleteBuffer(grid.buffer);
          this.shared.delete(cells);
        }
        t.ebo = regular ? null : buffer(gl, gl.ARRAY_BUFFER, idx);
        gl.bindBuffer(gl.ARRAY_BUFFER, t.ebo ?? grid.buffer);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribIPointer(0, 3, gl.UNSIGNED_SHORT, 6, 0);
        gl.vertexAttribDivisor(0, 1);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.corners);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 1, gl.UNSIGNED_BYTE, false, 0, 0);
        gl.bindVertexArray(null);
        // Charge a full index buffer per tile, as the Rust planner does.
        t.geometryBytes = pixels.byteLength + idx.byteLength;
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
      this.tiles.delete(key);
      this.tiles.set(key, t);
      this.visible[id] = t;
      if (this.mosaic) {
        if (!sceneLayers.has(scene)) sceneLayers.set(scene, { coarse: [], fine: [] });
        sceneLayers.get(scene)[coarse ? "coarse" : "fine"].push(t);
      }
    }
    this.sceneLayers = [...sceneLayers].sort(([a], [b]) => a - b).map(([, layer]) => layer);
    this.streaming = true;
  }

  neighbours(t, visit) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const other = this.tiles.get(this.key(t.layer, t.ifd, t.tx + dx, t.ty + dy));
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
      !t || t.ifd !== ifd || t.tx !== tx || t.ty !== ty || format !== 2 || w !== t.w || h !== t.h ||
      row !== this.streamRows[id] || !rows || row + rows > h || values.length !== rows * w * 2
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
    if (!row) t.edges.top.set(values.subarray(0, stride));
    if (row + rows === h) t.edges.bottom.set(values.subarray(-stride));
    this.neighbours(t, (other, dx, dy) => this.copyEdge(t, other, dx, dy, row, row + rows));
    const end = row + rows;
    this.streamRows[id] = end;
    if (end > t.readyRows) {
      t.row = Math.max(row, t.readyRows);
      t.stripEnd = end;
      t.readyRows = end;
      t.flash = performance.now();
    }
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
    const drawTiles = this.mosaic ? this.visible : levels.flatMap((ifd) =>
      Array.from(this.tiles.values()).filter((t) => t.tex && t.ifd === ifd && t.layer === this.layers[0])
    );
    for (const pass of showMesh ? [this.data, this.overlay] : [this.data]) {
      gl.useProgram(pass.p);
      gl.uniform2f(pass.u_scale, width / (x1 - x0), height / (y1 - y0));
      gl.uniform2f(pass.u_half, width / 2, height / 2);
      gl.uniform1i(pass.u_vertices, 2);
      if (pass === this.data) {
        gl.uniform2fv(pass.u_ramp, this.ramp);
        gl.uniform3fv(pass.u_bg, BG);
        gl.uniform1i(pass.u_bilinear, +this.bilinear);
        gl.uniform1i(pass.u_revealLower, 0);
        gl.uniform1i(pass.u_coverage, 0);
        gl.uniform1i(pass.u_tile, 0);
        gl.uniform1i(pass.u_lut, 1);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.lut);
      } else {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      }
      const drawTile = (t, coverage = false) => {
        const [ox, oy] = t.origin, [left, bottom, right, top] = t.bbox;
        if (oy + top < y0 || oy + bottom > y1) return;
        gl.bindVertexArray(t.vao);
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, t.vertices);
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
          const rx = x - x0, ry = oy - y0;
          const hx = Math.fround(rx), hy = Math.fround(ry);
          gl.uniform2f(pass.u_origin, hx, hy);
          gl.uniform2f(pass.u_originLow, rx - hx, ry - hy);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, t.ni / 3);
          if (pass === this.data && !coverage) labels.push({ key: t.coord, x, y: oy, rows: t.readyRows, h: t.h });
        }
      };
      if (this.mosaic && pass === this.data) {
        // Each scene owns its fine holes. Mask arrived fine geometry (including
        // nodata) out of its overview, then discard invalid fine fragments.
        for (const [i, scene] of this.sceneLayers.entries()) {
          gl.uniform1i(pass.u_revealLower, +(i > 0));
          if (i > 0 && scene.coarse.length) {
            gl.enable(gl.STENCIL_TEST);
            gl.clearStencil(0);
            gl.clear(gl.STENCIL_BUFFER_BIT);
            gl.stencilFunc(gl.ALWAYS, 1, 0xff);
            gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
            gl.colorMask(false, false, false, false);
            gl.uniform1i(pass.u_coverage, 1);
            for (const t of scene.fine) drawTile(t, true);
            gl.colorMask(true, true, true, true);
            gl.uniform1i(pass.u_coverage, 0);
            gl.stencilFunc(gl.EQUAL, 0, 0xff);
            gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
            for (const t of scene.coarse) drawTile(t);
            gl.disable(gl.STENCIL_TEST);
          } else {
            for (const t of scene.coarse) drawTile(t);
          }
          for (const t of scene.fine) drawTile(t);
        }
      } else {
        for (const t of drawTiles) drawTile(t);
      }
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    return { labels, flashing };
  }
}

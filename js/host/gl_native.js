// The packed manifest is little endian. World-copy selection and camera-relative
// origins use JS doubles. Native texels stay integer words through upload and fetch.
const CAP = Math.PI * 6378137;
const WORLD = 2 * CAP;
// Low words cost 8 B/vertex: 648 B for an 8-cell grid, ~0.06% of a 512² R32UI texture.
const VERTEX_BYTES = 24; // vec2 offset high, vec2 offset low, vec2 pixel
const BG = [0.043, 0.059, 0.090];
const RGBA8_FORMAT = 0; // rg_core::PixelFormat::Rgba8 strip ABI
const R32UI_FORMAT = 3; // rg_core::PixelFormat::R32ui strip ABI
const textureBytes = (w, h) => (w + 2) * (h + 2) * Uint32Array.BYTES_PER_ELEMENT;
const vertex = `#version 300 es
precision highp float;
precision highp int;
layout(location=0) in vec2 a_off_hi;
layout(location=1) in vec2 a_off_lo;
layout(location=2) in vec2 a_px;
uniform vec2 u_origin_hi, u_origin_lo, u_scale;
invariant gl_Position;
out vec2 v_px;

// All uniforms start at zero on link. XOR with this runtime zero makes the
// rounded IEEE bits observable between operations, even under fast-math on
// drivers without GLSL 'precise'. Leave the mask at its initial value.
uniform uint u_round_mask;
vec2 rounded(vec2 v) {
  return uintBitsToFloat(floatBitsToUint(v) ^ uvec2(u_round_mask));
}
vec2 relativePosition() {
  // Knuth TwoSum of the high words, followed by the two input residuals.
  vec2 sum = rounded(u_origin_hi + a_off_hi);
  vec2 b = rounded(sum - u_origin_hi);
  vec2 a = rounded(sum - b);
  vec2 error = rounded(rounded(u_origin_hi - a) + rounded(a_off_hi - b));
  vec2 low = rounded(u_origin_lo + a_off_lo);
  return rounded(sum + rounded(error + low));
}
void main() {
  v_px = a_px;
  gl_Position = vec4(relativePosition() * u_scale, 0., 1.);
}`;
const data = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
in vec2 v_px;
uniform highp usampler2D u_tile;
uniform sampler2D u_lut;
uniform vec2 u_size, u_ramp;
uniform vec3 u_bg;
uniform float u_ready;
uniform bool u_bilinear, u_discrete;
out vec4 color;
// The highp integer fetch and XOR recover every finite binary32 bit pattern.
// GLSL ES permits subnormal flushing once these bits enter the float pipeline.
float decode(uint word) {
  return uintBitsToFloat(word ^ 0x7f800000u);
}
vec2 tap(ivec2 at, float weight) {
  uint word = texelFetch(u_tile, at + 1, 0).r;
  // Gutter validity comes from the neighbour's own arrived strip.
  bool interior = all(greaterThanEqual(at, ivec2(0))) && all(lessThan(at, ivec2(u_size)));
  if (word == 0u || (interior && float(at.y) >= u_ready)) return vec2(0.);
  return vec2(decode(word) * weight, weight);
}
vec2 bilinear(ivec2 i, vec2 f) {
  return tap(i, (1.-f.x)*(1.-f.y)) + tap(i+ivec2(1,0), f.x*(1.-f.y))
       + tap(i+ivec2(0,1), (1.-f.x)*f.y) + tap(i+1, f.x*f.y);
}

float centerValue() {
  vec2 q = clamp(v_px, vec2(0.), u_size) - .5;
  ivec2 i = ivec2(floor(q));
  vec2 sum = bilinear(i, fract(q));
  return sum.x/sum.y;
}

// Integrate the projected screen pixel in strips perpendicular to its major
// singular axis. Clipping each strip to the screen square preserves its
// parallelogram footprint even when the Jacobian columns are nearly parallel.
float footprint(vec2 dx, vec2 dy, float xx, float yy, float xy, float fallback) {
  if (xx < yy) {
    vec2 tmp = dx; dx = dy; dy = tmp;
  }
  if (xy < 0.) dy = -dy;
  // After swapping/reflection, the major eigenvector of J^T J is (a,b),
  // with a >= b >= 0. Use a screen-aligned grid for numerically equal axes.
  float gap = abs(xx - yy), spread = length(vec2(gap, 2.*xy));
  vec2 axis = vec2(gap + spread, 2.*abs(xy));
  axis = axis.x > 1.e-5*(xx+yy) ? normalize(axis) : vec2(1.,0.);
  float a = axis.x, b = axis.y, span = a+b;
  vec2 major = a*dx + b*dy, minor = -b*dx + a*dy;

  // ES 3.0 permits dynamic loop bounds. Spend at most 24 bilinear samples.
  float width = length(minor)/a;
  int ny = int(clamp(ceil(1.6*width), 1., 4.));
  float sigma = sqrt(.5*(xx+yy+spread)), extent = span*sigma;
  // Alternate single and paired samples on long thin footprints (16 x 1.5).
  bool alternate = ny == 2 && width < 1.2 && extent >= 8.;
  int nx = alternate ? 16 : int(clamp(ceil(2.*extent), 1., float(min(16, 24/ny))));
  float ds = span/float(nx);
  float invB = 1./max(b, 1.e-8);
  vec2 total = vec2(0.);
  for (int x = 0; x < nx; ++x) {
    float s = (float(x)+.5)*ds-.5*span;
    // Screen coordinates (a*s-b*t, b*s+a*t) must lie in [-.5,.5]^2.
    float lo = max((a*s-.5)*invB, (-.5-b*s)/a);
    float hi = min((a*s+.5)*invB, ( .5-b*s)/a);
    int rows = alternate ? 1 + (x & 1) : ny;
    float area = (hi-lo)/float(rows);
    // Spread midpoint nodes slightly to reduce box-integration bias. In
    // alternating strips, the pair at +/-1/sqrt(6) preserves the box variance.
    float stepT = area * (alternate ? 1.63299316 : 1.+.32/float(rows*rows));
    for (int y = 0; y < rows; ++y) {
      float t = .5*(lo+hi) + (float(y)+.5-.5*float(rows))*stepT;
      vec2 q = v_px + s*major + t*minor - .5;
      // Only one neighbour texel is resident. Truncate wider footprints at
      // the outside edge of the gutter and clamp both bilinear fetch corners.
      if (any(lessThan(q, vec2(-1.5))) || any(greaterThan(q, u_size+.5))) continue;
      q = clamp(q, vec2(-1.), u_size);
      ivec2 i = min(ivec2(floor(q)), ivec2(u_size)-1);
      vec2 sum = bilinear(i, q-vec2(i));
      // Reconstruct from valid texels first, then average by strip area.
      if (sum.y > 0.) total += vec2(sum.x/sum.y, 1.)*area;
    }
  }
  float value = total.y > 0. ? total.x/total.y : fallback;
  if (sigma < 1.15) value = mix(centerValue(), value, clamp((sigma-1.)/.15, 0., 1.));
  return value;
}
void main() {
  // Derivatives must be evaluated before the non-uniform ownership exits.
  vec2 dx = dFdx(v_px), dy = dFdy(v_px);
  ivec2 own = clamp(ivec2(floor(v_px)), ivec2(0), ivec2(u_size)-1);
  if (float(own.y) >= u_ready) discard;
  uint word = texelFetch(u_tile, own+1, 0).r;
  if (word == 0u) { color = vec4(u_bg, 1.); return; }
  float value = decode(word);
  if (u_discrete) {
    float r = floor(value + 0.5);
    if (r < 0. || r > 255.) { color = vec4(u_bg, 1.); return; }
    vec4 c = texelFetch(u_lut, ivec2(int(r), 0), 0);
    color = vec4(mix(u_bg, c.rgb, c.a), 1.);
    return;
  }
  if (u_bilinear) {
    float xx = dot(dx,dx), yy = dot(dy,dy), xy = dot(dx,dy);
    // I - J^T J is positive semidefinite exactly when sigma_max <= 1.
    vec2 margin = 1. - vec2(xx,yy);
    if (min(margin.x,margin.y) >= 0. && margin.x*margin.y >= xy*xy) value = centerValue();
    else value = footprint(dx, dy, xx, yy, xy, value);
  }
  int index = int(clamp((value-u_ramp.x)*u_ramp.y, 0., 255.));
  vec4 c = texelFetch(u_lut, ivec2(index,0), 0);
  color = vec4(mix(u_bg,c.rgb,c.a),1.);
}`;
const rgbaData = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 v_px;
uniform sampler2D u_tile;
uniform vec2 u_size;
uniform vec3 u_bg;
uniform float u_ready;
uniform bool u_bilinear;
out vec4 color;
vec4 tap(ivec2 at, float weight) {
  vec4 px = texelFetch(u_tile, at + 1, 0);
  bool interior = all(greaterThanEqual(at, ivec2(0))) && all(lessThan(at, ivec2(u_size)));
  if (px.a < 0.5 || (interior && float(at.y) >= u_ready)) return vec4(0.);
  return vec4(px.rgb * weight, weight);
}
void main() {
  ivec2 own = clamp(ivec2(floor(v_px)), ivec2(0), ivec2(u_size)-1);
  if (float(own.y) >= u_ready) discard;
  vec4 px = texelFetch(u_tile, own + 1, 0);
  if (px.a < 0.5) { color = vec4(u_bg, 1.); return; }
  vec3 rgb = px.rgb;
  if (u_bilinear) {
    vec2 q = clamp(v_px, vec2(0.), u_size) - 0.5;
    ivec2 i = ivec2(floor(q));
    vec2 f = fract(q);
    vec4 sum = tap(i, (1.-f.x)*(1.-f.y)) + tap(i+ivec2(1,0), f.x*(1.-f.y))
             + tap(i+ivec2(0,1), (1.-f.x)*f.y) + tap(i+1, f.x*f.y);
    rgb = sum.a > 0.0 ? sum.rgb / sum.a : px.rgb;
  }
  color = vec4(rgb, 1.);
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

function program(gl, fragment, feedback = false) {
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
    gl.deleteShader(s);
  }
  if (feedback) gl.transformFeedbackVaryings(p, ["gl_Position"], gl.INTERLEAVED_ATTRIBS);
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
  const uniforms = {};
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    const name = gl.getActiveUniform(p, i).name;
    uniforms[name] = gl.getUniformLocation(p, name);
  }
  return { p, ...uniforms };
}

// Decode one R32UI tile word exactly as the data shader does (0 = nodata), widened to a double.
const wordView = new DataView(new ArrayBuffer(4));
export function decodeR32ui(word) {
  if (word === 0) return NaN;
  wordView.setUint32(0, (word ^ 0x7f800000) >>> 0, true);
  return wordView.getFloat32(0, true);
}

// Barycentric inverse of a tile mesh. `mesh` holds [x, y, u, v] per vertex with x/y the
// origin-relative EPSG:3857 position reconstructed from the df64 words (hi + lo) in doubles,
// so the inversion sees the same positions the vertex shader's TwoSum draws.
export function meshPixel(mesh, indices, ni, x, y) {
  const v = mesh;
  for (let i = 0; i < ni; i += 3) {
    const a = 4 * indices[i], b = 4 * indices[i + 1], c = 4 * indices[i + 2];
    const dx = x - v[c], dy = y - v[c + 1];
    const det = (v[b + 1] - v[c + 1]) * (v[a] - v[c]) + (v[c] - v[b]) * (v[a + 1] - v[c + 1]);
    if (!det) continue;
    const l1 = ((v[b + 1] - v[c + 1]) * dx + (v[c] - v[b]) * dy) / det;
    const l2 = ((v[c + 1] - v[a + 1]) * dx + (v[a] - v[c]) * dy) / det;
    const l3 = 1 - l1 - l2;
    if (l1 >= -1e-9 && l2 >= -1e-9 && l3 >= -1e-9) {
      return [l1 * v[a + 2] + l2 * v[b + 2] + l3 * v[c + 2], l1 * v[a + 3] + l2 * v[b + 3] + l3 * v[c + 3]];
    }
  }
  return null;
}

// 24 B vertices [off_hi.xy, off_lo.xy, px.uv] -> f64 [hi + lo, uv] per vertex.
export function meshFromVertices(verts) {
  const n = verts.length / 6, mesh = new Float64Array(4 * n);
  for (let i = 0; i < n; i++) {
    mesh[4 * i] = verts[6 * i] + verts[6 * i + 2];
    mesh[4 * i + 1] = verts[6 * i + 1] + verts[6 * i + 3];
    mesh[4 * i + 2] = verts[6 * i + 4];
    mesh[4 * i + 3] = verts[6 * i + 5];
  }
  return mesh;
}

function buffer(gl, target, bytes) {
  const buf = gl.createBuffer();
  gl.bindBuffer(target, buf);
  gl.bufferData(target, bytes, gl.STATIC_DRAW);
  return buf;
}

// Probe the freshly linked overlay program before its first draw. X cancels the
// high words exactly. Y needs TwoSum's lost half-ULP to round up by one ULP.
function verifyDf64Guard(gl, pass) {
  if (gl.isContextLost() || gl.getParameter(gl.TRANSFORM_FEEDBACK_ACTIVE)) return false;
  const current = gl.getParameter(gl.CURRENT_PROGRAM);
  const array = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
  const vao = gl.getParameter(gl.VERTEX_ARRAY_BINDING);
  const tf = gl.getParameter(gl.TRANSFORM_FEEDBACK_BINDING);
  const output = gl.getParameter(gl.TRANSFORM_FEEDBACK_BUFFER_BINDING);
  const discard = gl.isEnabled(gl.RASTERIZER_DISCARD);
  const probeVao = gl.createVertexArray(), probeTf = gl.createTransformFeedback();
  const input = gl.createBuffer(), result = gl.createBuffer();
  try {
    if (!probeVao || !probeTf || !input || !result) return false;
    gl.bindVertexArray(probeVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, input);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([500000, 2 ** -24, 1 / 256, 0]), gl.STATIC_DRAW);
    for (let i = 0; i < 2; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 2, gl.FLOAT, false, 16, 8 * i);
    }
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, probeTf);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, result);
    gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER, 16, gl.STREAM_READ);
    gl.useProgram(pass.p);
    gl.uniform2f(pass.u_origin_hi, -500000, 1);
    gl.uniform2f(pass.u_origin_lo, 1 / 128, 2 ** -25);
    gl.uniform2f(pass.u_scale, 1, 1);
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.beginTransformFeedback(gl.POINTS);
    try {
      gl.drawArrays(gl.POINTS, 0, 1);
    } finally {
      gl.endTransformFeedback();
    }
    const clip = new Float32Array(4);
    gl.getBufferSubData(gl.TRANSFORM_FEEDBACK_BUFFER, 0, clip);
    return clip[0] === 3 / 256 && clip[1] === 1 + 2 ** -23 && clip[3] === 1;
  } finally {
    if (!discard) gl.disable(gl.RASTERIZER_DISCARD);
    // A disposed renderer on this context can leave deleted objects bound.
    // Rebinding a deleted object is INVALID_OPERATION, so restore live ones only.
    const live = (object, test) => (object && test.call(gl, object) ? object : null);
    gl.useProgram(live(current, gl.isProgram));
    gl.bindVertexArray(live(vao, gl.isVertexArray));
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, live(tf, gl.isTransformFeedback));
    gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, live(output, gl.isBuffer));
    gl.bindBuffer(gl.ARRAY_BUFFER, live(array, gl.isBuffer));
    gl.deleteTransformFeedback(probeTf);
    gl.deleteVertexArray(probeVao);
    gl.deleteBuffer(input);
    gl.deleteBuffer(result);
  }
}

export class NativeRenderer {
  constructor(gl, createTexture) {
    this.gl = gl;
    this.texture = createTexture;
    this.data = program(gl, data);
    this.rgbaData = program(gl, rgbaData);
    this.overlay = program(gl, overlay, true);
    this.df64Verified = verifyDf64Guard(gl, this.overlay);
    this.lut = createTexture(gl.RGBA8, 256, 1);
    this.tiles = new Map();
    this.shared = new Map();
    this.visible = [];
    this.bytes = 0;
    // CPU mirror for value @ cursor: each scalar tile's R32UI words plus an f64 mesh copy.
    // Lifetime follows the GPU tile, so the GPU byte cap also bounds this memory. RGBA8
    // (True-Color) tiles keep no mirror: their texels are stretched display bytes, so RGB
    // inspection always goes through the engine (`rg_inspect_3857`).
    this.cpuBytes = 0;
    this.defaultByteCap = 192 * 1024 * 1024;
    this.byteCap = this.defaultByteCap;
    this.isRgba = false;
  }

  layer(sources, expr, isRgba = false) {
    const rgba = Boolean(isRgba);
    if (expr !== this.expr || sources !== this.sources || rgba !== this.isRgba) {
      this.visible = [];
      for (const [key, t] of this.tiles) {
        if (sources !== this.sources) this.evict(key, t);
        else this.dropTexture(t);
      }
    }
    this.sources = sources;
    this.expr = expr;
    this.isRgba = rgba;
  }

  style(min, max, bilinear, lut, discrete = false) {
    const gl = this.gl;
    this.discrete = Boolean(discrete);
    this.bilinear = Boolean(bilinear) && !this.discrete;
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
    if (t.mesh) this.cpuBytes -= t.mesh.byteLength + (t.ownIndices ? t.indices.byteLength : 0);
    t.mesh = t.indices = null;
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
    this.gl.deleteProgram(this.rgbaData.p);
    this.gl.deleteProgram(this.overlay.p);
  }

  evict(key, t) {
    const gl = this.gl;
    this.dropTexture(t);
    gl.deleteBuffer(t.vbo);
    gl.deleteBuffer(t.ebo);
    gl.deleteVertexArray(t.vao);
    this.bytes -= t.geometryBytes;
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
      this.shared.set(n, { buffer: buffer(this.gl, this.gl.ELEMENT_ARRAY_BUFFER, words), words });
    }
    return this.shared.get(n);
  }

  manifest(bytes) {
    this.streaming = true;
    const gl = this.gl, dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const word = (i) => dv.getUint32(i, true);
    const count = word(0), vertexBase = 24 + 80 * count;
    const indexBase = vertexBase + VERTEX_BYTES * word(20);
    // Reserve the new visible set before allocating. Evict offscreen results in
    // Map order so a pan never needs both full working sets at once.
    const wanted = new Set();
    let required = 0;
    for (let i = 0; i < count; i++) {
      const p = 24 + i * 80;
      const key = [word(p + 4), word(p + 8), word(p + 12)].join("/");
      wanted.add(key);
      required += textureBytes(word(p + 16), word(p + 20)) + word(p + 44) * VERTEX_BYTES + word(p + 52) * 2;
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
          textureBytes: textureBytes(w, h),
        };
      }
      // Indexed meshes carry a content key. A resident pan reuses both buffers.
      if (t.cells !== cells) {
        gl.deleteVertexArray(t.vao ?? null);
        gl.deleteBuffer(t.vbo ?? null);
        gl.deleteBuffer(t.ebo ?? null);
        this.bytes -= t.geometryBytes;
        t.origin = [dv.getFloat64(p + 24, true), dv.getFloat64(p + 32, true)];
        t.bbox = Array.from({ length: 4 }, (_, j) => dv.getFloat32(p + 56 + j * 4, true));
        const verts = new Float32Array(
          bytes.buffer,
          bytes.byteOffset + vertexBase + VERTEX_BYTES * word(p + 40),
          nv * VERTEX_BYTES / Float32Array.BYTES_PER_ELEMENT,
        );
        const idx = new Uint16Array(bytes.buffer, bytes.byteOffset + indexBase + 2 * word(p + 48), ni);
        t.vao = gl.createVertexArray();
        gl.bindVertexArray(t.vao);
        t.vbo = buffer(gl, gl.ARRAY_BUFFER, verts);
        for (const a of [0, 1, 2]) {
          gl.enableVertexAttribArray(a);
          gl.vertexAttribPointer(a, 2, gl.FLOAT, false, VERTEX_BYTES, 8 * a);
        }
        const grid = (cells & 0x80000000) ? null : this.grid(cells);
        t.ebo = grid ? null : buffer(gl, gl.ELEMENT_ARRAY_BUFFER, idx);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, t.ebo ?? grid.buffer);
        gl.bindVertexArray(null);
        // Own copies so the manifest blob can be released; regular grids share their indices.
        this.dropMesh(t);
        t.mesh = meshFromVertices(verts);
        t.ownIndices = !grid;
        t.indices = grid ? grid.words : idx.slice();
        this.cpuBytes += t.mesh.byteLength + (grid ? 0 : t.indices.byteLength);
        t.geometryBytes = verts.byteLength + (grid ? 0 : idx.byteLength);
        this.bytes += t.geometryBytes;
        t.ni = ni;
        t.cells = cells;
      }
      if (!t.tex) {
        // worker.createTex uses texStorage2D with one mip level and NEAREST for
        // both filters. LINEAR would make integer textures incomplete.
        // Zero-initialized gutters remain nodata until a neighbour arrives.
        t.tex = this.texture(this.isRgba ? gl.RGBA8 : gl.R32UI, w + 2, h + 2);
        const Arr = this.isRgba ? Uint8Array : Uint32Array;
        const comps = this.isRgba ? 4 : 1;
        t.edges = {
          left: new Arr(comps * h),
          right: new Arr(comps * h),
          top: new Arr(comps * w),
          bottom: new Arr(comps * w),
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
    const comps = this.isRgba ? 4 : 1;
    const x = dx < 0 ? dst.w + 1 : dx > 0 ? 0 : 1;
    const y = dy < 0 ? dst.h + 1 : dy > 0 ? 0 : row + 1;
    let bytes;
    if (dy) {
      bytes = dy < 0 ? src.edges.top : src.edges.bottom;
      if (dx) bytes = dx < 0 ? bytes.subarray(0, comps) : bytes.subarray(-comps);
    } else {
      bytes = (dx < 0 ? src.edges.left : src.edges.right).subarray(comps * row, comps * end);
    }
    gl.bindTexture(gl.TEXTURE_2D, dst.tex);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      x,
      y,
      dx ? 1 : src.w,
      dy ? 1 : end - row,
      this.isRgba ? gl.RGBA : gl.RED_INTEGER,
      this.isRgba ? gl.UNSIGNED_BYTE : gl.UNSIGNED_INT,
      bytes,
    );
  }

  upload(desc, values) {
    const [, id, ifd, tx, ty, row, rows, w, h, format] = desc, t = this.visible[id];
    const expectedFormat = this.isRgba ? RGBA8_FORMAT : R32UI_FORMAT;
    const comps = this.isRgba ? 4 : 1;
    if (
      !t || t.key !== [ifd, tx, ty].join("/") || format !== expectedFormat || w !== t.w || h !== t.h ||
      row !== t.genRows || !rows || row + rows > h || values.length !== rows * w * comps
    ) {
      throw Error("Native strip differs from manifest or row sequence");
    }
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, t.tex);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      1,
      row + 1,
      w,
      rows,
      this.isRgba ? gl.RGBA : gl.RED_INTEGER,
      this.isRgba ? gl.UNSIGNED_BYTE : gl.UNSIGNED_INT,
      values,
    );
    const stride = w * comps;
    for (let i = 0; i < rows; i++) {
      const dst = comps * (row + i), first = i * stride, last = first + stride - comps;
      for (let c = 0; c < comps; c++) {
        t.edges.left[dst + c] = values[first + c];
        t.edges.right[dst + c] = values[last + c];
      }
    }
    if (!this.isRgba) {
      if (!t.values) {
        t.values = new Uint32Array(w * h);
        this.cpuBytes += t.values.byteLength;
      }
      t.values.set(values, row * w);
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

  // Exact scalar value under an EPSG:3857 point, as drawn: the fine level wins over the
  // underlay, rows past the ready frontier fall through (the shader discards them), and nodata
  // texels are opaque hits with `valid: false`. Inverts the drawn df64 mesh, so curved
  // polar/UTM tiles resolve exactly. Always null for RGBA8 layers (see `cpuBytes`).
  lookup(x, y) {
    if (this.isRgba || !(Math.abs(y) < CAP)) return null;
    const levels = this.underlayIfd == null ? [this.ifd] : [this.ifd, this.underlayIfd];
    for (const ifd of levels) {
      for (const t of this.tiles.values()) {
        if (t.ifd !== ifd || !t.tex || !t.values || !t.mesh || !t.readyRows) continue;
        const [left, bottom, right, top] = t.bbox;
        const ly = y - t.origin[1];
        if (ly < bottom || ly > top) continue;
        let lx = x - t.origin[0];
        lx -= Math.round((lx - (left + right) / 2) / WORLD) * WORLD;
        if (lx < left || lx > right) continue;
        const px = meshPixel(t.mesh, t.indices, t.ni, lx, ly);
        if (!px) continue;
        const col = Math.min(t.w - 1, Math.max(0, Math.floor(px[0])));
        const row = Math.min(t.h - 1, Math.max(0, Math.floor(px[1])));
        if (row >= t.readyRows) continue;
        const value = decodeR32ui(t.values[row * t.w + col]);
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
    const dataPass = this.isRgba ? this.rgbaData : this.data;
    for (const pass of showMesh ? [dataPass, this.overlay] : [dataPass]) {
      gl.useProgram(pass.p);
      gl.uniform2f(pass.u_scale, 2 / (x1 - x0), 2 / (y1 - y0));
      if (pass === dataPass) {
        gl.uniform3fv(pass.u_bg, BG);
        gl.uniform1i(pass.u_bilinear, +this.bilinear);
        gl.uniform1i(pass.u_tile, 0);
        if (!this.isRgba) {
          gl.uniform2fv(pass.u_ramp, this.ramp);
          gl.uniform1i(pass.u_discrete, +Boolean(this.discrete));
          gl.uniform1i(pass.u_lut, 1);
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, this.lut);
        }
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
        if (pass === dataPass) {
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, t.tex);
        } else {
          const glow = Math.max(0, 1 - (now - t.flash) / 300);
          flashing ||= glow > 0;
          gl.uniform1f(pass.u_cells, (t.cells & 0x80000000) ? this.cells : t.cells);
          gl.uniform3f(pass.u_strip, t.row ?? 0, t.stripEnd ?? 0, glow);
        }
        const last = Math.floor((x1 - ox - left) / WORLD);
        for (let k = Math.ceil((x0 - ox - right) / WORLD); k <= last; k++) {
          const x = ox + k * WORLD;
          const dx = x - (x0 + x1) / 2, dy = oy - (y0 + y1) / 2;
          const hx = Math.fround(dx), hy = Math.fround(dy);
          gl.uniform2f(pass.u_origin_hi, hx, hy);
          gl.uniform2f(pass.u_origin_lo, Math.fround(dx - hx), Math.fround(dy - hy));
          gl.drawElements(gl.TRIANGLES, t.ni, gl.UNSIGNED_SHORT, 0);
          if (pass === dataPass) labels.push({ key: t.key, x, y: oy, rows: t.readyRows, h: t.h });
        }
      }
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    return { labels, flashing };
  }
}

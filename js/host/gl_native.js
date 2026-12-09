// The packed manifest is little endian. World-copy selection and camera-relative
// origins use JS doubles. Native texels stay integer words through upload and fetch.
const CAP = Math.PI * 6378137;
const WORLD = 2 * CAP;
// Low words cost 8 B/vertex: 648 B for an 8-cell grid, ~0.06% of a 512² R32UI texture.
const VERTEX_BYTES = 24; // vec2 offset high, vec2 offset low, vec2 pixel
const BG = [0.043, 0.059, 0.090];
const RGBA8_FORMAT = 0; // rg_core::PixelFormat::Rgba8 strip ABI
const R32UI_FORMAT = 3; // rg_core::PixelFormat::R32ui strip ABI
// Mosaic manifests (rg_plan MOSAIC_MAGIC, version 2) prefix the single-view
// header with [magic, version] and append each record's painter scene index.
const MOSAIC_MAGIC = 0x52474d32;
// Manifest v3 (rg_exec::manifest_v3): [magic, seq, n, n x [op, a, b, c, d], ...v2 blob].
// Rust's residency ledger decides every evict/alloc/commit; the host executes them in order.
const V3_MAGIC = 0x52474d33;
const V3_HEADER_WORDS = 3, V3_COMMAND_WORDS = 5;
const V3_COMMIT = 1, V3_EVICT = 2, V3_SKIP = 3, V3_ALLOC = 4;
// Both RGBA8 and R32UI use four bytes per texel, including the one-texel gutter.
const textureBytes = (w, h) => (w + 2) * (h + 2) * Uint32Array.BYTES_PER_ELEMENT;
// Shared GLSL chunks. Hosts that draw the same native tiles in another WebGL2
// context (e.g. the MapLibre custom layer) compose their programs from these.
// df64 camera-relative position: u_origin_hi/lo + a_off_hi/lo summed by TwoSum.
export const DF64_GLSL = `// All uniforms start at zero on link. XOR with this runtime zero makes the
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
}`;
const vertex = `#version 300 es
precision highp float;
precision highp int;
layout(location=0) in vec2 a_off_hi;
layout(location=1) in vec2 a_off_lo;
layout(location=2) in vec2 a_px;
uniform vec2 u_origin_hi, u_origin_lo, u_scale;
invariant gl_Position;
out vec2 v_px;

${DF64_GLSL}
void main() {
  v_px = a_px;
  gl_Position = vec4(relativePosition() * u_scale, 0., 1.);
}`;
export const COLOR_LOOKUP_GLSL = `// The highp integer fetch and XOR recover every finite binary32 bit pattern.
// GLSL ES permits subnormal flushing once these bits enter the float pipeline.
float decode(uint word) {
  return uintBitsToFloat(word ^ 0x7f800000u);
}
int rampIndex(float value) {
  return int(clamp((value-u_ramp.x)*u_ramp.y, 0., 255.));
}
vec4 lutColor(int index) {
  return texelFetch(u_lut, ivec2(index, 0), 0);
}`;
// Scalar R32UI reconstruction: nodata/ready-aware bilinear taps and the
// anisotropic screen-footprint integral. Needs u_tile, u_size, u_ready, u_max_taps
// and decode() (COLOR_LOOKUP_GLSL) in scope.
export const SCALAR_SAMPLING_GLSL = `vec2 tap(ivec2 at, float weight) {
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
  if (u_max_taps <= 1) return centerValue();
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
  float sigma = sqrt(.5*(xx+yy+spread)), extent = span*sigma;
  // The near-magnification blend below also samples the center.
  int budget = u_max_taps - (sigma < 1.15 ? 1 : 0);
  int ny = min(budget, int(clamp(ceil(1.6*width), 1., 4.)));
  // Alternate single and paired samples on long thin footprints (16 x 1.5).
  bool alternate = ny == 2 && width < 1.2 && extent >= 8.;
  int nx = alternate ? min(16, 2*budget/3) : int(clamp(ceil(2.*extent), 1., float(min(16, budget/ny))));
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
uniform int u_max_taps;
uniform bool u_bilinear, u_discrete;
// Mosaic painters let a lower scene show through this scene's nodata.
uniform bool u_reveal;
out vec4 color;
${COLOR_LOOKUP_GLSL}
${SCALAR_SAMPLING_GLSL}
void main() {
  // Derivatives must be evaluated before the non-uniform ownership exits.
  vec2 dx = dFdx(v_px), dy = dFdy(v_px);
  ivec2 own = clamp(ivec2(floor(v_px)), ivec2(0), ivec2(u_size)-1);
  if (float(own.y) >= u_ready) discard;
  uint word = texelFetch(u_tile, own+1, 0).r;
  if (word == 0u) {
    if (u_reveal) discard;
    color = vec4(u_bg, 1.);
    return;
  }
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
  int index = rampIndex(value);
  vec4 c = lutColor(index);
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
uniform int u_max_taps;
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
  if (u_bilinear && u_max_taps > 1) {
    vec2 q = clamp(v_px, vec2(0.), u_size) - 0.5;
    ivec2 i = ivec2(floor(q));
    vec2 f = fract(q);
    vec4 sum = tap(i, (1.-f.x)*(1.-f.y)) + tap(i+ivec2(1,0), f.x*(1.-f.y))
             + tap(i+ivec2(0,1), (1.-f.x)*f.y) + tap(i+1, f.x*f.y);
    rgb = sum.a > 0.0 ? sum.rgb / sum.a : px.rgb;
  }
  color = vec4(rgb, 1.);
}`;
// Mesh/row-frontier diagnostic overlay. Emits premultiplied color for ONE, ONE_MINUS_SRC_ALPHA.
export const MESH_OVERLAY_FS = `#version 300 es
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

export function linkProgram(gl, vs, fs, feedback = false) {
  const p = gl.createProgram();
  if (!p) throw Error("Cannot allocate GL program");
  const shaders = [], attached = [];
  let linked = false;
  try {
    for (const [type, source] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const shader = gl.createShader(type);
      if (!shader) throw Error("Cannot allocate GL shader");
      shaders.push(shader);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(p, shader);
      attached.push(shader);
    }
    if (feedback) gl.transformFeedbackVaryings(p, ["gl_Position"], gl.INTERLEAVED_ATTRIBS);
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
    linked = true;
    return p;
  } finally {
    for (const shader of attached) gl.detachShader(p, shader);
    for (const shader of shaders) gl.deleteShader(shader);
    if (!linked) gl.deleteProgram(p);
  }
}

export function program(gl, fragment, vertexSource = vertex, feedback = false) {
  const p = linkProgram(gl, vertexSource, fragment, feedback);
  const pass = { p };
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    const name = gl.getActiveUniform(p, i).name;
    pass[name] = gl.getUniformLocation(p, name);
  }
  return pass;
}

// Exercise the production decode and palette lookup. The least significant mantissa bit
// of -(65536 + 2^-7) selects LUT entry 97. A zeroed fetch, a mediump conversion
// or a missing XOR produces a different pixel.
function probe(gl, ledger) {
  const maxTextureSize = gl.getParameter?.(gl.MAX_TEXTURE_SIZE);
  const caps = { maxTextureSize, tested: false, reason: null };
  // Lightweight geometry/retention test doubles have no numeric GL limits.
  if (!Number.isFinite(maxTextureSize) && typeof gl.MAX_TEXTURE_SIZE !== "number") return caps;
  const get = key => gl.getParameter(key);
  const active = get(gl.ACTIVE_TEXTURE), viewport = get(gl.VIEWPORT);
  const drawFbo = get(gl.DRAW_FRAMEBUFFER_BINDING), readFbo = get(gl.READ_FRAMEBUFFER_BINDING);
  const current = get(gl.CURRENT_PROGRAM);
  const disabled = [gl.SCISSOR_TEST, gl.BLEND, gl.DEPTH_TEST, gl.RASTERIZER_DISCARD].filter(k => gl.isEnabled(k));
  const bindings = [];
  let fbo, output, tile, lut, shader, guard;
  try {
    if (!(maxTextureSize >= 2048)) throw Error("MAX_TEXTURE_SIZE below 2048");
    for (const stage of [gl.VERTEX_SHADER, gl.FRAGMENT_SHADER]) {
      const fp = gl.getShaderPrecisionFormat(stage, gl.HIGH_FLOAT);
      const ip = gl.getShaderPrecisionFormat(stage, gl.HIGH_INT);
      caps.floatPrecision = fp?.precision;
      caps.intRange = ip?.rangeMax;
      if (!(fp?.precision >= 23 && fp.rangeMin >= 126 && fp.rangeMax >= 127 && ip?.rangeMin >= 31 && ip.rangeMax >= 30)) {
        const name = stage === gl.VERTEX_SHADER ? "vertex" : "fragment";
        throw Error("Insufficient " + name + " HIGH_FLOAT/HIGH_INT precision");
      }
    }
    guard = program(gl, MESH_OVERLAY_FS, vertex, true);
    caps.df64Verified = verifyDf64Guard(gl, guard, ledger);
    if (!caps.df64Verified) throw Error("df64 TwoSum precision probe failed");
    for (const k of disabled) gl.disable(k);
    for (const unit of [gl.TEXTURE0, gl.TEXTURE1]) {
      gl.activeTexture(unit);
      bindings.push([unit, get(gl.TEXTURE_BINDING_2D)]);
    }
    shader = program(gl, `#version 300 es
      precision highp float;
      precision highp int;
      uniform highp usampler2D u_tile;
      uniform highp sampler2D u_lut;
      uniform vec2 u_ramp;
      out vec4 color;
      ${COLOR_LOOKUP_GLSL}
      void main() {
        color = lutColor(rampIndex(decode(texelFetch(u_tile, ivec2(0), 0).r)));
      }`, `#version 300 es
      void main() {
        gl_Position = vec4(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1., 0., 1.);
      }`);
    gl.activeTexture(gl.TEXTURE0);
    output = createTexture(gl, gl.RGBA8, 1, 1);
    ledger?.account(4);
    fbo = gl.createFramebuffer();
    if (!fbo) throw Error("Cannot allocate probe framebuffer");
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, output, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw Error("Incomplete probe FBO");
    tile = createTexture(gl, gl.R32UI, 1, 1);
    ledger?.account(4);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 1, 1, gl.RED_INTEGER, gl.UNSIGNED_INT,
      new Uint32Array([0xc7800001 ^ 0x7f800000]));
    gl.activeTexture(gl.TEXTURE1);
    lut = createTexture(gl, gl.RGBA8, 256, 1);
    ledger?.account(1024);
    const expected = new Uint8Array([37, 149, 213, 255]);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 97, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, expected);
    gl.useProgram(shader.p);
    gl.uniform1i(shader.u_tile, 0);
    gl.uniform1i(shader.u_lut, 1);
    gl.uniform2f(shader.u_ramp, -65536.015625, 12416);
    gl.viewport(0, 0, 1, 1);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const pixel = new Uint8Array(4);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    const error = gl.getError();
    if (error !== gl.NO_ERROR || !expected.every((v, i) => pixel[i] === v)) {
      throw Error("R32UI XOR decode / LUT readback failed (GL " + error + ", RGBA " + pixel + ")");
    }
    caps.tested = true;
  } catch (error) {
    caps.reason = error.message;
  } finally {
    gl.useProgram(current && gl.isProgram(current) ? current : null);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, drawFbo);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, readFbo);
    for (const [unit, texture] of bindings) {
      gl.activeTexture(unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
    }
    gl.activeTexture(active);
    gl.viewport(...viewport);
    for (const k of disabled) gl.enable(k);
    if (guard) gl.deleteProgram(guard.p);
    if (shader) gl.deleteProgram(shader.p);
    if (fbo) gl.deleteFramebuffer(fbo);
    if (output) { gl.deleteTexture(output); ledger?.account(-4); }
    if (tile) { gl.deleteTexture(tile); ledger?.account(-4); }
    if (lut) { gl.deleteTexture(lut); ledger?.account(-1024); }
  }
  return caps;
}

// Index 255 is reserved for primitive restart. The common 8-cell grid
// has only 81 vertices, so single-byte indices preserve the exact topology.
const gridWords = cells => (cells + 1) ** 2 <= 255 ? Uint8Array : Uint16Array;
const LUT_BYTES = 256 * 4;
export class GpuLedger {
  bytes = 0;
  peak = 0;
  account(delta) {
    this.bytes += delta;
    this.peak = Math.max(this.peak, this.bytes);
  }
}
export class NativeBudgetError extends Error {}
/** A v3 manifest arrived out of order (replayed, reordered or from a stale engine). */
export class ManifestSequenceError extends Error {}

function intersects(t, [x0, y0, x1, y1]) {
  const [ox, oy] = t.origin, [left, bottom, right, top] = t.bbox;
  return oy + top >= y0 && oy + bottom <= y1 &&
    Math.ceil((x0 - ox - right) / WORLD) <= Math.floor((x1 - ox - left) / WORLD);
}

export function createTexture(gl, internalFormat, width, height) {
  const t = gl.createTexture();
  if (!t) throw Error("Cannot allocate GL texture");
  try {
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage2D(gl.TEXTURE_2D, 1, internalFormat, width, height);
    return t;
  } catch (error) {
    gl.deleteTexture(t);
    throw error;
  }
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
  if (!buf) throw Error("Cannot allocate GL buffer");
  try {
    gl.bindBuffer(target, buf);
    gl.bufferData(target, bytes, gl.STATIC_DRAW);
    return buf;
  } catch (error) {
    gl.deleteBuffer(buf);
    throw error;
  }
}

// Probe the freshly linked overlay program before its first draw. X cancels the
// high words exactly. Y needs TwoSum's lost half-ULP to round up by one ULP.
function verifyDf64Guard(gl, pass, ledger) {
  if (gl.isContextLost() || gl.getParameter(gl.TRANSFORM_FEEDBACK_ACTIVE)) return false;
  const current = gl.getParameter(gl.CURRENT_PROGRAM);
  const array = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
  const vao = gl.getParameter(gl.VERTEX_ARRAY_BINDING);
  const tf = gl.getParameter(gl.TRANSFORM_FEEDBACK_BINDING);
  const output = gl.getParameter(gl.TRANSFORM_FEEDBACK_BUFFER_BINDING);
  const discard = gl.isEnabled(gl.RASTERIZER_DISCARD);
  const probeVao = gl.createVertexArray(), probeTf = gl.createTransformFeedback();
  const input = gl.createBuffer(), result = gl.createBuffer();
  let inputBytes = 0, resultBytes = 0;
  try {
    if (!probeVao || !probeTf || !input || !result) return false;
    gl.bindVertexArray(probeVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, input);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([500000, 2 ** -24, 1 / 256, 0]), gl.STATIC_DRAW);
    inputBytes = 16;
    ledger?.account(inputBytes);
    for (let i = 0; i < 2; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 2, gl.FLOAT, false, 16, 8 * i);
    }
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, probeTf);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, result);
    gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER, 16, gl.STREAM_READ);
    resultBytes = 16;
    ledger?.account(resultBytes);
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
    ledger?.account(-inputBytes);
    gl.deleteBuffer(result);
    ledger?.account(-resultBytes);
  }
}

export class NativeRenderer {
  static capabilities(gl, profile = {}, ledger) {
    const caps = gl ? probe(gl, ledger) : { tested: false, reason: "WebGL2 unavailable" };
    const nav = globalThis.navigator;
    const memory = profile.deviceMemory ?? nav?.deviceMemory ?? Infinity;
    const mobile = profile.mobile || profile.coarse || nav?.maxTouchPoints > 1 ||
      nav?.userAgentData?.mobile || /Mobile|Android|iPad|iPhone/i.test(nav?.userAgent);
    const size = Number(caps.maxTextureSize) || Infinity;
    const mib = memory <= 2 || size <= 4096 ? 32 : mobile ? 48 : memory <= 4 || size <= 8192 ? 64 : 192;
    caps.tier = mib === 32 ? "mobile-low" : mib <= 64 ? "mobile-mid" : "desktop";
    caps.gpuBudgetBytes = mib * 1024 * 1024;
    return caps;
  }

  // `options.programs === false` keeps only the tile cache (manifest, strips, LUT):
  // hosts that draw with their own programs (the MapLibre layer) or mirror the
  // cache without a GPU (the worker relay) skip compiling the standalone passes.
  constructor(gl, createTexture, caps, ledger, options = {}) {
    this.ledger = ledger ?? new GpuLedger();
    this.ownsDrawable = !ledger;
    this.gl = gl;
    this.syncDrawable();
    caps ??= NativeRenderer.capabilities(gl, {}, this.ledger);
    if (caps.reason) throw Error(caps.reason);
    this.texture = createTexture;
    this.data = this.rgbaData = this.overlay = null;
    try {
      if (options.programs !== false) {
        this.data = program(gl, data);
        this.rgbaData = program(gl, rgbaData);
        this.overlay = program(gl, MESH_OVERLAY_FS, vertex, true);
      }
      this.df64Verified = caps.df64Verified ?? false;
      this.lut = createTexture(gl.RGBA8, 256, 1);
    } catch (error) {
      for (const pass of [this.data, this.rgbaData, this.overlay]) if (pass) gl.deleteProgram(pass.p);
      throw error;
    }
    this.capabilities = caps;
    this.maxTaps = 24;
    this.drawTiles = [];
    this.labelPool = [];
    this.labels = [];
    const renderer = this;
    this.frame = { get labels() { return renderer.frameLabels(); }, flashing: false };
    this.tiles = new Map();
    this.shared = new Map();
    this.visible = [];
    this.bytes = this.sharedBytes = 0;
    this.account(LUT_BYTES);
    this.defaultByteCap = caps.gpuBudgetBytes;
    this.cpuBytes = 0;
    this.byteCap = this.defaultByteCap;
    this.isRgba = false;
    // Mosaic mode: painter-ordered scene keys (bottom first). Tiles are keyed by
    // their scene's input bindings, so inserting or reordering scenes keeps residency.
    this.sceneKeys = null;
    this.sceneOrder = new Map();
    this.viewSerial = 0;
    this.settled = false;
    // Manifest v3 executor: last applied sequence number, `group/ifd/tx/ty` -> tile key
    // (so evict/commit commands can name tiles), and counters tests assert on.
    this.lastSeq = 0;
    this.groupIndex = new Map();
    this.v3 = { manifests: 0, commands: 0, divergences: 0 };
  }

  /** GPU bytes held outside tiles and shared grids (LUT, drawable, patches): Rust's ledger input. */
  fixedGpuBytes() { return this.gpuBytes - this.bytes - (this.sharedBytes ?? 0); }

  /** A replacement engine restarts its sequence at 1. */
  resetSequence() { this.lastSeq = 0; }

  // Select single-view (null) or mosaic mode with each scene's binding key, bottom first.
  // Call before have() and before the query's manifest arrives.
  setScenes(keys) {
    const mosaic = Array.isArray(keys);
    if (mosaic !== Boolean(this.sceneKeys)) this.clear();
    this.sceneKeys = mosaic ? keys.map(String) : null;
    this.sceneOrder = new Map();
    this.sceneKeys?.forEach((key, i) => { if (!this.sceneOrder.has(key)) this.sceneOrder.set(key, i); });
    this.rebuildDrawTiles();
  }

  tileKey(prefix, ifd, tx, ty) {
    const key = ifd + "/" + tx + "/" + ty;
    return prefix == null ? key : prefix + "|" + key;
  }

  syncDrawable() {
    if (!this.ownsDrawable) return;
    const bytes = (this.gl.canvas?.width || 0) * (this.gl.canvas?.height || 0) * 8;
    if (bytes !== this.drawableBytes) this.account(bytes - (this.drawableBytes ?? 0));
    this.drawableBytes = bytes;
  }

  account(delta) { (this.ledger ??= new GpuLedger()).account(delta); }
  get gpuBytes() { return this.ledger?.bytes ?? 0; }
  get peakGpuBytes() { return this.ledger?.peak ?? 0; }

  layer(sources, expr, isRgba = false) {
    const rgba = Boolean(isRgba);
    if (expr !== this.expr || sources !== this.sources || rgba !== this.isRgba) {
      this.visible = [];
      for (const [key, t] of this.tiles) {
        if (sources !== this.sources) this.evict(key, t);
        else this.dropTexture(t);
      }
      this.rebuildDrawTiles();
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
    this.account(-t.textureBytes);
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
      if (t && t.genRows === t.h) t.complete = true;
    }
    // A finished mosaic has every fine tile resident. Its coarse underlays would
    // otherwise show through the fine level's nodata, since mosaic painters discard it.
    if (this.sceneKeys) {
      this.settled = true;
      this.rebuildDrawTiles();
    }
  }

  // Resident tile records: [ifd, tx, ty] per tile, or [scene, ifd, tx, ty] in mosaic mode
  // (the scene index in the current painter order, for rg_submit_native_mosaic_3857).
  have() {
    const keys = [];
    for (const t of this.tiles.values()) {
      if (!t.complete) continue;
      if (!this.sceneKeys) keys.push(t.ifd, t.tx, t.ty);
      else if (this.sceneOrder.has(t.prefix)) keys.push(this.sceneOrder.get(t.prefix), t.ifd, t.tx, t.ty);
    }
    return keys;
  }

  clear() {
    this.streaming = false;
    for (const [key, t] of this.tiles) this.evict(key, t);
    this.groupIndex?.clear();
    this.visible = [];
    this.rebuildDrawTiles();
    if (this.labels) this.labels.length = this.labelPool.length = 0;
  }

  dispose() {
    this.clear();
    this.gl.deleteTexture(this.lut);
    this.account(-LUT_BYTES);
    this.lut = null;
    for (const pass of [this.data, this.rgbaData, this.overlay]) if (pass) this.gl.deleteProgram(pass.p);
    this.data = this.rgbaData = this.overlay = null;
  }

  evict(key, t) {
    if (t.gkey !== undefined) this.groupIndex.delete(t.gkey);
    this.dropTexture(t);
    this.dropGeometry(t);
    this.tiles.delete(key);
  }

  dropGeometry(t) {
    this.dropMesh(t);
    const gl = this.gl;
    gl.deleteVertexArray(t.vao ?? null);
    if (t.vbo) {
      gl.deleteBuffer(t.vbo);
      this.account(-t.vertexBytes);
    }
    if (t.ebo) {
      gl.deleteBuffer(t.ebo);
      this.account(t.vertexBytes - t.geometryBytes);
    }
    t.vao = t.vbo = t.ebo = null;
    this.bytes -= t.geometryBytes;
    const grid = this.shared.get(t.cells);
    if (grid && --grid.users === 0) {
      gl.deleteBuffer(grid.buffer);
      this.sharedBytes -= grid.bytes;
      this.account(-grid.bytes);
      this.shared.delete(t.cells);
    }
    t.geometryBytes = 0;
    t.cells = undefined;
  }

  trim(bounds) {
    for (const [key, t] of this.tiles) {
      const level = this.sceneKeys ? !this.drawable(t) || t.level !== 0 : t.ifd !== this.ifd;
      if (level || !(bounds ? intersects(t, bounds) : this.visible.includes(t))) {
        this.evict(key, t);
      }
    }
    for (let i = 0; i < this.visible.length; i++) {
      if (!this.visible[i]?.tex) this.visible[i] = null;
    }
    this.underlayIfd = null;
    this.rebuildDrawTiles();
  }

  // Mosaic tiles draw only as part of the current view and scene set.
  drawable(t) {
    return t.tex && t.view === this.viewSerial && this.sceneOrder.has(t.prefix) && (t.level === 0 || !this.settled);
  }

  rebuildDrawTiles() {
    const out = this.drawTiles ??= [];
    out.length = 0;
    if (this.sceneKeys) {
      // Painter order: scenes bottom to top, each scene's coarse underlay before its fine level.
      for (const t of this.tiles.values()) if (this.drawable(t)) out.push(t);
      const order = this.sceneOrder;
      out.sort((a, b) => order.get(a.prefix) - order.get(b.prefix) || b.level - a.level);
      return;
    }
    if (this.underlayIfd != null) {
      for (const t of this.tiles.values()) if (t.tex && t.ifd === this.underlayIfd) out.push(t);
    }
    for (const t of this.tiles.values()) if (t.tex && t.ifd === this.ifd) out.push(t);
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
      const words = gridWords(n).from(indices);
      this.shared.set(n, { buffer: buffer(this.gl, this.gl.ELEMENT_ARRAY_BUFFER, words), words, users: 0, bytes: words.byteLength });
      this.account(words.byteLength);
      this.sharedBytes = (this.sharedBytes ?? 0) + words.byteLength;
    }
    const grid = this.shared.get(n);
    grid.users++;
    return grid;
  }

  /** Install a manifest synchronously (see `manifestSteps`). */
  manifest(bytes, fitFramebuffer) {
    for (const _ of this.manifestSteps(bytes, fitFramebuffer));
  }

  /**
   * Incremental manifest installation: a generator that yields after the
   * budget/eviction prelude and after each tile's geometry and texture are
   * created, so a host can spread 16-64-scene manifests over frame slices.
   * Until it completes, `installing` is true and `draw()` must not be called:
   * evicted tiles may still be referenced by the previous draw list. The
   * WebGL drawing buffer is preserved, so the last frame stays on screen.
   */
  *manifestSteps(bytes, fitFramebuffer) {
    this.installing = true;
    try {
      yield* this._installManifest(bytes, fitFramebuffer);
    } finally {
      this.installing = false;
    }
  }

  // Parse a v3 header without mutating anything. Returns the commands and the v2 geometry.
  _readV3(bytes) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const seq = dv.getUint32(4, true), n = dv.getUint32(8, true);
    const body = 4 * (V3_HEADER_WORDS + V3_COMMAND_WORDS * n);
    if (body > bytes.byteLength) throw Error("Truncated Manifest v3 command stream");
    if (!(seq > this.lastSeq)) {
      throw new ManifestSequenceError(`Manifest v3 sequence ${seq} does not follow ${this.lastSeq}`);
    }
    const commands = [];
    for (let i = 0; i < n; i++) {
      const at = 4 * (V3_HEADER_WORDS + V3_COMMAND_WORDS * i);
      commands.push(Array.from({ length: V3_COMMAND_WORDS }, (_, j) => dv.getUint32(at + 4 * j, true)));
    }
    return { seq, commands, geometry: bytes.subarray(body) };
  }

  _groupKey(group, ifd, tx, ty) { return group + "/" + ifd + "/" + tx + "/" + ty; }

  // Execute Rust's residency decisions in order. Nothing here searches: an evict
  // names its tile, a commit acknowledges rows already generated. A command that
  // names a tile this renderer does not hold is a divergence (counted, never fatal:
  // hidden-page trims and context loss legitimately drop tiles Rust still lists).
  _applyV3(plan) {
    const allocs = new Map();
    for (const [op, a, b, c, d] of plan.commands) {
      this.v3.commands++;
      if (op === V3_ALLOC) { allocs.set(a, b); continue; }
      if (op === V3_SKIP) { this.skipped.add(a); continue; }
      const key = this.groupIndex.get(this._groupKey(a, b, c, d)), t = key === undefined ? undefined : this.tiles.get(key);
      if (!t) { this.v3.divergences++; continue; }
      if (op === V3_EVICT) this.evict(key, t);
      else if (op === V3_COMMIT) {
        if (t.tex && t.genRows === t.h) t.complete = true;
        else this.v3.divergences++;
      } else throw Error("Unknown Manifest v3 command " + op);
    }
    this.lastSeq = plan.seq;
    this.v3.manifests++;
    return allocs;
  }

  *_installManifest(bytes, fitFramebuffer) {
    this.syncDrawable();
    this.streaming = true;
    const v3 = bytes.byteLength >= 12 && new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true) === V3_MAGIC
      ? this._readV3(bytes) : null;
    if (v3) bytes = v3.geometry;
    const gl = this.gl, dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const word = (i) => dv.getUint32(i, true);
    const mosaic = bytes.byteLength >= 8 && word(0) === MOSAIC_MAGIC;
    if (mosaic && word(4) !== 2) throw Error("Unsupported mosaic manifest version " + word(4));
    if (mosaic !== Boolean(this.sceneKeys)) throw Error("Manifest does not match the renderer's mosaic mode");
    // Header word offsets below are relative to `head`; records start at `head + 24`.
    const head = mosaic ? 8 : 0, stride = mosaic ? 84 : 80, first = head + 24;
    const count = word(head), vertexBase = first + stride * count;
    const indexBase = vertexBase + VERTEX_BYTES * word(head + 20);
    const prefixOf = (p) => {
      if (!mosaic) return null;
      const prefix = this.sceneKeys[word(p + 80)];
      if (prefix === undefined) throw Error("Mosaic manifest scene index out of range");
      return prefix;
    };
    // Reserve the new visible set before allocating. Evict offscreen results in
    // Map order so a pan never needs both full working sets at once.
    const entries = [], wanted = new Set(), grids = new Map();
    // Start with the final allocation for each requested tile, plus retained neighbours.
    let total = this.gpuBytes - this.bytes - (this.sharedBytes ?? 0);
    const charge = (bytes, cells, sign) => {
      total += sign * bytes;
      if (!(cells & 0x80000000)) {
        const refs = (grids.get(cells) ?? 0) + sign;
        if (refs === 0 || (refs === 1 && sign === 1)) total += sign * 6 * cells * cells * gridWords(cells).BYTES_PER_ELEMENT;
        grids.set(cells, refs);
      }
    };
    const fits = () => total <= this.byteCap;
    this.skipped = new Set();
    // v3: Rust's skipped underlays are known up front (no mutation yet).
    if (v3) for (const [op, a] of v3.commands) if (op === V3_SKIP) this.skipped.add(a);
    for (let i = 0; i < count; i++) {
      const p = first + i * stride, w = word(p + 16), h = word(p + 20);
      if (v3 && this.skipped.has(word(p))) continue;
      if (Math.max(w, h) + 2 > this.capabilities?.maxTextureSize) {
        if (word(p + 72) === 1) { this.skipped.add(word(p)); continue; }
        throw new NativeBudgetError("Padded native tile exceeds MAX_TEXTURE_SIZE");
      }
      const key = this.tileKey(prefixOf(p), word(p + 4), word(p + 8), word(p + 12));
      entries.push({ key, w, h, id: word(p), cells: word(p + 76), underlay: word(p + 72) === 1,
        bytes: textureBytes(w, h) + word(p + 44) * VERTEX_BYTES + (word(p + 76) & 0x80000000 ? word(p + 52) * 2 : 0) });
      wanted.add(key);
      const entry = entries.at(-1);
      if (!v3) charge(entry.bytes, entry.cells, 1);
    }
    const offscreen = [];
    for (const [key, t] of v3 ? [] : this.tiles) {
      if (wanted.has(key)) continue;
      const bytes = t.geometryBytes + (t.tex ? t.textureBytes : 0);
      charge(bytes, t.cells, 1);
      offscreen.push({ key, bytes, cells: t.cells });
    }
    const evictions = [];
    for (const entry of offscreen) {
      if (v3 || fits()) break;
      evictions.push(entry.key);
      charge(entry.bytes, entry.cells, -1);
    }
    for (const entry of v3 ? [] : entries) {
      if (fits()) break;
      if (!entry.underlay) continue;
      this.skipped.add(entry.id);
      if (this.tiles.has(entry.key)) evictions.push(entry.key);
      charge(entry.bytes, entry.cells, -1);
    }
    if (!v3 && !fits() && fitFramebuffer && total > this.byteCap) {
      total -= fitFramebuffer(total - this.byteCap);
    }
    if (!v3 && !fits()) throw new NativeBudgetError("Visible native tiles exceed the GPU cache budget");
    const allocs = v3 ? this._applyV3(v3) : null;
    for (const key of evictions) this.evict(key, this.tiles.get(key));
    // Release every obsolete mesh before creating the first replacement. This
    // also bounds transient usage when two visible meshes trade sizes.
    for (const entry of entries) {
      const t = this.tiles.get(entry.key);
      if (!t) continue;
      if (t.w !== entry.w || t.h !== entry.h) this.evict(entry.key, t);
      else if (t.cells !== entry.cells) this.dropGeometry(t);
    }
    this.cells = word(head + 4);
    this.underlayIfd = null;
    this.rowStreaming = !!word(head + 12);
    this.ifd = word(head + 16);
    this.visible = [];
    this.viewSerial++;
    this.settled = false;
    yield;
    for (let i = 0; i < count; i++) {
      if (i) yield;
      const p = first + i * stride, id = word(p), ifd = word(p + 4), tx = word(p + 8), ty = word(p + 12);
      const prefix = prefixOf(p), w = word(p + 16), h = word(p + 20), key = this.tileKey(prefix, ifd, tx, ty);
      const nv = word(p + 44), ni = word(p + 52), cells = word(p + 76);
      if (this.skipped.has(id)) { this.visible[id] = null; continue; }
      if (word(p + 72) === 1 && !mosaic) this.underlayIfd = ifd;
      let t = this.tiles.get(key);
      if (!t) {
        t = {
          key,
          prefix,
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
        this.tiles.set(key, t);
      }
      // Indexed meshes carry a content key. A resident pan reuses both buffers.
      if (t.cells !== cells) {
        t.origin = [dv.getFloat64(p + 24, true), dv.getFloat64(p + 32, true)];
        t.bbox = Array.from({ length: 4 }, (_, j) => dv.getFloat32(p + 56 + j * 4, true));
        const verts = new Float32Array(
          bytes.buffer,
          bytes.byteOffset + vertexBase + VERTEX_BYTES * word(p + 40),
          nv * VERTEX_BYTES / Float32Array.BYTES_PER_ELEMENT,
        );
        const idx = new Uint16Array(bytes.buffer, bytes.byteOffset + indexBase + 2 * word(p + 48), ni);
        t.vao = gl.createVertexArray();
        if (!t.vao) throw Error("Cannot allocate GL vertex array");
        gl.bindVertexArray(t.vao);
        t.vbo = buffer(gl, gl.ARRAY_BUFFER, verts);
        t.vertexBytes = verts.byteLength;
        t.geometryBytes = verts.byteLength;
        this.bytes += verts.byteLength;
        this.account(verts.byteLength);
        for (const a of [0, 1, 2]) {
          gl.enableVertexAttribArray(a);
          gl.vertexAttribPointer(a, 2, gl.FLOAT, false, VERTEX_BYTES, 8 * a);
        }
        const grid = (cells & 0x80000000) ? null : this.grid(cells);
        t.cells = cells;
        t.ebo = grid ? null : buffer(gl, gl.ELEMENT_ARRAY_BUFFER, idx);
        if (!grid) {
          t.geometryBytes += idx.byteLength;
          this.bytes += idx.byteLength;
          this.account(idx.byteLength);
        }
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, t.ebo ?? grid.buffer);
        gl.bindVertexArray(null);
        // Own copies so the manifest blob can be released; regular grids share their indices.
        t.mesh = meshFromVertices(verts);
        t.ownIndices = !grid;
        t.indices = grid ? grid.words : idx.slice();
        this.cpuBytes += t.mesh.byteLength + (grid ? 0 : t.indices.byteLength);
        t.indexType = grid && gridWords(cells) === Uint8Array ? gl.UNSIGNED_BYTE : gl.UNSIGNED_SHORT;
        t.ni = ni;
      }
      if (allocs) {
        // Rust allocates exactly the tiles lacking a texture; anything else is drift, healed below.
        if (allocs.has(id) === Boolean(t.tex)) this.v3.divergences++;
        if (allocs.has(id)) {
          t.gkey = this._groupKey(allocs.get(id), ifd, tx, ty);
          this.groupIndex.set(t.gkey, key);
        }
      }
      if (!t.tex) {
        // worker.createTex uses texStorage2D with one mip level and NEAREST for
        // both filters. LINEAR would make integer textures incomplete.
        // Zero-initialized gutters remain nodata until a neighbour arrives.
        t.tex = this.texture(this.isRgba ? gl.RGBA8 : gl.R32UI, w + 2, h + 2);
        const Arr = this.isRgba ? Uint8Array : Uint32Array;
        const comps = this.isRgba ? 4 : 1;
        this.bytes += t.textureBytes;
        this.account(t.textureBytes);
        t.edges = {
          left: new Arr(comps * h),
          right: new Arr(comps * h),
          top: new Arr(comps * w),
          bottom: new Arr(comps * w),
        };
        this.neighbours(t, (other, dx, dy) => this.copyEdge(other, t, -dx, -dy, 0, other.readyRows));
      }
      t.genRows = 0;
      t.level = word(p + 72);
      t.view = this.viewSerial;
      this.tiles.delete(key);
      this.tiles.set(key, t);
      this.visible[id] = t;
    }
    this.rebuildDrawTiles();
  }

  neighbours(t, visit) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const other = this.tiles.get(this.tileKey(t.prefix, t.ifd, t.tx + dx, t.ty + dy));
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
    if (!t && this.skipped?.has(id)) return false;
    if (
      !t || t.ifd !== ifd || t.tx !== tx || t.ty !== ty || format !== expectedFormat || w !== t.w || h !== t.h ||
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
    return true;
  }

  // Labels are consumed at HUD cadence. Reuse the records across frames and
  // avoid walking tile copies or building labels at all for an unobserved draw.
  frameLabels() {
    let count = 0;
    const bounds = this.drawBounds;
    if (bounds) {
      for (const t of this.drawTiles) {
        const ox = t.origin[0], oy = t.origin[1];
        if (oy + t.bbox[3] < bounds[1] || oy + t.bbox[1] > bounds[3]) continue;
        const last = Math.floor((bounds[2] - ox - t.bbox[0]) / WORLD);
        for (let k = Math.ceil((bounds[0] - ox - t.bbox[2]) / WORLD); k <= last; k++) {
          const label = this.labelPool[count] ??= {};
          label.key = t.key;
          label.x = ox + k * WORLD;
          label.y = oy;
          label.rows = t.readyRows;
          label.h = t.h;
          this.labels[count++] = label;
        }
      }
    }
    this.labels.length = count;
    return this.labels;
  }

  // Exact scalar value under an EPSG:3857 point, as drawn: the fine level wins over the
  // underlay, rows past the ready frontier fall through (the shader discards them), and nodata
  // texels are opaque hits with `valid: false`. Inverts the drawn df64 mesh, so curved
  // polar/UTM tiles resolve exactly. Always null for RGBA8 layers (see `cpuBytes`).
  // Mosaic painters discard nodata, so the topmost valid drawn texel wins there; a location
  // every covering painter leaves nodata reports the topmost one. `scene` is its painter index.
  lookup(x, y) {
    if (this.isRgba || !(Math.abs(y) < CAP)) return null;
    if (this.sceneKeys) {
      let hidden = null;
      for (let j = this.drawTiles.length - 1; j >= 0; j--) {
        const hit = this.hit(this.drawTiles[j], x, y);
        if (!hit) continue;
        if (hit.valid) return hit;
        hidden ??= hit;
      }
      return hidden;
    }
    const levels = this.underlayIfd == null ? [this.ifd] : [this.ifd, this.underlayIfd];
    for (const ifd of levels) {
      for (const t of this.tiles.values()) {
        if (t.ifd !== ifd) continue;
        const hit = this.hit(t, x, y);
        if (hit) return hit;
      }
    }
    return null;
  }

  hit(t, x, y) {
    if (!t.tex || !t.values || !t.mesh || !t.readyRows) return null;
    const [left, bottom, right, top] = t.bbox;
    const ly = y - t.origin[1];
    if (ly < bottom || ly > top) return null;
    let lx = x - t.origin[0];
    lx -= Math.round((lx - (left + right) / 2) / WORLD) * WORLD;
    if (lx < left || lx > right) return null;
    const px = meshPixel(t.mesh, t.indices, t.ni, lx, ly);
    if (!px) return null;
    const col = Math.min(t.w - 1, Math.max(0, Math.floor(px[0])));
    const row = Math.min(t.h - 1, Math.max(0, Math.floor(px[1])));
    if (row >= t.readyRows) return null;
    const value = decodeR32ui(t.values[row * t.w + col]);
    const hit = { value, valid: !Number.isNaN(value), ifd: t.ifd, tx: t.tx, ty: t.ty, col, row };
    if (this.sceneKeys) hit.scene = this.sceneOrder.get(t.prefix);
    return hit;
  }

  draw(bounds, width, height, showMesh) {
    this.syncDrawable();
    const gl = this.gl, now = performance.now();
    const x0 = bounds[0], y0 = bounds[1], x1 = bounds[2], y1 = bounds[3];
    gl.viewport(0, 0, width, height);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(BG[0], BG[1], BG[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    // Include exactly the framebuffer pixel centers inside the display cap.
    const scale = height / (y1 - y0);
    const bottomEdge = Math.max(0, Math.min(height, Math.ceil((-CAP - y0) * scale - 0.5)));
    const topEdge = Math.max(0, Math.min(height, Math.ceil((CAP - y0) * scale - 0.5)));
    gl.scissor(0, bottomEdge, width, topEdge - bottomEdge);
    gl.enable(gl.SCISSOR_TEST);
    let flashing = false;
    const dataPass = this.isRgba ? this.rgbaData : this.data;
    this.drawBounds = bounds;
    for (let i = 0; i < (showMesh ? 2 : 1); i++) {
      const pass = i === 0 ? dataPass : this.overlay;
      gl.useProgram(pass.p);
      gl.uniform2f(pass.u_scale, 2 / (x1 - x0), 2 / (y1 - y0));
      if (pass === dataPass) {
        gl.uniform3fv(pass.u_bg, BG);
        gl.uniform1i(pass.u_bilinear, +this.bilinear);
        gl.uniform1i(pass.u_max_taps, this.maxTaps);
        gl.uniform1i(pass.u_tile, 0);
        if (!this.isRgba) {
          gl.uniform1i(pass.u_reveal, +Boolean(this.sceneKeys));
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
      for (let j = 0; j < this.drawTiles.length; j++) {
        const t = this.drawTiles[j];
        const ox = t.origin[0], oy = t.origin[1];
        const left = t.bbox[0], bottom = t.bbox[1], right = t.bbox[2], top = t.bbox[3];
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
          gl.drawElements(gl.TRIANGLES, t.ni, t.indexType, 0);
        }
      }
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    this.frame.flashing = flashing;
    return this.frame;
  }
}

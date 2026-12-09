// The packed manifest is little endian. World-copy selection and camera-relative
// origins use JS doubles. Native texels stay integer words through upload and fetch.
const CAP = Math.PI * 6378137;
const WORLD = 2 * CAP;
// Low words cost 8 B/vertex: 648 B for an 8-cell grid, ~0.06% of a 512² R32UI texture.
const VERTEX_BYTES = 24; // vec2 offset high, vec2 offset low, vec2 pixel
const BG = [0.043, 0.059, 0.090];
const RGBA8_FORMAT = 0; // rg_core::PixelFormat::Rgba8 strip ABI
const R32UI_FORMAT = 3; // rg_core::PixelFormat::R32ui strip ABI
// Mosaic geometry (rg_mesh MOSAIC_MAGIC, MOSAIC_VERSION; the blob inside the Manifest v3
// envelope) prefixes the single-view header with [magic, version] and appends each record's
// painter scene index and gutter owner band (x | y << 16): 88-byte records.
const MOSAIC_MAGIC = 0x52474d32;
const MOSAIC_VERSION = 3;
// Manifest v3 (rg_exec::manifest_v3): [magic, seq, n, n x [op, a, b, c, d], ...geometry blob].
// Rust's residency ledger decides every evict/alloc/commit and owns the resident set; this
// renderer executes them in order and never searches, budgets or reports what it holds.
const V3_MAGIC = 0x52474d33;
const V3_HEADER_WORDS = 3, V3_COMMAND_WORDS = 5;
const V3_COMMIT = 1, V3_EVICT = 2, V3_SKIP = 3, V3_ALLOC = 4, V3_RESUME = 5;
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
// anisotropic screen-footprint integral. Needs v_px, u_tile, u_size, u_ready,
// u_max_taps and decode() (COLOR_LOOKUP_GLSL) in scope.
//
// Owner band contract (rg-mosaic overlap.rs consumer_strip): a gutter texel left of
// x = 0 contributes only while the fragment's owning texel has x < u_band.x, one
// right of the tile only while x >= width - u_band.x, and likewise in y; a corner
// texel needs both. Zero (the default) leaves an axis uncapped. So a donor tile's
// gutter changes no fragment outside its neighbours' bands, at any drawable size
// and whatever the derivatives, with or without mosaic cancellation.
export const SCALAR_SAMPLING_GLSL = `uniform ivec2 u_band;
bool outsideBand(ivec2 at) {
  ivec2 size = ivec2(u_size), own = clamp(ivec2(floor(v_px)), ivec2(0), size - 1);
  bool farX = (at.x < 0 && own.x >= u_band.x) || (at.x >= size.x && own.x < size.x - u_band.x);
  bool farY = (at.y < 0 && own.y >= u_band.y) || (at.y >= size.y && own.y < size.y - u_band.y);
  return (u_band.x > 0 && farX) || (u_band.y > 0 && farY);
}
vec2 tap(ivec2 at, float weight) {
  uint word = texelFetch(u_tile, at + 1, 0).r;
  // Gutter validity comes from the neighbour's own arrived strip.
  bool interior = all(greaterThanEqual(at, ivec2(0))) && all(lessThan(at, ivec2(u_size)));
  if (word == 0u || (interior && float(at.y) >= u_ready) || (!interior && outsideBand(at))) return vec2(0.);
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

// GPU pan cache. The settled view lives in an RGBA8 ring texture the size of the
// drawable: view pixel (i, j) is stored at texel ((ox + i) mod W, (oy + j) mod H).
// A pure pan advances (ox, oy) by the integer pixel shift, re-shades only the newly
// exposed edge strips at their wrapped texels, and presents with one full-screen
// quad. texelFetch at integer coordinates copies exactly: no filtering, no blur.
//
// Shifts are integers on an f64 lattice anchored at the last full draw. Each frame
// recomputes its shift from that anchor (residuals never accumulate) and rounds it:
// a moving camera off the lattice by more than PAN_EPS pixels is shown snapped, at
// most half a pixel away, until an exact (settle) draw re-anchors at that camera.
const PAN_EPS = 2 ** -12;
const PAN_COPY_VS = `#version 300 es
void main() {
  gl_Position = vec4(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1., 0., 1.);
}`;
const PAN_COPY_FS = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D u_ring;
uniform ivec2 u_ring_origin, u_ring_size;
out vec4 color;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy) + u_ring_origin;
  p -= u_ring_size * ivec2(greaterThanEqual(p, u_ring_size));
  color = texelFetch(u_ring, p, 0);
}`;
const mod = (a, n) => ((a % n) + n) % n;
// Frames [x0, y0, x1, y1, width, height]: same drawable, same zoom, moved camera.
function isPan(a, b) {
  if (!a || a[4] !== b[4] || a[5] !== b[5]) return false;
  const sx = a[2] - a[0], sy = a[3] - a[1];
  return Math.abs(b[2] - b[0] - sx) * b[4] <= PAN_EPS * sx && Math.abs(b[3] - b[1] - sy) * b[5] <= PAN_EPS * sy &&
    (a[0] !== b[0] || a[1] !== b[1]);
}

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
export const LUT_BYTES = 256 * 4;
export class GpuLedger {
  bytes = 0;
  peak = 0;
  account(delta) {
    this.bytes += delta;
    this.peak = Math.max(this.peak, this.bytes);
  }
}
/** The GPU refused an allocation (out of memory, or a tile beyond MAX_TEXTURE_SIZE). Terminal for the run. */
export class GpuAllocationError extends Error {}
/** A v3 manifest arrived out of order (replayed, reordered or from a stale engine). */
export class ManifestSequenceError extends Error {}

// Drains the GL error flag; true when the driver reported GL_OUT_OF_MEMORY for the last allocation.
const outOfMemory = (gl) => gl.OUT_OF_MEMORY !== undefined && gl.getError?.() === gl.OUT_OF_MEMORY;

function intersects(t, [x0, y0, x1, y1]) {
  const [ox, oy] = t.origin, [left, bottom, right, top] = t.bbox;
  return oy + top >= y0 && oy + bottom <= y1 &&
    Math.ceil((x0 - ox - right) / WORLD) <= Math.floor((x1 - ox - left) / WORLD);
}

// Provisional draws of tiles a new view dropped (incremental pan): Rust's residency ledger
// decides how long their textures live; at most this many are drawn below the new view.
const MAX_FALLBACK_TILES = 64;

// Only a complete monotone tensor grid certifies a filled rectangle. A curved,
// clipped or folded mesh can have holes inside its axis-aligned bounding box.
function solidRectangle(t) {
  if (t.solidRect !== undefined) return t.solidRect;
  t.solidRect = null;
  const n = t.cells, mesh = t.mesh, stride = 4 * (n + 1);
  if (!(n > 0) || (n & 0x80000000) || t.ni !== 6 * n * n || mesh.length !== stride * (n + 1)) return null;
  const left = mesh[0], right = mesh[4 * n], bottom = mesh[1], top = mesh[n * stride + 1];
  const dx = Math.sign(right - left), dy = Math.sign(top - bottom);
  if (!dx || !dy) return null;
  for (let j = 0; j <= n; j++) {
    const y = mesh[j * stride + 1];
    if (j && Math.sign(y - mesh[(j - 1) * stride + 1]) !== dy) return null;
    for (let i = 0; i <= n; i++) {
      const x = mesh[4 * i], k = j * stride + 4 * i;
      if (!j && i && Math.sign(x - mesh[4 * (i - 1)]) !== dx) return null;
      if (mesh[k] !== x || mesh[k + 1] !== y) return null;
    }
  }
  const [ox, oy] = t.origin;
  return t.solidRect = [ox + Math.min(left, right), oy + Math.min(bottom, top),
    ox + Math.max(left, right), oy + Math.max(bottom, top)];
}

// Irregular meshes can certify a replacement with the identical drawn triangles.
// The manifest's content key is a fast reject; verify the actual positions and topology too.
function sameFootprint(a, b) {
  if (a.cells !== b.cells || a.origin[0] !== b.origin[0] || a.origin[1] !== b.origin[1] ||
      a.ni !== b.ni || a.mesh.length !== b.mesh.length) return false;
  for (let k = 0; k < a.mesh.length; k += 4) {
    if (a.mesh[k] !== b.mesh[k] || a.mesh[k + 1] !== b.mesh[k + 1]) return false;
  }
  return a.indices === b.indices || a.indices.every((idx, i) => idx === b.indices[i]);
}

// Subtract a proven rectangle from the remaining uncovered rectangles of ONE
// fallback. Touching boundaries have no area; adjacent replacements may jointly
// retire the tile. Limit fragmentation conservatively for adversarial layouts.
function subtractCoverage(gaps, cover) {
  const next = [];
  for (const gap of gaps) {
    const [x0, y0, x1, y1] = gap;
    const l = Math.max(x0, cover[0]), b = Math.max(y0, cover[1]);
    const r = Math.min(x1, cover[2]), t = Math.min(y1, cover[3]);
    if (l >= r || b >= t) {
      next.push(gap);
    } else {
      if (x0 < l) next.push([x0, y0, l, y1]);
      if (r < x1) next.push([r, y0, x1, y1]);
      if (y0 < b) next.push([l, y0, r, b]);
      if (t < y1) next.push([l, t, r, y1]);
    }
    if (next.length > MAX_FALLBACK_TILES) return gaps;
  }
  return next;
}

export function createTexture(gl, internalFormat, width, height) {
  const t = gl.createTexture();
  if (!t) throw new GpuAllocationError("Cannot allocate GL texture");
  try {
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage2D(gl.TEXTURE_2D, 1, internalFormat, width, height);
    if (outOfMemory(gl)) throw new GpuAllocationError(`GL out of memory allocating a ${width}x${height} texture`);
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
  if (!buf) throw new GpuAllocationError("Cannot allocate GL buffer");
  try {
    gl.bindBuffer(target, buf);
    gl.bufferData(target, bytes, gl.STATIC_DRAW);
    if (outOfMemory(gl)) throw new GpuAllocationError(`GL out of memory allocating a ${bytes.byteLength} B buffer`);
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
  // `options.panCache` enables the GPU pan cache. It needs the standalone passes and
  // costs width × height × 4 bytes of the GPU budget, reserved when a view settles
  // (commit()), on the first pan, or on the first frame after a resize, and only
  // into budget the tiles leave free.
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
    this.fallbackTiles = [];
    this.sceneHistory = [];
    this.useSerial = 0;
    this.paintTiles = this.drawTiles;
    this.labelPool = [];
    this.labels = [];
    const renderer = this;
    // `kind`: "pan" (ring shift + edge strips), "full" (whole view into the ring) or
    // "direct" (legacy draw into the bound framebuffer). `shadedPx` counts the view
    // pixels the data pass re-shaded; `bounds` is the camera the pixels show.
    this.frame = { get labels() { return renderer.frameLabels(); }, flashing: false,
      kind: "direct", shadedPx: 0, miss: null, bounds: null, snapped: false };
    this.pan = {
      enabled: Boolean(options.panCache) && options.programs !== false,
      fbo: null, tex: null, copy: null, bytes: 0, w: 0, h: 0,
      valid: false, reason: "cold", failed: null, last: "full", snapped: false,
      // Lattice: the anchor camera of the last full draw, the view's integer pixel
      // offset from it, and the display cap's rows.
      ax0: 0, ay0: 0, ax1: 0, ay1: 0, spanX: 0, spanY: 0, kx: 0, ky: 0, capLo: 0, capHi: 0,
      // A ring released by a resize is re-reserved by the next frame at the new size.
      rearm: false,
      // What the ring was shaded with, its world bounds, and the previous frame's camera.
      mesh: false, maxTaps: 0, world: [0, 0, 0, 0], previous: null,
    };
    // The ring is single-sampled: a multisampled drawing buffer keeps the legacy path.
    if (this.pan.enabled && gl.getParameter(gl.SAMPLES) > 0) this.pan.failed = "msaa";
    this.panStats = { frames: 0, fullDraws: 0, panBlits: 0, bypassed: 0, shadedPx: 0, viewPx: 0,
      panPx: 0, panShadedPx: 0, invalidations: 0, budgetEvictions: 0, subpixelSnaps: 0, misses: {} };
    this.stripsSinceCommit = 0;
    this.lutCopy = null;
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
    // View serials of manifests some of whose coarse tiles this renderer skipped
    // (MAX_TEXTURE_SIZE or a Manifest v3 SKIP) or that Rust later evicted: their coarse
    // level has holes, so it may not preview them (the worker's paint mode).
    this.coarseDroppedViews = new Set();
    this.settled = false;
    // Manifest v3 executor: last applied sequence number, `group/ifd/tx/ty` -> tile key
    // (so evict/commit commands can name tiles), and counters tests assert on.
    // `divergences` counts commands naming a tile this renderer does not hold.
    this.lastSeq = 0;
    this.groupIndex = new Map();
    this.v3 = { manifests: 0, commands: 0, divergences: 0 };
  }

  /** GPU bytes held outside tiles and shared grids (LUT, drawable, patches): Rust's ledger input. */
  fixedGpuBytes() { return this.gpuBytes - this.bytes - (this.sharedBytes ?? 0); }

  /** A replacement engine restarts its sequence at 1. */
  resetSequence() { this.lastSeq = 0; }

  // Select single-view (null) or mosaic mode with each scene's binding key, bottom first.
  // Call before the query's manifest arrives. `eligible[i] === false` marks a scene whose
  // catalog bounds miss the camera.
  setScenes(keys, eligible = null) {
    const mosaic = Array.isArray(keys);
    if (mosaic !== Boolean(this.sceneKeys)) this.clear();
    const next = mosaic ? keys.map(String) : null;
    const prev = this.sceneKeys;
    if (!next !== !prev || (next && (next.length !== prev.length || next.some((k, i) => k !== prev[i])))) {
      this.invalidatePan("scenes");
    }
    this.sceneKeys = next;
    const installed = this.sceneOrder;
    this.sceneOrder = new Map();
    // A repeated binding paints at its last index whose bounds reach the camera,
    // as the planner keeps it there (A/B/A: the top A owns every valid A pixel
    // and may certify B as hidden). Each manifest then sets the index the
    // planner actually used, per tile.
    this.sceneKeys?.forEach((key, i) => {
      if (eligible?.[i] !== false || !this.sceneOrder.has(key)) this.sceneOrder.set(key, i);
    });
    // Until the next manifest, a repeated binding keeps the index the installed
    // one gave it, while that index still holds the same binding.
    for (const [key, i] of installed ?? []) {
      if (this.sceneKeys?.[i] === key && this.sceneOrder.has(key)) this.sceneOrder.set(key, i);
    }
    for (const t of this.tiles.values()) t.scene = undefined;
    this.pendingView = mosaic;
    if (mosaic) this.captureFallback(t => this.drawable(t));
    this.updateSceneHistory();
    this.rebuildDrawTiles();
  }

  // Keep each dropped scene just above its preceding surviving painter, ordered
  // by the resolved painter indices in `this.sceneOrder`.
  updateSceneHistory() {
    const after = new Map(), retained = new Set(this.fallbackTiles.map(t => t.prefix));
    let anchor = null;
    for (const key of this.sceneHistory) {
      if (this.sceneOrder.has(key)) anchor = key;
      else if (retained.has(key)) {
        if (!after.has(anchor)) after.set(anchor, []);
        after.get(anchor).push(key);
      }
    }
    const ordered = [...this.sceneOrder.entries()].sort((a, b) => a[1] - b[1]).map(([key]) => key);
    this.sceneHistory = after.get(null) ?? [];
    for (const key of ordered) this.sceneHistory.push(key, ...(after.get(key) ?? []));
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
      this.invalidatePan("layer");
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
    const before = [this.discrete, this.bilinear, ...(this.ramp ?? [])];
    this.discrete = Boolean(discrete);
    this.bilinear = Boolean(bilinear) && !this.discrete;
    const lo = Math.fround(min), hi = Math.fround(max);
    this.ramp = [lo, hi > lo ? Math.fround(255 / Math.fround(hi - lo)) : 0];
    const after = [this.discrete, this.bilinear, ...this.ramp];
    if (after.some((v, i) => !Object.is(v, before[i]))) this.invalidatePan("style");
    if (!lut) return;
    // Hosts resend unchanged custom palettes with every query; only new colours invalidate.
    if (!this.lutCopy || lut.length !== this.lutCopy.length || lut.some((v, i) => v !== this.lutCopy[i])) {
      this.invalidatePan("style");
      this.lutCopy = Uint8Array.from(lut);
    }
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
    if (this.panShows(t)) this.invalidatePan("evict");
    this.gl.deleteTexture(t.tex);
    this.bytes -= t.textureBytes;
    this.account(-t.textureBytes);
    t.tex = t.edges = null;
    t.genRows = t.readyRows = 0;
    t.flash = -Infinity;
  }

  // The view's rows are all generated: a mosaic settles to its fine level. Which tiles
  // count as resident-and-complete is Rust's decision (COMMIT commands), not tracked here.
  commit(width, height) {
    this.streaming = false;
    if (this.stripsSinceCommit) this.invalidatePan("commit");
    this.stripsSinceCommit = 0;
    // A finished mosaic has every fine tile resident. Its coarse underlays would
    // otherwise show through the fine level's nodata, since mosaic painters discard it.
    if (this.sceneKeys) {
      this.settled = true;
      this.pendingView = false;
      this.rebuildDrawTiles();
    }
    // The view settled: reserve the ring now at the actual drawable size (if provided)
    // so the first pan frame needs no allocation and never allocates at a stale size.
    this.reservePan(width, height);
  }

  clear() {
    this.streaming = false;
    // Cleared layers hold no pixels worth caching: free the ring's VRAM now.
    this.releasePan("clear");
    for (const [key, t] of this.tiles) this.evict(key, t);
    this.groupIndex?.clear();
    this.visible = [];
    this.rebuildDrawTiles();
    if (this.labels) this.labels.length = this.labelPool.length = 0;
  }

  dispose() {
    this.clear();
    this.releasePan("dispose");
    if (this.pan.copy) this.gl.deleteProgram(this.pan.copy.p);
    this.pan.copy = null;
    this.pan.enabled = false;
    this.gl.deleteTexture(this.lut);
    this.account(-LUT_BYTES);
    this.lut = null;
    for (const pass of [this.data, this.rgbaData, this.overlay]) if (pass) this.gl.deleteProgram(pass.p);
    this.data = this.rgbaData = this.overlay = null;
  }

  evict(key, t) {
    if (t.level && t.view !== undefined) this.coarseDroppedViews.add(t.view);
    if (t.gkey !== undefined) this.groupIndex.delete(t.gkey);
    this.dropTexture(t);
    this.dropGeometry(t);
    this.tiles.delete(key);
  }

  dropGeometry(t) {
    if (this.panShows(t)) this.invalidatePan("geometry");
    this.dropMesh(t);
    t.solidRect = undefined;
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

  // Snapshot the previous painter order before changing the stack or manifest.
  // Rust's residency ledger owns every tile: a dropped tile survives only while
  // the ledger keeps it (an EVICT command releases its texture), and is drawn
  // below replacement pixels until the query settles. Draw at most
  // MAX_FALLBACK_TILES of them, most recently drawn first; never evict here.
  captureFallback(active) {
    const previous = new Set([...this.fallbackTiles, ...this.drawTiles]);
    this.fallbackTiles = [...previous].filter(t => t.tex && t.readyRows && !active(t));
    if (this.fallbackTiles.length > MAX_FALLBACK_TILES) {
      this.fallbackTiles.sort((a, b) => b.lastUse - a.lastUse);
      this.fallbackTiles.length = MAX_FALLBACK_TILES;
    }
  }

  // Active mosaic painters belong to the current view and scene set.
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
      out.sort((a, b) => (a.scene ?? order.get(a.prefix)) - (b.scene ?? order.get(b.prefix)) || b.level - a.level);
      this.fallbackTiles = this.fallbackTiles.filter(t => t.tex && !this.drawable(t));
      const history = new Map(this.sceneHistory.map((key, i) => [key, i]));
      this.fallbackTiles.sort((a, b) => history.get(a.prefix) - history.get(b.prefix) ||
        b.level - a.level || a.view - b.view);
      // Recompute proofs on every camera/stack change: a previous contributing
      // replacement may itself have left the current view.
      for (const t of this.fallbackTiles) {
        const [x, y] = t.origin;
        t.uncovered = [solidRectangle(t) ?? [x + t.bbox[0], y + t.bbox[1], x + t.bbox[2], y + t.bbox[3]]];
      }
      for (const t of out) {
        if (!this.fallbackTiles.length) break;
        this.pruneFallback(t, false);
      }
      this.updatePaintOrder(false);
    } else {
      if (this.underlayIfd != null) {
        for (const t of this.tiles.values()) if (t.tex && t.ifd === this.underlayIfd) out.push(t);
      }
      for (const t of this.tiles.values()) if (t.tex && t.ifd === this.ifd) out.push(t);
      this.paintTiles = out;
    }
    if (this.pan?.valid && this.panSignature(this.paintTiles) !== this.pan.signature) {
      this.invalidatePan("drawList");
    }
  }

  // True when tile `t` paints pixels inside the cached view.
  panShows(t) {
    const pan = this.pan;
    return Boolean(pan?.valid && t.tex && t.readyRows > 0 && t.origin && intersects(t, pan.world));
  }

  // The cached pixels depend on the painter groups (scene and level, in draw order)
  // of the tiles they show, not on the order inside a group: the planner's meshes
  // pair shared edges, so same-level tiles never overlap. A resident pan re-inserts
  // its tiles in manifest order without changing the signature. Each tile's gutter
  // owner band is part of its entry: the sampler's band changes its pixels. Tiles
  // with no ready rows discard every fragment and are left out.
  panSignature(list) {
    const preview = this.sceneKeys ? (this.pendingView || !this.settled ? "P|" : "S|") : "";
    let signature = preview, group = null, keys = [];
    const flush = () => { if (group !== null) signature += group + ":" + keys.sort().join(",") + ";"; };
    for (const t of list) {
      if (!this.panShows(t)) continue;
      const g = (t.prefix ?? "") + "/" + t.ifd;
      if (g !== group) {
        flush();
        group = g;
        keys = [];
      }
      keys.push(t.key + "#" + (t.band?.[0] ?? 0) + "x" + (t.band?.[1] ?? 0));
    }
    flush();
    return signature;
  }

  updatePaintOrder(notify = true) {
    // Once settled, intentional holes belong to the requested scene set.
    // Retain uncovered history for the next pan without reporting it as current data.
    const preview = this.pendingView || !this.settled;
    this.paintTiles = preview && this.fallbackTiles.length
      ? this.fallbackTiles.concat(this.drawTiles)
      : this.drawTiles;
    if (notify && this.pan?.valid && this.panSignature(this.paintTiles) !== this.pan.signature) {
      this.invalidatePan("fallback");
    }
  }

  // Coarse tiles only, in painter order: a mosaic's preview below its coverage
  // floor. The worker asks for this only when no coarse tile was omitted on
  // fine evidence or cancelled through the padded screen grid (only exact
  // coarse witnesses, valid at any size) and none was dropped here
  // (coarseDroppedViews), so no fine tile's proof is at stake and hidden coarse
  // tiles leave no hole. Settled frames drop underlays from drawTiles, so
  // collect the current manifest's from the resident set. Fallback underlays
  // still painted stay beneath them, but only those of a view `previewView(view)`
  // certifies the same way and that lost no coarse tile.
  previewTiles(previewView = () => false) {
    if (!this.sceneKeys) return [];
    const order = this.sceneOrder, current = [];
    for (const t of this.tiles.values()) {
      if (t.level !== 0 && t.tex && t.view === this.viewSerial && order.has(t.prefix)) current.push(t);
    }
    current.sort((a, b) => (a.scene ?? order.get(a.prefix)) - (b.scene ?? order.get(b.prefix)));
    const fallback = this.showsFallback ? this.fallbackTiles.filter(t => t.level !== 0 && t.tex &&
      !this.coarseDroppedViews.has(t.view) && previewView(t.view)) : [];
    return fallback.concat(current);
  }

  // View serials of resident tiles: the manifests whose tiles may still paint.
  liveViews() {
    const views = new Set();
    for (const t of this.tiles.values()) if (t.view !== undefined) views.add(t.view);
    return views;
  }

  // Whether frames paint fallback tiles of an earlier manifest below the current ones.
  get showsFallback() {
    return Boolean(this.sceneKeys) && this.paintTiles !== this.drawTiles;
  }

  // Stop painting fallback tiles. They stay resident until Rust's ledger evicts them.
  releaseFallback() {
    if (!this.fallbackTiles.length) return;
    this.fallbackTiles = [];
    this.updateSceneHistory();
    this.updatePaintOrder();
  }

  pruneFallback(t, notify = true) {
    if (!this.fallbackTiles.length || t.level !== 0 || !t.opaque || t.readyRows !== t.h) return;
    const rect = solidRectangle(t);
    const keep = this.fallbackTiles.filter(old => {
      if (rect) old.uncovered = subtractCoverage(old.uncovered, rect);
      return old.uncovered.length && !sameFootprint(old, t);
    });
    if (keep.length !== this.fallbackTiles.length) {
      this.fallbackTiles = keep;
      this.updatePaintOrder(notify);
    }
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
  manifest(bytes, onDropped = null) {
    for (const _ of this.manifestSteps(bytes, onDropped));
  }

  /**
   * Incremental manifest installation: a generator that yields after the
   * command prelude and after each tile's geometry and texture are
   * created, so a host can spread 16-64-scene manifests over frame slices.
   * Until it completes, `installing` is true and `draw()` must not be called:
   * evicted tiles may still be referenced by the previous draw list. The
   * WebGL drawing buffer is preserved, so the last frame stays on screen.
   * A mosaic manifest calls `onDropped(ids)` with the manifest tile IDs of every
   * coarse tile it skips (a Manifest v3 SKIP or over MAX_TEXTURE_SIZE), once,
   * before the first yield, even when it skips none (`ids` empty), so the host
   * can tell the engine before it polls again: the engine must never count an
   * undrawn tile as a coverage witness, and counts no coarse witness at all
   * until the host acknowledges (`Abi.dropMosaicTiles`).
   */
  *manifestSteps(bytes, onDropped = null) {
    this.installing = true;
    try {
      yield* this._installManifest(bytes, onDropped);
    } finally {
      this.installing = false;
    }
  }

  // Parse a v3 header without mutating anything. Returns the commands and the geometry blob.
  _readV3(bytes) {
    if (bytes.byteLength < 4 * V3_HEADER_WORDS || new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true) !== V3_MAGIC) {
      throw Error("Native manifests are Manifest v3: missing command stream header");
    }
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
    const allocs = new Map(), resumes = new Map();
    for (const [op, a, b, c, d] of plan.commands) {
      this.v3.commands++;
      if (op === V3_ALLOC) { allocs.set(a, b); continue; }
      if (op === V3_RESUME) { resumes.set(a, b); continue; }
      if (op === V3_SKIP) { this.skipped.add(a); continue; }
      const key = this.groupIndex.get(this._groupKey(a, b, c, d)), t = key === undefined ? undefined : this.tiles.get(key);
      if (!t) { this.v3.divergences++; continue; }
      if (op === V3_EVICT) this.evict(key, t);
      else if (op === V3_COMMIT) {
        if (!(t.tex && t.genRows === t.h)) this.v3.divergences++;
      } else throw Error("Unknown Manifest v3 command " + op);
    }
    this.lastSeq = plan.seq;
    this.v3.manifests++;
    return { allocs, resumes };
  }

  *_installManifest(bytes, onDropped = null) {
    this.syncDrawable();
    this.streaming = true;
    const plan = this._readV3(bytes);
    bytes = plan.geometry;
    const gl = this.gl, dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const word = (i) => dv.getUint32(i, true);
    const mosaic = bytes.byteLength >= 8 && word(0) === MOSAIC_MAGIC;
    if (mosaic && word(4) !== MOSAIC_VERSION) throw Error("Unsupported mosaic manifest version " + word(4));
    if (mosaic !== Boolean(this.sceneKeys)) throw Error("Manifest does not match the renderer's mosaic mode");
    // Header word offsets below are relative to `head`; records start at `head + 24`.
    const head = mosaic ? 8 : 0, stride = mosaic ? 88 : 80, first = head + 24;
    const count = word(head), vertexBase = first + stride * count;
    const indexBase = vertexBase + VERTEX_BYTES * word(head + 20);
    const prefixOf = (p) => {
      if (!mosaic) return null;
      const prefix = this.sceneKeys[word(p + 80)];
      if (prefix === undefined) throw Error("Mosaic manifest scene index out of range");
      return prefix;
    };
    // Rust already fitted the view to the budget: skipped underlays are named up front.
    this.skipped = new Set();
    for (const [op, a] of plan.commands) if (op === V3_SKIP) this.skipped.add(a);
    const entries = [];
    for (let i = 0; i < count; i++) {
      const p = first + i * stride, w = word(p + 16), h = word(p + 20);
      if (this.skipped.has(word(p))) continue;
      if (Math.max(w, h) + 2 > this.capabilities?.maxTextureSize) {
        if (word(p + 72) === 1) { this.skipped.add(word(p)); continue; }
        throw new GpuAllocationError("Padded native tile exceeds MAX_TEXTURE_SIZE");
      }
      entries.push({ key: this.tileKey(prefixOf(p), word(p + 4), word(p + 8), word(p + 12)), w, h, cells: word(p + 76),
        origin: [dv.getFloat64(p + 24, true), dv.getFloat64(p + 32, true)] });
    }
    // Tile residency wins over the pan cache: release the ring before applying
    // Manifest v3 allocations if keeping it could exceed byteCap.
    if (this.pan?.bytes) {
      const incoming = entries.reduce((sum, e) => {
        const t = this.tiles.get(e.key);
        return sum + (t?.tex && t.w === e.w && t.h === e.h ? 0 : (e.w + 2) * (e.h + 2) * 4);
      }, 0);
      if (this.gpuBytes + incoming > this.byteCap) {
        this.panStats.budgetEvictions++;
        this.releasePan("budget");
      }
    }
    const { allocs, resumes } = this._applyV3(plan);
    const wanted = new Set(entries.map((e) => e.key));
    // Release every obsolete mesh before creating the first replacement. This
    // also bounds transient usage when two visible meshes trade sizes.
    for (const entry of entries) {
      const t = this.tiles.get(entry.key);
      if (!t) continue;
      if (t.w !== entry.w || t.h !== entry.h) this.evict(entry.key, t);
      // A regular grid's vertices are offsets from its origin: the planner's
      // shared IFD anchor, or a tile-local fallback at the same `cells`.
      else if (t.cells !== entry.cells || t.origin?.[0] !== entry.origin[0] ||
        t.origin?.[1] !== entry.origin[1]) this.dropGeometry(t);
    }
    this.cells = word(head + 4);
    this.underlayIfd = null;
    this.rowStreaming = !!word(head + 12);
    this.ifd = word(head + 16);
    this.visible = [];
    if (mosaic) this.captureFallback(t => wanted.has(t.key));
    this.viewSerial++;
    // Forget views no resident tile belongs to any more.
    const live = this.liveViews();
    for (const v of this.coarseDroppedViews) if (!live.has(v)) this.coarseDroppedViews.delete(v);
    if (mosaic && this.skipped.size) this.coarseDroppedViews.add(this.viewSerial);
    // Always, even with nothing dropped: the engine cannot tell an empty report
    // from an older host's silence, and lets coarse tiles witness other coarse
    // tiles only once acknowledged.
    if (mosaic) onDropped?.([...this.skipped]);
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
        // A resident tile remeshed into the cached view changes its pixels. (Its old
        // mesh was checked against the view when dropGeometry() released it.)
        if (this.panShows(t)) this.invalidatePan("geometry");
        const verts = new Float32Array(
          bytes.buffer,
          bytes.byteOffset + vertexBase + VERTEX_BYTES * word(p + 40),
          nv * VERTEX_BYTES / Float32Array.BYTES_PER_ELEMENT,
        );
        const idx = new Uint16Array(bytes.buffer, bytes.byteOffset + indexBase + 2 * word(p + 48), ni);
        t.vao = gl.createVertexArray();
        if (!t.vao) throw new GpuAllocationError("Cannot allocate GL vertex array");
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
      // Rust allocates exactly the tiles lacking a texture; anything else is drift, healed below.
      if (allocs.has(id) === Boolean(t.tex)) this.v3.divergences++;
      if (allocs.has(id)) {
        t.gkey = this._groupKey(allocs.get(id), ifd, tx, ty);
        this.groupIndex.set(t.gkey, key);
      }
      if (!t.tex) {
        // worker.createTex uses texStorage2D with one mip level and NEAREST for
        // both filters. LINEAR would make integer textures incomplete.
        // Zero-initialized gutters remain nodata until a neighbour arrives.
        t.opaque = mosaic;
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
      // Rust decides which partial textures keep their rows (RESUME, retained across a
      // superseded view) and every other texture restarts its row sequence at 0.
      const kept = resumes.get(id) ?? 0;
      if (kept > t.genRows) {
        this.v3.divergences++;
        throw Error(`Manifest v3 resumes ${kept} rows of a tile holding ${t.genRows}`);
      }
      t.retainedRows = t.genRows = kept;
      t.level = word(p + 72);
      // Only mosaic painters cap gutter consumers (see SCALAR_SAMPLING_GLSL).
      const band = mosaic ? word(p + 84) : 0, bx = band & 0xffff, by = band >>> 16;
      // A replacement manifest may move a resident tile's owner band (its pixels
      // change with no new texels or geometry): the cached view is stale.
      if (t.band && (t.band[0] !== bx || t.band[1] !== by) && this.panShows(t)) this.invalidatePan("band");
      t.band = [bx, by];
      if (mosaic) {
        // Paint where the planner placed this scene: with a repeated binding it
        // picks among the occurrences whose bounds reach the camera.
        const scene = word(p + 80);
        t.scene = scene;
        this.sceneOrder.set(prefix, scene);
      }
      t.view = this.viewSerial;
      t.lastUse = ++this.useSerial;
      this.tiles.delete(key);
      this.tiles.set(key, t);
      this.visible[id] = t;
    }
    if (mosaic) this.updateSceneHistory();
    // A warm standalone mosaic refresh whose fine tiles are all resident and complete
    // stays settled: its coarse underlays would otherwise flash in under the finished
    // view (and invalidate the pan cache twice) until commit(). Relay mirrors keep the
    // host-side ordering unchanged.
    const fine = this.visible.filter((t) => t && t.level === 0);
    if (mosaic && this.data && fine.length && fine.every((t) => t.tex && t.readyRows === t.h)) this.settled = true;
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
    const [, id, ifd, tx, ty, start, count, w, h, format] = desc, t = this.visible[id];
    const expectedFormat = this.isRgba ? RGBA8_FORMAT : R32UI_FORMAT;
    const comps = this.isRgba ? 4 : 1;
    if (!t && this.skipped?.has(id)) return false;
    if (
      !t || t.ifd !== ifd || t.tx !== tx || t.ty !== ty || format !== expectedFormat || w !== t.w || h !== t.h ||
      (start !== t.genRows && (start > t.retainedRows || t.genRows !== t.retainedRows)) || !count || start + count > h || values.length !== count * w * comps
    ) {
      throw Error("Native strip differs from manifest or row sequence");
    }
    // Some hosts replay pending strips after supersession. Never write the
    // preserved prefix again, including when the replacement band size differs.
    const row = t.genRows, rows = start + count - row;
    if (rows <= 0) return false;
    if (row !== start) values = values.subarray((row - start) * w * comps);
    if (t.opaque && values.includes(0)) t.opaque = false;
    const gl = this.gl;
    // New texels (and the gutters copied into neighbours below) are not baked into
    // the ring yet: the next frame is a full draw.
    this.invalidatePan("upload");
    this.stripsSinceCommit++;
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
    if (end === h) this.pruneFallback(t);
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
        // Label the world-space bounds center: a regular tile's origin is its IFD's anchor.
        const cx = ox + (t.bbox[0] + t.bbox[2]) / 2, cy = oy + (t.bbox[1] + t.bbox[3]) / 2;
        const last = Math.floor((bounds[2] - ox - t.bbox[0]) / WORLD);
        for (let k = Math.ceil((bounds[0] - ox - t.bbox[2]) / WORLD); k <= last; k++) {
          const label = this.labelPool[count] ??= {};
          label.key = t.key;
          label.x = cx + k * WORLD;
          label.y = cy;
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
      for (let j = this.paintTiles.length - 1; j >= 0; j--) {
        const hit = this.hit(this.paintTiles[j], x, y);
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
    if (this.sceneKeys) {
      const scene = this.drawable(t) ? (t.scene ?? this.sceneOrder.get(t.prefix)) : this.sceneOrder.get(t.prefix);
      if (scene !== undefined) hit.scene = scene;
      if (!this.drawable(t)) {
        hit.fallback = true;
        hit.sceneKey = t.prefix;
      }
    }
    return hit;
  }

  // Draw the view `bounds` (EPSG:3857) into a width × height framebuffer. While the
  // camera moves, a pan with a sub-pixel residual snaps to the nearest whole-pixel
  // ring shift (`frame.snapped`, offset below half a pixel). An unchanged camera
  // re-presents the ring. `options.exact` (or `true`) asks for the exact camera: hosts
  // pass it once motion settles, and for readbacks. `options.repaint` shades an
  // unchanged camera in full: the worker asks when a host re-sends the same camera.
  // `options.paint === false` clears to the background without drawing tiles (a
  // mosaic whose drawable is below its coverage floor); `options.paint ===
  // "coarse"` instead paints only the coarse tiles over it (previewTiles(), with
  // `options.previewView`), a preview no fine tile contributes to. Both bypass and
  // invalidate the ring, so no retained pixel of a fine tile is shown either, and
  // neither counts as a full draw or a quality sample (frame kind "floor").
  draw(bounds, width, height, showMesh, options = false) {
    const exact = options === true || Boolean(options?.exact), repaint = Boolean(options?.repaint);
    const paint = options?.paint === "coarse" ? "coarse" : options?.paint !== false;
    const previewView = options?.previewView;
    this.syncDrawable();
    const gl = this.gl, now = performance.now(), pan = this.pan, stats = this.panStats;
    // A lost context draws nothing: drop the ring and report the frame, no GL work.
    if (gl.isContextLost?.()) {
      this.releasePan("contextLost");
      if (pan.enabled) stats.misses.contextLost = (stats.misses.contextLost ?? 0) + 1;
      pan.last = "direct";
      this.frame.miss = "contextLost";
      this.drawBounds = bounds;
      return this.finishFrame("lost", 0, bounds, false, false);
    }
    stats.frames++;
    stats.viewPx += width * height;
    let bypass = !pan.enabled ? "disabled" : pan.failed;
    if (paint !== true) {
      this.invalidatePan("floor");
      bypass = "floor";
    }
    // Tiles always win: a manifest or resize that left the ring over budget drops it.
    if (pan.tex && this.gpuBytes > this.byteCap) {
      stats.budgetEvictions++;
      this.releasePan("budget");
    }
    // The amber strip flash animates the overlay every frame: draw it the legacy way.
    if (!bypass && showMesh && this.drawTiles.some((t) => now - t.flash < 300 && t.origin && intersects(t, bounds))) {
      this.invalidatePan("flashing");
      bypass = "flashing";
    }
    // Without a reserved ring (see commit()) or a resized one to replace, only an actual
    // pan allocates one: static views, zooms and streaming never do.
    const previous = pan.previous;
    pan.previous = [bounds[0], bounds[1], bounds[2], bounds[3], width, height];
    const moved = !previous || previous.some((v, i) => v !== pan.previous[i]);
    if (pan.tex && (pan.w !== width || pan.h !== height)) this.releasePan("resize");
    if (!bypass && !pan.tex && !pan.rearm && !isPan(previous, pan.previous)) bypass = "idle";
    let target = null;
    if (!bypass) {
      target = gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING) ?? null;
      if (target === pan.fbo) target = null;
      bypass = this.ensurePan(width, height, target);
      pan.rearm = false;
    }
    if (bypass) {
      if (pan.enabled) {
        if (bypass !== "idle") stats.bypassed++;
        stats.misses[bypass] = (stats.misses[bypass] ?? 0) + 1;
      }
      pan.last = "direct";
      pan.snapped = false;
      this.frame.miss = bypass;
      return this.drawDirect(bounds, width, height, showMesh, now, paint, previewView);
    }
    try {
      return this.drawCached(bounds, width, height, showMesh, exact, repaint, moved, now, target);
    } catch (error) {
      // A half-drawn ring is stale; leave no ring-path state behind.
      this.invalidatePan("error");
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.BLEND);
      throw error;
    } finally {
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, target);
    }
  }

  // Legacy path: shade every view pixel straight into the bound framebuffer.
  // `paint` as for draw(): true, false (background only) or "coarse" (with
  // `previewView` as for previewTiles()).
  drawDirect(bounds, width, height, showMesh, now, paint = true, previewView = undefined) {
    const gl = this.gl;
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
    const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
    this.drawBounds = bounds;
    // The data and mesh-overlay passes of a preview both see only coarse tiles.
    const preview = paint === "coarse" ? this.previewTiles(previewView) : null;
    for (let i = 0; i < (showMesh ? 2 : 1); i++) {
      const pass = i === 0 ? dataPass : this.overlay;
      this.beginPass(pass, dataPass, x1 - x0, y1 - y0);
      if (paint) flashing = this.drawPassTiles(pass, dataPass, mx, my, bounds, now, preview) || flashing;
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    // A floor frame (a clear, or a coarse preview over it) is neither a full
    // draw nor a quality sample.
    if (paint !== true) return this.finishFrame("floor", 0, bounds, flashing, false);
    this.panStats.fullDraws++;
    this.panStats.shadedPx += width * height;
    return this.finishFrame("direct", width * height, bounds, flashing, false);
  }

  // Ring path: re-shade only what the ring lacks, then present it with one quad.
  drawCached(bounds, width, height, showMesh, exact, repaint, moved, now, target) {
    const gl = this.gl, pan = this.pan, stats = this.panStats;
    const shift = this.panMiss(bounds, width, height, showMesh, exact, repaint, moved);
    const miss = shift.miss;
    const rects = [];
    if (miss) {
      // Re-anchor the lattice at the exact camera and shade the whole view.
      const [x0, y0, x1, y1] = bounds;
      Object.assign(pan, { ax0: x0, ay0: y0, ax1: x1, ay1: y1, spanX: x1 - x0, spanY: y1 - y0,
        kx: 0, ky: 0, mesh: showMesh, maxTaps: this.maxTaps, snapped: false });
      const scale = height / (y1 - y0);
      pan.capLo = Math.ceil((-CAP - y0) * scale - 0.5);
      pan.capHi = Math.ceil((CAP - y0) * scale - 0.5);
      rects.push([0, 0, width, height]);
    } else {
      // Columns scrolled in on one side, then rows scrolled in above or below them.
      const dx = shift.kx - pan.kx, dy = shift.ky - pan.ky;
      const cx0 = dx < 0 ? -dx : 0, cx1 = dx > 0 ? width - dx : width;
      if (dx > 0) rects.push([width - dx, 0, width, height]);
      if (dx < 0) rects.push([0, 0, -dx, height]);
      if (dy > 0) rects.push([cx0, height - dy, cx1, height]);
      if (dy < 0) rects.push([cx0, 0, cx1, -dy]);
      pan.kx = shift.kx;
      pan.ky = shift.ky;
      pan.snapped = shift.subpixel;
      if (shift.subpixel) stats.subpixelSnaps++;
    }
    // The camera these pixels show: the anchor shifted by whole pixels. At the anchor
    // it is the requested camera, bit for bit.
    const pw = pan.spanX / width, ph = pan.spanY / height;
    const shiftX = pan.kx ? pan.kx * pan.spanX / width : 0, shiftY = pan.ky ? pan.ky * pan.spanY / height : 0;
    const view = [pan.ax0 + shiftX, pan.ay0 + shiftY, pan.ax1 + shiftX, pan.ay1 + shiftY];
    const mx = (view[0] + view[2]) / 2, my = (view[1] + view[3]) / 2;
    const ox = mod(pan.kx, width), oy = mod(pan.ky, height);
    const capLo = Math.max(0, Math.min(height, pan.capLo - pan.ky));
    const capHi = Math.max(0, Math.min(height, pan.capHi - pan.ky));
    pan.world = view;
    this.drawBounds = view;

    const dataPass = this.isRgba ? this.rgbaData : this.data;
    let shaded = 0;
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    if (rects.length) {
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, pan.fbo);
      gl.enable(gl.SCISSOR_TEST);
      gl.clearColor(BG[0], BG[1], BG[2], 1);
      this.beginPass(dataPass, dataPass, pan.spanX, pan.spanY);
    }
    for (const [rx0, ry0, rx1, ry1] of rects) {
      shaded += (rx1 - rx0) * (ry1 - ry0);
      // View pixel (i, j) lives at ring texel (ox + i, oy + j) mod size, so a view
      // rectangle covers at most four ring pieces. Each piece draws the view with a
      // viewport offset by whole ring sizes.
      for (const py of [oy, oy - height]) {
        for (const px of [ox, ox - width]) {
          const sx0 = Math.max(rx0 + px, 0), sx1 = Math.min(rx1 + px, width);
          const sy0 = Math.max(ry0 + py, 0), sy1 = Math.min(ry1 + py, height);
          if (sx0 >= sx1 || sy0 >= sy1) continue;
          gl.viewport(px, py, width, height);
          gl.scissor(sx0, sy0, sx1 - sx0, sy1 - sy0);
          gl.clear(gl.COLOR_BUFFER_BIT);
          // Shade only the pixel centers inside the display cap.
          const vy0 = Math.max(sy0 - py, capLo), vy1 = Math.min(sy1 - py, capHi);
          if (vy0 >= vy1) continue;
          gl.scissor(sx0, vy0 + py, sx1 - sx0, vy1 - vy0);
          // Cull tiles to this piece (one pixel of slack for float32 bounding boxes).
          const cull = [view[0] + (sx0 - px - 1) * pw, view[1] + (vy0 - 1) * ph,
            view[0] + (sx1 - px + 1) * pw, view[1] + (vy1 + 1) * ph];
          this.drawPassTiles(dataPass, dataPass, mx, my, cull, now);
        }
      }
    }

    // Present: one full-screen quad, integer texel fetches with wrap-around.
    const copy = pan.copy;
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, target);
    gl.viewport(0, 0, width, height);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(null);
    gl.useProgram(copy.p);
    gl.uniform1i(copy.u_ring, 0);
    gl.uniform2i(copy.u_ring_origin, ox, oy);
    gl.uniform2i(copy.u_ring_size, width, height);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, pan.tex);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    // Never leave the ring bound to a sampler while it is a render target.
    gl.bindTexture(gl.TEXTURE_2D, null);

    let flashing = false;
    if (showMesh && capHi > capLo) {
      gl.scissor(0, capLo, width, capHi - capLo);
      gl.enable(gl.SCISSOR_TEST);
      this.beginPass(this.overlay, dataPass, pan.spanX, pan.spanY);
      flashing = this.drawPassTiles(this.overlay, dataPass, mx, my, view, now);
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);

    pan.valid = true;
    pan.reason = null;
    pan.last = miss ? "full" : "pan";
    const painted = this.paintTiles ?? this.drawTiles;
    for (const t of painted) {
      if (t.readyRows && t.origin && intersects(t, view)) t.lastUse = ++this.useSerial;
    }
    pan.signature = this.panSignature(painted);
    stats.shadedPx += shaded;
    if (miss) {
      stats.fullDraws++;
      stats.misses[miss] = (stats.misses[miss] ?? 0) + 1;
    } else {
      stats.panBlits++;
      stats.panPx += width * height;
      stats.panShadedPx += shaded;
    }
    this.frame.miss = miss;
    return this.finishFrame(miss ? "full" : "pan", shaded, view, flashing, pan.snapped);
  }

  finishFrame(kind, shadedPx, bounds, flashing, snapped) {
    const frame = this.frame;
    frame.kind = kind;
    frame.shadedPx = shadedPx;
    frame.bounds = bounds;
    frame.flashing = flashing;
    frame.snapped = snapped;
    return frame;
  }

  // Whole-pixel ring shift to `bounds`: { kx, ky, subpixel } (the view's offset from
  // the anchor, and whether the request lies off that lattice), or { miss } with the
  // reason the frame re-shades the whole view.
  panMiss(bounds, width, height, showMesh, exact, repaint, moved) {
    const pan = this.pan;
    if (!pan.valid) return { miss: pan.reason ?? "invalid" };
    if (showMesh !== pan.mesh) return { miss: "meshOverlay" };
    if (this.maxTaps !== pan.maxTaps) return { miss: "quality" };
    const [x0, y0, x1, y1] = bounds;
    // Same zoom: the spans may differ by at most PAN_EPS pixels across the view.
    if (!(Math.abs(x1 - x0 - pan.spanX) * width <= PAN_EPS * pan.spanX &&
          Math.abs(y1 - y0 - pan.spanY) * height <= PAN_EPS * pan.spanY)) return { miss: "zoom" };
    // Shift measured from the anchor every frame, never accumulated, then snapped to
    // whole pixels: the ring is never resampled and the offset stays below half a pixel.
    const fx = (x0 - pan.ax0) * width / pan.spanX, fy = (y0 - pan.ay0) * height / pan.spanY;
    if (!Number.isFinite(fx) || !Number.isFinite(fy)) return { miss: "invalid" };
    const kx = Math.round(fx), ky = Math.round(fy);
    const shiftX = kx ? kx * pan.spanX / width : 0, shiftY = ky ? ky * pan.spanY / height : 0;
    const viewX0 = pan.ax0 + shiftX, viewY0 = pan.ay0 + shiftY;
    const viewX1 = pan.ax1 + shiftX, viewY1 = pan.ay1 + shiftY;
    const exactMatch = viewX0 === x0 && viewY0 === y0 && viewX1 === x1 && viewY1 === y1;
    const subpixel = !exactMatch;
    // Settling or exact readback requires bit-identical bounds (zero tolerance at any zoom).
    if (exact && !exactMatch) return { miss: "settle" };
    if (Math.abs(kx - pan.kx) >= width || Math.abs(ky - pan.ky) >= height) return { miss: "jump" };
    // Polar-cap row parity: verify the translated cap scissor matches the direct
    // cap formula for the displayed bounds (half-pixel ties near +/-CAP can differ by 1 row).
    const tCapLo = Math.max(0, Math.min(height, pan.capLo - ky));
    const tCapHi = Math.max(0, Math.min(height, pan.capHi - ky));
    const scale = height / (viewY1 - viewY0);
    const dCapLo = Math.max(0, Math.min(height, Math.ceil((-CAP - viewY0) * scale - 0.5)));
    const dCapHi = Math.max(0, Math.min(height, Math.ceil((CAP - viewY0) * scale - 0.5)));
    if (tCapLo !== dCapLo || tCapHi !== dCapHi) return { miss: "cap" };
    // An unchanged camera re-presents the ring (label refresh, idle frame, readback)
    // unless the host asked for a repaint, which also keeps the frame-time governor's
    // samples real. Any camera move, even below half a pixel, shifts the ring.
    if (!moved && repaint) return { miss: "repaint" };
    return { kx, ky, subpixel };
  }

  // Uniforms shared by every tile of one pass, for a camera span of spanX × spanY.
  beginPass(pass, dataPass, spanX, spanY) {
    const gl = this.gl;
    gl.useProgram(pass.p);
    gl.uniform2f(pass.u_scale, 2 / spanX, 2 / spanY);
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
  }

  // Draw every world copy of every tile that meets `cull` = [x0, y0, x1, y1], relative
  // to the camera center (mx, my). Returns whether an overlay strip is still flashing.
  // `list` overrides the tiles of both passes (a coarse preview).
  drawPassTiles(pass, dataPass, mx, my, cull, now, list = null) {
    const gl = this.gl;
    const x0 = cull[0], y0 = cull[1], x1 = cull[2], y1 = cull[3];
    let flashing = false;
    const tiles = list ?? (pass === dataPass ? (this.paintTiles ?? this.drawTiles) : this.drawTiles);
    for (let j = 0; j < tiles.length; j++) {
      const t = tiles[j];
      const ox = t.origin[0], oy = t.origin[1];
      const left = t.bbox[0], bottom = t.bbox[1], right = t.bbox[2], top = t.bbox[3];
      if (oy + top < y0 || oy + bottom > y1) continue;
      const first = Math.ceil((x0 - ox - right) / WORLD), last = Math.floor((x1 - ox - left) / WORLD);
      // The data pass skips tiles without a world copy in range before binding anything;
      // the overlay pass still visits them to report a flashing strip.
      if (pass === dataPass && first > last) continue;
      if (pass === dataPass && t.readyRows) t.lastUse = ++this.useSerial;
      gl.bindVertexArray(t.vao);
      gl.uniform2f(pass.u_size, t.w, t.h);
      gl.uniform1f(pass.u_ready, t.readyRows);
      if (pass === dataPass) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, t.tex);
        if (!this.isRgba) gl.uniform2i(pass.u_band, t.band?.[0] ?? 0, t.band?.[1] ?? 0);
      } else {
        const glow = Math.max(0, 1 - (now - t.flash) / 300);
        flashing ||= glow > 0;
        gl.uniform1f(pass.u_cells, (t.cells & 0x80000000) ? this.cells : t.cells);
        gl.uniform3f(pass.u_strip, t.row ?? 0, t.stripEnd ?? 0, glow);
      }
      for (let k = first; k <= last; k++) {
        const x = ox + k * WORLD;
        const dx = x - mx, dy = oy - my;
        const hx = Math.fround(dx), hy = Math.fround(dy);
        gl.uniform2f(pass.u_origin_hi, hx, hy);
        gl.uniform2f(pass.u_origin_lo, Math.fround(dx - hx), Math.fround(dy - hy));
        gl.drawElements(gl.TRIANGLES, t.ni, t.indexType, 0);
      }
    }
    return flashing;
  }

  // Mark the ring stale: the next frame re-shades the whole view.
  invalidatePan(reason) {
    const pan = this.pan;
    if (!pan?.valid) return;
    pan.valid = false;
    pan.reason = reason;
    this.panStats.invalidations++;
  }

  // Free the ring: budget pressure, background trim, resize, clear, context loss or dispose.
  releasePan(reason) {
    const pan = this.pan, gl = this.gl;
    if (!pan) return;
    this.invalidatePan(reason);
    if (!pan.tex && !pan.fbo) return;
    pan.reason = reason;
    pan.rearm = reason === "resize";
    if (pan.fbo) gl.deleteFramebuffer(pan.fbo);
    if (pan.tex) {
      gl.deleteTexture(pan.tex);
      this.account(-pan.bytes);
    }
    pan.fbo = pan.tex = null;
    pan.bytes = pan.w = pan.h = 0;
    pan.snapped = false;
  }

  get panCacheBytes() { return this.pan?.bytes ?? 0; }

  // Reserve the ring for a settled view (default: its last drawn size), so the first
  // pan frame shifts it instead of allocating. Only into free budget: tiles always win.
  reservePan(width = this.pan?.previous?.[4], height = this.pan?.previous?.[5]) {
    const pan = this.pan;
    if (!pan?.enabled || pan.failed || pan.tex || !this.drawTiles.length || !(width > 0 && height > 0) ||
        this.gl.isContextLost?.()) return;
    const target = this.gl.getParameter(this.gl.DRAW_FRAMEBUFFER_BINDING) ?? null;
    if (this.ensurePan(width, height, target)) return;
    this.gl.bindFramebuffer(this.gl.DRAW_FRAMEBUFFER, target === pan.fbo ? null : target);
  }

  // Allocate the ring at the drawable size. Returns null when it is ready, else the
  // reason this frame bypasses it. The ring never displaces tiles: it is allocated
  // only into budget the resident tiles leave free.
  ensurePan(width, height, target) {
    const pan = this.pan, gl = this.gl;
    if (pan.tex && pan.w === width && pan.h === height) return null;
    this.releasePan("resize");
    const bytes = width * height * 4;
    if (!(width > 0 && height > 0) || Math.max(width, height) > (this.capabilities?.maxTextureSize ?? Infinity)) {
      return "size";
    }
    if (this.gpuBytes + bytes > this.byteCap) return "budget";
    try {
      pan.copy ??= program(gl, PAN_COPY_FS, PAN_COPY_VS);
      gl.activeTexture(gl.TEXTURE0);
      pan.tex = this.texture(gl.RGBA8, width, height);
      pan.bytes = bytes;
      pan.w = width;
      pan.h = height;
      this.account(bytes);
      pan.fbo = gl.createFramebuffer();
      if (!pan.fbo) throw Error("Cannot allocate pan cache framebuffer");
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, pan.fbo);
      gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, pan.tex, 0);
      if (gl.checkFramebufferStatus(gl.DRAW_FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        throw Error("Incomplete pan cache framebuffer");
      }
      return null;
    } catch {
      // Permanent for this renderer: frames keep drawing the legacy way.
      this.releasePan("failed");
      if (pan.copy) gl.deleteProgram(pan.copy.p);
      pan.copy = null;
      pan.failed = "failed";
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, target);
      return "failed";
    }
  }

  // The worker's numeric `proof` counters. panSavedRatio is the fraction of presented
  // view pixels, over every frame, that the data pass did not have to shade.
  panTelemetry() {
    const s = this.panStats;
    return {
      panBlits: s.panBlits,
      fullDraws: s.fullDraws,
      panSavedRatio: s.viewPx ? 1 - s.shadedPx / s.viewPx : 0,
      panCacheBytes: this.pan.bytes,
      panInvalidations: s.invalidations,
      panBudgetEvictions: s.budgetEvictions,
      panSubpixelSnaps: s.subpixelSnaps,
    };
  }
}

// `proof` pan counters for a worker without a renderer.
export const PAN_TELEMETRY_IDLE = Object.freeze({ panBlits: 0, fullDraws: 0, panSavedRatio: 0, panCacheBytes: 0,
  panInvalidations: 0, panBudgetEvictions: 0, panSubpixelSnaps: 0 });

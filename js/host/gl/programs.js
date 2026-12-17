import { STACK_LIMIT, STACK_TEXEL_STATE } from "./stack.js";
import { EXPR_BLOCK_BYTES } from "./expr_glsl.js";
// GLSL programs and GL resource helpers of the native renderer (js/host/gl_native.js):
// shader sources, program linking, the WebGL2 capability probe and texture/buffer
// allocation. Hosts that draw native tiles in another WebGL2 context (the MapLibre
// layer) compose their programs from the exported GLSL chunks.

export const BG = [0.043, 0.059, 0.090];

/**
 * The GPU refused an allocation (any GL error at an allocation boundary, a lost context, or a tile
 * beyond MAX_TEXTURE_SIZE). Terminal for the run. `details` carries `operation`, `format`, `width`,
 * `height`, `layers`, `bytes`, `limits`, `glError` (code), `contextLost` and `foreignError`.
 */
export class GpuAllocationError extends Error {
  constructor(message, details = {}) {
    super(message);
    this.name = "GpuAllocationError";
    Object.assign(this, details);
  }
}

const GL_ERRORS = { 0x500: "INVALID_ENUM", 0x501: "INVALID_VALUE", 0x502: "INVALID_OPERATION", 0x505: "OUT_OF_MEMORY", 0x506: "INVALID_FRAMEBUFFER_OPERATION", 0x9242: "CONTEXT_LOST_WEBGL" };
/** Drain the GL error flag; returns the first code found (0 for none). Bounded, never spins on a lost context. */
export function drainGlErrors(gl) {
  let first = 0;
  for (let i = 0; i < 16; i++) {
    const code = gl.getError?.() ?? 0;
    if (!code) break;
    first ||= code;
  }
  return first;
}

/**
 * Run one GL allocation (`texStorage*`, `bufferData`) at an allocation boundary. Errors already pending
 * (a shared MapLibre context) are drained first and recorded as `foreignError`, never charged to this
 * allocation. Afterwards the flag and `isContextLost()` are checked once: any error or a lost context
 * throws a structured GpuAllocationError. The caller accounts bytes only after this returns, and
 * disposes what it created on a throw. Never call it per strip or per texel.
 */
export function checkedAllocation(gl, info, allocate) {
  const foreignError = drainGlErrors(gl);
  allocate();
  const glError = drainGlErrors(gl);
  const contextLost = gl.isContextLost?.() === true;
  if (!glError && !contextLost) return;
  const { operation, format, width, height, layers, bytes } = info;
  const what = info.label ?? operation;
  const reason = contextLost ? "context lost"
    : glError === 0x505 ? "GL out of memory" : `GL ${GL_ERRORS[glError] ?? "error 0x" + glError.toString(16)}`;
  const limits = {};
  for (const key of ["MAX_TEXTURE_SIZE", "MAX_ARRAY_TEXTURE_LAYERS"]) {
    try { limits[key] = gl.getParameter?.(gl[key] ?? key) ?? null; } catch { limits[key] = null; }
  }
  throw new GpuAllocationError(`${reason} allocating ${what} (${operation})`,
    { operation, format, width, height, layers, bytes, limits, glError, contextLost, foreignError });
}

// Shared GLSL chunks. Hosts that draw the same native tiles in another WebGL2
// context (e.g. the MapLibre custom layer) compose their programs from these.

// Inputs of every tile vertex shader, at the locations a scene's vertex array binds
// (./scene_geometry.js): the per-vertex df64 offset from the tile origin and its pixel
// coordinate, then the camera-relative df64 tile origin of one world copy, per instance.
export const A_OFF_HI = 0, A_OFF_LO = 1, A_PX = 2, I_ORIGIN_HI = 3, I_ORIGIN_LO = 4;
export const TILE_INPUTS_GLSL = `layout(location=${A_OFF_HI}) in vec2 a_off_hi;
layout(location=${A_OFF_LO}) in vec2 a_off_lo;
layout(location=${A_PX}) in vec2 a_px;
layout(location=${I_ORIGIN_HI}) in vec2 i_origin_hi;
layout(location=${I_ORIGIN_LO}) in vec2 i_origin_lo;`;
// df64 camera-relative position: i_origin_hi/lo + a_off_hi/lo summed by TwoSum.
export const DF64_GLSL = `// All uniforms start at zero on link. XOR with this runtime zero makes the
// rounded IEEE bits observable between operations, even under fast-math on
// drivers without GLSL 'precise'. Leave the mask at its initial value.
uniform uint u_round_mask;
uniform int u_copy_stride;
vec2 rounded(vec2 v) {
  return uintBitsToFloat(floatBitsToUint(v) ^ uvec2(u_round_mask));
}
vec2 relativePosition() {
  // Knuth TwoSum of the high words, followed by the two input residuals.
  vec2 sum = rounded(i_origin_hi + a_off_hi);
  vec2 b = rounded(sum - i_origin_hi);
  vec2 a = rounded(sum - b);
  vec2 error = rounded(rounded(i_origin_hi - a) + rounded(a_off_hi - b));
  vec2 low = rounded(i_origin_lo + a_off_lo);
  if (u_copy_stride > 1) {
    float k = float(gl_InstanceID % u_copy_stride);
    vec2 stepHi = vec2(k * 40075016.0, 0.);
    vec2 combined = rounded(sum + stepHi);
    vec2 residual = rounded(sum - rounded(combined - stepHi));
    return rounded(combined + rounded(residual + error + low + vec2(k * 0.68557849, 0.)));
  }
  return rounded(sum + rounded(error + low));
}`;
const vertex = `#version 300 es
precision highp float;
precision highp int;
${TILE_INPUTS_GLSL}
uniform vec2 u_scale;
uniform vec4 u_viewport;
invariant gl_Position;
out vec2 v_px;
out vec2 v_screen;

${DF64_GLSL}
void main() {
  v_px = a_px;
  gl_Position = vec4(relativePosition() * u_scale, 0., 1.);
  v_screen = u_viewport.xy + (.5 * gl_Position.xy + .5) * u_viewport.zw;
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
export const MAX_LEVELS = 16;
// Shared by the scalar and RGBA pools. Needs nothing in scope.
export const PAGED_ADDRESSING_GLSL = `#define MAX_LEVELS ${MAX_LEVELS}
uniform highp usampler2D u_pt;
// x: page side log2, y: atlas cells per layer side log2, z: window side log2 (pages).
uniform ivec3 u_pool_geometry;
uniform int u_levels, u_slots, u_pool_layers;
uniform float u_octave[MAX_LEVELS];
uniform float u_lod_bias;
// >= 0 samples that level only (oracles, previews); -1 walks from the finest level.
uniform int u_fixed_level;
// Per level, finest first:
//   anchor  xy = I_l, the scene anchor's integer texel;  zw = raster size
//   map     xy = phi_l in [0, 1);                        zw = s_l, level texels per reference texel
//   window  xy = the window's block origin in the page table (x < 0: the level has no window)
//           zw = the first page the window addresses
uniform ivec4 u_level_anchor[MAX_LEVELS];
uniform vec4 u_level_map[MAX_LEVELS];
uniform ivec4 u_level_window[MAX_LEVELS];

const uint PT_VALID = 1u << 24;
const int ABSENT = 0, NODATA = 1, PRESENT = 2;

int pageMask() { return (1 << u_pool_geometry.x) - 1; }

// Page table entry of page 'page' of level l: zero outside the window. Windows are
// toroidal, so the range check is what keeps a far page from aliasing a mapped one.
uint pageEntry(int l, ivec2 page) {
  ivec4 w = u_level_window[l];
  int side = 1 << u_pool_geometry.z;
  ivec2 rel = page - w.zw;
  if (w.x < 0 || any(lessThan(rel, ivec2(0))) || any(greaterThanEqual(rel, ivec2(side)))) return 0u;
  return texelFetch(u_pt, w.xy + (page & (side - 1)), 0).r;
}

// Rows [0, ready) of a mapped page have arrived: the frontier only moves down.
bool rowReady(uint e, int localY) {
  return (e & PT_VALID) != 0u && localY < int((e >> 15) & 0x1ffu);
}

// Pool texel of page-local texel 'local' of the entry's slot.
bool poolTexel(uint e, ivec2 local, out ivec3 at) {
  int slot = int(e & 0x7fffu), bits = 2 * u_pool_geometry.y;
  int cell = slot & ((1 << bits) - 1);
  ivec2 c = ivec2(cell & ((1 << u_pool_geometry.y) - 1), cell >> u_pool_geometry.y);
  at = ivec3((c << u_pool_geometry.x) + local, slot >> bits);
  return slot < u_slots && at.z < u_pool_layers;
}

// One-entry memo: the taps of a footprint mostly share a page.
int memoLevel = -1;
ivec2 memoPage = ivec2(0);
uint memoEntry = 0u;
uint entryFor(int l, ivec2 page) {
  if (l != memoLevel || page != memoPage) {
    memoLevel = l;
    memoPage = page;
    memoEntry = pageEntry(l, page);
  }
  return memoEntry;
}

// Level-l coordinate of q relative to the level anchor (texel centres at +.5).
vec2 levelX(int l, vec2 q) { return u_level_map[l].xy + u_level_map[l].zw * q; }

// Keep signed edge coordinates: rasterization can snap a triangle edge across a pixel centre.
ivec2 ownTexel(int l, vec2 q) {
  return u_level_anchor[l].xy + ivec2(floor(levelX(l, q)));
}

bool insideLevel(int l, ivec2 t) {
  return all(greaterThanEqual(t, ivec2(0))) && all(lessThan(t, u_level_anchor[l].zw));
}

// Whether texel t (inside the raster) of level l is resident, and where in the pool.
bool resident(int l, ivec2 t, out ivec3 at) {
  uint e = entryFor(l, t >> u_pool_geometry.x);
  ivec2 local = t & pageMask();
  return rowReady(e, local.y) && poolTexel(e, local, at);
}

// Bracket the screen footprint on the actual per-IFD octave axis. Compute the small
// singular value by det(J)/sigmaMax to retain precision for long, narrow footprints.
int wantedLevel(vec2 dx, vec2 dy, bool filtered, out float blend) {
  blend = 0.;
  if (u_fixed_level >= 0) return u_fixed_level;
  float xx = dot(dx,dx), yy = dot(dy,dy), xy = dot(dx,dy);
  float major = sqrt(.5 * (xx + yy + length(vec2(xx - yy, 2.*xy))));
  float minor = abs(dx.x*dy.y - dx.y*dy.x) / max(major, 1.e-20);
  float lambda = log2(max(max(minor, major/16.), 1.e-20)) + u_lod_bias;
  for (int l = 0; l + 1 < u_levels; ++l) {
    float lo = u_octave[l], hi = u_octave[l+1];
    if (lambda < hi) {
      float t = clamp((lambda-lo)/max(hi-lo, 1.e-8), 0., 1.);
      if (!filtered) return t < .5 ? l : l+1;
      // RFC 2.3: the final quarter of each interval blends into its next level.
      blend = max(4.*t-3., 0.);
      return l;
    }
  }
  return u_levels-1;
}`;

// Both pool formats integrate the same parallelogram. Specialize the accumulator so a
// scalar pass carries one weighted value and an RGBA pass carries three.
export function pagedFilter(rgba) {
  const valueType = rgba ? "vec3" : "float", sumType = rgba ? "vec4" : "vec2";
  const channels = rgba ? "rgb" : "x", weight = rgba ? "a" : "y";
  return `// The filtered value of level l under q, whose screen derivatives are dx, dy (reference
// texels per pixel). 'own' is the fragment's own texel value at that level.
//
// Under magnification that is the bilinear centre sample. Under minification the screen
// pixel's footprint is integrated in strips perpendicular to its major singular axis (see
// footprint() in SCALAR_SAMPLING_GLSL: the same quadrature), blended with the centre sample
// near sigma = 1. The centre and the strip samples share one loop, so the shader holds a
// single copy of bilinear(): the compiled fragment stays small however many taps it takes.
${valueType} footprintAt(int l, vec2 q, vec2 dx, vec2 dy, ${valueType} own) {
  vec2 at = levelX(l, q);
  dx *= u_level_map[l].zw;
  dy *= u_level_map[l].zw;
  float xx = dot(dx,dx), yy = dot(dy,dy), xy = dot(dx,dy);
  // I - J^T J is positive semidefinite exactly when sigma_max <= 1 (magnification).
  vec2 margin = 1. - vec2(xx,yy);
  bool centreOnly = u_max_taps <= 1 || (min(margin.x,margin.y) >= 0. && margin.x*margin.y >= xy*xy);
  if (xx < yy) {
    vec2 tmp = dx; dx = dy; dy = tmp;
  }
  if (xy < 0.) dy = -dy;
  float gap = abs(xx - yy), spread = length(vec2(gap, 2.*xy));
  vec2 axis = vec2(gap + spread, 2.*abs(xy));
  axis = axis.x > 1.e-5*(xx+yy) ? normalize(axis) : vec2(1.,0.);
  float a = axis.x, b = axis.y, span = a+b;
  vec2 major = a*dx + b*dy, minor = -b*dx + a*dy;

  float width = length(minor)/a;
  float sigma = sqrt(.5*(xx+yy+spread)), extent = span*sigma;
  int budget = max(1, u_max_taps - (sigma < 1.15 ? 1 : 0));
  int ny = min(budget, int(clamp(ceil(1.6*width), 1., 4.)));
  bool alternate = ny == 2 && width < 1.2 && extent >= 8.;
  int nx = alternate ? min(16, 2*budget/3) : int(clamp(ceil(2.*extent), 1., float(min(16, budget/ny))));
  float ds = span/float(nx);
  float invB = 1./max(b, 1.e-8);

  // Sample 0 is the centre when it is needed; the strips follow, row y of strip x.
  bool centre = centreOnly || sigma < 1.15;
  ${valueType} centreValue = own;
  ${sumType} total = ${sumType}(0.);
  int x = 0, y = 0;
  for (int k = 0; k <= 64; ++k) {
    vec2 p = at;
    int rows = 1;
    float area = 0.;
    if (!centre) {
      if (x >= nx) break;
      float s = (float(x)+.5)*ds-.5*span;
      float lo = max((a*s-.5)*invB, (-.5-b*s)/a);
      float hi = min((a*s+.5)*invB, ( .5-b*s)/a);
      rows = alternate ? 1 + (x & 1) : ny;
      area = (hi-lo)/float(rows);
      float stepT = area * (alternate ? 1.63299316 : 1.+.32/float(rows*rows));
      float t = .5*(lo+hi) + (float(y)+.5-.5*float(rows))*stepT;
      p = at + s*major + t*minor;
    }
    ${sumType} sum = bilinear(l, p);
    if (centre) {
      centre = false;
      if (sum.${weight} > 0.) centreValue = sum.${channels}/sum.${weight};
      if (centreOnly) return centreValue;
    } else {
      if (sum.${weight} > 0.) total += ${sumType}(sum.${channels}/sum.${weight}, 1.)*area;
      if (++y >= rows) {
        y = 0;
        ++x;
      }
    }
  }
  ${valueType} value = total.${weight} > 0. ? total.${channels}/total.${weight} : own;
  if (sigma < 1.15) value = mix(centreValue, value, clamp((sigma-1.)/.15, 0., 1.));
  return value;
}

int sampleLevels(vec2 q, vec2 dx, vec2 dy, bool filtered,
                 out ${valueType} value, out int selected, out float blend) {
  int first = wantedLevel(dx, dy, filtered, blend);
  ${rgba ? `// The one-tap governor bypasses filtering but retains the continuously planned level.
  filtered = filtered && u_max_taps > 1;
  if (!filtered) blend = 0.;` : ""}
  int end = u_fixed_level >= 0 ? min(first + 1, u_levels) : u_levels;
  selected = -1;
  value = ${valueType}(0.);
  for (int l = first; l < end; ++l) {
    ${rgba ? "vec4" : "uint"} texel;
    int state = texelState(l, ownTexel(l, q), texel);
    if (state == PRESENT) {
      ${valueType} v = ${rgba ? "texel.rgb" : "decode(texel)"};
      if (filtered) v = footprintAt(l, q, dx, dy, v);
      if (selected >= 0) {
        value = mix(value, v, blend);
        return PRESENT;
      }
      selected = l;
      value = v;
      if (l != first) blend = 0.;
      if (blend <= 0.) return PRESENT;
    } else if (selected >= 0) {
      // Only the immediate coarser level can contribute to the blend.
      blend = 0.;
      return PRESENT;
    } else if (state == NODATA) {
      return NODATA;
    }
  }
  return selected >= 0 ? PRESENT : ABSENT;
}`;
}

// Scalar R32UI reconstruction over the pool: renormalised bilinear taps and the anisotropic
// screen-footprint integral, with no gutters and no truncation (a tap resolves whatever page
// holds it). Needs PAGED_ADDRESSING_GLSL, decode() (COLOR_LOOKUP_GLSL) and u_max_taps in scope.
export function pagedScalarSampling(stack) {
  return `uniform highp usampler2DArray u_pool;

${stack ? STACK_TEXEL_STATE : `int texelState(int l, ivec2 t, out uint word) {
  word = 0u;
  if (!insideLevel(l, t)) return NODATA;
  ivec3 at;
  if (!resident(l, t, at)) return ABSENT;
  word = texelFetch(u_pool, at, 0).r;
  return word == 0u ? NODATA : PRESENT;
}`}

// decode(0u) is +inf: a tap is selected, never multiplied by a zero weight.
vec2 tap(int l, ivec2 t, float w) {
  uint word;
  return texelState(l, t, word) == PRESENT ? vec2(decode(word) * w, w) : vec2(0.);
}

// Renormalised bilinear at level coordinate x: (sum value*w, sum w) over the present taps.
vec2 bilinear(int l, vec2 x) {
  vec2 b = floor(x - .5), f = x - .5 - b;
  ivec2 i = u_level_anchor[l].xy + ivec2(b), local = i & pageMask();
  vec4 wt = vec4((1.-f.x)*(1.-f.y), f.x*(1.-f.y), (1.-f.x)*f.y, f.x*f.y);
  ${stack ? "" : `if (all(lessThan(local, ivec2(pageMask()))) && insideLevel(l, i) && insideLevel(l, i + 1)) {
    uint e = entryFor(l, i >> u_pool_geometry.x);
    ivec3 p;
    if (rowReady(e, local.y + 1) && poolTexel(e, local, p)) {
      // Fast path: the 2x2 taps share one page whose two rows have arrived.
      uvec4 w4 = uvec4(texelFetch(u_pool, p, 0).r, texelFetch(u_pool, p + ivec3(1,0,0), 0).r,
                       texelFetch(u_pool, p + ivec3(0,1,0), 0).r, texelFetch(u_pool, p + ivec3(1,1,0), 0).r);
      bvec4 ok = notEqual(w4, uvec4(0u));
      vec4 v = mix(vec4(0.), vec4(decode(w4.x), decode(w4.y), decode(w4.z), decode(w4.w)), ok);
      wt = mix(vec4(0.), wt, ok);
      return vec2(dot(v, wt), wt.x + wt.y + wt.z + wt.w);
    }
  }
  `}
  // Page boundary, raster edge or row frontier: each tap resolves its own page.
  vec2 sum = vec2(0.);
  for (int k = 0; k < 4; ++k) sum += tap(l, i + ivec2(k & 1, k >> 1), wt[k]);
  return sum;
}

float centerValue(int l, vec2 x, float fallback) {
  vec2 sum = bilinear(l, x);
  return sum.y > 0. ? sum.x/sum.y : fallback;
}

${pagedFilter(false)}`;
}
export const PAGED_SAMPLING_GLSL = pagedScalarSampling(false);

// The RGBA8 pool: alpha below one half is nodata. Needs PAGED_ADDRESSING_GLSL in scope.
export const PAGED_RGBA_SAMPLING_GLSL = `uniform highp sampler2DArray u_pool;

int texelState(int l, ivec2 t, out vec4 px) {
  px = vec4(0.);
  if (!insideLevel(l, t)) return NODATA;
  ivec3 at;
  if (!resident(l, t, at)) return ABSENT;
  px = texelFetch(u_pool, at, 0);
  return px.a < .5 ? NODATA : PRESENT;
}

// A ready 2x2 block needs one table lookup. Both address paths then share
// one RGBA fetch site per tap, including at page seams and partial rows.
vec4 bilinear(int l, vec2 x) {
  vec2 b = floor(x-.5), f = x-.5-b;
  ivec2 i = u_level_anchor[l].xy + ivec2(b), local = i & pageMask();
  vec4 wt = vec4((1.-f.x)*(1.-f.y), f.x*(1.-f.y), (1.-f.x)*f.y, f.x*f.y), sum = vec4(0.);
  ivec3 base = ivec3(0);
  bool samePage = false;
  if (all(lessThan(local, ivec2(pageMask()))) && insideLevel(l, i) && insideLevel(l, i+1)) {
    uint e = entryFor(l, i >> u_pool_geometry.x);
    samePage = rowReady(e, local.y+1) && poolTexel(e, local, base);
  }
  for (int k = 0; k < 4; ++k) {
    ivec2 offset = ivec2(k & 1, k >> 1);
    ivec3 at = base + ivec3(offset, 0);
    if (!samePage && (!insideLevel(l, i+offset) || !resident(l, i+offset, at))) continue;
    vec4 px = texelFetch(u_pool, at, 0);
    if (px.a >= .5) sum += vec4(px.rgb, 1.) * wt[k];
  }
  return sum;
}

${pagedFilter(true)}`;

// Shared by the standalone scalar and RGBA passes. Raster coverage comes from the mesh.
const fragmentPosition = `bool fragmentPosition(vec2 pixel, vec2 screen, vec2 dx, vec2 dy, out vec2 q) {
  int l = max(u_fixed_level, 0);
  q = pixel;
  // WebGL2 rasterizes with at least four fractional bits. Vertex snapping can
  // move an edge by at most half a subpixel. Larger discrepancies in v_screen
  // come from interpolation of long, thin triangles.
  vec2 delta = u_viewport.z > 0. ?
      clamp(gl_FragCoord.xy - screen, vec2(-1./32.), vec2(1./32.)) : vec2(0.);
  ivec2 own = ownTexel(l, q);
  if (insideLevel(l, ownTexel(l, q + dx * delta.x + dy * delta.y)) && insideLevel(l, own)) return true;

  // At extreme magnification several display pixels fit within interpolation
  // roundoff at a mesh corner. Let the rasterized edge own the fragment when
  // its footprint and its distance outside the raster both fit that roundoff.
  vec2 scale = u_level_map[l].zw;
  vec2 span = vec2(u_level_anchor[l].zw);
  vec2 tolerance = min(vec2(1./1024.), 8. * 1.1920929e-7 * span);
  if (any(greaterThanEqual((abs(dx) + abs(dy)) * scale, tolerance))) return false;
  vec2 lo = vec2(-u_level_anchor[l].xy), hi = vec2(u_level_anchor[l].zw - u_level_anchor[l].xy);
  vec2 at = levelX(l, q);
  if (any(lessThan(at, lo - tolerance)) || any(greaterThan(at, hi + tolerance))) return false;
  q += (clamp(at, lo + .5, hi - .5) - at) / scale;
  return true;
}`;

// Shared fragment body. Keep the continuous lookup visible to native_aniso's probe.
export const SCALAR_STYLE_GLSL = `if (u_discrete) {
    float r = floor(value + 0.5);
    if (r < 0. || r > 255.) discard;
    vec4 c = lutColor(int(r));
    if (c.a <= 0.) discard;
    color = vec4(mix(u_bg, c.rgb, c.a), 1.);
  } else {
    vec4 c = lutColor(rampIndex(value));
    if (c.a <= 0.) discard;
    color = vec4(mix(u_bg,c.rgb,c.a),1.);
  }`;

// Paged data passes of the standalone renderer: one fragment resolves the fine level, its
// row frontier and the root fallback, so the scene is one draw and each pixel one write.
const pagedData = (stack) => `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
precision highp usampler2DArray;
in vec2 v_px;
in vec2 v_screen;
uniform vec4 u_viewport;
uniform sampler2D u_lut;
uniform vec2 u_ramp;
uniform vec3 u_bg;
uniform int u_max_taps;
uniform bool u_bilinear, u_discrete;
uniform int u_output_mode; // 0 display, 1 nearest stats, 2 filtered Overview
out vec4 color;
${COLOR_LOOKUP_GLSL}
${PAGED_ADDRESSING_GLSL}
${pagedScalarSampling(stack)}
${fragmentPosition}
vec4 packedFloat(uint bits) {
  return vec4((uvec4(bits) >> uvec4(0,8,16,24)) & 255u) / 255.;
}
void main() {
  // Derivatives must be evaluated before the non-uniform level walk.
  vec2 dx = dFdx(v_px), dy = dFdy(v_px);
  int l;
  float value, blend;
  vec2 q;
  if (!fragmentPosition(v_px, v_screen, dx, dy, q)) discard;
  // A grid point samples the finest resident texel, before stretch or filtering.
  // Preserve footprint precedence even for nodata. White (NaN) is outside all scenes.
  bool sampleGrid = u_output_mode == 1;
  if (sampleGrid) { dx = vec2(0.); dy = vec2(0.); }
  int state = sampleLevels(q, dx, dy, !sampleGrid && u_bilinear && !u_discrete, value, l, blend);
  if (sampleGrid) {
    uint bits = state == PRESENT && !isnan(value) && !isinf(value) ? floatBitsToUint(value) : 0x7f800000u;
    color = packedFloat(bits);
    return;
  }
  // Nothing resident under this fragment: the cleared background stays.
  if (state != PRESENT) discard;
  if (isnan(value) || isinf(value)) discard;
  ${SCALAR_STYLE_GLSL}
  // Only visible values may claim stencil, including when a LUT has holes.
  if (u_output_mode == 2) color = packedFloat(floatBitsToUint(value));
}`;
const pagedRgbaData = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
precision highp sampler2DArray;
in vec2 v_px;
in vec2 v_screen;
uniform vec4 u_viewport;
uniform vec3 u_bg;
uniform bool u_bilinear, u_discrete;
uniform int u_max_taps;
out vec4 color;
${PAGED_ADDRESSING_GLSL}
${PAGED_RGBA_SAMPLING_GLSL}
${fragmentPosition}
void main() {
  vec2 dx = dFdx(v_px), dy = dFdy(v_px);
  int l;
  float blend;
  vec3 rgb;
  vec2 q;
  if (!fragmentPosition(v_px, v_screen, dx, dy, q)) discard;
  int state = sampleLevels(q, dx, dy, u_bilinear && !u_discrete, rgb, l, blend);
  if (state != PRESENT) discard;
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

// Full-screen triangle that presents the pan cache ring (see ./pan_cache.js).
export const PAN_COPY_VS = `#version 300 es
void main() {
  gl_Position = vec4(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1., 0., 1.);
}`;
export const PAN_COPY_FS = `#version 300 es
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

// Tile vertex, scalar (R32UI) data and RGBA8 data passes, under their module names.

export const PAGED_SCALAR_FS = pagedData(false);
export const PAGED_STACK_FS = pagedData(true);
export { vertex as TILE_VS, pagedRgbaData as PAGED_RGBA_FS };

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
  return programUniforms(gl, p);
}

export function programUniforms(gl, p) {
  const pass = { p };
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    const name = gl.getActiveUniform(p, i).name;
    // An array uniform is listed as `name[0]`: the location of the whole array.
    pass[name] = pass[name.replace(/\[0\]$/, "")] = gl.getUniformLocation(p, name);
  }
  return pass;
}

export function expressionBinding(gl) {
  return Math.min(gl.getParameter(gl.MAX_UNIFORM_BUFFER_BINDINGS) - 2, 22);
}

// Run with probe's known 1x1 RGBA attachment and viewport. Verify all sampler
// classes and dynamic std140 access before negotiating the raw wire protocol.
function verifyRawInputs(gl) {
  if (!gl.getIndexedParameter || gl.getParameter(gl.MAX_UNIFORM_BLOCK_SIZE) < EXPR_BLOCK_BYTES ||
      gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS) < 15) return false;
  const buf = gl.getParameter(gl.UNIFORM_BUFFER_BINDING), point = expressionBinding(gl);
  const indexed = gl.getIndexedParameter(gl.UNIFORM_BUFFER_BINDING, point);
  const offset = gl.getIndexedParameter(gl.UNIFORM_BUFFER_START, point);
  const size = gl.getIndexedParameter(gl.UNIFORM_BUFFER_SIZE, point);
  const alignment = gl.getParameter(gl.UNPACK_ALIGNMENT);
  const arrays = [], textures = [];
  let ubo, pass;
  const specs = [["R8UI","UNSIGNED_BYTE",Uint8Array,1], ["R16UI","UNSIGNED_SHORT",Uint16Array,2],
    ["R16I","SHORT",Int16Array,-3], ["R32F","FLOAT",Float32Array,4], ["R32UI","UNSIGNED_INT",Uint32Array,5]];
  try {
    pass = program(gl, `#version 300 es
precision highp float; precision highp int;
layout(std140) uniform Probe { uvec4 v[2]; };
uniform int i;
${specs.map(([f],j)=>`uniform highp ${f==="R16I"?"i":f==="R32F"?"":"u"}sampler2DArray s${j};`).join("\n")}
out vec4 color;
void main(){ int sum=int(v[i].x)+${specs.map((_,j)=>`int(texelFetch(s${j},ivec3(0),0).r)`).join("+")};
uint maximum=v[i].y, negativeZero=v[i].z;
float overflow=uintBitsToFloat(maximum)*2.;
bool exact=floatBitsToUint(overflow)==0x7f800000u
  && floatBitsToUint(uintBitsToFloat(negativeZero))==0x80000000u
  && floatBitsToUint(abs(uintBitsToFloat(negativeZero)))==0u;
color=vec4(float(sum)/255.,float(exact),0.,1.); }`, `#version 300 es
void main(){gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);}`);
    gl.useProgram(pass.p);
    ubo = gl.createBuffer();
    gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
    gl.bufferData(gl.UNIFORM_BUFFER, new Uint32Array([0,0,0,0,100,0x7f7fffff,0x80000000,0]), gl.STATIC_DRAW);
    gl.uniformBlockBinding(pass.p, gl.getUniformBlockIndex(pass.p,"Probe"),point);
    gl.bindBufferBase(gl.UNIFORM_BUFFER,point,ubo);
    gl.uniform1i(pass.i,1);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
    for(const [j,[f,type,T,value]] of specs.entries()) {
      gl.activeTexture(gl.TEXTURE0+j);
      arrays.push(gl.getParameter(gl.TEXTURE_BINDING_2D_ARRAY));
      const tex=gl.createTexture();
      textures.push(tex);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY,tex);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY,1,gl[f],1,1,1);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY,0,0,0,0,1,1,1,f==="R32F"?gl.RED:gl.RED_INTEGER,gl[type],new T([value]));
      gl.uniform1i(pass["s"+j],j);
    }
    gl.drawArrays(gl.TRIANGLES,0,3);
    const px=new Uint8Array(4);
    gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,px);
    return px[0]===109 && px[1]===255 && gl.getError()===gl.NO_ERROR;
  } finally {
    gl.pixelStorei(gl.UNPACK_ALIGNMENT,alignment);
    if(indexed && size) gl.bindBufferRange(gl.UNIFORM_BUFFER,point,indexed,offset,size);
    else gl.bindBufferBase(gl.UNIFORM_BUFFER,point,indexed);
    gl.bindBuffer(gl.UNIFORM_BUFFER,buf);
    arrays.forEach((tex,j)=>{ gl.activeTexture(gl.TEXTURE0+j); gl.bindTexture(gl.TEXTURE_2D_ARRAY,tex); });
    for(const tex of textures) gl.deleteTexture(tex);
    if(ubo) gl.deleteBuffer(ubo);
    if(pass) gl.deleteProgram(pass.p);
  }
}

// Exercise the production decode and palette lookup. The least significant mantissa bit
// of -(65536 + 2^-7) selects LUT entry 97. A zeroed fetch, a mediump conversion
// or a missing XOR produces a different pixel.
export function probe(gl, ledger, { paged = false } = {}) {
  const maxTextureSize = gl.getParameter?.(gl.MAX_TEXTURE_SIZE);
  // `pagedNative`: the page pool of Manifest v4 works here (`pagedReason` when it does not).
  // Verified only for a host that asks (`paged`), so every other host runs the probe it
  // always ran. It is optional: a context without it falls back without setting `reason`.
  const caps = { maxTextureSize, tested: false, reason: null, pagedNative: false, pagedReason: null };
  // Lightweight geometry/retention test doubles have no numeric GL limits.
  if (!Number.isFinite(maxTextureSize) && typeof gl.MAX_TEXTURE_SIZE !== "number") return caps;
  caps.maxArrayTextureLayers = gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS);
  caps.max3dTextureSize = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE);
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
      // OpenGL ES 3.00 §4.5.2 defines a 24-bit floor for HIGH_INT (rangeMin/rangeMax >= 24),
      // which Firefox/Gecko reports verbatim on desktop GL. Actual 32-bit uint/bit-cast
      // exactness is verified directly below by verifyDf64Guard (vertex) and the R32UI XOR
      // decode readback probe (fragment).
      if (!(fp?.precision >= 23 && fp.rangeMin >= 126 && fp.rangeMax >= 127 && ip?.rangeMin >= 24 && ip.rangeMax >= 24)) {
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
    if (paged) {
      try {
        verifyPagedAddressing(gl, caps, ledger);
        caps.pagedNative = true;
        caps.stackLimit = 0;
        if (gl.MAX_FRAGMENT_UNIFORM_VECTORS !== undefined && gl.getParameter(gl.MAX_FRAGMENT_UNIFORM_VECTORS) >= 128) {
          try {
            const pass = program(gl, PAGED_STACK_FS);
            gl.deleteProgram(pass.p);
            caps.stackLimit = STACK_LIMIT;
          } catch { /* Use the engine reduction sink. */ }
        }
        try { caps.gpuExpr = verifyRawInputs(gl); }
        catch { caps.gpuExpr = false; }
      } catch (error) {
        caps.pagedReason = error.message;
      }
    }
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

// Exercise the production page-table lookup and atlas addressing on a forced a = 1 atlas:
// the only non-zero pool texel sits in layer 1, cell (1, 1), so a wrong cell origin, layer
// or page-table decode reads nodata. Runs inside probe(): its framebuffer, viewport and
// LUT (unit 1) are in place. -65536 selects LUT entry 194 under the probe's ramp.
function verifyPagedAddressing(gl, caps, ledger) {
  if (!(caps.maxArrayTextureLayers >= 256)) throw Error("MAX_ARRAY_TEXTURE_LAYERS below 256");
  const get = key => gl.getParameter(key);
  gl.activeTexture(gl.TEXTURE0);
  const array = get(gl.TEXTURE_BINDING_2D_ARRAY);
  gl.activeTexture(gl.TEXTURE2);
  const table2 = get(gl.TEXTURE_BINDING_2D);
  let shader, pool, table, poolBytes = 0;
  try {
    shader = program(gl, `#version 300 es
      precision highp float;
      precision highp int;
      precision highp sampler2D;
      precision highp usampler2D;
      precision highp usampler2DArray;
      uniform sampler2D u_lut;
      uniform vec2 u_ramp;
      uniform int u_max_taps;
      out vec4 color;
      ${COLOR_LOOKUP_GLSL}
      ${PAGED_ADDRESSING_GLSL}
      ${PAGED_SAMPLING_GLSL}
      void main() {
        int level;
        float value, blend;
        // At matched resolution the finest level is wanted but has no window.
        int state = sampleLevels(vec2(1.5, .5), vec2(1., 0.), vec2(0., 1.), false, value, level, blend);
        color = state == PRESENT && level == 1 ? lutColor(rampIndex(value)) : vec4(0.);
      }`, PAN_COPY_VS);
    const expected = new Uint8Array([201, 83, 19, 255]);
    gl.activeTexture(gl.TEXTURE1);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 194, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, expected);
    // Two layers of 2 x 2 pages of 2 x 2 texels: slot 7 is layer 1, cell (1, 1).
    pool = gl.createTexture();
    if (!pool) throw Error("Cannot allocate the probe page pool");
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, pool);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.R32UI, 4, 4, 2);
    poolBytes = 4 * 4 * 2 * 4;
    ledger?.account(poolBytes);
    // Page (1, 0) of the level, page-local texel (1, 0).
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 3, 2, 1, 1, 1, 1, gl.RED_INTEGER, gl.UNSIGNED_INT,
      new Uint32Array([0xc7800000 ^ 0x7f800000]));
    gl.activeTexture(gl.TEXTURE2);
    table = createTexture(gl, gl.R32UI, 2, 2);
    ledger?.account(16);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 1, 0, 1, 1, gl.RED_INTEGER, gl.UNSIGNED_INT,
      new Uint32Array([7 | 1 << 15 | 1 << 24]));
    gl.useProgram(shader.p);
    gl.uniform1i(shader.u_pool, 0);
    gl.uniform1i(shader.u_lut, 1);
    gl.uniform1i(shader.u_pt, 2);
    gl.uniform2f(shader.u_ramp, -65536.015625, 12416);
    gl.uniform3i(shader.u_pool_geometry, 1, 1, 1);
    gl.uniform1i(shader.u_slots, 8);
    gl.uniform1i(shader.u_pool_layers, 2);
    gl.uniform1i(shader.u_fixed_level, -1);
    gl.uniform1i(shader.u_levels, 2);
    gl.uniform1fv(shader.u_octave, new Float32Array([0, 1]));
    // Unmapped fine -> atlas-backed overview. Its anchor, phase and half scale
    // turn q = (1.5, .5) into texel (3, 0), the one nonzero word in the pool.
    gl.uniform4iv(shader.u_level_anchor, new Int32Array([5, 0, 8, 4, 2, 0, 4, 2]));
    gl.uniform4fv(shader.u_level_map, new Float32Array([0, 0, 1, 1, .5, 0, .5, .5]));
    gl.uniform4iv(shader.u_level_window, new Int32Array([-1, 0, 0, 0, 0, 0, 0, 0]));
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const pixel = new Uint8Array(4);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    const error = gl.getError();
    if (error !== gl.NO_ERROR || !expected.every((v, i) => pixel[i] === v)) {
      throw Error("TEXTURE_2D_ARRAY page lookup readback failed (GL " + error + ", RGBA " + pixel + ")");
    }
  } finally {
    if (shader) gl.deleteProgram(shader.p);
    if (pool) { gl.deleteTexture(pool); ledger?.account(-poolBytes); }
    if (table) { gl.deleteTexture(table); ledger?.account(-16); }
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, table2);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, array);
  }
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
    checkedAllocation(gl, { operation: "texStorage2D", label: `a ${width}x${height} texture`, format: internalFormat, width, height, bytes: width * height * 4 },
      () => gl.texStorage2D(gl.TEXTURE_2D, 1, internalFormat, width, height));
    return t;
  } catch (error) {
    gl.deleteTexture(t);
    throw error;
  }
}

// (Re)allocate the store of the buffer bound to `target`: `data` is its contents or its byte size.
export function bufferStore(gl, target, data, usage = gl.STATIC_DRAW) {
  const bytes = data.byteLength ?? data;
  checkedAllocation(gl, { operation: "bufferData", label: `a ${bytes} B buffer`, format: String(target), bytes }, () => gl.bufferData(target, data, usage));
}

// Probe the freshly linked overlay program before its first draw, through the path
// every tile draw takes: the origin arrives as a per-instance attribute (divisor 1) of
// an instanced draw. X cancels the high words exactly. Y needs TwoSum's lost half-ULP
// to round up by one ULP.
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
    // One vertex [off_hi, off_lo], then one instance [origin_hi, origin_lo].
    const words = new Float32Array([500000, 2 ** -24, 1 / 256, 0, -500000, 1, 1 / 128, 2 ** -25]);
    gl.bufferData(gl.ARRAY_BUFFER, words, gl.STATIC_DRAW);
    inputBytes = words.byteLength;
    ledger?.account(inputBytes);
    [A_OFF_HI, A_OFF_LO, I_ORIGIN_HI, I_ORIGIN_LO].forEach((location, i) => {
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, 2, gl.FLOAT, false, 0, 8 * i);
    });
    // The divisors live in the probe's own vertex array and die with it.
    gl.vertexAttribDivisor(I_ORIGIN_HI, 1);
    gl.vertexAttribDivisor(I_ORIGIN_LO, 1);
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, probeTf);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, result);
    gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER, 16, gl.STREAM_READ);
    resultBytes = 16;
    ledger?.account(resultBytes);
    gl.useProgram(pass.p);
    gl.uniform2f(pass.u_scale, 1, 1);
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.beginTransformFeedback(gl.POINTS);
    try {
      gl.drawArraysInstanced(gl.POINTS, 0, 1, 1);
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

// Rastergeist × MapLibre GL JS — a `CustomLayerInterface` that draws Rastergeist's
// native-TIFF-tile curved meshes directly inside MapLibre's own WebGL2 context.
//
// Architecture
//   worker (host/worker.js, relay mode)          main thread (this module)
//   ───────────────────────────────────          ─────────────────────────
//   WASM planner + HTTP 206 range streaming      RastergeistLayer.render(gl, …)
//   push decoders → R32UI / RGBA8 strips    ──▶  FIFO of cache ops, drained under a
//   NativeRenderer mirror on an inert GL         per-frame byte/ms upload budget into
//   (budget decisions, residency, lookups)       the same NativeRenderer code on `gl`
//                                           ◀──  acks (backpressure), resyncs (epochs)
//
// Every GL state the layer touches is snapshotted and restored (GLStateGuard), the
// layer never spins requestAnimationFrame (repaints are requested only for queued
// uploads, arriving tiles or style changes) and positions stay df64-exact: tile
// origins are made camera-relative in doubles on the CPU before MapLibre's
// projection matrix sees them, so z18–z22 scenes do not jitter.
//
// Zero runtime dependencies. MapLibre GL JS v4 (`render(gl, matrix)`) and v5
// (`render(gl, { defaultProjectionData: { mainMatrix } })`) are both supported.

import {
  COLOR_LOOKUP_GLSL, DF64_GLSL, GpuLedger, MESH_OVERLAY_FS, NativeRenderer, SCALAR_SAMPLING_GLSL,
  createTexture, program as linkPass,
} from "../host/gl_native.js";
import {
  ORIGIN_SHIFT, RAMP, compileFormula, isDiscreteRamp, lonLatTo3857, mercator3857ToLonLat, normalizeRamp,
  normalizeResample, parseSourceUrls, splitChannelFormulas,
} from "../rastergeist.js";

// ---------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------

/** EPSG:3857 half-extent in meters (π · 6378137). */
export const CAP = ORIGIN_SHIFT;
/** EPSG:3857 world width in meters. */
export const WORLD = 2 * CAP;
const EARTH_RADIUS = 6378137;
const MAX_LAT = 85.0511287798066;
/** Colormap names accepted by `setColormap()` (plus custom LUTs / color lists). */
export const COLORMAPS = Object.freeze(Object.keys(RAMP));
/** Default per-frame GPU upload budget. */
export const DEFAULT_UPLOAD_BUDGET = Object.freeze({ bytes: 4 * 1024 * 1024, ms: 4 });
/** Default hillshade parameters. */
export const DEFAULT_HILLSHADE = Object.freeze({ enabled: false, azimuth: 315, altitude: 45, strength: 0.65, exaggeration: 1 });
const TEXTURE_UNITS = [0, 1];
const TELEMETRY_INTERVAL_MS = 250;

// ---------------------------------------------------------------------------------------------
// WebGL2 state hygiene
// ---------------------------------------------------------------------------------------------

// Pixel-store parameters the uploads depend on, with the values the strip/LUT uploads need.
const UNPACK_DEFAULTS = [
  ["UNPACK_ALIGNMENT", 4],
  ["UNPACK_ROW_LENGTH", 0],
  ["UNPACK_SKIP_PIXELS", 0],
  ["UNPACK_SKIP_ROWS", 0],
  ["UNPACK_IMAGE_HEIGHT", 0],
  ["UNPACK_SKIP_IMAGES", 0],
  ["UNPACK_FLIP_Y_WEBGL", false],
  ["UNPACK_PREMULTIPLY_ALPHA_WEBGL", false],
];
// Capabilities the layer may switch. BLEND is enabled for the draw; the rest are disabled.
const CAPABILITIES = ["BLEND", "DEPTH_TEST", "CULL_FACE", "SCISSOR_TEST", "STENCIL_TEST", "RASTERIZER_DISCARD",
  "SAMPLE_ALPHA_TO_COVERAGE", "POLYGON_OFFSET_FILL"];
const BLEND_PARAMS = ["BLEND_SRC_RGB", "BLEND_DST_RGB", "BLEND_SRC_ALPHA", "BLEND_DST_ALPHA",
  "BLEND_EQUATION_RGB", "BLEND_EQUATION_ALPHA"];

const sameValue = (a, b) => {
  if (a === b) return true;
  if (a && b && typeof a === "object" && typeof b === "object" && "length" in a && "length" in b) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }
  return false;
};

/**
 * Snapshot / restore of every WebGL2 state the layer can touch. `full` adds the
 * framebuffer, transform-feedback and viewport state touched by the one-time GLSL
 * self-test in `onAdd`. Texture and sampler bindings are tracked per unit.
 */
export class GLStateGuard {
  constructor(gl, { units = TEXTURE_UNITS } = {}) {
    this.gl = gl;
    this.units = units;
    this.saved = null;
    this.depth = 0;
    this.checks = 0;
    this.leaks = 0;
    this.lastLeak = null;
  }

  static snapshot(gl, units = TEXTURE_UNITS, full = false) {
    const get = (name) => gl.getParameter(gl[name]);
    const s = {
      program: get("CURRENT_PROGRAM"),
      vao: get("VERTEX_ARRAY_BINDING"),
      arrayBuffer: get("ARRAY_BUFFER_BINDING"),
      elementBuffer: get("ELEMENT_ARRAY_BUFFER_BINDING"),
      unpackBuffer: get("PIXEL_UNPACK_BUFFER_BINDING"),
      activeTexture: get("ACTIVE_TEXTURE"),
      textures: [],
      samplers: [],
      pixelStore: UNPACK_DEFAULTS.map(([name]) => get(name)),
      caps: CAPABILITIES.map((name) => gl.isEnabled(gl[name])),
      blend: BLEND_PARAMS.map(get),
      depthMask: get("DEPTH_WRITEMASK"),
      colorMask: Array.from(get("COLOR_WRITEMASK") ?? []),
      full,
    };
    for (const unit of units) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      s.textures.push(get("TEXTURE_BINDING_2D"));
      s.samplers.push(get("SAMPLER_BINDING"));
    }
    gl.activeTexture(s.activeTexture);
    if (full) {
      s.drawFramebuffer = get("DRAW_FRAMEBUFFER_BINDING");
      s.readFramebuffer = get("READ_FRAMEBUFFER_BINDING");
      s.transformFeedback = get("TRANSFORM_FEEDBACK_BINDING");
      s.transformFeedbackBuffer = get("TRANSFORM_FEEDBACK_BUFFER_BINDING");
      s.viewport = Array.from(get("VIEWPORT") ?? []);
      s.clearColor = Array.from(get("COLOR_CLEAR_VALUE") ?? []);
    }
    return s;
  }

  static apply(gl, s, units = TEXTURE_UNITS) {
    // The element binding belongs to the VAO: rebind the VAO first.
    gl.bindVertexArray(s.vao);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, s.elementBuffer);
    gl.bindBuffer(gl.ARRAY_BUFFER, s.arrayBuffer);
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, s.unpackBuffer);
    gl.useProgram(s.program);
    units.forEach((unit, i) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, s.textures[i]);
      gl.bindSampler(unit, s.samplers[i]);
    });
    gl.activeTexture(s.activeTexture);
    UNPACK_DEFAULTS.forEach(([name], i) => gl.pixelStorei(gl[name], s.pixelStore[i]));
    CAPABILITIES.forEach((name, i) => (s.caps[i] ? gl.enable(gl[name]) : gl.disable(gl[name])));
    gl.blendFuncSeparate(s.blend[0], s.blend[1], s.blend[2], s.blend[3]);
    gl.blendEquationSeparate(s.blend[4], s.blend[5]);
    gl.depthMask(s.depthMask);
    if (s.colorMask.length === 4) gl.colorMask(s.colorMask[0], s.colorMask[1], s.colorMask[2], s.colorMask[3]);
    if (s.full) {
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, s.drawFramebuffer);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, s.readFramebuffer);
      gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, s.transformFeedback);
      gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, s.transformFeedbackBuffer);
      if (s.viewport.length === 4) gl.viewport(s.viewport[0], s.viewport[1], s.viewport[2], s.viewport[3]);
      if (s.clearColor.length === 4) gl.clearColor(s.clearColor[0], s.clearColor[1], s.clearColor[2], s.clearColor[3]);
    }
  }

  /** Keys whose current value differs from snapshot `s` (empty = no leak). */
  static diff(gl, s, units = TEXTURE_UNITS) {
    const now = GLStateGuard.snapshot(gl, units, s.full);
    const out = [];
    for (const key of Object.keys(s)) {
      const a = s[key], b = now[key];
      if (Array.isArray(a) && a.length && typeof a[0] !== "number" && typeof a[0] !== "boolean") {
        a.forEach((v, i) => { if (!sameValue(v, b[i])) out.push(`${key}[${i}]`); });
      } else if (Array.isArray(a) && (key === "pixelStore" || key === "caps" || key === "blend")) {
        const names = key === "pixelStore" ? UNPACK_DEFAULTS.map(([n]) => n) : key === "caps" ? CAPABILITIES : BLEND_PARAMS;
        a.forEach((v, i) => { if (!sameValue(v, b[i])) out.push(names[i]); });
      } else if (!sameValue(a, b)) {
        out.push(key);
      }
    }
    return out;
  }

  /** Snapshot now. Nested saves are counted; only the outermost one restores. */
  save(full = false) {
    if (this.depth++ === 0) this.saved = GLStateGuard.snapshot(this.gl, this.units, full);
  }

  /** Restore the outermost snapshot; with `verify`, re-read and count any leaked state. */
  restore(verify = false) {
    if (--this.depth > 0 || !this.saved) return [];
    const s = this.saved;
    this.saved = null;
    if (this.gl.isContextLost?.()) return [];
    GLStateGuard.apply(this.gl, s, this.units);
    if (!verify) return [];
    this.checks++;
    const leaked = GLStateGuard.diff(this.gl, s, this.units);
    if (leaked.length) {
      this.leaks += leaked.length;
      this.lastLeak = leaked;
    }
    return leaked;
  }

  /** Run `fn` between save() and restore(); restores even when `fn` throws. */
  run(fn, { full = false, verify = false } = {}) {
    this.save(full);
    try {
      return fn();
    } finally {
      this.restore(verify);
    }
  }

  /** Default pixel-store state for typed-array uploads (MapLibre may leave FLIP_Y/PREMULTIPLY/ALIGNMENT set). */
  prepareUploads() {
    const gl = this.gl;
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    for (const [name, value] of UNPACK_DEFAULTS) gl.pixelStorei(gl[name], value);
  }

  /** The draw state: premultiplied "over", no depth/stencil/scissor/cull, all channels written. */
  prepareDraw() {
    const gl = this.gl;
    for (const name of CAPABILITIES) if (name !== "BLEND") gl.disable(gl[name]);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.blendEquationSeparate(gl.FUNC_ADD, gl.FUNC_ADD);
    gl.depthMask(false);
    gl.colorMask(true, true, true, true);
    for (const unit of this.units) gl.bindSampler(unit, null);
  }
}

// ---------------------------------------------------------------------------------------------
// Projection math (MapLibre Mercator [0,1] Y-down  ⇄  EPSG:3857 meters Y-up), all in doubles
// ---------------------------------------------------------------------------------------------

const isMatrix = (m) => m != null && typeof m === "object" && typeof m.length === "number" && m.length === 16;

/**
 * Normalize MapLibre's `render()` second argument to a float64 Mercator-[0,1]→clip matrix.
 * v4 passes the matrix itself; v5 passes `{ defaultProjectionData: { mainMatrix } }`.
 * `modelViewProjectionMatrix` (world pixels → clip) is rescaled by `worldSize` when it is
 * the only matrix provided. Returns `{ matrix, projection }` or null.
 */
export function extractMatrix(arg, worldSize = NaN) {
  if (isMatrix(arg)) return { matrix: Float64Array.from(arg), projection: "mercator", version: 4 };
  if (!arg || typeof arg !== "object") return null;
  const data = arg.defaultProjectionData;
  if (data && isMatrix(data.mainMatrix)) {
    // On the globe, mainMatrix projects onto the sphere and fallbackMatrix holds the Mercator one.
    const globe = isMatrix(data.fallbackMatrix) && data.fallbackMatrix !== data.mainMatrix &&
      !sameValue(data.fallbackMatrix, data.mainMatrix);
    return { matrix: Float64Array.from(data.mainMatrix), projection: globe ? "globe" : "mercator", version: 5 };
  }
  if (isMatrix(arg.modelViewProjectionMatrix) && worldSize > 0) {
    const m = Float64Array.from(arg.modelViewProjectionMatrix);
    for (let i = 0; i < 12; i++) m[i] *= worldSize; // MapLibre's mercatorMatrix: scale(worldSize³)
    return { matrix: m, projection: "mercator", version: 5 };
  }
  if (isMatrix(arg.matrix)) return { matrix: Float64Array.from(arg.matrix), projection: "mercator", version: 4 };
  return null;
}

/** EPSG:3857 meters → MapLibre Mercator units ([0,1], Y down). */
export function toMercatorUnits(x, y) {
  return [(x + CAP) / WORLD, (CAP - y) / WORLD];
}

/** MapLibre Mercator units → EPSG:3857 meters. */
export function fromMercatorUnits(mx, my) {
  return [mx * WORLD - CAP, CAP - my * WORLD];
}

/** Column-major 4×4 × [x, y, z, w]. */
export function transform4(m, x, y, z = 0, w = 1) {
  return [
    m[0] * x + m[4] * y + m[8] * z + m[12] * w,
    m[1] * x + m[5] * y + m[9] * z + m[13] * w,
    m[2] * x + m[6] * y + m[10] * z + m[14] * w,
    m[3] * x + m[7] * y + m[11] * z + m[15] * w,
  ];
}

/** Column-major 4×4 inverse in doubles (null when singular). */
export function invert4(m) {
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det || !Number.isFinite(det)) return null;
  const d = 1 / det;
  return new Float64Array([
    (a11 * b11 - a12 * b10 + a13 * b09) * d, (a02 * b10 - a01 * b11 - a03 * b09) * d,
    (a31 * b05 - a32 * b04 + a33 * b03) * d, (a22 * b04 - a21 * b05 - a23 * b03) * d,
    (a12 * b08 - a10 * b11 - a13 * b07) * d, (a00 * b11 - a02 * b08 + a03 * b07) * d,
    (a32 * b02 - a30 * b05 - a33 * b01) * d, (a20 * b05 - a22 * b02 + a23 * b01) * d,
    (a10 * b10 - a11 * b08 + a13 * b06) * d, (a01 * b08 - a00 * b10 - a03 * b06) * d,
    (a30 * b04 - a31 * b02 + a33 * b00) * d, (a21 * b02 - a20 * b04 - a23 * b00) * d,
    (a11 * b07 - a10 * b09 - a12 * b06) * d, (a00 * b09 - a01 * b07 + a02 * b06) * d,
    (a31 * b01 - a30 * b03 - a32 * b00) * d, (a20 * b03 - a21 * b01 + a22 * b00) * d,
  ]);
}

/**
 * Ground point (EPSG:3857 meters) under the screen center: solves clip.x = clip.y = 0 on
 * the z = 0 plane. Exact under pitch and bearing; null when the view is degenerate.
 */
export function cameraCenter3857(m) {
  const det = m[0] * m[5] - m[4] * m[1];
  if (!det || !Number.isFinite(det)) return null;
  const mx = (-m[12] * m[5] + m[4] * m[13]) / det;
  const my = (-m[0] * m[13] + m[1] * m[12]) / det;
  return fromMercatorUnits(mx, my);
}

/**
 * Matrix taking camera-relative EPSG:3857 meters (x east, y north, relative to `center`)
 * to clip space: M · T(center in Mercator units) · S(1/WORLD, −1/WORLD). Composed in
 * doubles; only the small relative offsets ever reach float32.
 */
export function relativeMatrix(m, center) {
  const [cmx, cmy] = toMercatorUnits(center[0], center[1]);
  const u = new Float64Array(16);
  for (let r = 0; r < 4; r++) {
    u[r] = m[r] / WORLD;
    u[4 + r] = -m[4 + r] / WORLD;
    u[8 + r] = m[8 + r];
    u[12 + r] = m[r] * cmx + m[4 + r] * cmy + m[12 + r];
  }
  return u;
}

/** df64 split: `hi = fround(v)`, `lo = fround(v − hi)`, hi + lo ≈ v to ~2⁻⁴⁸ relative. */
export function splitDf64(v) {
  const hi = Math.fround(v);
  return [hi, Math.fround(v - hi)];
}

/**
 * Float32 emulation of the layer's vertex shader for one coordinate pair: Knuth TwoSum
 * of the camera-relative origin and vertex offset words, then `u_matrix · vec4(p, 0, 1)`
 * with every product and sum rounded to binary32. Used by the precision tests.
 */
export function emulateVertexF32(u32, originHi, originLo, offHi, offLo) {
  const f = Math.fround;
  const p = [0, 1].map((i) => {
    const sum = f(originHi[i] + offHi[i]);
    const b = f(sum - originHi[i]);
    const a = f(sum - b);
    const error = f(f(originHi[i] - a) + f(offHi[i] - b));
    const low = f(originLo[i] + offLo[i]);
    return f(sum + f(error + low));
  });
  const out = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) out[r] = f(f(f(u32[r] * p[0]) + f(u32[4 + r] * p[1])) + u32[12 + r]);
  return out;
}

function unprojectGround(inv, nx, ny) {
  const near = transform4(inv, nx, ny, -1, 1), far = transform4(inv, nx, ny, 1, 1);
  const n = [near[0] / near[3], near[1] / near[3], near[2] / near[3]];
  const f = [far[0] / far[3], far[1] / far[3], far[2] / far[3]];
  if (![...n, ...f].every(Number.isFinite)) return null;
  const dz = n[2] - f[2];
  const t = dz ? n[2] / dz : Infinity;
  if (t >= 0 && t <= 1) return { mx: n[0] + t * (f[0] - n[0]), my: n[1] + t * (f[1] - n[1]), ground: true };
  // Above the horizon: the far plane bounds what MapLibre can show.
  return { mx: f[0], my: f[1], ground: false };
}

/**
 * Visible ground footprint of a MapLibre camera in EPSG:3857 meters, robust to pitch and
 * bearing: the screen corners and edge midpoints are unprojected onto z = 0 (horizon rays
 * are clamped to `maxExtent` × the near footprint radius). `width`/`height` are drawing-buffer
 * pixels. X may extend past ±CAP (world copies); Y is clamped to the Mercator cap.
 */
export function visibleBounds3857(m, width, height, { maxExtent = 6 } = {}) {
  const inv = invert4(m);
  const center = cameraCenter3857(m);
  if (!inv || !center) return null;
  const samples = [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]];
  const pts = samples.map(([x, y]) => unprojectGround(inv, x, y));
  if (pts.some((p) => !p)) return null;
  const meters = pts.map((p) => fromMercatorUnits(p.mx, p.my));
  // Near footprint: farthest ground point among the bottom-row samples (always on the ground).
  let near = 1;
  [0, 1, 4].forEach((i) => {
    if (pts[i].ground) near = Math.max(near, Math.hypot(meters[i][0] - center[0], meters[i][1] - center[1]));
  });
  const limit = maxExtent * near;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, clamped = false;
  for (const [i, [x, y]] of meters.entries()) {
    let dx = x - center[0], dy = y - center[1];
    const d = Math.hypot(dx, dy);
    if (d > limit || !pts[i].ground) {
      const s = d > limit ? limit / d : 1;
      dx *= s; dy *= s;
      clamped ||= d > limit;
    }
    x0 = Math.min(x0, center[0] + dx); x1 = Math.max(x1, center[0] + dx);
    y0 = Math.min(y0, center[1] + dy); y1 = Math.max(y1, center[1] + dy);
  }
  y0 = Math.max(-CAP, Math.min(CAP, y0));
  y1 = Math.max(-CAP, Math.min(CAP, y1));
  // Ground resolution at the screen center (meters per drawing-buffer pixel, horizontal axis).
  const c = unprojectGround(inv, 0, 0), e = unprojectGround(inv, 2 / Math.max(1, width), 0);
  const [cx, cy] = fromMercatorUnits(c.mx, c.my), [ex, ey] = fromMercatorUnits(e.mx, e.my);
  const resolution = Math.hypot(ex - cx, ey - cy);
  return { bounds: [x0, y0, x1, y1], center, resolution, clamped };
}

/**
 * Worker query geometry for a camera: EPSG:3857 `bounds` plus the pixel `width`/`height` the
 * planner uses to pick the overview level. The center ground resolution drives the level; the
 * pixel count is capped (`maxPixels`, default 2.5 × drawing buffer) so steep pitch degrades to
 * a coarser level rather than an unbounded working set.
 */
export function planViewport(m, width, height, opts = {}) {
  const view = visibleBounds3857(m, width, height, opts);
  if (!view || !(view.resolution > 0)) return null;
  let [x0, y0, x1, y1] = view.bounds;
  if (x1 - x0 >= WORLD) {
    x0 = -CAP;
    x1 = CAP;
  }
  if (!(y1 > y0) || !(x1 > x0)) return null;
  let w = (x1 - x0) / view.resolution, h = (y1 - y0) / view.resolution;
  const maxPixels = opts.maxPixels ?? 2.5 * Math.max(1, width) * Math.max(1, height);
  const scale = Math.min(1, Math.sqrt(maxPixels / (w * h)));
  w = Math.max(1, Math.min(16384, Math.round(w * scale)));
  h = Math.max(1, Math.min(16384, Math.round(h * scale)));
  return { bounds: [x0, y0, x1, y1], width: w, height: h, center: view.center,
    resolution: view.resolution / scale, clamped: view.clamped || scale < 1 };
}

/** Inclusive world-copy index range of a tile (origin + local bbox) intersecting `[x0, x1]`. */
export function worldCopyRange(originX, left, right, x0, x1) {
  return [Math.ceil((x0 - originX - right) / WORLD) || 0, Math.floor((x1 - originX - left) / WORLD) || 0];
}

/** True when the four corners of a relative bbox are all outside one clip plane (or behind the eye). */
export function outsideFrustum(u, rx, ry, left, bottom, right, top) {
  let l = 0, r = 0, b = 0, t = 0, behind = 0;
  for (const [x, y] of [[left, bottom], [right, bottom], [right, top], [left, top]]) {
    const c = transform4(u, rx + x, ry + y);
    if (c[3] <= 0) { behind++; continue; }
    if (c[0] < -c[3]) l++;
    if (c[0] > c[3]) r++;
    if (c[1] < -c[3]) b++;
    if (c[1] > c[3]) t++;
  }
  return behind === 4 || l === 4 || r === 4 || b === 4 || t === 4;
}

/** `{lng, lat}`, `[lng, lat]` or a MapLibre `LngLat` → `[lng, lat]` (finite) or null. */
export function toLngLat(value) {
  if (Array.isArray(value) && value.length >= 2) return [Number(value[0]), Number(value[1])].every(Number.isFinite) ? [Number(value[0]), Number(value[1])] : null;
  if (value && typeof value === "object") {
    const lng = Number(value.lng ?? value.lon ?? value.longitude), lat = Number(value.lat ?? value.latitude);
    if (Number.isFinite(lng) && Number.isFinite(lat)) return [lng, lat];
  }
  return null;
}

// ---------------------------------------------------------------------------------------------
// Shaders (composed from the native renderer's df64 / decode / sampling chunks)
// ---------------------------------------------------------------------------------------------

export const LAYER_VERTEX_SHADER = `#version 300 es
precision highp float;
precision highp int;
layout(location=0) in vec2 a_off_hi;
layout(location=1) in vec2 a_off_lo;
layout(location=2) in vec2 a_px;
uniform vec2 u_origin_hi, u_origin_lo;
// Camera-relative EPSG:3857 meters -> clip (MapLibre MVP composed in doubles on the CPU).
uniform mat4 u_matrix;
// Distance of the tile origin to the Mercator caps: (CAP - y, CAP + y), meters.
uniform vec2 u_cap;
invariant gl_Position;
out vec2 v_px;
out vec2 v_pos;
out vec2 v_cap;
${DF64_GLSL}
void main() {
  v_px = a_px;
  v_pos = a_off_hi + a_off_lo;
  v_cap = u_cap + vec2(-v_pos.y, v_pos.y);
  gl_Position = u_matrix * vec4(relativePosition(), 0., 1.);
}`;

export const LAYER_DATA_SHADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
in vec2 v_px;
in vec2 v_pos;
in vec2 v_cap;
uniform highp usampler2D u_tile;
uniform sampler2D u_lut;
uniform vec2 u_size, u_ramp;
uniform float u_ready, u_opacity, u_origin_y;
uniform int u_max_taps;
uniform bool u_bilinear, u_discrete;
// (strength, exaggeration, enabled, 0) and the unit vector toward the light (x east, y north, z up).
uniform vec4 u_hillshade;
uniform vec3 u_light;
out vec4 color;
${COLOR_LOOKUP_GLSL}
${SCALAR_SAMPLING_GLSL}
// Ready/nodata-aware bilinear elevation at a continuous texel position. The one-texel
// gutter holds the neighbouring tiles' edges, so relief is seamless across tiles.
float elevationAt(vec2 p, float fallback) {
  vec2 q = clamp(p - .5, vec2(-1.), u_size - vec2(.001));
  ivec2 i = ivec2(floor(q));
  vec2 sum = bilinear(i, q - vec2(i));
  return sum.y > 0. ? sum.x / sum.y : fallback;
}
// Lambertian relief. Texel-space gradients (Horn) are mapped to EPSG:3857 meters through
// the per-fragment Jacobian d(pos)/d(px) = d(pos)/d(screen) * inverse(d(px)/d(screen)), so curved
// and rotated (polar, Albers, UTM) grids light correctly; cosh(y/R) undoes the Mercator scale.
float relief(float z, vec2 dx, vec2 dy, vec2 pdx, vec2 pdy) {
  mat2 T = mat2(dx, dy), P = mat2(pdx, pdy);
  float dt = determinant(T);
  if (abs(dt) < 1e-20) return 1.;
  mat2 J = P * inverse(T);
  float dj = determinant(J);
  if (abs(dj) < 1e-20) return 1.;
  // Horn's 3x3 kernel (as GDAL hillshade) on bilinear samples: smooth across quantized DEM terraces.
  float a = elevationAt(v_px + vec2(-1., -1.), z), b = elevationAt(v_px + vec2(0., -1.), z), c = elevationAt(v_px + vec2(1., -1.), z);
  float d = elevationAt(v_px + vec2(-1., 0.), z), f = elevationAt(v_px + vec2(1., 0.), z);
  float g7 = elevationAt(v_px + vec2(-1., 1.), z), h = elevationAt(v_px + vec2(0., 1.), z), i = elevationAt(v_px + vec2(1., 1.), z);
  vec2 g = vec2((c + 2.*f + i) - (a + 2.*d + g7), (g7 + 2.*h + i) - (a + 2.*b + c)) / 8.;
  vec2 slope = inverse(transpose(J)) * g * cosh((u_origin_y + v_pos.y) / 6378137.) * u_hillshade.y;
  vec3 n = normalize(vec3(-slope, 1.));
  float lit = dot(n, u_light) / max(u_light.z, .05);
  return mix(1., clamp(lit, 0., 1.6), u_hillshade.x);
}
void main() {
  // Derivatives must be evaluated before any non-uniform exit.
  vec2 dx = dFdx(v_px), dy = dFdy(v_px);
  vec2 pdx = dFdx(v_pos), pdy = dFdy(v_pos);
  if (min(v_cap.x, v_cap.y) < 0.) discard;
  ivec2 own = clamp(ivec2(floor(v_px)), ivec2(0), ivec2(u_size)-1);
  if (float(own.y) >= u_ready) discard;
  uint word = texelFetch(u_tile, own+1, 0).r;
  // Nodata stays transparent so the basemap shows through.
  if (word == 0u) discard;
  float value = decode(word);
  vec4 c;
  if (u_discrete) {
    float r = floor(value + 0.5);
    if (r < 0. || r > 255.) discard;
    c = texelFetch(u_lut, ivec2(int(r), 0), 0);
  } else {
    float shown = value;
    if (u_bilinear) {
      float xx = dot(dx,dx), yy = dot(dy,dy), xy = dot(dx,dy);
      vec2 margin = 1. - vec2(xx,yy);
      if (min(margin.x,margin.y) >= 0. && margin.x*margin.y >= xy*xy) shown = centerValue();
      else shown = footprint(dx, dy, xx, yy, xy, value);
    }
    c = lutColor(rampIndex(shown));
  }
  vec3 rgb = c.rgb;
  if (u_hillshade.z > 0.) rgb = clamp(rgb * relief(value, dx, dy, pdx, pdy), 0., 1.);
  float a = c.a * u_opacity;
  if (a <= 0.) discard;
  // MapLibre composites premultiplied color with ONE, ONE_MINUS_SRC_ALPHA.
  color = vec4(rgb * a, a);
}`;

export const LAYER_RGBA_SHADER = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 v_px;
in vec2 v_cap;
uniform sampler2D u_tile;
uniform vec2 u_size;
uniform float u_ready, u_opacity;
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
  if (min(v_cap.x, v_cap.y) < 0.) discard;
  ivec2 own = clamp(ivec2(floor(v_px)), ivec2(0), ivec2(u_size)-1);
  if (float(own.y) >= u_ready) discard;
  vec4 px = texelFetch(u_tile, own + 1, 0);
  if (px.a < 0.5) discard;
  vec3 rgb = px.rgb;
  if (u_bilinear && u_max_taps > 1) {
    vec2 q = clamp(v_px, vec2(0.), u_size) - 0.5;
    ivec2 i = ivec2(floor(q));
    vec2 f = fract(q);
    vec4 sum = tap(i, (1.-f.x)*(1.-f.y)) + tap(i+ivec2(1,0), f.x*(1.-f.y))
             + tap(i+ivec2(0,1), (1.-f.x)*f.y) + tap(i+1, f.x*f.y);
    rgb = sum.a > 0.0 ? sum.rgb / sum.a : px.rgb;
  }
  color = vec4(rgb * u_opacity, u_opacity);
}`;

// ---------------------------------------------------------------------------------------------
// GPU side: the native tile cache replayed on MapLibre's context
// ---------------------------------------------------------------------------------------------

/** Raised when the replayed cache disagrees with the worker mirror's fingerprint. */
export class MirrorDriftError extends Error {}

/**
 * NativeRenderer (manifest/strip/LUT/gutter code shared with standalone mode) whose
 * passes draw into MapLibre's framebuffer. The caller owns GL state hygiene.
 */
export class SharedTileRenderer extends NativeRenderer {
  constructor(gl, caps, ledger = new GpuLedger()) {
    super(gl, (format, w, h) => createTexture(gl, format, w, h), caps, ledger, { programs: false });
    this.passes = null;
    try {
      this.passes = {
        data: linkPass(gl, LAYER_DATA_SHADER, LAYER_VERTEX_SHADER),
        rgba: linkPass(gl, LAYER_RGBA_SHADER, LAYER_VERTEX_SHADER),
        mesh: linkPass(gl, MESH_OVERLAY_FS, LAYER_VERTEX_SHADER),
      };
    } catch (error) {
      for (const pass of Object.values(this.passes ?? {})) gl.deleteProgram(pass.p);
      super.dispose();
      throw error;
    }
  }

  /** Bytes an op contributes to the per-frame upload budget. */
  static cost(op) {
    if (op.op === "strip") return op.values.byteLength;
    if (op.op === "manifest") return op.bytes.byteLength;
    if (op.op === "style") return op.lut ? op.lut.byteLength : 0;
    return 0;
  }

  /** Replay one worker cache op. Throws on a sequencing or fingerprint mismatch. */
  apply(op) {
    switch (op.op) {
      case "layer": this.layer(op.sources, op.expr, op.rgba); return;
      case "style": this.style(op.min, op.max, op.bilinear, op.lut, op.discrete); return;
      case "manifest": {
        this.byteCap = op.byteCap ?? this.byteCap;
        this.manifest(op.bytes);
        const c = op.check;
        if (c && (c.tiles !== this.tiles.size || c.bytes !== this.bytes)) {
          throw new MirrorDriftError(`tile cache drift: worker ${c.tiles} tiles / ${c.bytes} B, ` +
            `host ${this.tiles.size} tiles / ${this.bytes} B`);
        }
        return;
      }
      case "strip": this.upload(op.desc, op.values); return;
      case "trim": this.trim(op.bounds); return;
      case "clear": this.clear(); return;
      default: throw Error(`Unknown relay op ${op.op}`);
    }
  }

  /**
   * Draw every resident tile (underlay first) for each visible world copy. `frame` carries
   * the camera-relative matrix (f64 for culling, f32 for the GPU), the camera center and the
   * visible X range. Returns draw statistics.
   */
  drawLayer(frame) {
    const gl = this.gl, now = performance.now();
    const { u64, u32, center, x0, x1, opacity, hillshade, light, showMesh, maxCopies } = frame;
    const pass = this.isRgba ? this.passes.rgba : this.passes.data;
    const stats = { draws: 0, culled: 0, copies: new Set(), flashing: false };
    const passes = showMesh ? [pass, this.passes.mesh] : [pass];
    for (const p of passes) {
      gl.useProgram(p.p);
      gl.uniformMatrix4fv(p.u_matrix, false, u32);
      if (p === pass) {
        gl.uniform1i(p.u_tile, 0);
        gl.uniform1f(p.u_opacity, opacity);
        gl.uniform1i(p.u_bilinear, +Boolean(this.bilinear));
        gl.uniform1i(p.u_max_taps, this.maxTaps);
        if (!this.isRgba) {
          gl.uniform2fv(p.u_ramp, this.ramp ?? [0, 0]);
          gl.uniform1i(p.u_discrete, +Boolean(this.discrete));
          gl.uniform1i(p.u_lut, 1);
          gl.uniform4f(p.u_hillshade, hillshade.strength, hillshade.exaggeration, hillshade.enabled ? 1 : 0, 0);
          gl.uniform3f(p.u_light, light[0], light[1], light[2]);
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, this.lut);
        }
        gl.activeTexture(gl.TEXTURE0);
      }
      for (const t of this.drawTiles) {
        const [ox, oy] = t.origin, [left, bottom, right, top] = t.bbox;
        gl.bindVertexArray(t.vao);
        gl.uniform2f(p.u_size, t.w, t.h);
        gl.uniform1f(p.u_ready, t.readyRows);
        if (p === pass) {
          gl.bindTexture(gl.TEXTURE_2D, t.tex);
          if (!this.isRgba) gl.uniform1f(p.u_origin_y, oy);
        } else {
          const glow = Math.max(0, 1 - (now - t.flash) / 300);
          stats.flashing ||= glow > 0;
          gl.uniform1f(p.u_cells, (t.cells & 0x80000000) ? this.cells : t.cells);
          gl.uniform3f(p.u_strip, t.row ?? 0, t.stripEnd ?? 0, glow);
        }
        const [capHi, capLo] = [CAP - oy, CAP + oy];
        if (p.u_cap) gl.uniform2f(p.u_cap, capHi, capLo);
        let [k0, k1] = worldCopyRange(ox, left, right, x0, x1);
        if (maxCopies < 0) {
          // renderWorldCopies: false — only the canonical world [−CAP, CAP).
          k0 = k1 = -Math.floor((ox + CAP) / WORLD) || 0;
        } else {
          // Bound the number of copies drawn on each side of the camera when zoomed far out.
          const kc = Math.round((center[0] - ox) / WORLD);
          k0 = Math.max(k0, kc - maxCopies);
          k1 = Math.min(k1, kc + maxCopies);
        }
        for (let k = k0; k <= k1; k++) {
          const rx = ox + k * WORLD - center[0], ry = oy - center[1];
          if (outsideFrustum(u64, rx, ry, left, bottom, right, top)) {
            stats.culled++;
            continue;
          }
          const [hx, lx] = splitDf64(rx), [hy, ly] = splitDf64(ry);
          gl.uniform2f(p.u_origin_hi, hx, hy);
          gl.uniform2f(p.u_origin_lo, lx, ly);
          gl.drawElements(gl.TRIANGLES, t.ni, t.indexType, 0);
          stats.draws++;
          stats.copies.add(k || 0); // normalize −0
        }
      }
    }
    gl.bindVertexArray(null);
    return stats;
  }

  dispose() {
    for (const pass of Object.values(this.passes ?? {})) this.gl.deleteProgram(pass.p);
    this.passes = null;
    super.dispose();
  }
}

// ---------------------------------------------------------------------------------------------
// Style helpers
// ---------------------------------------------------------------------------------------------

function parseColor(c) {
  if (Array.isArray(c)) return [c[0], c[1], c[2], c[3] ?? 255].map((v) => Math.max(0, Math.min(255, Math.round(v))));
  const s = String(c).trim();
  let m = /^#?([0-9a-f]{6})([0-9a-f]{2})?$/i.exec(s);
  if (m) {
    const n = parseInt(m[1], 16);
    return [n >> 16, (n >> 8) & 255, n & 255, m[2] ? parseInt(m[2], 16) : 255];
  }
  m = /^#?([0-9a-f])([0-9a-f])([0-9a-f])$/i.exec(s);
  if (m) return [m[1], m[2], m[3]].map((h) => parseInt(h + h, 16)).concat(255);
  m = /^rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,\s/]+([\d.]+))?\s*\)$/i.exec(s);
  if (m) return [m[1], m[2], m[3]].map(Number).concat(m[4] === undefined ? 255 : Math.round(Number(m[4]) * 255)).map((v) => Math.max(0, Math.min(255, Math.round(v))));
  throw new TypeError(`Invalid color ${JSON.stringify(c)} (use #rrggbb, #rgb, rgb(), or [r, g, b, a])`);
}

/** Interpolate a list of colors (evenly spaced) into a 256-entry RGBA8 LUT (1024 bytes). */
export function colorRampLut(colors) {
  if (!Array.isArray(colors) || colors.length < 2) throw new TypeError("A custom colormap needs at least 2 colors");
  const stops = colors.map(parseColor), lut = new Uint8Array(1024);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (stops.length - 1), j = Math.min(stops.length - 2, Math.floor(t)), f = t - j;
    for (let c = 0; c < 4; c++) lut[4 * i + c] = Math.round(stops[j][c] * (1 - f) + stops[j + 1][c] * f);
  }
  return lut;
}

/** Normalize a colormap argument to the worker's style fields. */
export function normalizeColormap(ramp, opts = {}) {
  if (ramp instanceof Uint8Array) {
    if (ramp.byteLength !== 1024) throw new TypeError("A custom LUT must be a 1024-byte RGBA8 Uint8Array");
    return { paletteBytes: ramp.slice(), discrete: Boolean(opts.discrete), name: "custom" };
  }
  if (Array.isArray(ramp)) return { paletteBytes: colorRampLut(ramp), discrete: Boolean(opts.discrete), name: "custom" };
  const rampKind = normalizeRamp(ramp);
  return { rampKind, paletteBytes: null, discrete: opts.discrete ?? isDiscreteRamp(rampKind),
    name: COLORMAPS[rampKind] };
}

function normalizeHillshade(base, value) {
  const patch = typeof value === "boolean" ? { enabled: value } : value ?? {};
  if (typeof patch !== "object") throw new TypeError("setHillshade() takes a boolean or an options object");
  const out = { ...base, enabled: true, ...patch };
  const num = (k, lo, hi) => {
    const v = Number(out[k]);
    if (!Number.isFinite(v)) throw new RangeError(`hillshade.${k} must be a finite number`);
    out[k] = Math.max(lo, Math.min(hi, v));
  };
  num("azimuth", -720, 720);
  num("altitude", 1, 90);
  num("strength", 0, 1);
  num("exaggeration", 0, 1000);
  out.enabled = Boolean(out.enabled);
  return out;
}

/** Unit light vector (x east, y north, z up) from azimuth (° clockwise from north) and altitude (°). */
export function lightVector(azimuth, altitude) {
  const az = (azimuth * Math.PI) / 180, alt = (altitude * Math.PI) / 180;
  return [Math.sin(az) * Math.cos(alt), Math.cos(az) * Math.cos(alt), Math.sin(alt)];
}

function normalizeSource(source) {
  if (typeof source === "string" || Array.isArray(source)) source = { url: source };
  if (!source || typeof source !== "object") throw new TypeError("A source needs `url` (string or array of band URLs)");
  const raw = source.urls ?? source.sources ?? source.url;
  const base = globalThis.location?.href;
  const urls = parseSourceUrls(raw, base);
  const env = source.env ?? Object.fromEntries(urls.map((_, i) => ["b" + i, i]));
  const out = { urls, env, formula: source.formula ?? "b0", rgb: null, gamma: 1, rgbIrBytes: null, irBytes: null };
  if (source.rgb !== undefined && source.rgb !== null && source.rgb !== false) {
    let channels = source.rgb === true ? (source.formula ?? (urls.length >= 3 ? "b0, b1, b2" : "b0, b0, b0")) : source.rgb;
    if (typeof channels === "string") channels = splitChannelFormulas(channels);
    if (!Array.isArray(channels) || channels.length !== 3) throw new TypeError("`rgb` needs 3 channel formulas");
    out.rgb = channels.map(String);
    out.rgbIrBytes = out.rgb.map((f) => compileFormula(f, env));
    out.gamma = source.gamma ?? 1;
    if (!(out.gamma > 0)) throw new RangeError("`gamma` must be > 0");
  } else {
    out.irBytes = compileFormula(String(out.formula), env);
  }
  return out;
}

function normalizeRange(range) {
  if (range === "auto" || range === undefined || range === null) return { auto: true, vmin: null, vmax: null };
  const [lo, hi] = Array.isArray(range) ? range : [range.min, range.max];
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || !(hi > lo)) {
    throw new RangeError("range must be [min, max] with finite min < max, or \"auto\"");
  }
  return { auto: false, vmin: lo, vmax: hi };
}

const filterName = (resample) => (resample === 1 ? "bilinear" : "nearest");

// ---------------------------------------------------------------------------------------------
// The custom layer
// ---------------------------------------------------------------------------------------------

const EVENTS = ["ready", "view", "progress", "done", "styled", "error", "telemetry", "context"];

/**
 * MapLibre GL JS custom layer streaming a Cloud-Optimized GeoTIFF through Rastergeist.
 *
 * ```js
 * const layer = new RastergeistLayer({ id: "dem", url: "https://…/dem.tif", colormap: "magma", range: "auto" });
 * map.addLayer(layer, firstSymbolLayerId); // labels stay on top
 * ```
 */
export class RastergeistLayer {
  constructor(options = {}) {
    this.id = options.id ?? "rastergeist";
    this.type = "custom";
    this.renderingMode = "2d";
    const o = options;
    this._workerUrl = o.workerUrl ?? new URL("../host/worker.js", import.meta.url);
    this._workerFactory = o.workerFactory ?? ((url) => new Worker(url, { type: "module" }));
    this._uploadBudget = { ...DEFAULT_UPLOAD_BUDGET, ...(o.uploadBudget ?? {}) };
    this._arenaBytes = o.arenaBytes ?? 32 * 1024 * 1024;
    this._gpuBudgetBytes = o.gpuBudgetBytes ?? null;
    this._relayWindow = o.relayWindow ?? 8 * 1024 * 1024;
    this._selfTest = o.selfTest ?? true;
    this._verifyState = o.verifyState ?? "sampled";
    this._planDelay = o.planDelayMs ?? 90;
    this._planMaxWait = o.planMaxWaitMs ?? 350;
    this._maxCopies = o.maxWorldCopies ?? 4;
    this._maxPitchExtent = o.maxPitchExtent ?? 6;
    this._restoreOnContextLoss = o.restoreOnContextLoss ?? true;
    this._telemetryCallback = typeof o.onTelemetry === "function" ? o.onTelemetry : null;
    this._listeners = new Map();
    this._source = null;
    const cmap = normalizeColormap(o.colormap ?? o.ramp ?? "viridis", { discrete: o.discrete });
    const range = normalizeRange(o.range ?? (o.vmin !== undefined ? [o.vmin, o.vmax] : "auto"));
    this._style = {
      rampKind: cmap.rampKind ?? 2, paletteBytes: cmap.paletteBytes, discrete: cmap.discrete,
      colormap: cmap.name, vmin: range.vmin ?? 0, vmax: range.vmax ?? 1, autoRange: range.auto,
      resample: normalizeResample(o.filter ?? o.resample ?? "bilinear"),
    };
    this._opacity = 1;
    this.setOpacity(o.opacity ?? 1);
    this._hillshade = normalizeHillshade(DEFAULT_HILLSHADE, o.hillshade ?? { enabled: false });
    this._showMesh = Boolean(o.showMesh);
    this._resetRuntime();
    if (o.url || o.urls || o.sources) this._source = normalizeSource(o);
  }

  _resetRuntime() {
    this.map = null;
    this._gl = null;
    this._worker = null;
    this._renderer = null;
    this._guard = null;
    this._caps = null;
    this._ready = false;
    this._lost = false;
    this._failed = null;
    this._epoch = 1;
    this._queue = [];
    this._queueHead = 0;
    this._queuedBytes = 0;
    this._pendingAck = 0;
    this._matrix = null;
    this._cameraKey = "";
    this._viewport = [1, 1];
    this._planTimer = 0;
    this._lastPlanAt = -Infinity;
    this._lastPlan = null;
    this._seq = 0;
    this._viewportId = 0;
    this._waiters = new Map();
    this._mapHandlers = [];
    this._lastEmit = -Infinity;
    this._stats = null;
    this._driftStreak = 0;
    this._t = {
      bytesFetched: 0, httpRequests: 0, uploadedBytes: 0, uploadedOps: 0, strips: 0, frames: 0, drawFrames: 0,
      repaintsRequested: 0, plans: 0, contextLosses: 0, contextRestores: 0, resyncs: 0, errors: 0,
      lastError: null, lastUploadMs: 0, lastDrawMs: 0, maxUploadBytesPerFrame: 0, done: 0, lastDone: null,
      sketch: null, ifd: null, droppedOps: 0,
    };
    // Network counters of the query in flight (folded into the totals when it completes or is superseded).
    this._run = { bytes: 0, gets: 0 };
  }

  // ------------------------------------------------------------------ events

  /** Subscribe to `ready`, `view`, `progress`, `done`, `styled`, `error`, `telemetry` or `context`. */
  on(event, handler) {
    if (!EVENTS.includes(event)) throw new RangeError(`Unknown event "${event}" (expected ${EVENTS.join(", ")})`);
    if (typeof handler !== "function") throw new TypeError("handler must be a function");
    if (!this._listeners.has(event)) this._listeners.set(event, new Set());
    this._listeners.get(event).add(handler);
    return () => this.off(event, handler);
  }

  off(event, handler) {
    this._listeners.get(event)?.delete(handler);
  }

  _emit(event, payload) {
    for (const fn of [...(this._listeners.get(event) ?? [])]) {
      try { fn(payload); } catch (e) { setTimeout(() => { throw e; }, 0); }
    }
  }

  // ------------------------------------------------------------------ CustomLayerInterface

  onAdd(map, gl) {
    if (this.map) throw new Error(`RastergeistLayer "${this.id}" is already added to a map`);
    this._resetRuntime();
    this.map = map;
    this._gl = gl;
    if (!gl || typeof gl.texStorage2D !== "function" || typeof gl.bindVertexArray !== "function") {
      this._fail(new Error("RastergeistLayer requires a WebGL2 context (MapLibre GL JS v3+)"));
      return;
    }
    this._guard = new GLStateGuard(gl);
    try {
      this._caps = this._guard.run(() => {
        // The probe uploads texels: MapLibre may have left FLIP_Y / ROW_LENGTH / an unpack buffer set.
        this._guard.prepareUploads();
        gl.activeTexture(gl.TEXTURE0);
        return this._probe(gl);
      }, { full: true, verify: true });
      if (this._caps.reason) throw new Error(`WebGL2 self-test failed: ${this._caps.reason}`);
      this._createGpu();
    } catch (error) {
      this._fail(error);
      return;
    }
    this._listen("webglcontextlost", () => this._onContextLost());
    this._listen("webglcontextrestored", () => this._onContextRestored());
    this._startWorker();
    this._requestRepaint();
  }

  render(gl, matrixOrOptions) {
    if (!this._renderer || this._lost || this._failed || gl.isContextLost?.()) return;
    const t = this._t;
    t.frames++;
    const worldSize = this.map?.transform?.worldSize ?? (this.map?.getZoom ? 512 * 2 ** this.map.getZoom() : NaN);
    const extracted = extractMatrix(matrixOrOptions, worldSize);
    if (!extracted) return;
    this._projection = extracted.projection;
    this._apiVersion = extracted.version;
    if (extracted.projection !== "mercator") return; // Globe: Mercator meshes would be misplaced.
    const m = extracted.matrix;
    const width = gl.drawingBufferWidth || 1, height = gl.drawingBufferHeight || 1;
    this._observeCamera(m, width, height);
    const renderer = this._renderer;
    const pending = this._queue.length - this._queueHead;
    if (!pending && !renderer.drawTiles.length) return; // Nothing to do: touch no GL state at all.
    const verify = this._verifyState === true || this._verifyState === "always" ||
      (this._verifyState === "sampled" && (this._guard.checks === 0 || t.drawFrames % 120 === 0));
    let flashing = false;
    this._guard.save();
    try {
      if (pending) this._drainUploads();
      if (this._renderer && renderer.drawTiles.length) flashing = this._draw(m, width, height);
    } catch (error) {
      this._onRenderError(error);
    } finally {
      this._guard.restore(verify);
    }
    if (this._pendingAck) this._ack();
    const remaining = this._queue.length > this._queueHead;
    if (remaining || flashing) this._requestRepaint();
    // Report the drained state at once: no further frame may come to flush a throttled update.
    if (pending && !remaining) this._emitTelemetry();
    else this._maybeTelemetry();
  }

  onRemove(map, gl) {
    const lost = Boolean(gl?.isContextLost?.() ?? this._gl?.isContextLost?.());
    const beforeId = lost && this._restoreOnContextLoss ? this._layerAbove(map) : undefined;
    clearTimeout(this._planTimer);
    for (const [type, fn] of this._mapHandlers) map?.off?.(type, fn);
    this._mapHandlers = [];
    this._disposeGpu();
    if (this._worker) {
      this._worker.onmessage = null;
      this._worker.onerror = null;
      this._worker.terminate();
      this._worker = null;
    }
    for (const w of this._waiters.values()) {
      clearTimeout(w.timer);
      w.resolve(null);
    }
    this._waiters.clear();
    this._queue = [];
    this._queueHead = this._queuedBytes = 0;
    this._ready = false;
    this.map = null;
    this._gl = null;
    this._emit("context", { state: "removed" });
    // MapLibre v5 destroys the style on context loss (calling onRemove) and cannot restore
    // custom layers itself. Re-add this layer once the restored style is ready.
    if (lost && beforeId !== undefined && map?.once) this._scheduleReAdd(map, beforeId);
  }

  // ------------------------------------------------------------------ runtime controls

  /** Stream a new COG (`url` string, comma list or array of band URLs). `opts` as in `setSource`. */
  setUrl(url, opts = {}) {
    return this.setSource({ ...opts, url });
  }

  /**
   * Replace the source: `{ url | urls, formula?, env?, rgb?, gamma?, colormap?, range?, filter? }`.
   * Resident tiles of the previous source are evicted; the new one streams immediately.
   */
  setSource(source) {
    const next = normalizeSource(source);
    this._source = next;
    if (source && typeof source === "object") {
      if (source.colormap !== undefined || source.ramp !== undefined) {
        Object.assign(this._style, this._colormapStyle(source.colormap ?? source.ramp, source));
      }
      if (source.filter !== undefined || source.resample !== undefined) {
        this._style.resample = normalizeResample(source.filter ?? source.resample);
      }
      const range = normalizeRange(source.range ?? "auto");
      this._style.autoRange = range.auto;
      if (!range.auto) Object.assign(this._style, { vmin: range.vmin, vmax: range.vmax });
    }
    this._t.sketch = null;
    this._plan(true);
    this._requestRepaint();
    return this;
  }

  /** Current source (normalized URLs and expression). */
  getSource() {
    const s = this._source;
    return s && { urls: [...s.urls], formula: s.rgb ? null : s.formula, rgb: s.rgb ? [...s.rgb] : null, gamma: s.gamma };
  }

  _colormapStyle(ramp, opts = {}) {
    const c = normalizeColormap(ramp, opts);
    return { rampKind: c.rampKind ?? this._style.rampKind, paletteBytes: c.paletteBytes, discrete: c.discrete, colormap: c.name };
  }

  /** Colormap: a name from `COLORMAPS`, a ramp id, a color list, or a 1024-byte RGBA LUT. */
  setColormap(ramp, opts = {}) {
    Object.assign(this._style, this._colormapStyle(ramp, opts));
    this._sendStyle({ rampKind: this._style.rampKind, paletteBytes: this._style.paletteBytes, discrete: this._style.discrete,
      resample: this._effectiveResample() });
    return this;
  }

  /** Alias of `setColormap`. */
  setRamp(ramp, opts) {
    return this.setColormap(ramp, opts);
  }

  /** Stretch: `setRange(min, max)`, `setRange([min, max])` or `setRange("auto")` (viewport P2–P98). */
  setRange(min, max) {
    const range = normalizeRange(max === undefined ? min : [min, max]);
    this._style.autoRange = range.auto;
    if (range.auto) {
      if (this._t.sketch) this._applyAutoRange(this._t.sketch);
      return this;
    }
    this._style.vmin = range.vmin;
    this._style.vmax = range.vmax;
    if (this._source?.rgb) this._plan(true); // RGB stretch is baked into RGBA8 strips by the worker.
    else this._sendStyle({ vmin: range.vmin, vmax: range.vmax });
    return this;
  }

  /** Layer opacity in [0, 1]; a pure uniform change (no worker round trip, no upload). */
  setOpacity(opacity) {
    const v = Number(opacity);
    if (!Number.isFinite(v)) throw new RangeError("opacity must be a finite number in [0, 1]");
    const next = Math.max(0, Math.min(1, v));
    if (next !== this._opacity) {
      this._opacity = next;
      this._requestRepaint();
    }
    return this;
  }

  /** `"nearest"` or `"bilinear"` (anisotropic footprint filtering on minification). */
  setFilter(mode) {
    this._style.resample = normalizeResample(mode);
    this._sendStyle({ resample: this._effectiveResample() });
    return this;
  }

  /** Alias of `setFilter`. */
  setResample(mode) {
    return this.setFilter(mode);
  }

  /** Shader hillshade on scalar (R32UI) data: `true`/`false` or `{ enabled, azimuth, altitude, strength, exaggeration }`. */
  setHillshade(options) {
    // An options object without `enabled` turns hillshade on.
    this._hillshade = normalizeHillshade(this._hillshade, options);
    this._requestRepaint();
    return this;
  }

  /** Debug overlay of the curved tile meshes and the streaming row frontier. */
  setMeshOverlay(enabled) {
    this._showMesh = Boolean(enabled);
    this._requestRepaint();
    return this;
  }

  /** Current style. */
  getStyle() {
    const s = this._style;
    return {
      colormap: s.colormap, range: [s.vmin, s.vmax], autoRange: s.autoRange, filter: filterName(s.resample),
      discrete: s.discrete, opacity: this._opacity, hillshade: { ...this._hillshade }, meshOverlay: this._showMesh,
    };
  }

  /**
   * Value under `{ lng, lat }` / `[lng, lat]`. Resolves `{ value, valid, source, … }` from the texel
   * being drawn (`source: "gpu"`) and the engine's exact readout from its warm cache (`exact`);
   * `null` where nothing is loaded. Never fetches.
   */
  async inspect(lngLat, { timeoutMs = 2000 } = {}) {
    const ll = toLngLat(lngLat);
    if (!ll) throw new TypeError("inspect() takes { lng, lat } or [lng, lat]");
    const [lng, lat] = ll;
    if (Math.abs(lat) > MAX_LAT) return null;
    const [x, y] = lonLatTo3857(lng, lat);
    const gpu = this._lookup(x, y);
    let exact = null;
    if (this._worker && this._ready) {
      const reply = await this._request({ type: "inspect", x, y }, timeoutMs);
      exact = reply?.exact ?? null;
    }
    return composeInspection(lng, lat, x, y, gpu, exact);
  }

  /** Synchronous drawn-texel readout (scalar layers only); `null` where nothing is drawn. */
  inspectRendered(lngLat) {
    const ll = toLngLat(lngLat);
    if (!ll || Math.abs(ll[1]) > MAX_LAT) return null;
    const [x, y] = lonLatTo3857(ll[0], ll[1]);
    return composeInspection(ll[0], ll[1], x, y, this._lookup(x, y), null);
  }

  /** Probe the source headers and resolve its footprint as `[[west, south], [east, north]]` (or null). */
  async getSourceBounds({ timeoutMs = 20000 } = {}) {
    if (!this._source) return null;
    if (!this._worker || !this._ready) await this._whenReady(timeoutMs);
    const reply = await this._request({ type: "probe", sources: this._source.urls }, timeoutMs);
    this._plan(true); // A probe supersedes the active render.
    if (!reply || reply.type !== "probed") {
      if (reply?.message) throw new Error(reply.message);
      return null;
    }
    const b = reply.bounds?.[0];
    if (!b) return null;
    const [w, s] = mercator3857ToLonLat(b[0], Math.max(-CAP, b[1]));
    const [e, n] = mercator3857ToLonLat(b[2], Math.min(CAP, b[3]));
    return [[w, s], [e, n]];
  }

  /** Fit the map to the source footprint (`map.fitBounds` options pass through). */
  async fitToSource(options = {}) {
    const bounds = await this.getSourceBounds();
    if (bounds && this.map) this.map.fitBounds(bounds, { padding: 40, maxZoom: 16, ...options });
    return bounds;
  }

  /** Snapshot of streaming, upload, GPU and state-hygiene counters. */
  getTelemetry() {
    const t = this._t, r = this._renderer, g = this._guard;
    return {
      state: this._failed ? "failed" : this._lost ? "context-lost" : !this.map ? "removed" : !this._ready ? "starting"
        : this._queue.length > this._queueHead ? "uploading" : t.inFlight ? "streaming" : "idle",
      apiVersion: this._apiVersion ?? null,
      projection: this._projection ?? null,
      bytesFetched: t.bytesFetched + this._run.bytes,
      httpRequests: t.httpRequests + this._run.gets,
      activeTiles: r ? r.drawTiles.length : 0,
      residentTiles: r ? r.tiles.size : 0,
      drawCalls: this._stats?.draws ?? 0,
      culledCopies: this._stats?.culled ?? 0,
      worldCopies: this._stats ? [...this._stats.copies].sort((a, b) => a - b) : [],
      queuedUploads: this._queue.length - this._queueHead,
      queuedBytes: this._queuedBytes,
      uploadedBytes: t.uploadedBytes,
      uploadedOps: t.uploadedOps,
      strips: t.strips,
      maxUploadBytesPerFrame: t.maxUploadBytesPerFrame,
      uploadBudget: { ...this._uploadBudget },
      lastUploadMs: t.lastUploadMs,
      lastDrawMs: t.lastDrawMs,
      gpuBytes: r ? r.gpuBytes : 0,
      gpuBudgetBytes: this._caps?.gpuBudgetBytes ?? null,
      frames: t.frames,
      drawFrames: t.drawFrames,
      repaintsRequested: t.repaintsRequested,
      plans: t.plans,
      ifd: r?.ifd ?? null,
      sketch: t.sketch,
      stateHygiene: {
        checks: g?.checks ?? 0, leaks: g?.leaks ?? 0, lastLeak: g?.lastLeak ?? null,
        ok: (g?.leaks ?? 0) === 0, mode: this._verifyState,
      },
      selfTest: this._caps ? { tested: Boolean(this._caps.tested), df64Verified: Boolean(this._caps.df64Verified),
        tier: this._caps.tier ?? null } : null,
      contextLosses: t.contextLosses,
      contextRestores: t.contextRestores,
      resyncs: t.resyncs,
      errors: t.errors,
      lastError: t.lastError,
    };
  }

  /** True once the worker and WASM engine are ready. */
  get ready() { return this._ready; }

  // ------------------------------------------------------------------ GPU lifecycle

  _probe(gl) {
    let caps;
    if (this._selfTest) {
      // Runs the native renderer's GLSL decode/LUT readback and df64 TwoSum probes on this context.
      caps = NativeRenderer.capabilities(gl, {}, new GpuLedger());
    } else {
      // Budget tiering only; no shader probes.
      const maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
      caps = { ...NativeRenderer.capabilities(null, {}), maxTextureSize, tested: false, reason: null };
      if (maxTextureSize <= 4096) caps.gpuBudgetBytes = Math.min(caps.gpuBudgetBytes, 32 * 1024 * 1024);
    }
    if (this._gpuBudgetBytes) caps.gpuBudgetBytes = this._gpuBudgetBytes;
    return caps;
  }

  _createGpu() {
    this._guard.run(() => {
      // Texture creation binds on the active unit; keep it on a guarded unit (MapLibre may leave TEXTURE3+ active).
      this._gl.activeTexture(this._gl.TEXTURE0);
      this._renderer = new SharedTileRenderer(this._gl, this._caps, new GpuLedger());
      this._renderer.byteCap = this._caps.gpuBudgetBytes;
    }, { verify: true });
  }

  _disposeGpu() {
    const r = this._renderer;
    this._renderer = null;
    if (!r) return;
    if (this._gl?.isContextLost?.()) return; // Objects died with the context; drop the references.
    this._guard.run(() => r.dispose());
  }

  _onContextLost() {
    if (this._lost) return;
    this._lost = true;
    this._epoch++; // In-flight relay batches belong to the dead context.
    this._renderer = null;
    this._queue = [];
    this._queueHead = this._queuedBytes = this._pendingAck = 0;
    this._t.contextLosses++;
    this._emit("context", { state: "lost" });
    this._emitTelemetry();
  }

  _onContextRestored() {
    if (!this._lost || !this.map) return;
    this._lost = false;
    try {
      this._createGpu();
    } catch (error) {
      this._fail(error);
      return;
    }
    this._t.contextRestores++;
    this._resync("context restored");
    this._emit("context", { state: "restored" });
    this._requestRepaint();
  }

  _scheduleReAdd(map, beforeId) {
    const readd = () => {
      if (this.map) return;
      const tryAdd = () => {
        if (this.map) return;
        if (map.isStyleLoaded && !map.isStyleLoaded()) {
          map.once("styledata", tryAdd);
          return;
        }
        try {
          map.addLayer(this, beforeId && map.getLayer?.(beforeId) ? beforeId : undefined);
          this._t.contextRestores++;
        } catch (error) {
          this._emit("error", { message: `Re-adding after context restore failed: ${error.message}`, error });
        }
      };
      tryAdd();
    };
    map.once("webglcontextrestored", readd);
  }

  _layerAbove(map) {
    try {
      const order = map.getLayersOrder?.() ?? map.style?._order ?? map.getStyle?.()?.layers?.map((l) => l.id) ?? [];
      const i = order.indexOf(this.id);
      return i >= 0 ? order[i + 1] ?? null : null;
    } catch {
      return null;
    }
  }

  _listen(type, fn) {
    if (!this.map?.on) return;
    this.map.on(type, fn);
    this._mapHandlers.push([type, fn]);
  }

  _fail(error) {
    this._failed = error;
    this._t.errors++;
    this._t.lastError = error.message;
    this._emit("error", { message: error.message, error, fatal: true });
    this._emitTelemetry();
  }

  _onRenderError(error) {
    this._t.errors++;
    this._t.lastError = error.message;
    this._emit("error", { message: error.message, error });
    if (error instanceof MirrorDriftError && ++this._driftStreak > 3) {
      this._fail(new Error(`Tile cache could not be resynchronized: ${error.message}`));
      return;
    }
    // A failed replay leaves the cache in an unknown state: rebuild from the worker.
    this._queue = [];
    this._queueHead = this._queuedBytes = 0;
    if (this._renderer) this._renderer.clear();
    this._resync(error.message);
  }

  _resync(reason) {
    this._epoch++;
    this._queue = [];
    this._queueHead = this._queuedBytes = this._pendingAck = 0;
    this._t.resyncs++;
    this._t.lastResync = reason;
    this._post({ type: "relayResync", epoch: this._epoch });
  }

  // ------------------------------------------------------------------ uploads (bounded per frame)

  _drainUploads() {
    const start = performance.now(), budget = this._uploadBudget;
    const renderer = this._renderer, gl = this._gl;
    this._guard.prepareUploads();
    gl.activeTexture(gl.TEXTURE0);
    let bytes = 0, ops = 0;
    while (this._queueHead < this._queue.length) {
      if (ops > 0 && (bytes >= budget.bytes || performance.now() - start >= budget.ms)) break;
      const item = this._queue[this._queueHead];
      this._queue[this._queueHead++] = undefined;
      this._queuedBytes -= item.cost;
      this._pendingAck += item.wire;
      renderer.apply(item.op);
      if (item.op.op === "strip") this._t.strips++;
      if (item.op.op === "manifest") this._driftStreak = 0;
      bytes += item.cost;
      ops++;
    }
    if (this._queueHead === this._queue.length) {
      this._queue = [];
      this._queueHead = 0;
    } else if (this._queueHead > 1024) {
      this._queue = this._queue.slice(this._queueHead);
      this._queueHead = 0;
    }
    const t = this._t;
    t.uploadedBytes += bytes;
    t.uploadedOps += ops;
    t.maxUploadBytesPerFrame = Math.max(t.maxUploadBytesPerFrame, bytes);
    t.lastUploadMs = performance.now() - start;
  }

  _draw(m, width, height) {
    const start = performance.now();
    const view = visibleBounds3857(m, width, height, { maxExtent: this._maxPitchExtent });
    if (!view) return false;
    const center = view.center;
    const u64 = relativeMatrix(m, center);
    const h = this._hillshade;
    this._guard.prepareDraw();
    const stats = this._renderer.drawLayer({
      u64, u32: Float32Array.from(u64), center,
      x0: view.bounds[0], x1: view.bounds[2],
      opacity: this._opacity,
      hillshade: h,
      light: lightVector(h.azimuth, h.altitude),
      showMesh: this._showMesh,
      maxCopies: this.map?.getRenderWorldCopies?.() === false ? -1 : this._maxCopies,
    });
    this._stats = stats;
    this._t.drawFrames++;
    this._t.lastDrawMs = performance.now() - start;
    return stats.flashing;
  }

  _lookup(x, y) {
    const r = this._renderer;
    if (!r || this._lost) return null;
    return r.lookup(x, y);
  }

  // ------------------------------------------------------------------ camera → planner

  _observeCamera(m, width, height) {
    let key = `${width}x${height}`;
    for (let i = 0; i < 16; i++) key += "," + m[i];
    this._matrix = m;
    this._viewport = [width, height];
    if (key === this._cameraKey) return;
    this._cameraKey = key;
    clearTimeout(this._planTimer);
    const wait = performance.now() - this._lastPlanAt >= this._planMaxWait ? 0 : this._planDelay;
    this._planTimer = setTimeout(() => this._plan(), wait);
  }

  /** Submit the worker query for the latest camera (`force` re-submits even when unchanged). */
  _plan(force = false) {
    clearTimeout(this._planTimer);
    this._planTimer = 0;
    if (!this._ready || !this._source || !this._matrix || this._lost || this._failed) return false;
    const [width, height] = this._viewport;
    const plan = planViewport(this._matrix, width, height, { maxExtent: this._maxPitchExtent });
    if (!plan) return false;
    const key = plan.bounds.map((v) => v.toFixed(3)).join(",") + `/${plan.width}x${plan.height}`;
    if (!force && key === this._lastPlan) return false;
    this._lastPlan = key;
    this._lastPlanAt = performance.now();
    const s = this._source, st = this._style;
    const msg = {
      type: "nativeTiles3857",
      sources: s.urls,
      irBytes: s.irBytes,
      bounds: plan.bounds,
      width: plan.width,
      height: plan.height,
      dpr: globalThis.devicePixelRatio ?? 1,
      rampKind: st.rampKind,
      vmin: st.vmin,
      vmax: st.vmax,
      resample: this._effectiveResample(),
      discrete: st.discrete,
      arenaBytes: this._arenaBytes,
      bandRows: 16,
      mesh: false,
      slowMo: "off",
      viewportId: ++this._viewportId,
    };
    if (st.paletteBytes) msg.paletteBytes = st.paletteBytes;
    if (s.rgb) {
      msg.rgbIrBytes = s.rgbIrBytes;
      msg.gamma = s.gamma;
      msg.discrete = false;
      delete msg.irBytes;
      delete msg.paletteBytes;
    }
    this._foldRun();
    this._t.plans++;
    this._t.inFlight = true;
    this._t.plan = { bounds: plan.bounds, width: plan.width, height: plan.height, resolution: plan.resolution };
    this._post(msg);
    return true;
  }

  _foldRun() {
    this._t.bytesFetched += this._run.bytes;
    this._t.httpRequests += this._run.gets;
    this._run = { bytes: 0, gets: 0 };
  }

  _effectiveResample() {
    return this._style.discrete && !this._source?.rgb ? 0 : this._style.resample;
  }

  _sendStyle(patch) {
    if (this._ready) this._post({ type: "nativeStyle", style: patch });
    this._requestRepaint();
  }

  _applyAutoRange(sketch) {
    if (!sketch?.valid || !(sketch.p2 < sketch.p98)) return false;
    this._style.vmin = sketch.p2;
    this._style.vmax = sketch.p98;
    this._style.autoRange = false;
    this._sendStyle({ vmin: sketch.p2, vmax: sketch.p98 });
    return true;
  }

  // ------------------------------------------------------------------ worker

  _startWorker() {
    let worker;
    try {
      worker = this._workerFactory(this._workerUrl);
    } catch (error) {
      this._fail(error);
      return;
    }
    this._worker = worker;
    worker.onmessage = (ev) => this._onWorkerMessage(ev.data);
    worker.onerror = (e) => {
      e?.preventDefault?.();
      this._fail(new Error("Rastergeist worker error: " + (e?.message ?? e)));
    };
    const caps = this._caps;
    worker.postMessage({
      type: "init", relay: true, epoch: this._epoch, relayWindow: this._relayWindow,
      capabilities: { maxTextureSize: caps.maxTextureSize, gpuBudgetBytes: caps.gpuBudgetBytes, tier: caps.tier,
        df64Verified: caps.df64Verified ?? false },
    });
  }

  _post(msg, transfer) {
    if (!this._worker) return false;
    if (transfer) this._worker.postMessage(msg, transfer);
    else this._worker.postMessage(msg);
    return true;
  }

  _request(msg, timeoutMs) {
    if (!this._worker) return Promise.resolve(null);
    const seq = ++this._seq;
    return new Promise((resolve) => {
      const timer = timeoutMs > 0 ? setTimeout(() => {
        if (this._waiters.delete(seq)) resolve(null);
      }, timeoutMs) : 0;
      this._waiters.set(seq, { resolve, timer });
      this._post({ ...msg, seq });
    });
  }

  _whenReady(timeoutMs) {
    if (this._ready) return Promise.resolve(true);
    return new Promise((resolve) => {
      const timer = setTimeout(() => { off(); resolve(false); }, timeoutMs);
      const off = this.on("ready", () => { clearTimeout(timer); off(); resolve(true); });
    });
  }

  _ack() {
    this._post({ type: "relayAck", epoch: this._epoch, bytes: this._pendingAck });
    this._pendingAck = 0;
  }

  _onWorkerMessage(m) {
    if (!m || typeof m !== "object" || !this.map) return;
    const t = this._t;
    switch (m.type) {
      case "ready":
        this._ready = true;
        this._emit("ready", { renderer: m.renderer, capabilities: this._caps });
        this._plan(true);
        break;
      case "relay": {
        if (m.epoch !== this._epoch || this._lost || !this._renderer) {
          t.droppedOps += m.ops.length;
          return;
        }
        for (const op of m.ops) {
          const cost = SharedTileRenderer.cost(op);
          this._queue.push({ op, cost, wire: cost });
          this._queuedBytes += cost;
        }
        this._requestRepaint();
        break;
      }
      case "nativeView":
        t.inFlight = true;
        this._emit("view", { rowStreaming: m.rowStreaming, proof: m.proof });
        break;
      case "progress":
        this._run = { bytes: m.bytesIn ?? this._run.bytes, gets: m.httpGets ?? this._run.gets };
        this._emit("progress", m);
        break;
      case "done": {
        t.done++;
        t.inFlight = false;
        this._run = { bytes: m.totalBytesIn ?? this._run.bytes, gets: m.httpGets ?? this._run.gets };
        this._foldRun();
        t.lastDone = { elapsedMs: m.elapsedMs, firstEmitMs: m.firstEmitMs, httpGets: m.httpGets, bytes: m.totalBytesIn,
          ifd: m.stats?.resolvedIfd ?? null };
        if (m.sketch) {
          t.sketch = { ...m.sketch, bins: [...(m.sketch.bins ?? [])], rampColors: m.rampColors ?? [] };
          if (this._style.autoRange) this._applyAutoRange(m.sketch);
        }
        this._emit("done", m);
        this._emitTelemetry();
        break;
      }
      case "nativeStyled":
        if (t.sketch && m.bins) t.sketch = { ...t.sketch, bins: [...m.bins], rampColors: m.rampColors ?? t.sketch.rampColors };
        this._emit("styled", m);
        break;
      case "inspected":
      case "probed":
      case "probeError": {
        const w = this._waiters.get(m.seq);
        if (!w) return;
        this._waiters.delete(m.seq);
        clearTimeout(w.timer);
        w.resolve(m);
        break;
      }
      case "error":
        t.errors++;
        t.inFlight = false;
        t.lastError = m.message;
        this._emit("error", { message: m.message, fatal: false });
        this._emitTelemetry();
        break;
      default:
        break;
    }
  }

  // ------------------------------------------------------------------ repaint & telemetry

  _requestRepaint() {
    if (!this.map || this._lost || this._failed) return;
    this._t.repaintsRequested++;
    this.map.triggerRepaint();
  }

  _maybeTelemetry() {
    const now = performance.now();
    if (now - this._lastEmit < TELEMETRY_INTERVAL_MS) return;
    this._emitTelemetry(now);
  }

  _emitTelemetry(now = performance.now()) {
    if (!this._telemetryCallback && !this._listeners.get("telemetry")?.size) return;
    this._lastEmit = now;
    const snapshot = this.getTelemetry();
    if (this._telemetryCallback) {
      try { this._telemetryCallback(snapshot); } catch (e) { setTimeout(() => { throw e; }, 0); }
    }
    this._emit("telemetry", snapshot);
  }
}

function composeInspection(lng, lat, x, y, gpu, exact) {
  if (!gpu && !exact) return null;
  const primary = gpu ?? exact;
  return {
    lng, lat, x, y,
    source: gpu ? "gpu" : "engine",
    kind: gpu ? "scalar" : exact.kind,
    valid: Boolean(primary.valid),
    value: primary.valid ? primary.value : NaN,
    rgb: exact?.rgb ?? null,
    rgba: exact?.rgba ?? null,
    ifd: primary.ifd ?? null,
    tile: gpu ? { tx: gpu.tx, ty: gpu.ty, col: gpu.col, row: gpu.row } : null,
    gpu: gpu ?? null,
    exact: exact ?? null,
  };
}

/** Convenience factory: `createRastergeistLayer({ id, url, … })`. */
export function createRastergeistLayer(options) {
  return new RastergeistLayer(options);
}

export default RastergeistLayer;

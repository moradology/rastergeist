// Rastergeist × MapLibre — internals of the custom layer (`rastergeist/maplibre/internals`).
//
// Not part of the stable public API: GL state hygiene (GLStateGuard), the float64 projection
// math (MapLibre Mercator [0,1] Y-down ⇄ EPSG:3857 Y-up, df64 camera-relative origins), the
// layer's GLSL programs, the NativeRenderer subclass that executes the relayed Manifest v4 command
// streams on MapLibre's context, and option normalizers. Exported for tests, debugging and advanced hosts.

import {
  COLOR_LOOKUP_GLSL, DF64_GLSL, GpuLedger, MESH_OVERLAY_FS, NativeRenderer, PAGED_ADDRESSING_GLSL,
  PAGED_RGBA_SAMPLING_GLSL, TILE_INPUTS_GLSL,
  createTexture, initPagedPass, pageTableBytes, poolBytes, poolCommands, poolGeometry, program as linkPass,
  withDrawTarget,
} from "../host/gl_native.js";
import {
  RAMP, normalizeMosaic, compileFormula, isDiscreteRamp, lonLatTo3857, mercator3857ToLonLat, normalizeRamp,
  normalizeResample, parseSourceUrls, splitChannelFormulas,
} from "../rastergeist.js";
import { PAN_COPY_VS, expressionBinding, pagedScalarSampling } from "../host/gl/programs.js";
import { CAP, MAX_LAT, WORLD, worldCopyRange } from "../geo/mercator.js";

// ---------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------

// EPSG:3857 CAP (half-extent, π · 6378137 m), WORLD (world width) and MAX_LAT, plus
// worldCopyRange, live in ../geo/mercator.js and are re-exported here.
export { CAP, MAX_LAT, WORLD, worldCopyRange };
/** Colormap names accepted by `setColormap()` (plus custom LUTs / color lists). */
export const COLORMAPS = Object.freeze(Object.keys(RAMP));
/** Default per-frame GPU upload budget. */
export const DEFAULT_UPLOAD_BUDGET = Object.freeze({ bytes: 4 * 1024 * 1024, ms: 4 });
/** Default hillshade parameters. */
export const DEFAULT_HILLSHADE = Object.freeze({ enabled: false, azimuth: 315, altitude: 45, strength: 0.65, exaggeration: 1 });
// Seven native inputs use a data and a page-table unit each. Unit 14 holds the colour ramp.
export const TEXTURE_UNITS = Object.freeze(Array.from({length: 15}, (_, i) => i));
const UNITS_EMPTY = Object.freeze([]);
const UNITS_0 = Object.freeze([0]);
const UNITS_01 = Object.freeze([0, 1]);
const UNITS_02 = Object.freeze([0, 2]);
const UNITS_012 = Object.freeze([0, 1, 2]);
const ALL_UNITS_MASK = (1 << TEXTURE_UNITS.length) - 1;
export const TELEMETRY_INTERVAL_MS = 250;

function unitsFromMask(mask) {
  if (mask === 0) return UNITS_EMPTY;
  if (mask === 1) return UNITS_0;
  if (mask === 3) return UNITS_01;
  if (mask === 5) return UNITS_02;
  if (mask === 7) return UNITS_012;
  if (mask === ALL_UNITS_MASK) return TEXTURE_UNITS;
  const units = [];
  for (let u = 0; u < TEXTURE_UNITS.length; u++) if (mask & (1 << u)) units.push(u);
  return units;
}

function hasDirtyPages(renderer) {
  if (!renderer?.pools) return false;
  for (const pool of renderer.pools.values()) {
    const dirty = pool.dirty;
    if (!dirty) continue;
    for (let i = 0; i < dirty.length; i++) if (dirty[i]) return true;
  }
  return false;
}

/**
 * Compute the minimal GLStateGuard scope `{ units, full, upload, draw, ubo }` for a MapLibre
 * frame given the renderer's current state and the pending upload queue prefix within the
 * frame's byte budget. Falls back conservatively to all 15 texture units for manifest/resource
 * setup or any operation whose footprint is unknown.
 */
export function frameGuardScope(renderer, queue, queueHead, budgetBytes, sourceScenes = false) {
  const pending = queue.length - queueHead;
  let full = Boolean(sourceScenes || renderer.mosaicClaims);
  let upload = pending > 0;
  let willDraw = Boolean(renderer.drawsData);
  let unitMask = 0;

  if (pending > 0) {
    let bytes = 0, ops = 0;
    for (let i = queueHead; i < queue.length; i++) {
      const item = queue[i];
      if (ops > 0 && (bytes >= budgetBytes || item.cost + bytes > budgetBytes)) break;
      const op = item.op;
      switch (op?.op) {
        case "scenes":
          if (renderer.installed && renderer.stale) willDraw = true;
          break;
        case "style":
          if (op.lut) unitMask |= 1 << 0;
          break;
        case "strip":
          unitMask |= (1 << 0) | (1 << 2);
          break;
        case "compositePatch":
          unitMask |= 1 << 0;
          break;
        case "stackAnalytics":
          full = true;
          break;
        case "clear":
        case "resetSequence":
          break;
        case "viewportComposite":
        case "layer":
        case "manifest":
        default:
          return { units: TEXTURE_UNITS, full: true, upload: true, draw: true, ubo: true };
      }
      bytes += item.cost;
      ops++;
    }
  }

  if (hasDirtyPages(renderer)) {
    unitMask |= 1 << 2;
    upload = true;
  }

  let ubo = false;
  if (willDraw) {
    if (renderer.viewportComposite) {
      unitMask |= (1 << 0) | (1 << 1);
    } else if (renderer.stack) {
      unitMask |= (1 << 0) | (1 << 1) | (1 << 2);
    } else if (renderer.gpuLayer) {
      ubo = true;
      unitMask |= 1 << 14;
      let maxInputs = 0;
      const scenes = renderer.pagedScenes;
      if (scenes?.length) {
        for (const scene of scenes) {
          const n = (scene.rawLayer ?? renderer.gpuLayer)?.bindings?.length ?? 0;
          if (!n || n > 7) return { units: TEXTURE_UNITS, full, upload: true, draw: true, ubo: true };
          if (n > maxInputs) maxInputs = n;
        }
      } else {
        const n = renderer.gpuLayer.bindings?.length ?? 0;
        if (!n || n > 7) return { units: TEXTURE_UNITS, full, upload: true, draw: true, ubo: true };
        maxInputs = n;
      }
      unitMask |= (1 << (2 * maxInputs)) - 1;
      if (renderer.mosaicClaims && scenes.length >= 2) {
        full = true;
        unitMask |= 1 << 0;
      }
    } else if (renderer.pagedScenes?.length > 0 && renderer.pool?.geometry) {
      unitMask |= renderer.isRgba ? ((1 << 0) | (1 << 2)) : ((1 << 0) | (1 << 1) | (1 << 2));
      if (renderer.mosaicClaims && renderer.pagedScenes.length >= 2) {
        full = true;
        unitMask |= 1 << 0;
      }
    } else {
      return { units: TEXTURE_UNITS, full, upload: true, draw: true, ubo: true };
    }
  }

  return { units: unitsFromMask(unitMask), full, upload, draw: willDraw, ubo };
}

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
// Pack state read by the self-test's readPixels (MapLibre may leave a PIXEL_PACK_BUFFER bound).
const PACK_DEFAULTS = [
  ["PACK_ALIGNMENT", 4],
  ["PACK_ROW_LENGTH", 0],
  ["PACK_SKIP_PIXELS", 0],
  ["PACK_SKIP_ROWS", 0],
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
 * self-test in `onAdd`. Texture (2D and 2D-array) and sampler bindings are tracked per unit. Attribute
 * pointers and divisors are vertex-array state, and the layer sets them on its own
 * vertex arrays only: restoring the binding restores MapLibre's.
 */
export class GLStateGuard {
  constructor(gl, { units = TEXTURE_UNITS } = {}) {
    this.gl = gl;
    this.units = units;
    this.uboPoint = gl.getIndexedParameter ? expressionBinding(gl) : undefined;
    this.saved = null;
    this.savedUnits = null;
    this.verifySaved = null;
    this.depth = 0;
    this.checks = 0;
    this.leaks = 0;
    this.lastLeak = null;
  }

  static snapshot(gl, units = TEXTURE_UNITS, fullOrScope = false, uboPoint) {
    const scope = typeof fullOrScope === "object" && fullOrScope !== null
      ? fullOrScope
      : { full: Boolean(fullOrScope) };
    const full = Boolean(scope.full);
    const upload = full || scope.upload !== false;
    const draw = full || scope.draw !== false;
    const ubo = full || scope.ubo !== false;
    const get = (name) => gl.getParameter(gl[name]);
    const s = {
      activeTexture: get("ACTIVE_TEXTURE"),
      textures: [],
      arrayTextures: [],
      samplers: [],
      full,
      upload,
      draw,
      ubo,
    };
    if (draw) {
      s.program = get("CURRENT_PROGRAM");
      s.vao = get("VERTEX_ARRAY_BINDING");
      s.arrayBuffer = get("ARRAY_BUFFER_BINDING");
      s.elementBuffer = get("ELEMENT_ARRAY_BUFFER_BINDING");
      s.caps = CAPABILITIES.map((name) => gl.isEnabled(gl[name]));
      s.blend = BLEND_PARAMS.map(get);
      s.depthMask = get("DEPTH_WRITEMASK");
      s.colorMask = Array.from(get("COLOR_WRITEMASK") ?? []);
    }
    if (upload) {
      s.unpackBuffer = get("PIXEL_UNPACK_BUFFER_BINDING");
      s.pixelStore = UNPACK_DEFAULTS.map(([name]) => get(name));
    }
    if (ubo && gl.getIndexedParameter && typeof gl.UNIFORM_BUFFER === "number") {
      s.uboPoint = uboPoint ?? expressionBinding(gl);
      s.ubo = get("UNIFORM_BUFFER_BINDING");
      s.indexedUbo = gl.getIndexedParameter(gl.UNIFORM_BUFFER_BINDING, s.uboPoint);
      s.uboStart = gl.getIndexedParameter(gl.UNIFORM_BUFFER_START, s.uboPoint);
      s.uboSize = gl.getIndexedParameter(gl.UNIFORM_BUFFER_SIZE, s.uboPoint);
    }
    if (units.length) {
      for (const unit of units) {
        gl.activeTexture(gl.TEXTURE0 + unit);
        s.textures.push(get("TEXTURE_BINDING_2D"));
        // The page pool is a TEXTURE_2D_ARRAY: its own binding point on each unit.
        s.arrayTextures.push(get("TEXTURE_BINDING_2D_ARRAY"));
        s.samplers.push(get("SAMPLER_BINDING"));
      }
      gl.activeTexture(s.activeTexture);
    }
    if (full) {
      s.renderbuffer = get("RENDERBUFFER_BINDING");
      s.clearStencil = get("STENCIL_CLEAR_VALUE");
      const face = prefix => ["FUNC", "REF", "VALUE_MASK", "WRITEMASK", "FAIL", "PASS_DEPTH_FAIL", "PASS_DEPTH_PASS"]
        .map(name => get(prefix + name));
      s.stencilFront = face("STENCIL_");
      s.stencilBack = face("STENCIL_BACK_");
      s.drawFramebuffer = get("DRAW_FRAMEBUFFER_BINDING");
      s.readFramebuffer = get("READ_FRAMEBUFFER_BINDING");
      s.transformFeedback = get("TRANSFORM_FEEDBACK_BINDING");
      s.transformFeedbackBuffer = get("TRANSFORM_FEEDBACK_BUFFER_BINDING");
      s.viewport = Array.from(get("VIEWPORT") ?? []);
      s.packBuffer = get("PIXEL_PACK_BUFFER_BINDING");
      s.packStore = PACK_DEFAULTS.map(([name]) => get(name));
      s.clearColor = Array.from(get("COLOR_CLEAR_VALUE") ?? []);
    }
    return s;
  }

  static apply(gl, s, units = TEXTURE_UNITS) {
    if (s.draw !== false) {
      // The element binding belongs to the VAO: rebind the VAO first.
      gl.bindVertexArray(s.vao);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, s.elementBuffer);
      gl.bindBuffer(gl.ARRAY_BUFFER, s.arrayBuffer);
      gl.useProgram(s.program);
    }
    if (s.upload !== false) {
      gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, s.unpackBuffer);
    }
    if ("uboPoint" in s) {
      if (s.indexedUbo && s.uboSize) gl.bindBufferRange(gl.UNIFORM_BUFFER, s.uboPoint, s.indexedUbo, s.uboStart, s.uboSize);
      else gl.bindBufferBase(gl.UNIFORM_BUFFER, s.uboPoint, s.indexedUbo);
      gl.bindBuffer(gl.UNIFORM_BUFFER, s.ubo);
    }
    for (let i = 0; i < units.length; i++) {
      const unit = units[i];
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, s.textures[i]);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, s.arrayTextures[i]);
      gl.bindSampler(unit, s.samplers[i]);
    }
    gl.activeTexture(s.activeTexture);
    if (s.upload !== false) {
      UNPACK_DEFAULTS.forEach(([name], i) => gl.pixelStorei(gl[name], s.pixelStore[i]));
    }
    if (s.draw !== false) {
      CAPABILITIES.forEach((name, i) => (s.caps[i] ? gl.enable(gl[name]) : gl.disable(gl[name])));
      gl.blendFuncSeparate(s.blend[0], s.blend[1], s.blend[2], s.blend[3]);
      gl.blendEquationSeparate(s.blend[4], s.blend[5]);
      gl.depthMask(s.depthMask);
      if (s.colorMask.length === 4) gl.colorMask(s.colorMask[0], s.colorMask[1], s.colorMask[2], s.colorMask[3]);
    }
    if (s.full) {
      gl.bindRenderbuffer(gl.RENDERBUFFER, s.renderbuffer);
      gl.clearStencil(s.clearStencil);
      for (const [face, state] of [[gl.FRONT,s.stencilFront],[gl.BACK,s.stencilBack]]) {
        gl.stencilFuncSeparate(face, state[0], state[1], state[2]);
        gl.stencilMaskSeparate(face, state[3]);
        gl.stencilOpSeparate(face, state[4], state[5], state[6]);
      }
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, s.drawFramebuffer);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, s.readFramebuffer);
      gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, s.transformFeedback);
      gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, s.transformFeedbackBuffer);
      if (s.viewport.length === 4) gl.viewport(s.viewport[0], s.viewport[1], s.viewport[2], s.viewport[3]);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, s.packBuffer);
      PACK_DEFAULTS.forEach(([name], i) => gl.pixelStorei(gl[name], s.packStore[i]));
      if (s.clearColor.length === 4) gl.clearColor(s.clearColor[0], s.clearColor[1], s.clearColor[2], s.clearColor[3]);
    }
  }

  /** Keys whose current value differs from snapshot `s` (empty = no leak). */
  static diff(gl, s, units = TEXTURE_UNITS) {
    const now = GLStateGuard.snapshot(gl, units, {
      full: s.full,
      upload: s.upload !== false,
      draw: s.draw !== false,
      ubo: s.ubo !== false,
    }, s.uboPoint);
    const out = [];
    for (const key of Object.keys(s)) {
      const a = s[key], b = now[key];
      if (key === "textures" || key === "arrayTextures" || key === "samplers") {
        a.forEach((v, i) => { if (!sameValue(v, b[i])) out.push(`${key}[${units[i]}]`); });
      } else if (Array.isArray(a) && a.length && typeof a[0] !== "number" && typeof a[0] !== "boolean") {
        a.forEach((v, i) => { if (!sameValue(v, b[i])) out.push(`${key}[${i}]`); });
      } else if (Array.isArray(a) && (key === "pixelStore" || key === "packStore" || key === "caps" || key === "blend")) {
        const names = key === "pixelStore" ? UNPACK_DEFAULTS.map(([n]) => n) : key === "packStore" ? PACK_DEFAULTS.map(([n]) => n)
          : key === "caps" ? CAPABILITIES : BLEND_PARAMS;
        a.forEach((v, i) => { if (!sameValue(v, b[i])) out.push(names[i]); });
      } else if (!sameValue(a, b)) {
        out.push(key);
      }
    }
    return out;
  }

  /** Snapshot now. Nested saves are counted; only the outermost one restores. */
  save(fullOrOptions = false, verify = false) {
    const opts = typeof fullOrOptions === "object" && fullOrOptions !== null
      ? fullOrOptions
      : { full: Boolean(fullOrOptions) };
    if (this.depth++ === 0) {
      const units = opts.units ?? this.units;
      this.savedUnits = units;
      this.saved = GLStateGuard.snapshot(this.gl, units, opts, this.uboPoint);
      const wantVerify = Boolean(verify || opts.verify);
      this.verifySaved = wantVerify && !(units === this.units && this.saved.full)
        ? GLStateGuard.snapshot(this.gl, this.units, true, this.uboPoint)
        : null;
      return;
    }
    const s = this.saved;
    if (!s) return;
    const gl = this.gl;
    const get = (name) => gl.getParameter(gl[name]);
    const wantFull = Boolean(opts.full);
    if ((wantFull || opts.draw !== false) && s.draw === false) {
      s.draw = true;
      s.program = get("CURRENT_PROGRAM");
      s.vao = get("VERTEX_ARRAY_BINDING");
      s.arrayBuffer = get("ARRAY_BUFFER_BINDING");
      s.elementBuffer = get("ELEMENT_ARRAY_BUFFER_BINDING");
      s.caps = CAPABILITIES.map((name) => gl.isEnabled(gl[name]));
      s.blend = BLEND_PARAMS.map(get);
      s.depthMask = get("DEPTH_WRITEMASK");
      s.colorMask = Array.from(get("COLOR_WRITEMASK") ?? []);
    }
    if ((wantFull || opts.upload !== false) && s.upload === false) {
      s.upload = true;
      s.unpackBuffer = get("PIXEL_UNPACK_BUFFER_BINDING");
      s.pixelStore = UNPACK_DEFAULTS.map(([name]) => get(name));
    }
    if ((wantFull || opts.ubo !== false) && s.ubo === false && gl.getIndexedParameter && typeof gl.UNIFORM_BUFFER === "number") {
      s.ubo = true;
      s.uboPoint = this.uboPoint ?? expressionBinding(gl);
      s.ubo = get("UNIFORM_BUFFER_BINDING");
      s.indexedUbo = gl.getIndexedParameter(gl.UNIFORM_BUFFER_BINDING, s.uboPoint);
      s.uboStart = gl.getIndexedParameter(gl.UNIFORM_BUFFER_START, s.uboPoint);
      s.uboSize = gl.getIndexedParameter(gl.UNIFORM_BUFFER_SIZE, s.uboPoint);
    }
    const reqUnits = opts.units ?? this.units;
    const missingUnits = reqUnits.filter((u) => !this.savedUnits.includes(u));
    if (missingUnits.length) {
      const curActive = get("ACTIVE_TEXTURE");
      this.savedUnits = [...this.savedUnits, ...missingUnits];
      for (const unit of missingUnits) {
        gl.activeTexture(gl.TEXTURE0 + unit);
        s.textures.push(get("TEXTURE_BINDING_2D"));
        s.arrayTextures.push(get("TEXTURE_BINDING_2D_ARRAY"));
        s.samplers.push(get("SAMPLER_BINDING"));
      }
      gl.activeTexture(curActive);
    }
    if (wantFull && !s.full) {
      s.full = true;
      s.renderbuffer = get("RENDERBUFFER_BINDING");
      s.clearStencil = get("STENCIL_CLEAR_VALUE");
      const face = (prefix) => ["FUNC", "REF", "VALUE_MASK", "WRITEMASK", "FAIL", "PASS_DEPTH_FAIL", "PASS_DEPTH_PASS"]
        .map((name) => get(prefix + name));
      s.stencilFront = face("STENCIL_");
      s.stencilBack = face("STENCIL_BACK_");
      s.drawFramebuffer = get("DRAW_FRAMEBUFFER_BINDING");
      s.readFramebuffer = get("READ_FRAMEBUFFER_BINDING");
      s.transformFeedback = get("TRANSFORM_FEEDBACK_BINDING");
      s.transformFeedbackBuffer = get("TRANSFORM_FEEDBACK_BUFFER_BINDING");
      s.viewport = Array.from(get("VIEWPORT") ?? []);
      s.packBuffer = get("PIXEL_PACK_BUFFER_BINDING");
      s.packStore = PACK_DEFAULTS.map(([name]) => get(name));
      s.clearColor = Array.from(get("COLOR_CLEAR_VALUE") ?? []);
    }
  }

  /** Restore the outermost snapshot; with `verify`, re-read and count any leaked state. */
  restore(verify = false) {
    if (--this.depth > 0 || !this.saved) return [];
    const s = this.saved, units = this.savedUnits ?? this.units;
    const vs = this.verifySaved;
    this.saved = null;
    this.savedUnits = null;
    this.verifySaved = null;
    if (this.gl.isContextLost?.()) return [];
    GLStateGuard.apply(this.gl, s, units);
    if (!verify) return [];
    this.checks++;
    const leaked = vs
      ? GLStateGuard.diff(this.gl, vs, this.units)
      : GLStateGuard.diff(this.gl, s, units);
    if (leaked.length) {
      this.leaks += leaked.length;
      this.lastLeak = leaked;
    }
    return leaked;
  }

  /** Run `fn` between save() and restore(); restores even when `fn` throws. */
  run(fn, options = {}) {
    this.save(options, Boolean(options.verify));
    try {
      return fn();
    } finally {
      this.restore(Boolean(options.verify));
    }
  }

  /** Default pixel-store state for typed-array uploads (MapLibre may leave FLIP_Y/PREMULTIPLY/ALIGNMENT set). */
  prepareUploads() {
    const gl = this.gl;
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    for (const [name, value] of UNPACK_DEFAULTS) gl.pixelStorei(gl[name], value);
  }

  /** Default pack state for readPixels into a client array (the GLSL self-test). Full-profile saves restore it. */
  prepareReadback() {
    const gl = this.gl;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    for (const [name, value] of PACK_DEFAULTS) gl.pixelStorei(gl[name], value);
  }

  /** The draw state: premultiplied "over", no depth/stencil/scissor/cull, all channels written. */
  prepareDraw(units = this.savedUnits ?? this.units) {
    const gl = this.gl;
    for (const name of CAPABILITIES) if (name !== "BLEND") gl.disable(gl[name]);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.blendEquationSeparate(gl.FUNC_ADD, gl.FUNC_ADD);
    gl.depthMask(false);
    gl.colorMask(true, true, true, true);
    for (const unit of units) gl.bindSampler(unit, null);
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

// Mercator cap clip. v_cap carries (CAP − y, CAP + y) in meters; float32 rounding of the
// interpolated distance must not drop texels that touch ±CAP exactly, so allow 1e-4 m plus
// a few ULPs of the local offset.
const CAP_CLIP_GLSL = `in vec2 v_cap;
in vec2 v_pos;
bool outsideCap() {
  return min(v_cap.x, v_cap.y) < -(1e-4 + 2.4e-7 * abs(v_pos.y));
}`;

export const LAYER_VERTEX_SHADER = `#version 300 es
precision highp float;
precision highp int;
${TILE_INPUTS_GLSL}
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

const layerPagedData = (stack) => `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
precision highp usampler2DArray;
in vec2 v_px;
uniform sampler2D u_lut;
uniform vec2 u_ramp;
uniform float u_opacity, u_origin_y;
uniform int u_max_taps;
uniform bool u_bilinear, u_discrete;
uniform vec4 u_hillshade;
uniform vec3 u_light;
out vec4 color;
${CAP_CLIP_GLSL}
${COLOR_LOOKUP_GLSL}
${PAGED_ADDRESSING_GLSL}
${pagedScalarSampling(stack)}
// Lambertian relief on level l (see relief() in LAYER_DATA_SHADER): Horn's kernel on the
// level's renormalised bilinear samples, which cross page boundaries like any other tap.
// ldx, ldy are the level-texel screen derivatives.
float relief(int l, vec2 ldx, vec2 ldy, vec2 pdx, vec2 pdy) {
  mat2 T = mat2(ldx, ldy), P = mat2(pdx, pdy);
  float dt = determinant(T);
  if (abs(dt) < 1e-20) return 1.;
  mat2 J = P * inverse(T);
  float dj = determinant(J);
  if (abs(dj) < 1e-20) return 1.;
  vec2 x = levelX(l, v_px);
  // The centre belongs to this level even in the blend band. Use it for any
  // missing neighbours so a difference between overview elevations adds no slope.
  float e[9], centre = 0.;
  for (int k = 0; k < 9; ++k) {
    int i = (k + 4) % 9;
    e[i] = centerValue(l, x + vec2(float(i % 3 - 1), float(i / 3 - 1)), centre);
    if (k == 0) centre = e[i];
  }
  vec2 g = vec2((e[2] + 2.*e[5] + e[8]) - (e[0] + 2.*e[3] + e[6]), (e[6] + 2.*e[7] + e[8]) - (e[0] + 2.*e[1] + e[2])) / 8.;
  vec2 slope = inverse(transpose(J)) * g * cosh((u_origin_y + v_pos.y) / 6378137.) * u_hillshade.y;
  vec3 n = normalize(vec3(-slope, 1.));
  float lit = dot(n, u_light) / max(u_light.z, .05);
  return mix(1., clamp(lit, 0., 1.6), u_hillshade.x);
}
void main() {
  // Derivatives must be evaluated before any non-uniform exit.
  vec2 dx = dFdx(v_px), dy = dFdy(v_px);
  vec2 pdx = dFdx(v_pos), pdy = dFdy(v_pos);
  if (outsideCap()) discard;
  int l;
  float value, blend;
  // Absent: nothing resident here yet. Nodata: authoritative, the basemap shows through.
  if (sampleLevels(v_px, dx, dy, u_bilinear && !u_discrete, value, l, blend) != PRESENT) discard;
  vec4 c;
  if (u_discrete) {
    float r = floor(value + 0.5);
    if (r < 0. || r > 255.) discard;
    c = texelFetch(u_lut, ivec2(int(r), 0), 0);
  } else {
    c = lutColor(rampIndex(value));
  }
  vec3 rgb = c.rgb;
  // Class IDs are not elevations: categorical rasters are never shaded.
  if (!u_discrete && u_hillshade.z > 0.) {
    float shade = 1.;
    for (int k = 0; k <= int(blend > 0.); ++k) {
      vec2 s = u_level_map[l+k].zw;
      float light = relief(l+k, s*dx, s*dy, pdx, pdy);
      shade = k == 0 ? light : mix(shade, light, blend);
    }
    rgb = clamp(rgb * shade, 0., 1.);
  }
  float a = c.a * u_opacity;
  if (a <= 0.) discard;
  // MapLibre composites premultiplied color with ONE, ONE_MINUS_SRC_ALPHA.
  color = vec4(rgb * a, a);
}`;

export const LAYER_PAGED_DATA_SHADER = layerPagedData(false);

export const LAYER_PAGED_RGBA_SHADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
precision highp sampler2DArray;
in vec2 v_px;
uniform float u_opacity;
uniform bool u_bilinear, u_discrete;
uniform int u_max_taps;
out vec4 color;
${CAP_CLIP_GLSL}
${PAGED_ADDRESSING_GLSL}
${PAGED_RGBA_SAMPLING_GLSL}
void main() {
  vec2 dx = dFdx(v_px), dy = dFdy(v_px);
  if (outsideCap()) discard;
  int l;
  float blend;
  vec3 rgb;
  if (sampleLevels(v_px, dx, dy, u_bilinear && !u_discrete, rgb, l, blend) != PRESENT) discard;
  color = vec4(rgb * u_opacity, u_opacity);
}`;

// ---------------------------------------------------------------------------------------------
// GPU side: the native tile cache replayed on MapLibre's context
// ---------------------------------------------------------------------------------------------

/**
 * The region of PagedView.stripVisible for one MapLibre frame: per world copy of a scene at
 * origin (ox, oy), the six clip-space frustum planes (the four sides and near/far, -w <= z <= w:
 * under high pitch the far plane cuts ground the sides still hold) and the Mercator cap, as
 * planes over the scene's origin-relative metres. `u64` is relativeMatrix(m, center). `copies`
 * are the world-copy indices the frame drew (`drawLayer(...).copies`): the draw's cull is
 * reused, not repeated. `region.at(x, y)` is the plane set of one origin at world (x, y). The
 * returned lists are scratch: the next call reuses them.
 */
export function frustumRegion(u64, center, copies) {
  const ks = [...copies], sides = [];
  for (const i of [0, 1, 2]) {
    for (const s of [1, -1]) sides.push([u64[3] + s * u64[i], u64[7] + s * u64[4 + i], u64[15] + s * u64[12 + i]]);
  }
  const slot = () => [[0, 1, 0], [0, -1, 0], ...sides.map(([a, b]) => [a, b, 0])];
  const fill = (planes, x, y) => {
    const dx = x - center[0], dy = y - center[1];
    planes[0][2] = y + CAP;
    planes[1][2] = CAP - y;
    for (let i = 0; i < 6; i++) planes[2 + i][2] = sides[i][0] * dx + sides[i][1] * dy + sides[i][2];
    return planes;
  };
  const slots = ks.map(slot), single = slot();
  const region = (ox, oy) => {
    for (let i = 0; i < ks.length; i++) fill(slots[i], ox + ks[i] * WORLD, oy);
    return slots;
  };
  region.at = (x, y) => fill(single, x, y);
  return region;
}

/**
 * NativeRenderer sharing page commands, uploads and sampling with standalone mode. Its
 * passes draw into MapLibre's framebuffer. The caller owns GL state hygiene.
 */
export class SharedTileRenderer extends NativeRenderer {

  constructor(gl, caps, ledger = new GpuLedger(), options = {}) {
    super(gl, (format, w, h) => createTexture(gl, format, w, h), caps, ledger,
      { programs: false, pagedNative: options.pagedNative !== false });
    // Assigned one at a time so a failed link frees every program linked before it.
    this.rawSources = [LAYER_VERTEX_SHADER, LAYER_PAGED_DATA_SHADER, LAYER_PAGED_RGBA_SHADER];
    this.passes = {};
    try {
      this.passes.mesh = linkPass(gl, MESH_OVERLAY_FS, LAYER_VERTEX_SHADER);
      if (this.pagedEnabled) {
        this.passes.pagedData = initPagedPass(gl, linkPass(gl, LAYER_PAGED_DATA_SHADER, LAYER_VERTEX_SHADER));
        this.passes.pagedRgba = initPagedPass(gl, linkPass(gl, LAYER_PAGED_RGBA_SHADER, LAYER_VERTEX_SHADER));
      }
    } catch (error) {
      this.dispose();
      throw error;
    }
  }

  /** Bytes of an op on the relay wire: what the worker counted and the host acknowledges. */
  static wireBytes(op) {
    if (op.op === "strip" || op.op === "compositePatch") return op.values.byteLength;
    if (op.op === "manifest") return op.bytes.byteLength;
    if (op.op === "style") return op.lut ? op.lut.byteLength : 0;
    return 0;
  }

  /**
   * Bytes an op contributes to the per-frame upload budget: its wire bytes, and for a
   * Manifest v4 that (re)creates the page pool, the pool and its page table. The driver
   * zero-fills that storage, so the allocation gets a frame's budget to itself.
   */
  static cost(op) {
    const wire = SharedTileRenderer.wireBytes(op);
    if (op.op === "viewportComposite") return op.width * op.height * 4;
    if (op.op !== "manifest") return wire;
    let bytes = wire;
    for (const command of poolCommands(op.bytes)) {
      const geometry = poolGeometry(command);
      bytes += poolBytes(geometry) + pageTableBytes(geometry);
    }
    return bytes;
  }

  /**
   * Execute one relayed op: the worker's layer/style/strip calls and Rust's Manifest v4 command
   * streams. A strip or composite patch returns whether any of its texels were written.
   */
  apply(op) {
    switch (op.op) {
      case "scenes": this.setScenes(op.keys); return;
      case "layer": this.layer(op.sources, op.expr, op.rgba); return;
      case "style": this.style(op.min, op.max, op.bilinear, op.lut, op.discrete); return;
      // The manifest header's sequence number is checked before anything is applied (strict order).
      case "manifest": this.rawQuery = op.query; this.manifest(op.bytes); return;
      case "viewportComposite": this.beginViewportComposite(op.bounds,op.width,op.height); return;
      case "compositePatch": this.uploadCompositePatch(op.rect,op.values); return true;
      case "strip": return this.upload(op.desc, op.values);
      case "clear": this.clear(); return;
      case "resetSequence": this.resetSequence(); return;
      default: throw Error(`Unknown relay op ${op.op}`);
    }
  }

  /**
   * Draw each visible scene and its world copies in one instanced data pass.
   * Mosaics claim pixels in a private target before one premultiplied composite.
   */
  drawLayer(frame) {
    this.rawPass?.beginFrame();
    if (this.viewportComposite && !this.stale) {
      this.drawComposite(frame.u32,frame.center,frame.opacity);
      return { draws:1,instances:1,scenesDrawn:1,culled:0,copies:new Set([0]),flashing:false };
    }
    if (!(this.mosaicClaims && this.pagedScenes.length >= 2)) {
      this.releaseClaimTarget();
      return this.drawScenes(frame);
    }
    const gl = this.gl;
    const destination = gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING);
    const vp = gl.getParameter(gl.VIEWPORT);
    const x = vp?.[0] ?? 0, y = vp?.[1] ?? 0;
    const width = (vp?.[2] > 0 ? vp[2] : gl.drawingBufferWidth) || 1;
    const height = (vp?.[3] > 0 ? vp[3] : gl.drawingBufferHeight) || 1;
    const target = this.ensureClaimTarget(width, height);
    if (!target) {
      return { draws: 0, instances: 0, culled: 0, copies: new Set(), flashing: false, claimTarget: "budget-exceeded" };
    }
    let stats;
    withDrawTarget(gl, target.fbo, destination, () => {
      gl.viewport(0, 0, width, height);
      gl.disable(gl.BLEND);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      this.beginClaims("private");
      try {
        stats = this.drawScenes({...frame, opacity: 1});
      } finally {
        gl.disable(gl.STENCIL_TEST);
        gl.viewport(x, y, width, height);
      }
    });
    const copy = this.passes.composite;
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(copy.p);
    gl.uniform1i(copy.u_image, 0);
    gl.uniform2i(copy.u_offset, x, y);
    gl.uniform1f(copy.u_opacity, frame.opacity);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, target.tex);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return {...stats, claimTarget: "private"};
  }

  ensureClaimTarget(width, height) {
    const gl = this.gl;
    if (this.claim?.width === width && this.claim?.height === height) return this.claim;
    this.releaseClaimTarget();
    const bytes = width * height * 8;
    if (this.gpuBytes + bytes > this.byteCap) return null;
    this.passes.composite ??= linkPass(gl, `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D u_image;
uniform ivec2 u_offset;
uniform float u_opacity;
out vec4 color;
void main() { color = u_opacity * texelFetch(u_image, ivec2(gl_FragCoord.xy) - u_offset, 0); }`, PAN_COPY_VS);
    const target = this.claim = {width,height,bytes:0};
    try {
      gl.activeTexture(gl.TEXTURE0);
      target.tex = this.texture(gl.RGBA8, width, height);
      target.fbo = gl.createFramebuffer();
      target.stencil = gl.createRenderbuffer();
      if (!target.fbo || !target.stencil) throw Error("Cannot allocate mosaic claim target");
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, target.fbo);
      gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target.tex, 0);
      gl.bindRenderbuffer(gl.RENDERBUFFER, target.stencil);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH24_STENCIL8, width, height);
      gl.framebufferRenderbuffer(gl.DRAW_FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, target.stencil);
      if (gl.checkFramebufferStatus(gl.DRAW_FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw Error("Incomplete mosaic claim target");
      target.bytes = bytes;
      this.account(bytes);
      return target;
    } catch (error) {
      this.releaseClaimTarget();
      throw error;
    }
  }

  releaseClaimTarget() {
    const target = this.claim;
    if (!target) return;
    const gl = this.gl;
    gl.deleteFramebuffer(target.fbo);
    gl.deleteRenderbuffer(target.stencil);
    gl.deleteTexture(target.tex);
    this.account(-target.bytes);
    this.claim = null;
  }

  clear() {
    this.releaseClaimTarget();
    super.clear();
  }

  drawScenes(frame) {
    const gl = this.gl, now = performance.now(), origins = this.origins, runs = this.runs;
    const { u64, u32, center, x0, x1, opacity, hillshade, light, showMesh, maxCopies } = frame;
    this.rawPass?.beginFrame();
    const pass = this.stack && this.drawsPaged
      ? (this.passes.stack ??= initPagedPass(gl, linkPass(gl, layerPagedData(true), LAYER_VERTEX_SHADER)))
      : this.gpuLayer && this.drawsPaged ? this.rawPass.pass() : this.isRgba ? this.passes.pagedRgba : this.passes.pagedData;
    const stats = { draws: 0, instances: 0, culled: 0, copies: new Set(), flashing: false };
    // Cull every world copy in doubles and stage the survivors' camera-relative df64
    // origins once: both passes draw the same instances.
    origins.begin();
    runs.length = 0;
    for (const t of (this.drawsPaged ? (this.stack ? [this.paged] : this.pagedScenes) : [])) {
      const [ox, oy] = t.origin, [left, bottom, right, top] = t.bbox;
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
      const first = origins.count;
      for (let k = k0; k <= k1; k++) {
        const rx = ox + k * WORLD - center[0], ry = oy - center[1];
        if (outsideFrustum(u64, rx, ry, left, bottom, right, top)) {
          stats.culled++;
          continue;
        }
        const [hx, lx] = splitDf64(rx), [hy, ly] = splitDf64(ry);
        origins.push(hx, hy, lx, ly);
        stats.copies.add(k || 0); // normalize −0
      }
      const copies = origins.count - first;
      if (copies) runs.push(t, origins.run(first), copies);
    }
    this.frame.draws = this.frame.instances = this.frame.scenesDrawn = 0;
    origins.bind();
    this.passContext.beginFrame({
      matrix: u32,
      opacity,
      ...(this.isRgba ? {} : {
        hillshade: [hillshade.strength, hillshade.exaggeration, hillshade.enabled ? 1 : 0, 0],
        light,
      }),
    });
    try {
      for (const p of showMesh ? [pass, this.passes.mesh] : [pass]) {
        // A paged view with nothing to draw binds nothing.
        if (!runs.length) break;
        if (this.mosaicClaims && p !== pass) {
          gl.disable(gl.STENCIL_TEST);
          gl.enable(gl.BLEND);
        }
        if (p !== pass) this.passContext.usePass(p);
        let scene = null;
        for (let j = 0; j < runs.length; j += 3) {
          const t = runs[j], oy = t.origin[1];
          if (t.geometry !== scene) gl.bindVertexArray((scene = t.geometry).vao);
          let active = p;
          if (p === pass) {
            if (t.rawLayer && t.rawLayer !== this.gpuLayer) active = this.rawPass.pass(t.rawLayer);
            if (this.passContext.usePass(active)) {
              this.bindPagedPass(active, t);
              gl.activeTexture(gl.TEXTURE0);
            } else {
              this._bindScene(active, t);
            }
            this.frame.scenesDrawn++;
            if (!this.isRgba) gl.uniform1f(active.u_origin_y, oy);
          } else {
            // The mesh overlay: the scene's tessellation, every row counted as arrived.
            gl.uniform2f(p.u_size, t.size[0], t.size[1]);
            gl.uniform1f(p.u_ready, t.size[1]);
            gl.uniform1f(p.u_cells, t.cells);
            const fade = t.flash ? Math.max(0, 1 - (now-t.flash.at)/300) : 0;
            gl.uniform3f(p.u_strip, t.flash?.y ?? 0, t.flash?.end ?? 0, fade);
            stats.flashing ||= fade > 0;
          }
          if (active.u_cap) gl.uniform2f(active.u_cap, CAP - oy, CAP + oy);
          this.drawCopies(t, runs[j + 1], runs[j + 2], active);
        }
      }
    } finally {
      this.passContext.endFrame();
      gl.bindVertexArray(null);
    }
    stats.draws = this.frame.draws;
    stats.instances = this.frame.instances;
    stats.scenesDrawn = this.frame.scenesDrawn;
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
    name: typeof rampKind === "string" ? rampKind : COLORMAPS[rampKind] };
}

export function normalizeHillshade(base, value) {
  const patch = typeof value === "boolean" ? { enabled: value } : value ?? {};
  if (typeof patch !== "object") throw new TypeError("setHillshade() takes a boolean or an options object");
  const out = { ...base, ...patch };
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

// Resolve every input on the map page before the worker can interpret a
// relative path against its own module URL. normalizeMosaic owns these copies.
export function resolveSceneUrls(scenes) {
  for (const scene of scenes) {
    for (const input of scene.inputs) {
      [input.url] = parseSourceUrls([input.url], globalThis.location?.href);
    }
  }
  return scenes;
}

export function normalizeSource(source) {
  if (typeof source === "string" || Array.isArray(source)) source = { url: source };
  if (!source || typeof source !== "object") throw new TypeError("A source needs `url` (string or array of band URLs)");
  if (source.scenes || source.mosaic) {
    const scenes = resolveSceneUrls(normalizeMosaic(source.scenes ?? source.mosaic));
    const normalized = normalizeSource({...source, mosaic: undefined, scenes: undefined,
      urls: scenes[0].inputs.map(input => input.url)});
    return {...normalized, scenes};
  }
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

export function normalizeRange(range) {
  if (range === "auto" || range === undefined || range === null) return { auto: true, vmin: null, vmax: null };
  const [lo, hi] = Array.isArray(range) ? range : [range.min, range.max];
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || !(hi > lo)) {
    throw new RangeError("range must be [min, max] with finite min < max, or \"auto\"");
  }
  return { auto: false, vmin: lo, vmax: hi };
}

export const filterName = (resample) => (resample === 1 ? "bilinear" : "nearest");
/** Stretch used for RGB sources when no `range` is given (RGB emits no sketch for "auto"). */
export const RGB_DEFAULT_RANGE = Object.freeze([0, 255]);

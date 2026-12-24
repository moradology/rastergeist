// Test doubles for js/tests/maplibre_layer.test.mjs (no node:test import, so CI does not run it
// as a suite): a strict WebGL2 state machine that records every mutation and validates the
// state each upload and draw sees, a MapLibre map double, a scripted relay worker, a native
// manifest builder and MapLibre's camera matrix (v4 `customLayerMatrix` / v5 `mainMatrix`).

import { RelayForwarder } from "../host/relay.js";

// ------------------------------------------------------------------------------------------
// Strict WebGL2 mock
// ------------------------------------------------------------------------------------------

export const GL = {
  NO_ERROR: 0, INVALID_ENUM: 0x500, INVALID_VALUE: 0x501, INVALID_OPERATION: 0x502,
  FRONT: 0x404, BACK: 0x405, KEEP: 0x1e00, INCR: 0x1e02, EQUAL: 0x202, ALWAYS: 0x207,
  RENDERBUFFER: 0x8d41, RENDERBUFFER_BINDING: 0x8ca7, DEPTH24_STENCIL8: 0x88f0, DEPTH_STENCIL_ATTACHMENT: 0x821a,
  STENCIL_CLEAR_VALUE: 0xb91, STENCIL_BUFFER_BIT: 0x400,
  STENCIL_FUNC: 0xb92, STENCIL_REF: 0xb97, STENCIL_VALUE_MASK: 0xb93, STENCIL_WRITEMASK: 0xb98,
  STENCIL_FAIL: 0xb94, STENCIL_PASS_DEPTH_FAIL: 0xb95, STENCIL_PASS_DEPTH_PASS: 0xb96,
  STENCIL_BACK_FUNC: 0x8800, STENCIL_BACK_REF: 0x8ca3, STENCIL_BACK_VALUE_MASK: 0x8ca4, STENCIL_BACK_WRITEMASK: 0x8ca5,
  STENCIL_BACK_FAIL: 0x8801, STENCIL_BACK_PASS_DEPTH_FAIL: 0x8802, STENCIL_BACK_PASS_DEPTH_PASS: 0x8803,
  POINTS: 0, TRIANGLES: 4, ZERO: 0, ONE: 1, SRC_ALPHA: 0x302, ONE_MINUS_SRC_ALPHA: 0x303, DST_ALPHA: 0x304,
  ONE_MINUS_DST_ALPHA: 0x305, DST_COLOR: 0x306, FUNC_ADD: 0x8006, FUNC_SUBTRACT: 0x800a, FUNC_REVERSE_SUBTRACT: 0x800b,
  BLEND_EQUATION_RGB: 0x8009, BLEND_EQUATION_ALPHA: 0x883d, BLEND_DST_RGB: 0x80c8, BLEND_SRC_RGB: 0x80c9,
  BLEND_DST_ALPHA: 0x80ca, BLEND_SRC_ALPHA: 0x80cb,
  ARRAY_BUFFER: 0x8892, ELEMENT_ARRAY_BUFFER: 0x8893, ARRAY_BUFFER_BINDING: 0x8894, ELEMENT_ARRAY_BUFFER_BINDING: 0x8895,
  PIXEL_UNPACK_BUFFER: 0x88ec, PIXEL_UNPACK_BUFFER_BINDING: 0x88ef,
  PIXEL_PACK_BUFFER: 0x88eb, PIXEL_PACK_BUFFER_BINDING: 0x88ed,
  UNIFORM_BUFFER: 0x8a11, UNIFORM_BUFFER_BINDING: 0x8a28, UNIFORM_BUFFER_START: 0x8a29, UNIFORM_BUFFER_SIZE: 0x8a2a,
  MAX_UNIFORM_BUFFER_BINDINGS: 0x8a2f, MAX_UNIFORM_BLOCK_SIZE: 0x8a30, UNIFORM_BUFFER_OFFSET_ALIGNMENT: 0x8a34,
  MAX_TEXTURE_IMAGE_UNITS: 0x8872,
  PACK_ALIGNMENT: 0x0d05, PACK_ROW_LENGTH: 0x0d02, PACK_SKIP_ROWS: 0x0d03, PACK_SKIP_PIXELS: 0x0d04, STATIC_DRAW: 0x88e4, STREAM_READ: 0x88e1,
  DYNAMIC_DRAW: 0x88e8,
  TRANSFORM_FEEDBACK_BUFFER: 0x8c8e, TRANSFORM_FEEDBACK_BUFFER_BINDING: 0x8c8f,
  CULL_FACE: 0x0b44, BLEND: 0x0be2, DITHER: 0x0bd0, STENCIL_TEST: 0x0b90, DEPTH_TEST: 0x0b71, SCISSOR_TEST: 0x0c11,
  POLYGON_OFFSET_FILL: 0x8037, SAMPLE_ALPHA_TO_COVERAGE: 0x809e, RASTERIZER_DISCARD: 0x8c89,
  VIEWPORT: 0x0ba2, COLOR_CLEAR_VALUE: 0x0c22, COLOR_WRITEMASK: 0x0c23, DEPTH_WRITEMASK: 0x0b72,
  UNPACK_ALIGNMENT: 0x0cf5, UNPACK_ROW_LENGTH: 0x0cf2, UNPACK_SKIP_ROWS: 0x0cf3, UNPACK_SKIP_PIXELS: 0x0cf4,
  UNPACK_IMAGE_HEIGHT: 0x806e, UNPACK_SKIP_IMAGES: 0x806d, UNPACK_FLIP_Y_WEBGL: 0x9240,
  UNPACK_PREMULTIPLY_ALPHA_WEBGL: 0x9241, UNPACK_COLORSPACE_CONVERSION_WEBGL: 0x9243,
  MAX_ARRAY_TEXTURE_LAYERS: 0x88ff, MAX_3D_TEXTURE_SIZE: 0x8073, TEXTURE_2D_ARRAY: 0x8c1a, TEXTURE_BINDING_2D_ARRAY: 0x8c1d,
  RGBA_INTEGER: 0x8d99, IMPLEMENTATION_COLOR_READ_TYPE: 0x8b9a, IMPLEMENTATION_COLOR_READ_FORMAT: 0x8b9b,
  MAX_TEXTURE_SIZE: 0x0d33, TEXTURE_2D: 0x0de1, UNSIGNED_BYTE: 0x1401, SHORT: 0x1402, UNSIGNED_SHORT: 0x1403, UNSIGNED_INT: 0x1405,
  FLOAT: 0x1406, RGBA: 0x1908, RED: 0x1903, RED_INTEGER: 0x8d94, R32UI: 0x8236, R8UI: 0x8232, R16UI: 0x8234, R16I: 0x8233, R32F: 0x822e, RGBA8: 0x8058, R8: 0x8229,
  FRAGMENT_SHADER: 0x8b30, VERTEX_SHADER: 0x8b31, COMPILE_STATUS: 0x8b81, LINK_STATUS: 0x8b82, ACTIVE_UNIFORMS: 0x8b86,
  CURRENT_PROGRAM: 0x8b8d, NEAREST: 0x2600, LINEAR: 0x2601, TEXTURE_MAG_FILTER: 0x2800, TEXTURE_MIN_FILTER: 0x2801,
  TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803, CLAMP_TO_EDGE: 0x812f,
  TEXTURE0: 0x84c0, ACTIVE_TEXTURE: 0x84e0, TEXTURE_BINDING_2D: 0x8069, SAMPLER_BINDING: 0x8919,
  VERTEX_ARRAY_BINDING: 0x85b5,
  FRAMEBUFFER: 0x8d40, READ_FRAMEBUFFER: 0x8ca8, DRAW_FRAMEBUFFER: 0x8ca9, DRAW_FRAMEBUFFER_BINDING: 0x8ca6,
  READ_FRAMEBUFFER_BINDING: 0x8caa, COLOR_ATTACHMENT0: 0x8ce0, FRAMEBUFFER_COMPLETE: 0x8cd5,
  TRANSFORM_FEEDBACK: 0x8e22, TRANSFORM_FEEDBACK_BINDING: 0x8e25, TRANSFORM_FEEDBACK_ACTIVE: 0x8e24,
  INTERLEAVED_ATTRIBS: 0x8c8c, HIGH_FLOAT: 0x8df2, HIGH_INT: 0x8df5, COLOR_BUFFER_BIT: 0x4000,
};
for (let i = 1; i < 8; i++) GL[`TEXTURE${i}`] = GL.TEXTURE0 + i;

const ENABLE_CAPS = ["BLEND", "CULL_FACE", "DEPTH_TEST", "DITHER", "POLYGON_OFFSET_FILL", "SAMPLE_ALPHA_TO_COVERAGE",
  "SCISSOR_TEST", "STENCIL_TEST", "RASTERIZER_DISCARD"];
const PIXEL_STORE = ["UNPACK_ALIGNMENT", "UNPACK_ROW_LENGTH", "UNPACK_SKIP_ROWS", "UNPACK_SKIP_PIXELS",
  "UNPACK_IMAGE_HEIGHT", "UNPACK_SKIP_IMAGES", "UNPACK_FLIP_Y_WEBGL", "UNPACK_PREMULTIPLY_ALPHA_WEBGL",
  "UNPACK_COLORSPACE_CONVERSION_WEBGL", "PACK_ALIGNMENT", "PACK_ROW_LENGTH", "PACK_SKIP_ROWS", "PACK_SKIP_PIXELS"];
const UNITS = 16;

// Attribute locations of the tile vertex shaders (TILE_INPUTS_GLSL): per-vertex, then per-instance.
// Shared with the worker tests' mock (gl_mock.mjs), like the two fetch helpers below.
export const VERTEX_ATTRIBUTES = [0, 1, 2], INSTANCE_ATTRIBUTES = [3, 4];

/** The two floats attribute `a` ({ buffer: { store }, stride, offset }) fetches for `element`, or null past its buffer. */
export function attributeWords(a, element) {
  const at = a.offset + element * (a.stride || 8);
  return at + 8 <= a.buffer.store.length ? Array.from(new Float32Array(a.buffer.store.slice(at, at + 8).buffer)) : null;
}

/**
 * What an instanced indexed tile draw fetches through `attribute(location)` and the element
 * buffer bytes `elements`: `vertices` holds [off_hi.xy, off_lo.xy, px.uv] for every drawn
 * index and `origins` [hi.xy, lo.xy] for every instance. `error` names a fetch past a buffer.
 */
export function tileDrawFetch(attribute, elements, width, offset, count, instances) {
  if (offset + count * width > elements.length) return { error: "index range past the element buffer" };
  const indices = new (width === 4 ? Uint32Array : Uint16Array)(elements.slice(offset, offset + count * width).buffer);
  const words = (locations, element) => locations.flatMap((i) => attributeWords(attribute(i), element) ?? [null]);
  const vertices = Array.from(indices, (index) => words(VERTEX_ATTRIBUTES, index));
  const origins = Array.from({ length: instances }, (_, i) => words(INSTANCE_ATTRIBUTES, Math.floor(i / attribute(INSTANCE_ATTRIBUTES[0]).divisor)));
  if (vertices.flat().includes(null)) return { error: "an index past the vertex buffer" };
  if (origins.flat().includes(null)) return { error: "an instance past the origin buffer" };
  return { vertices, origins };
}

/** DF64_GLSL's relativePosition() for one coordinate, every operation rounded to binary32. */
export function df64Sum(originHi, originLo, offHi, offLo) {
  const f = Math.fround, sum = f(originHi + offHi), b = f(sum - originHi), a = f(sum - b);
  return f(sum + f(f(f(originHi - a) + f(offHi - b)) + f(originLo + offLo)));
}

function uniformNames(source) {
  const names = [];
  for (const m of source.matchAll(/^\s*uniform\s+(?:(?:highp|mediump|lowp)\s+)?\w+\s+([^;]+);/gm)) {
    for (const n of m[1].split(",")) names.push(n.trim().replace(/\[.*$/, ""));
  }
  return names;
}

class MockObject {
  constructor(type, id, gen) { this.type = type; this.id = id; this.gen = gen; this.deleted = false; }
}

/**
 * Strict WebGL2 state machine. Every mutating call is logged; `state()` returns a canonical
 * snapshot of all tracked state for deep comparison; `violations` collects uploads with
 * non-default unpack state, draws with non-compositing state, use of deleted objects, etc.
 *
 * Vertex arrays own their element buffer, attribute pointers and divisors, and buffers keep
 * their bytes: an instanced draw is validated against what it would fetch (index range,
 * per-vertex and per-instance attributes) and records the df64 origin of each instance.
 *
 * The page pool (Manifest v4) is a TEXTURE_2D_ARRAY: array textures have their own binding per
 * unit, texStorage3D / texSubImage3D keep a small backing store (so tests can read which pool
 * texel a strip segment reached), and a paged draw is checked for its pool and page table.
 */
export class MockWebGL2 {
  constructor({ width = 1024, height = 768, selfTestPixel = [37, 149, 213, 255], pagedPixel = [201, 83, 19, 255],
    maxArrayTextureLayers = 2048, df64 = true, failLink = 0, rawInputs = false, readFormat = GL.RGBA_INTEGER } = {}) {
    Object.assign(this, GL);
    // The implementation-chosen integer read pair of an R32UI read framebuffer: RGBA_INTEGER
    // (the mandatory pair only) or RED_INTEGER (single-component reads accepted too).
    this.readFormat = readFormat;
    // Every integer pool readback: { format, w, h, bytes, rowLength, offset }.
    this.readbacks = [];
    this.rawInputs = rawInputs;
    if (rawInputs) {
      this.getIndexedParameter = (pname, index) => {
        const slot = this.s.indexedUbo.get(index);
        if (pname === GL.UNIFORM_BUFFER_BINDING) return slot?.buffer ?? null;
        if (pname === GL.UNIFORM_BUFFER_START) return slot?.offset ?? 0;
        if (pname === GL.UNIFORM_BUFFER_SIZE) return slot?.size ?? 0;
        return null;
      };
    }
    this.drawingBufferWidth = width;
    this.drawingBufferHeight = height;
    this.canvas = { width, height };
    this.selfTestPixel = selfTestPixel;
    // What the paged addressing probe reads back (programs.js verifyPagedAddressing).
    this.pagedPixel = pagedPixel;
    this.maxArrayTextureLayers = maxArrayTextureLayers;
    this.df64 = df64;
    this.failLink = failLink; // 1-based index of a linkProgram call that reports LINK_STATUS false
    this.links = 0;
    this.calls = [];
    this.violations = [];
    this.draws = [];
    this.uploads = [];
    this.objects = [];
    this.nextId = 1;
    this.generation = 0;
    this.lost = false;
    this.resetState();
  }

  resetState() {
    this.defaultVao = { type: "VertexArray", elementBuffer: null, attributes: new Map(), default: true };
    this.s = {
      program: null, vao: null, arrayBuffer: null, unpackBuffer: null, packBuffer: null, tfBuffer: null, ubo: null,
      indexedUbo: new Map(),
      activeTexture: GL.TEXTURE0,
      textures: Array.from({ length: UNITS }, () => null), samplers: Array.from({ length: UNITS }, () => null),
      arrayTextures: Array.from({ length: UNITS }, () => null),
      pixel: { UNPACK_ALIGNMENT: 4, UNPACK_ROW_LENGTH: 0, UNPACK_SKIP_ROWS: 0, UNPACK_SKIP_PIXELS: 0,
        UNPACK_IMAGE_HEIGHT: 0, UNPACK_SKIP_IMAGES: 0, UNPACK_FLIP_Y_WEBGL: false,
        UNPACK_PREMULTIPLY_ALPHA_WEBGL: false, UNPACK_COLORSPACE_CONVERSION_WEBGL: 0x9244,
        PACK_ALIGNMENT: 4, PACK_ROW_LENGTH: 0, PACK_SKIP_ROWS: 0, PACK_SKIP_PIXELS: 0 },
      caps: Object.fromEntries(ENABLE_CAPS.map((k) => [k, k === "DITHER"])),
      blend: [GL.ONE, GL.ZERO, GL.ONE, GL.ZERO, GL.FUNC_ADD, GL.FUNC_ADD],
      depthMask: true, colorMask: [true, true, true, true],
      viewport: [0, 0, this.drawingBufferWidth, this.drawingBufferHeight], clearColor: [0, 0, 0, 0],
      renderbuffer:null, stencilClear:0, stencil:{},
      drawFbo: null, readFbo: null, tf: null,
    };
    this.stencilFunc(GL.ALWAYS,0,255);
    this.stencilMask(255);
    this.stencilOp(GL.KEEP,GL.KEEP,GL.KEEP);
  }

  // ---- bookkeeping
  log(name, args) { this.calls.push([name, ...args]); }
  violate(msg) { this.violations.push(msg); }
  make(type, extra = {}) {
    if (this.lost) return null;
    const o = Object.assign(new MockObject(type, this.nextId++, this.generation), extra);
    this.objects.push(o);
    return o;
  }
  alive(o) { return o instanceof MockObject && !o.deleted && o.gen === this.generation; }
  check(o, type, what) {
    if (o === null) return true;
    if (!(o instanceof MockObject) || o.type !== type) { this.violate(`${what}: not a ${type}`); return false; }
    if (!this.alive(o)) { this.violate(`${what}: ${type}#${o.id} is deleted or from a lost context`); return false; }
    return true;
  }
  /** Live (created, not deleted, current generation) objects with id >= sinceId, by type. */
  live(sinceId = 0) {
    const out = {};
    for (const o of this.objects) if (this.alive(o) && o.id >= sinceId) out[o.type] = (out[o.type] ?? 0) + 1;
    return out;
  }

  /** Canonical snapshot of every tracked state (object identities included). */
  state() {
    const s = this.s, vao = s.vao ?? this.defaultVao;
    return {
      program: s.program, vao: s.vao, elementBuffer: vao.elementBuffer, arrayBuffer: s.arrayBuffer,
      unpackBuffer: s.unpackBuffer, packBuffer: s.packBuffer, tfBuffer: s.tfBuffer, activeTexture: s.activeTexture,
      ...(this.rawInputs ? { ubo: s.ubo, indexedUbo: Object.fromEntries([...s.indexedUbo.entries()].map(([k, v]) => [k, { ...v }])) } : {}),
      textures: [...s.textures], arrayTextures: [...s.arrayTextures], samplers: [...s.samplers],
      pixel: { ...s.pixel }, caps: { ...s.caps },
      blend: [...s.blend], depthMask: s.depthMask, colorMask: [...s.colorMask], viewport: [...s.viewport],
      stencil:{...s.stencil}, stencilClear:s.stencilClear, renderbuffer:s.renderbuffer, clearColor: [...s.clearColor], drawFbo: s.drawFbo, readFbo: s.readFbo, tf: s.tf,
      // Divisors of the bound vertex array: the layer may only ever set them on its own.
      divisors: Object.fromEntries([...vao.attributes].filter(([, a]) => a.divisor).map(([i, a]) => [i, a.divisor])),
    };
  }

  // ---- context loss
  loseContext() { this.lost = true; this.generation++; }
  restoreContext() { this.lost = false; this.resetState(); }
  isContextLost() { return this.lost; }

  // ---- queries
  // `pendingError` models a GL error flag (set by a refused allocation or by a foreign caller).
  getError() { const e = this.pendingError ?? GL.NO_ERROR; this.pendingError = GL.NO_ERROR; return e; }
  getExtension() { return null; }
  getParameter(p) {
    const s = this.s, vao = s.vao ?? this.defaultVao, unit = s.activeTexture - GL.TEXTURE0;
    if (p in s.stencil) return s.stencil[p];
    switch (p) {
      case GL.RENDERBUFFER_BINDING:return s.renderbuffer;
      case GL.STENCIL_CLEAR_VALUE:return s.stencilClear;
      case GL.MAX_TEXTURE_SIZE: return 8192;
      case GL.MAX_ARRAY_TEXTURE_LAYERS: return this.maxArrayTextureLayers;
      case GL.MAX_3D_TEXTURE_SIZE: return 2048;
      case GL.TEXTURE_BINDING_2D_ARRAY: return s.arrayTextures[unit];
      case GL.CURRENT_PROGRAM: return s.program;
      case GL.VERTEX_ARRAY_BINDING: return s.vao;
      case GL.ARRAY_BUFFER_BINDING: return s.arrayBuffer;
      case GL.ELEMENT_ARRAY_BUFFER_BINDING: return vao.elementBuffer;
      case GL.PIXEL_UNPACK_BUFFER_BINDING: return s.unpackBuffer;
      case GL.PIXEL_PACK_BUFFER_BINDING: return s.packBuffer;
      case GL.TRANSFORM_FEEDBACK_BUFFER_BINDING: return s.tfBuffer;
      case GL.UNIFORM_BUFFER_BINDING: return s.ubo;
      case GL.MAX_UNIFORM_BUFFER_BINDINGS: return 24;
      case GL.MAX_UNIFORM_BLOCK_SIZE: return 65536;
      case GL.UNIFORM_BUFFER_OFFSET_ALIGNMENT: return 256;
      case GL.MAX_TEXTURE_IMAGE_UNITS: return 16;
      case GL.ACTIVE_TEXTURE: return s.activeTexture;
      case GL.TEXTURE_BINDING_2D: return s.textures[unit];
      case GL.SAMPLER_BINDING: return s.samplers[unit];
      case GL.BLEND_SRC_RGB: return s.blend[0];
      case GL.BLEND_DST_RGB: return s.blend[1];
      case GL.BLEND_SRC_ALPHA: return s.blend[2];
      case GL.BLEND_DST_ALPHA: return s.blend[3];
      case GL.BLEND_EQUATION_RGB: return s.blend[4];
      case GL.BLEND_EQUATION_ALPHA: return s.blend[5];
      case GL.DEPTH_WRITEMASK: return s.depthMask;
      case GL.COLOR_WRITEMASK: return [...s.colorMask];
      case GL.VIEWPORT: return new Int32Array(s.viewport);
      case GL.COLOR_CLEAR_VALUE: return new Float32Array(s.clearColor);
      case GL.DRAW_FRAMEBUFFER_BINDING: return s.drawFbo;
      case GL.READ_FRAMEBUFFER_BINDING: return s.readFbo;
      case GL.TRANSFORM_FEEDBACK_BINDING: return s.tf;
      case GL.TRANSFORM_FEEDBACK_ACTIVE: return false;
      case GL.IMPLEMENTATION_COLOR_READ_FORMAT:
      case GL.IMPLEMENTATION_COLOR_READ_TYPE: {
        const t = s.readFbo?.texture;
        if (!t || t.format !== GL.R32UI) { this.violate("IMPLEMENTATION_COLOR_READ_* without an R32UI read attachment"); return null; }
        return p === GL.IMPLEMENTATION_COLOR_READ_TYPE ? GL.UNSIGNED_INT : this.readFormat;
      }
      default: {
        const name = PIXEL_STORE.find((k) => GL[k] === p);
        if (name) return s.pixel[name];
        this.violate(`getParameter(0x${p?.toString(16)}) unsupported`);
        return null;
      }
    }
  }
  isEnabled(cap) {
    const name = ENABLE_CAPS.find((k) => GL[k] === cap);
    if (!name) this.violate(`isEnabled(0x${cap?.toString(16)})`);
    return this.s.caps[name];
  }
  getShaderPrecisionFormat(_, type) {
    return type === GL.HIGH_FLOAT ? { precision: 23, rangeMin: 127, rangeMax: 127 } : { precision: 0, rangeMin: 31, rangeMax: 30 };
  }
  isProgram(o) { return this.alive(o) && o.type === "Program"; }
  isBuffer(o) { return this.alive(o) && o.type === "Buffer"; }
  isVertexArray(o) { return this.alive(o) && o.type === "VertexArray"; }
  isTransformFeedback(o) { return this.alive(o) && o.type === "TransformFeedback"; }
  isTexture(o) { return this.alive(o) && o.type === "Texture"; }

  // ---- state mutation
  enable(cap) { this.log("enable", [cap]); this.setCap(cap, true); }
  disable(cap) { this.log("disable", [cap]); this.setCap(cap, false); }
  setCap(cap, on) {
    const name = ENABLE_CAPS.find((k) => GL[k] === cap);
    if (!name) return this.violate(`enable/disable(0x${cap?.toString(16)})`);
    this.s.caps[name] = on;
  }
  blendFunc(a, b) { this.log("blendFunc", [a, b]); this.s.blend.splice(0, 4, a, b, a, b); }
  blendFuncSeparate(a, b, c, d) { this.log("blendFuncSeparate", [a, b, c, d]); this.s.blend.splice(0, 4, a, b, c, d); }
  blendEquation(e) { this.log("blendEquation", [e]); this.s.blend.splice(4, 2, e, e); }
  blendEquationSeparate(e, f) { this.log("blendEquationSeparate", [e, f]); this.s.blend.splice(4, 2, e, f); }
  stencilState(face, suffix, value) {
    this.s.stencil[GL[(face === GL.FRONT ? "STENCIL_" : "STENCIL_BACK_") + suffix]] = value;
  }
  stencilFuncSeparate(face, func, ref, mask) {
    for (const [name,n] of [["FUNC",func],["REF",ref],["VALUE_MASK",mask]]) this.stencilState(face,name,n);
  }
  stencilFunc(...args) { for (const face of [GL.FRONT,GL.BACK]) this.stencilFuncSeparate(face,...args); }
  stencilMaskSeparate(face,mask) { this.stencilState(face,"WRITEMASK",mask); }
  stencilMask(mask) { for (const face of [GL.FRONT,GL.BACK]) this.stencilMaskSeparate(face,mask); }
  stencilOpSeparate(face,fail,zfail,pass) {
    for (const [name,n] of [["FAIL",fail],["PASS_DEPTH_FAIL",zfail],["PASS_DEPTH_PASS",pass]]) this.stencilState(face,name,n);
  }
  stencilOp(...args) { for (const face of [GL.FRONT,GL.BACK]) this.stencilOpSeparate(face,...args); }
  clearStencil(n) { this.s.stencilClear = n; }
  createRenderbuffer() { return this.make("Renderbuffer"); }
  deleteRenderbuffer(rb) { this.deleteObject(rb,"Renderbuffer"); }
  bindRenderbuffer(_,rb) { this.s.renderbuffer = rb; }
  renderbufferStorage(_,fmt,w,h) { Object.assign(this.s.renderbuffer,{fmt,w,h}); }
  framebufferRenderbuffer(_,attachment,target,rb) { this.s.drawFbo.stencil = rb; }
  depthMask(v) { this.log("depthMask", [v]); this.s.depthMask = Boolean(v); }
  colorMask(r, g, b, a) { this.log("colorMask", [r, g, b, a]); this.s.colorMask = [r, g, b, a].map(Boolean); }
  viewport(x, y, w, h) { this.log("viewport", [x, y, w, h]); this.s.viewport = [x, y, w, h]; }
  clearColor(r, g, b, a) { this.log("clearColor", [r, g, b, a]); this.s.clearColor = Array.from(new Float32Array([r, g, b, a])); }
  scissor(...a) { this.log("scissor", a); }
  clear(mask) { this.log("clear", [mask]); }
  pixelStorei(p, v) {
    this.log("pixelStorei", [p, v]);
    const name = PIXEL_STORE.find((k) => GL[k] === p);
    if (!name) return this.violate(`pixelStorei(0x${p?.toString(16)})`);
    this.s.pixel[name] = typeof this.s.pixel[name] === "boolean" ? Boolean(v) : v;
  }
  useProgram(p) {
    this.log("useProgram", [p]);
    if (p && !this.check(p, "Program", "useProgram")) return;
    if (p && !p.linked) this.violate("useProgram: program not linked");
    this.s.program = p;
  }
  activeTexture(unit) {
    this.log("activeTexture", [unit]);
    if (!Number.isInteger(unit) || unit < GL.TEXTURE0 || unit >= GL.TEXTURE0 + UNITS) return this.violate(`activeTexture(${unit})`);
    this.s.activeTexture = unit;
  }
  bindTexture(target, t) {
    this.log("bindTexture", [target, t]);
    if (target !== GL.TEXTURE_2D && target !== GL.TEXTURE_2D_ARRAY) return this.violate("bindTexture target");
    if (t && !this.check(t, "Texture", "bindTexture")) return;
    // A texture keeps the target it was first bound to.
    if (t && (t.target ??= target) !== target) return this.violate("bindTexture: texture bound to another target");
    (target === GL.TEXTURE_2D ? this.s.textures : this.s.arrayTextures)[this.s.activeTexture - GL.TEXTURE0] = t;
  }
  bindSampler(unit, smp) {
    this.log("bindSampler", [unit, smp]);
    if (smp && !this.check(smp, "Sampler", "bindSampler")) return;
    this.s.samplers[unit] = smp;
  }
  bindVertexArray(v) {
    this.log("bindVertexArray", [v]);
    if (v && !this.check(v, "VertexArray", "bindVertexArray")) return;
    this.s.vao = v;
  }
  bindBuffer(target, b) {
    this.log("bindBuffer", [target, b]);
    if (b && !this.check(b, "Buffer", "bindBuffer")) return;
    if (target === GL.ARRAY_BUFFER) this.s.arrayBuffer = b;
    else if (target === GL.ELEMENT_ARRAY_BUFFER) (this.s.vao ?? this.defaultVao).elementBuffer = b;
    else if (target === GL.PIXEL_UNPACK_BUFFER) this.s.unpackBuffer = b;
    else if (target === GL.PIXEL_PACK_BUFFER) this.s.packBuffer = b;
    else if (target === GL.TRANSFORM_FEEDBACK_BUFFER) this.s.tfBuffer = b;
    else if (target === GL.UNIFORM_BUFFER) this.s.ubo = b;
    else this.violate(`bindBuffer target 0x${target?.toString(16)}`);
  }
  bindBufferBase(target, index, b) {
    this.log("bindBufferBase", [target, index, b]);
    this.bindBuffer(target, b);
    if (target === GL.UNIFORM_BUFFER) {
      if (b) this.s.indexedUbo.set(index, { buffer: b, offset: 0, size: 0 });
      else this.s.indexedUbo.delete(index);
    }
  }
  bindBufferRange(target, index, b, offset, size) {
    this.log("bindBufferRange", [target, index, b, offset, size]);
    this.bindBuffer(target, b);
    if (target === GL.UNIFORM_BUFFER) {
      if (b) this.s.indexedUbo.set(index, { buffer: b, offset, size });
      else this.s.indexedUbo.delete(index);
    }
  }
  bindFramebuffer(target, f) {
    this.log("bindFramebuffer", [target, f]);
    if (f && !this.check(f, "Framebuffer", "bindFramebuffer")) return;
    if (target === GL.FRAMEBUFFER || target === GL.DRAW_FRAMEBUFFER) this.s.drawFbo = f;
    if (target === GL.FRAMEBUFFER || target === GL.READ_FRAMEBUFFER) this.s.readFbo = f;
  }
  bindTransformFeedback(target, tf) {
    this.log("bindTransformFeedback", [target, tf]);
    if (tf && !this.check(tf, "TransformFeedback", "bindTransformFeedback")) return;
    this.s.tf = tf;
  }

  // ---- objects
  createTexture() { this.log("createTexture", []); return this.make("Texture"); }
  createBuffer() { this.log("createBuffer", []); return this.make("Buffer"); }
  createVertexArray() { this.log("createVertexArray", []); return this.make("VertexArray", { elementBuffer: null, attributes: new Map() }); }
  createProgram() { this.log("createProgram", []); return this.make("Program", { shaders: [], uniforms: {}, values: {}, linked: false }); }
  createShader(type) { this.log("createShader", [type]); return this.make("Shader", { shaderType: type, source: "" }); }
  createFramebuffer() { this.log("createFramebuffer", []); return this.make("Framebuffer"); }
  createTransformFeedback() { this.log("createTransformFeedback", []); return this.make("TransformFeedback"); }
  createSampler() { this.log("createSampler", []); return this.make("Sampler"); }
  createQuery() { return this.make("Query"); }
  deleteObject(o, type) {
    this.log("delete" + type, [o]);
    if (!o) return;
    if (!(o instanceof MockObject) || o.type !== type) return this.violate(`delete${type}: wrong object`);
    if (o.gen !== this.generation) return; // Objects of a lost context: harmless no-op.
    if (o.deleted) return this.violate(`delete${type}: double delete #${o.id}`);
    o.deleted = true;
    // Spec: deleting a bound object unbinds it from the current bindings.
    const s = this.s;
    if (type === "Texture") {
      s.textures = s.textures.map((t) => (t === o ? null : t));
      s.arrayTextures = s.arrayTextures.map((t) => (t === o ? null : t));
    }
    if (type === "Buffer") {
      if (s.arrayBuffer === o) s.arrayBuffer = null;
      if (s.unpackBuffer === o) s.unpackBuffer = null;
      if (s.packBuffer === o) s.packBuffer = null;
      if (s.tfBuffer === o) s.tfBuffer = null;
      if (s.ubo === o) s.ubo = null;
      for (const [idx, slot] of s.indexedUbo) if (slot.buffer === o) s.indexedUbo.delete(idx);
      const vao = s.vao ?? this.defaultVao;
      if (vao.elementBuffer === o) vao.elementBuffer = null;
    }
    if (type === "VertexArray" && s.vao === o) s.vao = null;
    if (type === "Framebuffer") {
      if (s.drawFbo === o) s.drawFbo = null;
      if (s.readFbo === o) s.readFbo = null;
    }
    if (type === "TransformFeedback" && s.tf === o) s.tf = null;
    if (type === "Sampler") s.samplers = s.samplers.map((x) => (x === o ? null : x));
  }
  deleteTexture(o) { this.deleteObject(o, "Texture"); }
  deleteBuffer(o) { this.deleteObject(o, "Buffer"); }
  deleteVertexArray(o) { this.deleteObject(o, "VertexArray"); }
  deleteProgram(o) { this.deleteObject(o, "Program"); }
  deleteShader(o) { this.deleteObject(o, "Shader"); }
  deleteFramebuffer(o) { this.deleteObject(o, "Framebuffer"); }
  deleteTransformFeedback(o) { this.deleteObject(o, "TransformFeedback"); }
  deleteSampler(o) { this.deleteObject(o, "Sampler"); }
  deleteQuery(o) { this.deleteObject(o, "Query"); }

  // ---- shaders / programs
  shaderSource(sh, src) { this.check(sh, "Shader", "shaderSource"); sh.source = src; }
  compileShader(sh) { this.check(sh, "Shader", "compileShader"); }
  getShaderParameter() { return true; }
  getShaderInfoLog() { return ""; }
  getProgramInfoLog() { return ""; }
  attachShader(p, sh) { this.check(p, "Program", "attachShader"); p.shaders.push(sh); }
  detachShader(p, sh) { p.shaders = p.shaders.filter((x) => x !== sh); }
  transformFeedbackVaryings() {}
  linkProgram(p) {
    this.check(p, "Program", "linkProgram");
    const names = new Set(p.shaders.flatMap((sh) => uniformNames(sh.source)));
    p.uniformList = [...names];
    p.sources = p.shaders.map((sh) => sh.source);
    p.linked = ++this.links !== this.failLink;
  }
  getProgramParameter(p, pname) {
    if (pname === GL.LINK_STATUS) return p.linked;
    if (pname === GL.ACTIVE_UNIFORMS) return p.uniformList.length;
    return null;
  }
  getActiveUniform(p, i) { return { name: p.uniformList[i] }; }
  getUniformLocation(p, name) { return p.uniformList.includes(name) ? { program: p, name } : null; }
  getUniformBlockIndex() { return 0; }
  uniformBlockBinding() {}
  setUniform(loc, value) {
    if (!loc) return;
    if (loc.program !== this.s.program) this.violate(`uniform ${loc.name} set on a program that is not current`);
    loc.program.values[loc.name] = value;
  }
  uniform1i(l, v) { this.setUniform(l, v); }
  uniform1f(l, v) { this.setUniform(l, v); }
  uniform2f(l, a, b) { this.setUniform(l, [a, b]); }
  uniform3f(l, a, b, c) { this.setUniform(l, [a, b, c]); }
  uniform4f(l, a, b, c, d) { this.setUniform(l, [a, b, c, d]); }
  uniform2i(l, a, b) { this.setUniform(l, [a, b]); }
  uniform3i(l, a, b, c) { this.setUniform(l, [a, b, c]); }
  uniform3ui(l, a, b, c) { this.setUniform(l, [a, b, c]); }
  uniform1fv(l, v) { this.setUniform(l, Array.from(v)); }
  uniform3iv(l, v) { this.setUniform(l, Array.from(v)); }
  uniform4iv(l, v) { this.setUniform(l, Array.from(v)); }
  uniform4fv(l, v) { this.setUniform(l, Array.from(v)); }
  uniform2fv(l, v) { this.setUniform(l, Array.from(v)); }
  uniform3fv(l, v) { this.setUniform(l, Array.from(v)); }
  uniformMatrix4fv(l, transpose, v) {
    if (transpose) this.violate("uniformMatrix4fv transpose must be false in WebGL");
    this.setUniform(l, Float32Array.from(v));
  }

  // ---- buffers / vertex state
  boundBuffer(target) {
    return target === GL.ARRAY_BUFFER ? this.s.arrayBuffer : target === GL.ELEMENT_ARRAY_BUFFER
      ? (this.s.vao ?? this.defaultVao).elementBuffer : target === GL.TRANSFORM_FEEDBACK_BUFFER ? this.s.tfBuffer
      : target === GL.UNIFORM_BUFFER ? this.s.ubo : null;
  }
  bufferData(target, data, usage) {
    this.log("bufferData", [target, typeof data === "number" ? data : data.byteLength, usage]);
    const b = this.boundBuffer(target);
    if (!b) return this.violate("bufferData with no bound buffer");
    b.store = typeof data === "number" ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
    b.bytes = b.store.length;
  }
  bufferSubData(target, at, data, from = 0, length = data.length - from) {
    this.log("bufferSubData", [target, at, length * data.BYTES_PER_ELEMENT]);
    const b = this.boundBuffer(target);
    if (!b?.store) return this.violate("bufferSubData with no allocated buffer bound");
    const bytes = new Uint8Array(data.buffer, data.byteOffset + from * data.BYTES_PER_ELEMENT, length * data.BYTES_PER_ELEMENT);
    if (at + bytes.length > b.store.length) return this.violate("bufferSubData past the end of the buffer");
    b.store.set(bytes, at);
  }
  getBufferSubData(target, offset, dst) {
    const b = this.boundBuffer(target);
    dst.set(new dst.constructor(b.store.slice(offset, offset + dst.byteLength).buffer));
  }
  attribute(i) {
    const { attributes } = this.s.vao ?? this.defaultVao;
    if (!attributes.has(i)) attributes.set(i, { enabled: false, divisor: 0, buffer: null, stride: 0, offset: 0 });
    return attributes.get(i);
  }
  enableVertexAttribArray(i) { this.attribute(i).enabled = true; }
  vertexAttribPointer(i, size, type, normalized, stride, offset) {
    if (!this.s.arrayBuffer) return this.violate("vertexAttribPointer without ARRAY_BUFFER");
    if (size !== 2 || type !== GL.FLOAT) this.violate("vertexAttribPointer: tile attributes are vec2 floats");
    Object.assign(this.attribute(i), { buffer: this.s.arrayBuffer, stride, offset });
  }
  vertexAttribDivisor(i, divisor) {
    this.log("vertexAttribDivisor", [i, divisor]);
    // The default vertex array is MapLibre's: a divisor left there breaks its draws.
    if (!this.s.vao) this.violate("vertexAttribDivisor on the default vertex array");
    this.attribute(i).divisor = divisor;
  }
  /** Validate the bound vertex array for a tile program; returns the per-instance origin attributes. */
  tileAttributes(what, perVertex = VERTEX_ATTRIBUTES) {
    const { attributes } = this.s.vao ?? this.defaultVao;
    const live = (i, divisor) => {
      const a = attributes.get(i);
      if (!a?.enabled || !this.alive(a.buffer) || !a.buffer.store) this.violate(`${what}: attribute ${i} has no live buffer`);
      else if (a.divisor !== divisor) this.violate(`${what}: attribute ${i} has divisor ${a.divisor}, not ${divisor}`);
      else return a;
      return null;
    };
    const ok = perVertex.map((i) => live(i, 0)).every(Boolean);
    const origins = INSTANCE_ATTRIBUTES.map((i) => live(i, 1));
    return ok && origins.every(Boolean) ? origins : null;
  }

  // ---- textures
  texParameteri() {}
  texStorage2D(target, levels, format, w, h) {
    const t = this.s.textures[this.s.activeTexture - GL.TEXTURE0];
    if (!t) return this.violate("texStorage2D with no bound texture");
    Object.assign(t, { format, w, h });
  }
  texSubImage2D(target, level, x, y, w, h, format, type, data) {
    const s = this.s, t = s.textures[s.activeTexture - GL.TEXTURE0];
    this.log("texSubImage2D", [x, y, w, h]);
    if (!t) return this.violate("texSubImage2D with no bound texture");
    if (!this.alive(t)) return this.violate("texSubImage2D into a deleted texture");
    const p = s.pixel;
    if (s.unpackBuffer) this.violate("texSubImage2D from a client array with PIXEL_UNPACK_BUFFER bound");
    if (p.UNPACK_FLIP_Y_WEBGL || p.UNPACK_PREMULTIPLY_ALPHA_WEBGL || p.UNPACK_ROW_LENGTH || p.UNPACK_SKIP_PIXELS ||
        p.UNPACK_SKIP_ROWS) this.violate(`texSubImage2D with dirty unpack state ${JSON.stringify(p)}`);
    if (x < 0 || y < 0 || x + w > t.w || y + h > t.h) this.violate(`texSubImage2D out of bounds ${[x, y, w, h]} in ${t.w}x${t.h}`);
    const bpp = format === GL.RGBA ? 4 : format === GL.RED_INTEGER ? 4 : 1;
    if (data && data.byteLength < w * h * bpp) this.violate("texSubImage2D short data");
    this.uploads.push({ texture: t, x, y, w, h, bytes: w * h * bpp, nonzero: Boolean(data?.some?.((v) => v !== 0)) });
  }
  // The page pool: `depth` layers of w x h texels. Small pools keep their texels.
  texStorage3D(target, levels, format, w, h, depth) {
    const t = this.s.arrayTextures[this.s.activeTexture - GL.TEXTURE0];
    this.log("texStorage3D", [format, w, h, depth]);
    if (target !== GL.TEXTURE_2D_ARRAY || !t) return this.violate("texStorage3D with no bound array texture");
    if (t.w !== undefined) return this.violate("texStorage3D on immutable storage");
    // `allocFault`: { error } sets that GL error and allocates nothing; { lose: true } loses the context.
    if (this.allocFault) {
      const { error, lose } = this.allocFault;
      if (lose) this.loseContext(); else this.pendingError = error;
      return;
    }
    if (depth > this.maxArrayTextureLayers || Math.max(w, h) > 8192) this.violate(`texStorage3D ${w}x${h}x${depth} beyond the device limits`);
    Object.assign(t, { format, w, h, depth });
    if (w * h * depth <= 1 << 22) t.image = format === GL.RGBA8 ? new Uint8Array(4 * w * h * depth) : new Uint32Array(w * h * depth);
  }
  // A strip segment into one pool layer. UNPACK_ROW_LENGTH spaces the segment's rows in the
  // strip, so it is honoured here (and must be reset afterwards: every texSubImage2D checks
  // that). Real drivers reject a 3D upload whose UNPACK_SKIP_ROWS reaches past the image
  // height ("invalid unpack params combination"), so skips are a violation.
  texSubImage3D(target, level, x, y, z, w, h, depth, format, type, data) {
    const s = this.s, t = s.arrayTextures[s.activeTexture - GL.TEXTURE0], p = s.pixel;
    this.log("texSubImage3D", [x, y, z, w, h, depth]);
    if (target !== GL.TEXTURE_2D_ARRAY || !t) return this.violate("texSubImage3D with no bound array texture");
    if (!this.alive(t)) return this.violate("texSubImage3D into a deleted texture");
    if (s.unpackBuffer) this.violate("texSubImage3D from a client array with PIXEL_UNPACK_BUFFER bound");
    if (p.UNPACK_FLIP_Y_WEBGL || p.UNPACK_PREMULTIPLY_ALPHA_WEBGL || p.UNPACK_IMAGE_HEIGHT || p.UNPACK_SKIP_IMAGES ||
        p.UNPACK_SKIP_ROWS || p.UNPACK_SKIP_PIXELS) {
      this.violate(`texSubImage3D with dirty unpack state ${JSON.stringify(p)}`);
    }
    if (depth !== 1 || x < 0 || y < 0 || z < 0 || x + w > t.w || y + h > t.h || z >= t.depth) {
      return this.violate(`texSubImage3D out of bounds ${[x, y, z, w, h, depth]} in ${t.w}x${t.h}x${t.depth}`);
    }
    const comps = format === GL.RGBA ? 4 : 1, rowLength = p.UNPACK_ROW_LENGTH || w;
    if (!data || data.length < ((h - 1) * rowLength + w) * comps) return this.violate("texSubImage3D short data");
    for (let row = 0; t.image && row < h; row++) {
      const from = row * rowLength * comps;
      t.image.set(data.subarray(from, from + w * comps), ((z * t.h + y + row) * t.w + x) * comps);
    }
    this.uploads.push({ texture: t, x, y, z, w, h, bytes: w * h * 4 });
  }
  framebufferTexture2D() {}
  framebufferTextureLayer(target, attachment, texture, level, layer) {
    const f = target === GL.READ_FRAMEBUFFER ? this.s.readFbo : this.s.drawFbo;
    if (f) Object.assign(f, { texture, layer });
  }
  checkFramebufferStatus() { return GL.FRAMEBUFFER_COMPLETE; }
  readPixels(x, y, w, h, f, t, out, dstOffset = 0) {
    this.log("readPixels", [x, y, w, h]);
    const p = this.s.pixel;
    // WebGL2: readPixels into an ArrayBufferView with a PIXEL_PACK_BUFFER bound is INVALID_OPERATION;
    // SKIP_* would scatter the pixels into the wrong bytes. PACK_ROW_LENGTH is honoured below
    // for integer pool reads (the row stride of a rectangle read into a wider band).
    if (this.s.packBuffer) return this.violate("readPixels into a client array with PIXEL_PACK_BUFFER bound (INVALID_OPERATION)");
    if (p.PACK_SKIP_PIXELS || p.PACK_SKIP_ROWS) return this.violate(`readPixels with dirty pack state ${JSON.stringify(p)}`);
    // A rectangle of a pool layer: value inspection and analytics readback.
    const pool = this.s.readFbo?.texture;
    if ((f === GL.RGBA_INTEGER || f === GL.RED_INTEGER) && pool?.image) {
      if (t !== GL.UNSIGNED_INT) return this.violate("integer readPixels without UNSIGNED_INT");
      if (f === GL.RED_INTEGER && this.readFormat !== GL.RED_INTEGER) {
        return this.violate("readPixels RED_INTEGER on an implementation that only reads RGBA_INTEGER (INVALID_OPERATION)");
      }
      const comps = f === GL.RGBA_INTEGER ? 4 : 1, align = p.PACK_ALIGNMENT || 4;
      const rowBytes = (p.PACK_ROW_LENGTH || w) * comps * 4;
      const stride = Math.ceil(rowBytes / align) * align / 4;
      if (x < 0 || y < 0 || x + w > pool.w || y + h > pool.h) return this.violate(`readPixels out of bounds ${[x, y, w, h]}`);
      if (out.length < dstOffset + (h - 1) * stride + w * comps) return this.violate("readPixels destination too short (INVALID_OPERATION)");
      const layer = this.s.readFbo.layer;
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
        const word = pool.image[(layer * pool.h + y + j) * pool.w + x + i], at = dstOffset + j * stride + i * comps;
        if (comps === 1) out[at] = word;
        else out.set([word, 0, 0, 1], at);
      }
      this.readbacks.push({ format: f, w, h, bytes: w * h * comps * 4, rowLength: p.PACK_ROW_LENGTH, offset: dstOffset });
      return;
    }
    if (p.PACK_ROW_LENGTH) return this.violate(`readPixels with dirty pack state ${JSON.stringify(p)}`);
    // The self-tests: the per-tile decode probe, the paged addressing probe, and the raw inputs probe.
    if (this.s.program?.uniformList.includes("s0")) out.set([109, 255, 0, 255]);
    else out.set(this.s.program?.uniformList.includes("u_pool") ? this.pagedPixel : this.selfTestPixel);
  }

  // ---- draws
  beginTransformFeedback() {}
  endTransformFeedback() {}
  drawArrays(mode, first, count) { this.log("drawArrays", [mode, first, count]); }
  // The df64 self-test: one point through the instanced attribute path into transform feedback.
  // Run the shader's TwoSum (or, with `df64: false`, a driver's naive sum) on what it fetches.
  drawArraysInstanced(mode, first, count, instances) {
    this.log("drawArraysInstanced", [mode, first, count, instances]);
    const origins = this.tileAttributes("drawArraysInstanced", [0, 1]), p = this.s.program;
    if (!origins || !p || !this.s.tfBuffer?.store) return this.violate("drawArraysInstanced: incomplete df64 probe");
    const [originHi, originLo] = origins.map((a) => attributeWords(a, 0));
    const [offHi, offLo] = [0, 1].map((i) => attributeWords(this.attribute(i), first));
    const clip = [0, 1].map((i) => (this.df64 ? df64Sum(originHi[i], originLo[i], offHi[i], offLo[i])
      : Math.fround(originHi[i] + offHi[i])) * p.values.u_scale[i]);
    this.s.tfBuffer.store.set(new Uint8Array(Float32Array.of(clip[0], clip[1], 0, 1).buffer));
  }
  drawElements() { this.violate("drawElements: tiles draw with drawElementsInstanced"); }
  drawElementsInstanced(mode, count, type, offset, instances) {
    this.log("drawElementsInstanced", [mode, count, type, offset, instances]);
    const s = this.s, p = s.program;
    if (!p) return this.violate("drawElementsInstanced without a program");
    if (!s.vao) return this.violate("drawElementsInstanced on the default VAO");
    if (!s.vao.elementBuffer) return this.violate("drawElementsInstanced without an element buffer");
    const width = type === GL.UNSIGNED_SHORT ? 2 : type === GL.UNSIGNED_INT ? 4 : 0;
    if (mode !== GL.TRIANGLES || !width || offset % width || count % 3) return this.violate("drawElementsInstanced: mode, index type, offset or count");
    if (!this.alive(s.vao.elementBuffer)) return this.violate("drawElementsInstanced with a deleted element buffer");
    if (!(instances > 0)) this.violate("drawElementsInstanced without instances");
    if (!this.tileAttributes("drawElementsInstanced")) return;
    const { vertices, origins, error } = tileDrawFetch((i) => this.attribute(i), s.vao.elementBuffer.store, width, offset, count, instances);
    if (error) return this.violate("drawElementsInstanced: " + error);
    const claim = s.drawFbo?.stencil?.fmt === GL.DEPTH24_STENCIL8 && s.caps.STENCIL_TEST;
    if (claim) {
      for (const prefix of ["STENCIL_","STENCIL_BACK_"]) {
        for (const [name,value] of [["FUNC",GL.EQUAL],["REF",0],["WRITEMASK",255],["PASS_DEPTH_PASS",GL.INCR]]) {
          if (s.stencil[GL[prefix + name]] !== value) this.violate("incorrect claim " + prefix + name);
        }
      }
      if (s.caps.BLEND) this.violate("blending claim fragments");
    } else if (!s.caps.BLEND) this.violate("draw with BLEND disabled");
    if (s.blend[0] !== GL.ONE || s.blend[1] !== GL.ONE_MINUS_SRC_ALPHA || s.blend[2] !== GL.ONE ||
        s.blend[3] !== GL.ONE_MINUS_SRC_ALPHA || s.blend[4] !== GL.FUNC_ADD || s.blend[5] !== GL.FUNC_ADD) {
      this.violate("draw without premultiplied ONE, ONE_MINUS_SRC_ALPHA blending");
    }
    for (const cap of ["DEPTH_TEST", "STENCIL_TEST", "SCISSOR_TEST", "CULL_FACE", "RASTERIZER_DISCARD", "SAMPLE_ALPHA_TO_COVERAGE"]) {
      if (s.caps[cap] && !(claim && cap === "STENCIL_TEST")) this.violate(`draw with ${cap} enabled`);
    }
    if (s.depthMask) this.violate("draw with depth writes enabled");
    if (!s.colorMask.every(Boolean)) this.violate("draw with a partial color mask");
    if (p.values.u_tile !== undefined) {
      if (s.samplers[0] || s.samplers[1]) this.violate("draw with a sampler object overriding texelFetch units");
      const tex = s.textures[p.values.u_tile];
      if (!tex || !this.alive(tex)) this.violate("draw with no live tile texture on u_tile's unit");
    }
    let pool = null, pageTable = null;
    if (p.uniformList.includes("u_pool")) {
      // A paged draw: the pool on a 2D-array unit, the page table and the ramp on 2D units,
      // no two sampler types sharing a unit, and the scene's level uniforms in place.
      pool = s.arrayTextures[p.values.u_pool];
      pageTable = s.textures[p.values.u_pt];
      if (!pool || !this.alive(pool) || pool.w === undefined) this.violate("paged draw with no live pool on u_pool's unit");
      if (!pageTable || !this.alive(pageTable)) this.violate("paged draw with no live page table on u_pt's unit");
      const units = [p.values.u_pool, p.values.u_pt, ...(p.uniformList.includes("u_lut") ? [p.values.u_lut] : [])];
      if (units.some((u) => u === undefined) || new Set(units).size !== units.length) this.violate("paged draw with samplers sharing a unit");
      for (const u of units) if (s.samplers[u]) this.violate(`draw with a sampler object overriding unit ${u}`);
      if (!(p.values.u_levels >= 1) || !p.values.u_pool_geometry || p.values.u_level_anchor?.length !== 4 * p.values.u_levels) {
        this.violate("paged draw without its scene uniforms");
      }
    } else if (p.uniformList.includes("raw0")) {
      for (const name of p.uniformList) {
        if (name.startsWith("raw") || name.startsWith("table") || name === "u_lut") {
          const u = p.values[name];
          if (u !== undefined && s.samplers[u]) this.violate(`draw with a sampler object overriding unit ${u}`);
        }
      }
    }
    // `vertices`: the words of every drawn index; `origins`: those of every instance (world copy).
    this.draws.push({ program: p, vao: s.vao, count, type, offset, vertices, origins, texture: s.textures[0],
      lut: s.textures[1], pool, pageTable, uniforms: structuredClone(p.values), drawFbo: s.drawFbo });
  }
}

/** One record per drawn world copy: each draw repeated for every instance, with its df64 origin words. */
export function drawnCopies(gl) {
  return gl.draws.flatMap((d) => d.origins.map(([hx, hy, lx, ly]) => ({ ...d, originHi: [hx, hy], originLo: [lx, ly] })));
}

/** Put the mock in a deliberately "dirty" MapLibre-like state and return the objects involved. */
export function dirtyMapLibreState(gl) {
  const program = gl.createProgram();
  gl.linkProgram(program);
  const vao = gl.createVertexArray(), ebo = gl.createBuffer(), vbo = gl.createBuffer(), pbo = gl.createBuffer();
  const packBo = gl.createBuffer();
  const t0 = gl.createTexture(), t1 = gl.createTexture(), t3 = gl.createTexture(), sampler = gl.createSampler();
  const fbo = gl.createFramebuffer();
  gl.useProgram(program);
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, pbo);
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, packBo);
  gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.PACK_ROW_LENGTH, 9);
  gl.pixelStorei(gl.PACK_SKIP_PIXELS, 1);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t0); gl.bindSampler(0, sampler);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, t1);
  gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, t3);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 7);
  gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 2);
  gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 3);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  for (const cap of [gl.DEPTH_TEST, gl.CULL_FACE, gl.SCISSOR_TEST, gl.STENCIL_TEST, gl.POLYGON_OFFSET_FILL]) gl.enable(cap);
  gl.disable(gl.BLEND);
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.DST_ALPHA, gl.ONE_MINUS_DST_ALPHA, gl.DST_COLOR);
  gl.blendEquationSeparate(gl.FUNC_SUBTRACT, gl.FUNC_REVERSE_SUBTRACT);
  gl.depthMask(true);
  gl.colorMask(true, false, true, false);
  gl.viewport(3, 5, 640, 480);
  gl.clearColor(0.1, 0.2, 0.3, 0.4);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  return { program, vao, ebo, vbo, pbo, packBo, t0, t1, t3, sampler, fbo };
}

// ------------------------------------------------------------------------------------------
// MapLibre map double
// ------------------------------------------------------------------------------------------

/**
 * Style and listener rules follow MapLibre 4.7 and 5.24: `once` listeners run after the `on` ones; a
 * custom layer is in the style before its `onAdd` and out of it before the `onRemove` of
 * `removeLayer()`; `remove()` and `setStyle()` without a diff drop it without `onRemove`; and
 * `isStyleLoaded()` also waits for every source, whose end only `idle` announces. A style that starts
 * to load fires `styledataloading`, one that fails fires `error`, and `setStyle(null)` fires nothing.
 */
export class FakeMap {
  constructor({ zoom = 3, worldCopies = true } = {}) {
    this.listeners = new Map();
    this.onceListeners = new Map();
    this.implementations = new Map(); // custom layers by id
    this.style = "loaded"; // null (none) | "loading" | "sources" (JSON loaded, sources loading) | "loaded"
    this.repaints = 0;
    this.zoom = zoom;
    this.worldCopies = worldCopies;
    this.layers = [];
    this.transform = { worldSize: 512 * 2 ** zoom };
    this.fitted = null;
  }
  on(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type).add(fn);
    return this;
  }
  off(type, fn) { this.listeners.get(type)?.delete(fn); this.onceListeners.get(type)?.delete(fn); return this; }
  once(type, fn) {
    if (!this.onceListeners.has(type)) this.onceListeners.set(type, new Set());
    this.onceListeners.get(type).add(fn);
    return this;
  }
  listens(type) { return Boolean(this.listeners.get(type)?.size || this.onceListeners.get(type)?.size); }
  fire(type, event = {}) {
    if (type === "error" && !this.listens(type)) console.error(event.error);
    for (const fn of [...(this.listeners.get(type) ?? [])]) fn({ type, ...event });
    for (const fn of [...(this.onceListeners.get(type) ?? [])]) {
      this.onceListeners.get(type).delete(fn);
      fn({ type, ...event });
    }
  }
  listenerCount() {
    let n = 0;
    for (const s of [...this.listeners.values(), ...this.onceListeners.values()]) n += s.size;
    return n;
  }
  triggerRepaint() { this.repaints++; }
  getZoom() { return this.zoom; }
  getRenderWorldCopies() { return this.worldCopies; }
  fitBounds(b) { this.fitted = b; }
  isStyleLoaded() {
    if (this.style) return this.style === "loaded";
    console.warn("There is no style added to the map.");
  }
  _needStyle(json = true) {
    if (!this.style) throw new TypeError("Cannot read properties of null (style)");
    if (json && this.style === "loading") throw new Error("Style is not done loading");
  }
  getLayer(id) {
    this._needStyle(false);
    return this.layers.includes(id) ? { id, implementation: this.implementations.get(id) } : undefined;
  }
  getLayersOrder() { this._needStyle(false); return [...this.layers]; }
  addLayer(layer, beforeId) {
    if (!this.style) { // MapLibre starts an empty style, synchronously
      this.setStyle([]);
      this.loadStyle();
      this.style = "loaded";
    }
    this._needStyle();
    if (this.layers.includes(layer.id)) {
      this.fire("error", { error: new Error(`Layer "${layer.id}" already exists on this map.`) });
      return;
    }
    const i = beforeId ? this.layers.indexOf(beforeId) : -1;
    if (i >= 0) this.layers.splice(i, 0, layer.id); else this.layers.push(layer.id);
    this.added = { layer, beforeId };
    this.implementations.set(layer.id, layer);
    layer.onAdd(this, this.gl);
  }
  removeLayer(id) {
    this._needStyle();
    if (!this.layers.includes(id)) {
      this.fire("error", { error: new Error(`Cannot remove non-existing layer "${id}".`) });
      return;
    }
    const layer = this.implementations.get(id);
    this.layers.splice(this.layers.indexOf(id), 1);
    this.implementations.delete(id);
    layer?.onRemove(this, this.gl);
    this.fire("styledata");
  }
  remove() {
    this._dropStyle();
    this.gl.loseContext();
    this.fire("remove");
  }
  _dropStyle(next = null, layers = []) {
    this.style = next;
    this.layers = layers;
    this.implementations.clear();
  }
  /** `setStyle(null)`, which fires nothing, or `setStyle(…, { diff: false })`; `loadStyle()` then `loadSources()` finish it, or `failStyle()`. */
  setStyle(layers) {
    if (!layers) return this._dropStyle();
    this._dropStyle("loading", [...layers]);
    this.fire("styledataloading");
  }
  failStyle(message = "Not Found (404)") { this.fire("error", { error: new Error(message) }); }
  loadStyle() {
    this.style = "sources";
    this.fire("styledata");
    this.fire("style.load");
    this.fire("styledata"); // the style's first frame
  }
  loadSources() { this.style = "loaded"; this.fire("idle"); }
  /** MapLibre v5: a lost context destroys the style (`onRemove`); the restore loads its JSON layers again. */
  loseContext() {
    this.gl.loseContext();
    // A style whose JSON has not loaded is not restored; neither is no style at all.
    this.lostLayers = this.style && this.style !== "loading" ? this.layers.filter((id) => !this.implementations.has(id)) : null;
    for (const layer of this.implementations.values()) layer.onRemove(this, this.gl);
    this._dropStyle();
    this.fire("webglcontextlost");
  }
  restoreContext() {
    this.gl.restoreContext();
    if (this.lostLayers) this.setStyle(this.lostLayers);
    this.fire("webglcontextrestored");
  }
}

// ------------------------------------------------------------------------------------------
// Relay worker double (records posts; the test scripts the replies)
// ------------------------------------------------------------------------------------------

export class FakeWorker {
  constructor(url) {
    this.url = url;
    this.posted = [];
    this.terminated = false;
    this.onmessage = null;
    this.onerror = null;
  }
  postMessage(msg) {
    if (this.terminated) throw new Error("postMessage after terminate");
    this.posted.push(msg);
  }
  terminate() { this.terminated = true; }
  emit(msg) { this.onmessage?.({ data: msg }); }
  of(type) { return this.posted.filter((m) => m.type === type); }
  last(type) { return this.of(type).at(-1); }
}

/** The worker side of the relay delivers ordered v4 ops to the custom layer. */
export function relayMirror(capabilities, epoch = 1) {
  const sink = {
    ops: [], bytes: 0, epoch,
    op(op, transfer, bytes = 0) { this.ops.push(op); this.bytes += bytes; },
  };
  const mirror = new RelayForwarder(sink);
  mirror.byteCap = capabilities.gpuBudgetBytes;
  mirror.manifest = bytes => { for (const _ of mirror.manifestSteps(bytes)); };
  mirror.flush = (worker, ep = sink.epoch) => {
    const ops = sink.ops.splice(0), bytes = sink.bytes;
    sink.bytes = 0;
    if (ops.length) worker.emit({ type: "relay", epoch: ep, ops, bytes });
    return ops;
  };
  mirror.sink = sink;
  return mirror;
}

/** rg_core::r32ui::encode */
export function encodeR32ui(v) {
  const f = new Float32Array([v]);
  if (!Number.isFinite(f[0])) return 0;
  return (new Uint32Array(f.buffer)[0] ^ 0x7f800000) >>> 0;
}

/** Strip descriptor [qid, id, ifd, tx, ty, row, rows, w, h, format] (format 3 = R32UI, 0 = RGBA8). */
export function stripDesc(t, row, rows, format = 3, qid = 1) {
  return Uint32Array.from([qid, t.id, t.ifd ?? 0, t.tx, t.ty, row, rows, t.w, t.h, format]);
}

// ------------------------------------------------------------------------------------------
// MapLibre camera matrices (gl-matrix semantics, column-major, float64)
// ------------------------------------------------------------------------------------------

const ident = () => { const m = new Float64Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; };
export function mul(a, b) {
  const o = new Float64Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    o[c * 4 + r] = s;
  }
  return o;
}
const scaleM = (x, y, z) => { const m = ident(); m[0] = x; m[5] = y; m[10] = z; return m; };
const translateM = (x, y, z) => { const m = ident(); m[12] = x; m[13] = y; m[14] = z; return m; };
const rotX = (a) => { const m = ident(), c = Math.cos(a), s = Math.sin(a); m[5] = c; m[6] = s; m[9] = -s; m[10] = c; return m; };
const rotZ = (a) => { const m = ident(), c = Math.cos(a), s = Math.sin(a); m[0] = c; m[1] = s; m[4] = -s; m[5] = c; return m; };
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), m = new Float64Array(16);
  m[0] = f / aspect; m[5] = f; m[10] = (far + near) / (near - far); m[11] = -1; m[14] = (2 * far * near) / (near - far);
  return m;
}

export const mercX = (lng) => (lng + 180) / 360;
export const mercY = (lat) => (1 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / Math.PI) / 2;

/**
 * MapLibre's `customLayerMatrix()` (v4) == `defaultProjectionData.mainMatrix` (v5, Mercator):
 * perspective · flipY · translate(−d) · rotateX(pitch) · rotateZ(−bearing) · translate(−center px) · scale(worldSize).
 * Also returns the pixel-space `viewProj` (v5 `modelViewProjectionMatrix`).
 */
export function maplibreMatrix({ lng, lat, zoom, pitch = 0, bearing = 0, width = 1024, height = 768, fov = 0.6435011087932844 }) {
  const worldSize = 512 * 2 ** zoom;
  const dist = (0.5 / Math.tan(fov / 2)) * height;
  const p = (pitch * Math.PI) / 180;
  // MapLibre's farZ: the ground point at the top edge of the view, plus 1%.
  const groundAngle = Math.PI / 2 + p, above = fov / 2;
  const topHalf = (Math.sin(above) * dist) / Math.sin(Math.min(Math.max(Math.PI - groundAngle - above, 0.01), Math.PI - 0.01));
  const far = (Math.cos(Math.PI / 2 - p) * topHalf + dist) * 1.01;
  let m = perspective(fov, width / height, height / 50, far);
  m = mul(m, scaleM(1, -1, 1));
  m = mul(m, translateM(0, 0, -dist));
  m = mul(m, rotX(p));
  m = mul(m, rotZ((-bearing * Math.PI) / 180));
  m = mul(m, translateM(-mercX(lng) * worldSize, -mercY(lat) * worldSize, 0));
  const viewProj = m;
  const matrix = mul(m, scaleM(worldSize, worldSize, worldSize));
  return { matrix, viewProj, worldSize, width, height };
}

/** Screen pixel (x right, y down) of a clip-space position. */
export function clipToScreen(c, width, height) {
  return [((c[0] / c[3]) * 0.5 + 0.5) * width, (0.5 - (c[1] / c[3]) * 0.5) * height];
}

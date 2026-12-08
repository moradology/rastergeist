// Deterministic WebGL2 mock shared by the worker tests: a GL allocation ledger,
// a frame clock (`now`) that draws and strip uploads advance, and an
// independent decoder for the native R32UI tile word.
import assert from "node:assert/strict";

export function gpu(fault = {}) {
  const live = new Set(), formats = new Map(), bindings = new Map();
  const state = { live, bytes: 0, peak: 0, reads: 0, draws: 0, errors: 0,
    now: 0, load: 0, measureWork: true, taps: 24, drawCost: 0, uploads: 0, sample: null,
    uploadCost: 0, frame: 0, uploadFrames: [] };
  let unit = "TEXTURE0", fb, prog, viewport = [0, 0, 1, 1], vao, tf, query, queryStart;
  const enabled = new Set();
  const uniforms = new Map();
  function valid(obj) {
    if (obj && !live.has(obj)) {
      state.errors++;
      assert.fail("GL used a deleted " + obj.kind);
    }
    return obj;
  }
  function allocate(obj, size) {
    valid(obj);
    state.bytes += size - obj.bytes;
    obj.bytes = size;
    state.peak = Math.max(state.peak, state.bytes);
  }
  const gl = {
    NO_ERROR: 0, getError: () => state.errors,
    getParameter(key) {
      return ({ disjoint: !!fault.disjoint, MAX_TEXTURE_SIZE: fault.size ?? 4096, CURRENT_PROGRAM: prog, VIEWPORT: viewport,
        ACTIVE_TEXTURE: unit, TEXTURE_BINDING_2D: bindings.get(unit), VERTEX_ARRAY_BINDING: vao,
        ARRAY_BUFFER_BINDING: formats.get("ARRAY_BUFFER"), TRANSFORM_FEEDBACK_BINDING: tf,
        TRANSFORM_FEEDBACK_BUFFER_BINDING: formats.get("TRANSFORM_FEEDBACK_BUFFER"),
        DRAW_FRAMEBUFFER_BINDING: fb, READ_FRAMEBUFFER_BINDING: fb })[key] ?? null;
    },
    isContextLost: () => false,
    getExtension: name => fault.timer && name === "EXT_disjoint_timer_query_webgl2"
      ? { TIME_ELAPSED_EXT: "elapsed", GPU_DISJOINT_EXT: "disjoint" } : null,
    beginQuery(_, q) { assert.ok(!query); query = valid(q); queryStart = state.drawCost; },
    endQuery() { query.ns = (state.drawCost - queryStart) * 1e6; query = null; },
    getQueryParameter(q, name) { return name === "QUERY_RESULT_AVAILABLE" || valid(q).ns; },
    isProgram: o => live.has(o), isBuffer: o => live.has(o), isVertexArray: o => live.has(o),
    isTransformFeedback: o => live.has(o),
    isEnabled: k => enabled.has(k), enable: k => enabled.add(k), disable: k => enabled.delete(k),
    bindTransformFeedback(_, o) { tf = valid(o); },
    bindBufferBase(k, i, o) { formats.set(k, valid(o)); },
    getBufferSubData(k, off, dest) {
      valid(formats.get(k));
      dest.set([3/256, fault.df64 ? 1 : 1 + 2**-23, 0, 1]);
    },
    getShaderPrecisionFormat: (_, format) => format === "HIGH_FLOAT"
      ? { precision: fault.precision ?? 23, rangeMax: 127, rangeMin: 127 }
      : { precision: 0, rangeMax: fault.intRange ?? 30, rangeMin: 31 },
    shaderSource(s, src) { valid(s).src = src; },
    getShaderParameter: () => !fault.compile,
    attachShader(p, s) {
      (valid(p).attached ??= new Set()).add(valid(s));
      (p.src ??= []).push(s.src);
    },
    detachShader(p, s) { assert.ok(valid(p).attached.delete(valid(s))); },
    linkProgram(p) { p.uniforms = [...new Set(p.src.join(" ").match(/\bu_\w+/g))]; },
    getProgramParameter(p, name) { return name === "LINK_STATUS" ? true : p.uniforms.length; },
    getActiveUniform(p, i) { return { name: p.uniforms[i] }; },
    getUniformLocation: (_, name) => name,
    useProgram(p) { prog = valid(p); },
    uniform1i(name, x) { uniforms.set(name, x); if (name === "u_max_taps") state.taps = x; },
    uniform2f(name, x, y) { uniforms.set(name, [x, y]); },
    activeTexture(u) { unit = u; },
    bindTexture(_, t) { bindings.set(unit, valid(t)); },
    texStorage2D(_, levels, fmt, w, h) {
      const tex = bindings.get(unit);
      allocate(tex, w * h * (fmt === "R8" ? 1 : 4));
      tex.w = w;
      tex.h = h;
      tex.fmt = fmt;
      // Only small fixture textures need a backing store.
      if (w <= 256 && h <= 256) tex.image = fmt === "R32UI" ? new Uint32Array(w*h) : new Uint8Array(w*h*4);
    },
    texSubImage2D(_, lvl, x, y, w, h, fmt, type, src) {
      const tex = valid(bindings.get(unit));
      assert.ok(x + w <= tex.w && y + h <= tex.h);
      const channels = fmt === "RGBA" ? 4 : 1;
      if (tex.fmt === "R32UI" && x === 1 && y > 0 && y + h < tex.h && w === tex.w - 2) {
        state.uploads++;
        state.uploadFrames.push(state.frame);
        state.now += state.uploadCost;
      }
      if (!tex.image) return;
      for (let row = 0; row < h; row++) {
        tex.image.set(src.subarray(row*w*channels, (row+1)*w*channels), ((y+row)*tex.w+x)*channels);
      }
    },
    bindBuffer(target, buf) {
      formats.set(target, valid(buf));
      if (vao && target === "ELEMENT_ARRAY_BUFFER") vao.indices = buf;
    },
    vertexAttribPointer(index) {
      (valid(vao).attributes ??= [])[index] = valid(formats.get("ARRAY_BUFFER"));
    },
    bufferData(target, data) { allocate(formats.get(target), data.byteLength ?? data); },
    bindVertexArray(o) { vao = valid(o); },
    bindFramebuffer(_, f) { fb = valid(f); },
    framebufferTexture2D(_, attachment, target, tex) { valid(fb).attachment = valid(tex); },
    checkFramebufferStatus: () => "FRAMEBUFFER_COMPLETE",
    viewport(x, y, w, h) { viewport = [x,y,w,h]; },
    drawArrays(mode) {
      if (mode === "POINTS" || !fb) return;
      // Independently decode the word and look up the uploaded palette entry.
      assert.match(prog.src.join(" "), /uintBitsToFloat\(word \^ 0x7f800000u\)/);
      const tile = bindings.get("TEXTURE" + uniforms.get("u_tile"));
      const lut = bindings.get("TEXTURE" + uniforms.get("u_lut"));
      const word = fault.fetch ? 0 : tile.image[0];
      const val = new Float32Array(Uint32Array.of(word ^ (fault.xor ? 0 : 0x7f800000)).buffer)[0];
      const [lo, mult] = uniforms.get("u_ramp");
      const i = Math.trunc(Math.min(255, Math.max(0, (val-lo)*mult))) * 4;
      fb.attachment.image.set(lut.image.subarray(i, i+4));
    },
    readPixels(x, y, w, h, format, type, dest) {
      if (fb) { state.reads++; dest.set(fb.attachment.image); }
    },
    drawElements() {
      state.draws++;
      valid(prog);
      assert.ok(valid(vao)?.indices);
      valid(vao.indices);
      for (const buffer of vao.attributes) valid(buffer);
      valid(bindings.get("TEXTURE1"));
      const tex = valid(bindings.get("TEXTURE0"));
      if (!prog.uniforms.includes("u_max_taps")) return;
      // Measure submitted pixels and the actual bound tap uniform. Preserve a
      // decoded interior texel as an independent nearest-sample control.
      const cost = state.load * viewport[2]*viewport[3] / (192*192) * (0.6 + 0.4*state.taps/24);
      if (state.measureWork) state.now += cost;
      state.drawCost += cost;
      if (tex.image) state.sample = new Float32Array(Uint32Array.of(tex.image[tex.w+1] ^ 0x7f800000).buffer)[0];
    },
  };
  for (const kind of ["Shader", "Program", "Texture", "Buffer", "VertexArray", "TransformFeedback", "Framebuffer", "Query"]) {
    gl["create"+kind] = () => { const obj = { kind, bytes: 0 }; live.add(obj); return obj; };
    gl["delete"+kind] = obj => {
      if (obj == null) return;
      valid(obj);
      assert.equal(obj.kind, kind);
      state.bytes -= obj.bytes;
      if (kind === "Shader") for (const p of live) assert.ok(!p.attached?.has(obj));
      if (prog === obj) prog = null;
      if (vao === obj) vao = null;
      if (tf === obj) tf = null;
      if (fb === obj) fb = null;
      for (const map of [bindings, formats]) {
        for (const [k, v] of map) if (v === obj) map.delete(k);
      }
      live.delete(obj);
    };
  }
  state.gl = new Proxy(gl, { get: (obj, k) => obj[k] ?? (k === k.toUpperCase() ? k : () => {}) });
  return state;
}

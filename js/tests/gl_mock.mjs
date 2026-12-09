// Deterministic WebGL2 mock shared by the worker tests: a GL allocation ledger,
// a frame clock (`now`) that draws and strip uploads advance, and an
// independent decoder for the native R32UI tile word. Draw cost and `shaded`
// count the pixels a draw can touch (viewport ∩ scissor). Set `state.log = []`
// to record clears, data-pass draws and pan-cache presents with their target,
// viewport and scissor box.
import assert from "node:assert/strict";

export function gpu(fault = {}) {
  const live = new Set(), formats = new Map(), bindings = new Map();
  const state = { live, bytes: 0, peak: 0, reads: 0, draws: 0, clears: 0, errors: 0,
    now: 0, load: 0, measureWork: true, taps: 24, drawCost: 0, uploads: 0, sample: null,
    uploadCost: 0, frame: 0, uploadFrames: [], shaded: 0, presents: 0, log: null };
  let unit = "TEXTURE0", fb, prog, viewport = [0, 0, 1, 1], vao, tf, query, queryStart;
  let box = [0, 0, 0, 0];
  // Pixels of the bound framebuffer a draw or clear can write: viewport ∩ scissor.
  function region() {
    const [vx, vy, vw, vh] = viewport;
    if (!enabled.has("SCISSOR_TEST")) return [vx, vy, vw, vh];
    const x0 = Math.max(vx, box[0]), y0 = Math.max(vy, box[1]);
    const x1 = Math.min(vx + vw, box[0] + box[2]), y1 = Math.min(vy + vh, box[1] + box[3]);
    return [x0, y0, Math.max(0, x1 - x0), Math.max(0, y1 - y0)];
  }
  const record = (op, extra = {}) => state.log?.push({ op, fb: fb ?? null, viewport: [...viewport],
    scissor: enabled.has("SCISSOR_TEST") ? [...box] : null, region: region(), ...extra });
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
        DRAW_FRAMEBUFFER_BINDING: fb, READ_FRAMEBUFFER_BINDING: fb, SAMPLES: fault.samples ?? 0 })[key] ?? null;
    },
    isContextLost: () => Boolean(fault.lost),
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
    uniform2i(name, x, y) { uniforms.set(name, [x, y]); },
    scissor(x, y, w, h) { box = [x, y, w, h]; },
    clear() { state.clears++; record("clear"); },
    activeTexture(u) { unit = u; },
    bindTexture(_, t) { bindings.set(unit, valid(t)); state.log?.push({ op: "bindTexture", unit, tex: t }); },
    texStorage2D(_, levels, fmt, w, h) {
      const tex = bindings.get(unit);
      // Optional per-texture cost, e.g. to spread a manifest install over slices.
      state.textures = (state.textures ?? 0) + 1;
      state.now += state.textureCost ?? 0;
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
    bindVertexArray(o) { vao = valid(o); state.log?.push({ op: "bindVertexArray", vao: o }); },
    bindFramebuffer(_, f) { fb = valid(f); },
    framebufferTexture2D(_, attachment, target, tex) { valid(fb).attachment = valid(tex); },
    checkFramebufferStatus: () => fault.incomplete ? "FRAMEBUFFER_INCOMPLETE_ATTACHMENT" : "FRAMEBUFFER_COMPLETE",
    viewport(x, y, w, h) { viewport = [x,y,w,h]; },
    drawArrays(mode) {
      if (prog?.uniforms.includes("u_ring")) {
        // Pan-cache present: one quad fetching the ring bound to TEXTURE0.
        state.presents++;
        record("present", { ring: valid(bindings.get("TEXTURE0")), origin: uniforms.get("u_ring_origin") });
        return;
      }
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
      const [, , w, h] = region();
      state.shaded += w * h;
      record("draw", { tile: tex, band: uniforms.get("u_band") });
      const cost = state.load * w * h / (192*192) * (0.6 + 0.4*state.taps/24);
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

// Mosaic manifest v3 ([magic, version] + the single-view header, then 88 B records ending with
// the painter scene and the gutter owner band ([x, y], default uncapped); `corners` are positions
// relative to the f64 `origin`, which equal pixel coordinates by default) behind a Manifest v3 command
// header, as Rust's residency ledger emits it. Each record is ALLOCated unless `alloc: false`
// (the tile already holds a texture); `group` (default: the scene) names its binding group;
// `resume: rows` adds a RESUME command keeping that many rows of an incomplete texture.
// `evict` lists `[group, ifd, tx, ty]` tiles the ledger releases first. Sequence numbers only
// increase (gaps are allowed).
let mosaicSeq = 0;
export function mosaicManifest(records, size = 4, { evict = [] } = {}) {
  const nv = 4, ni = 6, vertices = 32 + 88*records.length;
  const bytes = new Uint8Array(vertices + records.length*(nv*24+ni*2));
  const dv = new DataView(bytes.buffer), word = (p, n) => dv.setUint32(p, n, true);
  word(0, 0x52474d32); word(4, 3); word(8, records.length); word(12, 1); word(28, records.length*nv);
  records.forEach(({ scene, tx = 0, level = 0, corners, origin = [0, 0], band = [0, 0] }, i) => {
    const p = 32+88*i;
    word(p, i); word(p+8, tx); word(p+16, size); word(p+20, size);
    dv.setFloat64(p+24, origin[0], true); dv.setFloat64(p+32, origin[1], true);
    word(p+40, i*nv); word(p+44, nv); word(p+48, i*ni); word(p+52, ni);
    const uv = [[0,0],[size,0],[0,size],[size,size]];
    const positions = corners ?? uv;
    const xs = positions.map(([x]) => x), ys = positions.map(([,y]) => y);
    [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)].forEach((v, j) => dv.setFloat32(p+56+4*j, v, true));
    word(p+72, level); word(p+76, 1); word(p+80, scene); word(p+84, band[0] | band[1] << 16);
    positions.forEach(([x, y], k) => {
      const v = vertices + 24*(i*nv+k);
      dv.setFloat32(v, x, true); dv.setFloat32(v+4, y, true);
      dv.setFloat32(v+16, uv[k][0], true); dv.setFloat32(v+20, uv[k][1], true);
    });
  });
  const commands = evict.map(([group, ifd, tx, ty]) => [2, group, ifd, tx, ty]);
  records.forEach(({ scene, group = scene, alloc = true, resume = 0 }, i) => {
    if (alloc) commands.push([4, i, group, 0, 0]);
    if (resume) commands.push([5, i, resume, 0, 0]);
  });
  const head = new Uint32Array([0x52474d33, ++mosaicSeq, commands.length, ...commands.flat()]);
  const out = new Uint8Array(head.byteLength + bytes.byteLength);
  out.set(new Uint8Array(head.buffer));
  out.set(bytes, head.byteLength);
  return out;
}

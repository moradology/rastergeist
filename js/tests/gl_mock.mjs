// Deterministic WebGL2 mock shared by the worker tests: a GL allocation ledger,
// a frame clock (`now`) that draws and strip uploads advance, and an
// independent decoder for the native R32UI tile word. Draw cost and `shaded`
// count the pixels a draw can touch (viewport ∩ scissor), once per instance. Set
// `state.log = []` to record clears, data-pass draws and pan-cache presents with
// their target, viewport and scissor box.
//
// Tiles draw instanced: `draws` counts drawElementsInstanced calls, `instances` the
// world copies they drew, `glCalls` every GL function called and `calls` how often
// each one was. Vertex arrays keep their own element buffer, attribute pointers and
// divisors, buffers keep their bytes, and each tile draw is checked against them
// (index range, per-vertex and per-instance attributes) and logs the vertices it
// indexes (`vertices`) and the df64 origin of every instance (`origins`); see
// tileDrawFetch in maplibre_harness.mjs.
//
// The page pool (Manifest v4): TEXTURE_2D_ARRAY bindings are tracked per unit next to the
// 2D ones, texStorage3D / texSubImage3D keep the pool's texels (honouring the unpack row
// length a strip segment uses; skips are refused, as real drivers refuse them for 3D uploads
// past the image height), `segments` counts those uploads, and the paged
// addressing probe is answered by an independent page-table and atlas decode. A paged draw
// logs `pool` and `pageTable` instead of `tile`.
import assert from "node:assert/strict";
import { INSTANCE_ATTRIBUTES, VERTEX_ATTRIBUTES, attributeWords, df64Sum, tileDrawFetch } from "./maplibre_harness.mjs";

export function gpu(fault = {}) {
  const live = new Set(), formats = new Map(), bindings = new Map(), arrays = new Map();
  const unpack = { UNPACK_ROW_LENGTH: 0, UNPACK_SKIP_PIXELS: 0, UNPACK_SKIP_ROWS: 0 };
  const state = { live, bytes: 0, peak: 0, reads: 0, draws: 0, instances: 0, glCalls: 0, calls: {}, clears: 0, errors: 0,
    now: 0, load: 0, measureWork: true, taps: 24, drawCost: 0, uploads: 0, sample: null,
    uploadCost: 0, frame: 0, uploadFrames: [], shaded: 0, presents: 0, log: null, segments: 0 };
  let unit = "TEXTURE0", fb, prog, viewport = [0, 0, 1, 1], vao, tf, query, queryStart;
  let box = [0, 0, 0, 0];
  // Vertex array state (element buffer, attribute pointers, divisors) is per object.
  const defaultVao = { kind: "VertexArray", attributes: [] };
  const bound = (target) => target === "ELEMENT_ARRAY_BUFFER" ? (vao ?? defaultVao).indices : formats.get(target);
  const attribute = (index) => (vao ?? defaultVao).attributes[index] ??= { enabled: false, divisor: 0 };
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
  // The bound vertex array feeds a tile program: per-vertex offsets and pixel
  // coordinates, per-instance origins. Returns the origin attributes.
  function tileAttributes(perVertex = VERTEX_ATTRIBUTES) {
    for (const index of perVertex) {
      const a = valid(vao).attributes[index];
      assert.ok(a?.enabled && valid(a.buffer) && a.divisor === 0, "per-vertex attribute " + index);
    }
    return INSTANCE_ATTRIBUTES.map((index) => {
      const a = vao.attributes[index];
      assert.ok(a?.enabled && valid(a.buffer) && a.divisor === 1, "per-instance attribute " + index);
      return a;
    });
  }
  const gl = {
    NO_ERROR: 0, getError: () => state.errors,
    getParameter(key) {
      return ({ disjoint: !!fault.disjoint, MAX_TEXTURE_SIZE: fault.size ?? 4096, CURRENT_PROGRAM: prog, VIEWPORT: viewport,
        MAX_ARRAY_TEXTURE_LAYERS: fault.layers ?? 2048, MAX_3D_TEXTURE_SIZE: 2048, TEXTURE_BINDING_2D_ARRAY: arrays.get(unit),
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
      const { store } = valid(formats.get(k));
      dest.set(new dest.constructor(store.slice(off, off + dest.byteLength).buffer));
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
    uniform3i(name, x, y, z) { uniforms.set(name, [x, y, z]); },
    uniform1f(name, v) { uniforms.set(name, v); },
    uniform1fv(name, v) { uniforms.set(name, Array.from(v)); },
    uniform4iv(name, v) { uniforms.set(name, Array.from(v)); },
    uniform4fv(name, v) { uniforms.set(name, Array.from(v)); },
    pixelStorei(name, value) { if (name in unpack) unpack[name] = value; },
    scissor(x, y, w, h) { box = [x, y, w, h]; },
    clear() { state.clears++; record("clear"); },
    activeTexture(u) { unit = u; },
    bindTexture(target, t) {
      (target === "TEXTURE_2D_ARRAY" ? arrays : bindings).set(unit, valid(t));
      state.log?.push({ op: "bindTexture", unit, tex: t });
    },
    // The page pool: `depth` layers, four bytes per texel (R32UI or RGBA8).
    texStorage3D(target, levels, fmt, w, h, depth) {
      assert.equal(target, "TEXTURE_2D_ARRAY");
      const tex = valid(arrays.get(unit));
      assert.ok(tex && tex.w === undefined, "texStorage3D needs a fresh bound array texture");
      assert.ok(depth <= (fault.layers ?? 2048) && Math.max(w, h) <= (fault.size ?? 4096), "pool within the device limits");
      // `state.failPool`: the driver refuses the allocation.
      if (state.failPool) throw Error("mock GL: out of memory allocating the page pool");
      state.textures = (state.textures ?? 0) + 1;
      allocate(tex, w * h * depth * 4);
      Object.assign(tex, { w, h, depth, fmt });
      if (w * h * depth <= 1 << 22) tex.image = fmt === "R32UI" ? new Uint32Array(w * h * depth) : new Uint8Array(w * h * depth * 4);
    },
    // One strip segment into one pool layer, cut from the strip by the unpack state.
    texSubImage3D(target, lvl, x, y, z, w, h, depth, fmt, type, src) {
      assert.equal(target, "TEXTURE_2D_ARRAY");
      const tex = valid(arrays.get(unit));
      assert.ok(depth === 1 && x >= 0 && y >= 0 && x + w <= tex.w && y + h <= tex.h && z < tex.depth, "segment inside the pool");
      const channels = fmt === "RGBA" ? 4 : 1, rowLength = unpack.UNPACK_ROW_LENGTH || w;
      assert.deepEqual([unpack.UNPACK_SKIP_ROWS, unpack.UNPACK_SKIP_PIXELS], [0, 0], "3D uploads use no unpack skips");
      state.segments++;
      (state.segmentFrames ??= []).push(state.frame);
      state.now += state.uploadCost;
      for (let row = 0; row < h; row++) {
        const from = row * rowLength * channels;
        assert.ok(from + w * channels <= src.length, "segment inside the strip");
        tex.image?.set(src.subarray(from, from + w * channels), ((z * tex.h + y + row) * tex.w + x) * channels);
      }
    },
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
      assert.deepEqual(Object.values(unpack), [0, 0, 0], "2D uploads with the default unpack state");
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
      if (target === "ELEMENT_ARRAY_BUFFER") (vao ?? defaultVao).indices = valid(buf);
      else formats.set(target, valid(buf));
    },
    enableVertexAttribArray(index) { attribute(index).enabled = true; },
    vertexAttribPointer(index, size, type, normalized, stride, offset) {
      assert.deepEqual([size, type], [2, "FLOAT"]);
      Object.assign(attribute(index), { buffer: valid(formats.get("ARRAY_BUFFER")), stride, offset });
    },
    vertexAttribDivisor(index, divisor) {
      // A divisor on the default vertex array would leak into every other draw of the context.
      assert.ok(valid(vao), "vertexAttribDivisor on the default vertex array");
      attribute(index).divisor = divisor;
    },
    bufferData(target, data) {
      const buf = bound(target);
      allocate(buf, data.byteLength ?? data);
      buf.uploads = (buf.uploads ?? 0) + 1;
      buf.store = typeof data === "number" ? new Uint8Array(data)
        : new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
    },
    bufferSubData(target, at, data, from = 0, length = data.length - from) {
      const { store } = valid(bound(target));
      const bytes = new Uint8Array(data.buffer, data.byteOffset + from * data.BYTES_PER_ELEMENT, length * data.BYTES_PER_ELEMENT);
      assert.ok(at + bytes.length <= store.length, "bufferSubData past the end of the buffer");
      store.set(bytes, at);
    },
    bindVertexArray(o) { vao = valid(o); state.log?.push({ op: "bindVertexArray", vao: o }); },
    bindFramebuffer(_, f) { fb = valid(f); },
    framebufferTexture2D(_, attachment, target, tex) { valid(fb).attachment = valid(tex); },
    framebufferTextureLayer(_, attachment, tex, level, layer) { Object.assign(valid(fb), { attachment: valid(tex), layer }); },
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
      const lut = bindings.get("TEXTURE" + uniforms.get("u_lut"));
      let word;
      if (prog.uniforms.includes("u_pool")) {
        // Independently walk the probe's levels, stopping on the first arrived
        // own texel (including a zero word). The overview contains the test word.
        const pool = arrays.get("TEXTURE" + uniforms.get("u_pool")), table = bindings.get("TEXTURE" + uniforms.get("u_pt"));
        const [p, a, side] = uniforms.get("u_pool_geometry"), mask = (1 << side) - 1;
        const levels = fault.levelWalk ? 1 : uniforms.get("u_levels");
        for (let l = 0; l < levels; l++) {
          const [ax, ay] = uniforms.get("u_level_anchor").slice(4*l);
          const [phiX, phiY, sx, sy] = uniforms.get("u_level_map").slice(4*l);
          const [blockX, blockY, pageX, pageY] = uniforms.get("u_level_window").slice(4*l);
          const tx = ax + Math.floor(phiX + sx * 1.5), ty = ay + Math.floor(phiY + sy * .5);
          const px = tx >> p, py = ty >> p;
          if (blockX < 0 || px-pageX < 0 || px-pageX > mask || py-pageY < 0 || py-pageY > mask) continue;
          const entry = table.image[(blockY + (py & mask)) * table.w + blockX + (px & mask)];
          const slot = entry & 0x7fff, ready = (entry >>> 15) & 0x1ff, cell = slot & ((1 << (2 * a)) - 1);
          const layer = fault.atlas ? 0 : slot >> (2 * a), lx = tx & ((1 << p) - 1), ly = ty & ((1 << p) - 1);
          if (!((entry >>> 24) & 1) || ly >= ready) continue;
          const x = ((cell & ((1 << a) - 1)) << p) + lx, y = ((cell >> a) << p) + ly;
          word = pool.image[(layer * pool.h + y) * pool.w + x];
          break;
        }
        if (!word) return fb.attachment.image.fill(0);
      } else {
        word = fault.fetch ? 0 : bindings.get("TEXTURE" + uniforms.get("u_tile")).image[0];
      }
      const val = new Float32Array(Uint32Array.of(word ^ (fault.xor ? 0 : 0x7f800000)).buffer)[0];
      const [lo, mult] = uniforms.get("u_ramp");
      const i = Math.trunc(Math.min(255, Math.max(0, (val-lo)*mult))) * 4;
      fb.attachment.image.set(lut.image.subarray(i, i+4));
    },
    readPixels(x, y, w, h, format, type, dest) {
      if (!fb) return;
      state.reads++;
      // One texel of the pool layer attached for value inspection, or the probe's pixel.
      const image = fb.attachment.image;
      if (format === "RGBA_INTEGER") dest.set([image[(fb.layer * fb.attachment.h + y) * fb.attachment.w + x], 0, 0, 1]);
      else dest.set(image);
    },
    // The df64 probe: one point through the instanced attribute path into transform
    // feedback. Run the shader's TwoSum on what the vertex array actually fetches.
    drawArraysInstanced(mode, first, count, instances) {
      assert.deepEqual([mode, first, count, instances], ["POINTS", 0, 1, 1]);
      const [originHi, originLo] = tileAttributes([0, 1]).map((a) => attributeWords(a, 0));
      const [offHi, offLo] = [0, 1].map((index) => attributeWords(vao.attributes[index], first));
      const [sx, sy] = uniforms.get("u_scale");
      const clip = [0, 1].map((i) => fault.df64 ? Math.fround(originHi[i] + offHi[i])
        : df64Sum(originHi[i], originLo[i], offHi[i], offLo[i]));
      valid(formats.get("TRANSFORM_FEEDBACK_BUFFER")).store
        .set(new Uint8Array(Float32Array.of(clip[0] * sx, clip[1] * sy, 0, 1).buffer));
    },
    // Tiles never draw one call per world copy.
    drawElements() { assert.fail("tiles draw with drawElementsInstanced"); },
    drawElementsInstanced(mode, count, type, offset, instances) {
      state.draws++;
      state.instances += instances;
      valid(prog);
      assert.equal(mode, "TRIANGLES");
      assert.ok(instances > 0, "an instanced draw without instances");
      const width = { UNSIGNED_SHORT: 2, UNSIGNED_INT: 4 }[type];
      assert.ok(width && offset % width === 0 && count % 3 === 0, "index type, offset and count");
      tileAttributes();
      const { vertices, origins, error } = tileDrawFetch((i) => vao.attributes[i], valid(vao.indices).store, width, offset, count, instances);
      assert.equal(error, undefined);
      const paged = prog.uniforms.includes("u_pool");
      if (paged) {
        // A paged scene: the pool on unit 0 (2D array), the ramp on 1, the page table on 2.
        const pool = valid(arrays.get("TEXTURE0")), pageTable = valid(bindings.get("TEXTURE2"));
        assert.ok(pool?.w && pageTable?.w, "a paged draw binds its pool and page table");
        assert.deepEqual([uniforms.get("u_pool"), uniforms.get("u_pt")], [0, 2], "paged sampler units");
        assert.ok(uniforms.get("u_levels") >= 1 && uniforms.get("u_pool_geometry"), "paged scene uniforms");
        const [, , w, h] = region();
        state.shaded += w * h * instances;
        record("draw", { pool, pageTable, vao, vertices, origins, levels: uniforms.get("u_levels") });
        const cost = instances * state.load * w * h / (192*192) * (0.6 + 0.4*state.taps/24);
        if (state.measureWork) state.now += cost;
        state.drawCost += cost;
        return;
      }
      valid(bindings.get("TEXTURE1"));
      const tex = valid(bindings.get("TEXTURE0"));
      if (!prog.uniforms.includes("u_max_taps")) return;
      // Measure submitted pixels and the actual bound tap uniform. Preserve a
      // decoded interior texel as an independent nearest-sample control.
      const [, , w, h] = region();
      state.shaded += w * h * instances;
      record("draw", { tile: tex, band: uniforms.get("u_band"), vao, vertices, origins });
      const cost = instances * state.load * w * h / (192*192) * (0.6 + 0.4*state.taps/24);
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
      for (const map of [bindings, formats, arrays]) {
        for (const [k, v] of map) if (v === obj) map.delete(k);
      }
      // Deleting a buffer detaches it from the bound vertex array only.
      if ((vao ?? defaultVao).indices === obj) (vao ?? defaultVao).indices = undefined;
      live.delete(obj);
    };
  }
  gl.createVertexArray = () => { const obj = { kind: "VertexArray", bytes: 0, attributes: [] }; live.add(obj); return obj; };
  const noop = () => {};
  state.gl = new Proxy(gl, { get(obj, k) {
    if (typeof k !== "string" || k === k.toUpperCase()) return obj[k] ?? k;
    const fn = obj[k] ?? noop;
    if (typeof fn !== "function") return fn;
    return (...args) => {
      state.glCalls++;
      state.calls[k] = (state.calls[k] ?? 0) + 1;
      return fn.apply(obj, args);
    };
  } });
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
    // Tile-local indices of the one-cell row-major grid, as rg-mesh packs them.
    [0, 1, 3, 0, 3, 2].forEach((index, k) => dv.setUint16(vertices + 24*nv*records.length + 2*(i*ni+k), index, true));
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

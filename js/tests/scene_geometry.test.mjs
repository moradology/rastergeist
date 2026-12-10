import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { CAP, WORLD, worldCopyRange } from "../geo/mercator.js";
import { Abi, POLL } from "../host/abi.js";
import { compileFormula } from "../host/expr.js";
import { MAX_INSTANCES } from "../host/gl/scene_geometry.js";
import { NativeRenderer, RENDERER_BYTES, createTexture, sceneGeometryBytes } from "../host/gl_native.js";
import { gpu } from "./gl_mock.mjs";
import { encodeV4, mosaicStack, takeSeq } from "./paged_harness.mjs";

function setup(t, options) {
  const driver = gpu(), gl = driver.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), undefined, undefined, options);
  t.after(() => {
    r.dispose();
    assert.deepEqual([driver.live.size, driver.bytes], [0, 0], "dispose() leaves no GL object behind");
  });
  // One frame: what it reports, its data-pass draws, and how often it called each GL function.
  const frame = (bounds, width, height, mesh = false) => {
    const before = { ...driver.calls };
    driver.log = [];
    const { draws, instances } = r.draw(bounds, width, height, mesh);
    const log = driver.log.filter((e) => e.op === "draw");
    driver.log = null;
    return { draws, instances, log, calls: (name) => (driver.calls[name] ?? 0) - (before[name] ?? 0) };
  };
  return { r, driver, frame };
}


test("each scene draws all visible world copies in one call with exact df64 origins", t => {
  const {r, driver, frame} = setup(t);
  const stack = mosaicStack(3);
  r.manifest(stack.manifest);
  for (const strip of stack.strips) r.upload(...strip);
  const bounds = [-1.9 * WORLD, -32, 1.9 * WORLD, 0];
  const f = frame(bounds, 100, 30);
  assert.deepEqual([f.draws, f.instances], [3, 9]);
  const offsets = [-WORLD, 0, WORLD].map(x => [Math.fround(x), 16, Math.fround(x - Math.fround(x)), 0]);
  for (const draw of f.log) assert.deepEqual(draw.origins, offsets);
  assert.equal(frame(bounds, 100, 30).calls("bufferSubData"), 0);
  const mesh = frame(bounds, 100, 30, true);
  assert.deepEqual([mesh.draws, mesh.instances], [6, 18]);
  assert.equal(r.gpuBytes, driver.bytes);
});

test("a scene crossing the origin window still draws once without growing its fixed buffer", t => {
  const {r, frame} = setup(t);
  const stack = mosaicStack(1);
  r.manifest(stack.manifest);
  const multiple = MAX_INSTANCES + 2;
  const bounds = [-(multiple + 0.25) * WORLD, -32, (multiple + 0.25) * WORLD, 0];
  const bytes = r.gpuBytes;
  const f = frame(bounds, 1200, 32);
  assert.deepEqual([f.draws, f.instances], [1, 2 * multiple + 1]);
  const stride = Math.ceil(f.instances / MAX_INSTANCES);
  for (let i = 0; i < f.instances; i++) {
    const [hi, , lo] = f.log[0].origins[i];
    const reconstructed = hi + lo + (i % stride) * WORLD;
    assert.ok(Math.abs(reconstructed - (i - multiple) * WORLD) < 1e-4);
  }
  const narrow = frame([-32, -32, 32, 0], 32, 32);
  assert.deepEqual(narrow.log[0].origins, [[0, 16, 0, 0]]);
  assert.equal(r.gpuBytes, bytes);
});

test("a mesh crossing the primitive restart index widens its indices and shrinks on replacement", t => {
  const {r, driver, frame} = setup(t);
  const stack = mosaicStack(1), small = stack.scenes[0];
  r.manifest(stack.manifest);
  const fixed = r.gpuBytes - r.paged.geometry.bytes;
  const vertices = new Float32Array(65536 * 6);
  vertices.set(small.vertices);
  vertices.set([20, -4, 0, 0, 20, 4], 65535 * 6);
  const big = {...small, key: small.key + 1, vertices, indices: Uint16Array.of(0, 1, 65535)};
  const install = scene => r.manifest(encodeV4({seq:takeSeq(), scene}));
  install(big);
  assert.equal(r.paged.geometry.indexType, driver.gl.UNSIGNED_INT);
  assert.equal(r.gpuBytes, fixed + sceneGeometryBytes(65536, 3));
  assert.deepEqual(frame([0,-32,32,0],32,32).log[0].vertices[2].slice(0,2), [20,-4]);
  install(small);
  assert.equal(r.paged.geometry.indexType, driver.gl.UNSIGNED_SHORT);
  assert.equal(r.gpuBytes, driver.bytes);
});

test("an invalid replacement window fails closed and leaves no drawable stale mesh", t => {
  const {r, frame} = setup(t);
  const stack = mosaicStack(2);
  r.manifest(stack.manifest);
  const scene = stack.scenes[1];
  scene.levels[0].window = 99;
  assert.throws(() => r.manifest(encodeV4({seq:takeSeq(), scene})), /window/);
  assert.equal(frame([0,-32,32,0],32,32).draws, 0);
  assert.equal(r.gpuBytes, RENDERER_BYTES);
});

const wasmBytes = await readFile(new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url));
const fixture = new Uint8Array(await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url)));
async function streamView(t, cap) {
  const { instance: { exports: wasm } } = await WebAssembly.instantiate(wasmBytes, {});
  const { r, driver } = setup(t);
  r.layer("seam", "b0");
  const abi = new Abi(wasm, wasm.rg_engine_new(1 << 24, 8)), scratch = wasm.rg_alloc(fixture.length);
  // The planner's budget is generous: only the ledger's exact bytes meet the cap.
  abi.setGpuLimits(4096, 256);
  abi.setPagedNative(true, 32);
  abi.setNativeGpuBudget(1 << 26);
  abi.setNativeResidencyCap(cap);
  abi.setNativeFixedGpuBytes(r.fixedGpuBytes());
  // The whole 64x64 raster at its own resolution: four 32x32 fine tiles over one overview tile.
  abi.submit("nativeCamera", { bindings: [1, 0], bounds: [1000, 1936, 1064, 2000], width: 64, height: 64,
    ir: compileFormula("b0", { b0: 0 }) });
  for (;;) {
    const rec = abi.poll(1_000_000);
    if (rec.code === POLL.fetch) {
      const chunk = fixture.subarray(Number(rec.offset), Number(rec.offset + rec.len));
      new Uint8Array(wasm.memory.buffer, scratch, chunk.length).set(chunk);
      abi.responseBegin(rec.fetchId, 206, rec.offset);
      assert.equal(wasm.rg_ingest_bytes(abi.handle, rec.fetchId, scratch, chunk.length), 0);
      abi.fetchEnd(rec.fetchId, true);
    } else if (rec.code === POLL.view) {
      r.manifest(abi.view(rec.query));
    } else if (rec.code === POLL.strip) {
      r.upload(rec.desc, new Uint32Array(wasm.memory.buffer, abi.fragmentPtr(rec.token), rec.len / 4));
      abi.releaseFrag(rec.token);
    } else if (rec.code === POLL.done) {
      r.commit();
      assert.equal(r.gpuBytes, driver.bytes);
      assert.equal(r.peakGpuBytes, driver.peak);
      assert.equal(r.v4.divergences, 0);
      assert.equal(abi.pagePoolStats().gpuBytes, r.gpuBytes);
      wasm.rg_free(scratch, fixture.length);
      wasm.rg_engine_free(abi.handle);
      return { bytes: r.gpuBytes, pages: r.pagedStats.pool.used };
    } else if (rec.code === POLL.failed) {
      return { error: rec.message };
    } else {
      assert.equal(rec.code, POLL.yield);
    }
  }
}

test("Rust and WebGL agree on the complete allocation for every page of a native view", async t => {
  const result = await streamView(t, 1 << 26);
  assert.equal(result.pages, 5);
  assert.ok(result.bytes > 5 * 32 * 32 * 4);
});

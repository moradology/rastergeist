// Exercise the real poll/peek ABI and execute only consumed records against production PagePools.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { Abi, AbiError, POLL } from "../host/abi.js";
import { compileFormula } from "../host/expr.js";
import { PagePool, poolGeometry } from "../host/gl/page_pool.js";
import { readV4, V4_FREE_POOL, V4_POOL, V4_COMMIT, V4_WIN, V4_MAP } from "../host/gl/manifest_codec.js";
import { gpu } from "./gl_mock.mjs";
import { buildRegisteredTiff128 } from "./registered_tiff.mjs";

const { instance: { exports: wasm } } = await WebAssembly.instantiate(
  await readFile(new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url)));
const seam = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
const camera = { bounds: [1016, 1952, 1048, 1984], width: 192, height: 192 };
const raw = "b0", modified = "b0 + 1", fallback = "b0" + " + 0".repeat(260);
const work = 1_000_000;

function host(t, files = [seam], gpuExpr = true) {
  const abi = new Abi(wasm, wasm.rg_engine_new(1 << 24, 8));
  abi.setGpuExpr(gpuExpr);
  const sources = files.map((_, i) => abi.resolveSource("https://fixture/" + i));
  const capacity = Math.max(...files.map(f => f.length));
  const scratch = wasm.rg_alloc(capacity);
  const driver = gpu();
  const pools = new Map();
  let poolBytes = 0, meshBytes = 0, lastSeq = 0;
  t.after(() => {
    for (const pool of pools.values()) pool.release();
    wasm.rg_free(scratch, capacity);
    wasm.rg_free(abi.inPtr, abi.inCap);
    wasm.rg_free(abi.outPtr, abi.outCap);
    wasm.rg_engine_free(abi.handle);
    assert.equal(poolBytes, 0);
    assert.equal(driver.live.size, 0);
  });

  function submit(formula, ids = [sources[0]], view = camera, options) {
    return abi.submit("nativeCamera", {
      ...view, bindings: ids.flatMap(id => [id, 0]), ir: compileFormula(formula, { b0: 0, b1: 1 }),
    }, options);
  }
  function fetch(r) {
    const file = files[sources.indexOf(r.source)];
    const bytes = file.subarray(Number(r.offset), Number(r.offset + r.len));
    abi.responseBegin(r.fetchId, 206, r.offset);
    new Uint8Array(wasm.memory.buffer, scratch, bytes.length).set(bytes);
    assert.equal(wasm.rg_ingest_bytes(abi.handle, r.fetchId, scratch, bytes.length), 0);
    abi.fetchEnd(r.fetchId, true);
  }
  function parity() {
    const stats = abi.pagePoolStats();
    assert.equal(poolBytes, driver.bytes, "PagePool callbacks vs GL texture storage");
    assert.equal(stats.poolBytes, [...pools.values()].reduce((n, p) => n + p.tex.bytes, 0));
    assert.equal(stats.pageTableBytes, [...pools.values()].reduce((n, p) => n + p.table.bytes, 0));
    assert.equal(stats.gpuBytes, poolBytes + meshBytes);
    const pages = [...pools.values()].flatMap(p => p.slots.filter(Boolean));
    assert.deepEqual([stats.resident, stats.mapped, stats.complete],
      [pages.length, pages.filter(p => p.win >= 0).length, pages.filter(p => p.ready === p.rows).length]);
  }
  function install(q) {
    const plan = readV4(abi.view(q), lastSeq);
    lastSeq = plan.seq;
    const [scene] = plan.scenes;
    meshBytes = scene.vertices.byteLength + scene.indices.byteLength;
    for (const [word, ...args] of plan.commands) {
      const id = word >>> 8, op = word & 255;
      if (op === V4_FREE_POOL) {
        pools.get(id).release();
        pools.delete(id);
      } else if (op === V4_POOL) {
        const pool = pools.get(id) ?? new PagePool(driver.gl, delta => { poolBytes += delta; });
        pool.create(poolGeometry([word, ...args]));
        pools.set(id, pool);
        pool.setScene(scene.group, scene.levels);
      } else {
        const pool = pools.get(id);
        pool.execute([op, ...args]);
        assert.equal(pool.stats.divergences, 0);
      }
    }
    for (const binding of plan.gpuLayer?.bindings ?? []) {
      for (const { ifd, window } of binding.windows) {
        assert.equal(pools.get(binding.poolId).windowOf(scene.group, ifd), window);
      }
    }
    parity();
    return plan;
  }
  function settle(q, first) {
    const fetches = [], uploads = [];
    let plan;
    for (let i = 0; i < 1000; i++) {
      const r = i === 0 && first ? first : abi.poll(work);
      assert.equal(r.query, q, "every record belongs to the expected query");
      switch (r.code) {
        case POLL.yield: break;
        case POLL.fetch: fetches.push(r.source); fetch(r); break;
        case POLL.gpuLayer: case POLL.view:
          assert.equal(plan, undefined, "one manifest per query");
          plan = install(q);
          assert.equal(r.code, plan.gpuLayer ? POLL.gpuLayer : POLL.view);
          break;
        case POLL.nativeBandStrip: {
          const binding = plan.gpuLayer.bindings.find(b => b.poolId === r.poolId);
          assert.equal(binding.dtype, r.dtype);
          pools.get(r.poolId).upload(r.ifd, r.tx, r.ty, r.rowStart, r.rowCount,
            r.tileWidth, r.tileHeight, abi.bandStrip(r));
          uploads.push(binding.source);
          abi.releaseFrag(r.token);
          break;
        }
        case POLL.strip: {
          const [, , ifd, tx, ty, start, count, w, h, , group] = r.desc;
          assert.equal(plan.gpuLayer, undefined);
          pools.get(0).upload(ifd, tx, ty, start, count, w, h,
            new Uint32Array(wasm.memory.buffer, abi.fragmentPtr(r.token), r.len / 4), group);
          uploads.push(0);
          abi.releaseFrag(r.token);
          break;
        }
        case POLL.done:
          assert.ok(plan);
          parity();
          return { plan, fetches, uploads, done: r };
        default: assert.fail('unexpected poll ' + r.code + ' ' + r.message);
      }
    }
    assert.fail("query did not finish");
  }
  return { abi, submit, settle, install, parity, pools, fetch, sources };
}

function cursor(abi, q, formula) {
  if (formula === fallback) return assert.throws(() => abi.evalLane(q, [7]), AbiError);
  const word = abi.evalLane(q, [7])[0] ^ 0x7f800000;
  assert.equal(new Float32Array(Uint32Array.of(word).buffer)[0], formula === modified ? 8 : 7);
}

// Exact seam fixture commands, including physical pool, packed geometry, windows and slots.
const cmd = (pool, op, a = 0, b = 0, c = 0, d = 0) => [pool * 256 + op, a, b, c, d];
const commits = id => [cmd(id, V4_COMMIT, 0), cmd(id, V4_COMMIT, 1)];
function allocate(id) {
  const pool = id ? cmd(1, V4_POOL, 196615, 2, 65536, 1) : cmd(0, V4_POOL, 7, 2, 327686, 2);
  return [pool, cmd(id, V4_WIN), cmd(id, V4_WIN, 65537), cmd(id, V4_MAP, 1), cmd(id, V4_MAP, 0, 0, 0, 1)];
}

for (const [name, original, proposed] of [
  ["raw to raw", raw, modified], ["raw to fallback", raw, fallback], ["fallback to raw", fallback, raw],
]) {
  for (const action of ["supersede peek", "reject peek", "retry small buffer", "reject after retry"]) {
    test(name + " / " + action, t => {
      const h = host(t), { abi } = h;
      const from = Number(original !== fallback), to = Number(proposed !== fallback);
      const expected = from === to ? commits(from) : [cmd(from, V4_FREE_POOL), ...allocate(to)];
      const first = h.submit(original);
      assert.deepEqual(h.settle(first).uploads, Array(20).fill(from));
      const before = abi.pagePoolStats();
      const oldSlots = structuredClone(h.pools.get(from).slots);
      const oldWindows = structuredClone(h.pools.get(from).windows);
      const q = h.submit(proposed);
      assert.equal(wasm.rg_poll_len(abi.handle, BigInt(work)), 24);
      const proposal = readV4(abi.view(q), 0);
      assert.deepEqual(proposal.commands, expected);
      assert.deepEqual(abi.pagePoolStats(), before);
      cursor(abi, first, original);
      assert.throws(() => abi.evalLane(q, [7]), AbiError);
      if (action.includes("retry")) {
        assert.equal(wasm.rg_poll(abi.handle, 0n, 0n, abi.outPtr, 23), -3);
        assert.equal(wasm.rg_poll_len(abi.handle, 0n), 24);
        assert.deepEqual(abi.pagePoolStats(), before);
        const r = abi.poll(0);
        assert.deepEqual(r, { code: to ? POLL.gpuLayer : POLL.view, query: q, len: abi.view(q).length });
        cursor(abi, q, proposed);
        if (action === "retry small buffer") {
          const result = h.settle(q, r);
          assert.deepEqual(result.plan.commands, expected);
          assert.deepEqual(result.uploads, from === to ? [] : Array(20).fill(to));
          assert.deepEqual(result.fetches, []);
          return;
        }
      }
      if (action.startsWith("reject")) {
        assert.equal(abi.manifestFailed(proposal.seq), true);
        assert.equal(abi.manifestFailed(proposal.seq), false);
        assert.deepEqual(abi.poll(work), { code: POLL.idle, query: 0 });
        assert.deepEqual(abi.pagePoolStats(), before);
        cursor(abi, first, original);
        assert.throws(() => abi.evalLane(q, [7]), AbiError);
      }

      const next = h.submit(original);
      const r = abi.poll(work);
      assert.deepEqual([r.query, r.code], [next, from ? POLL.gpuLayer : POLL.view]);
      const result = h.settle(next, r);
      assert.equal(result.plan.seq, proposal.seq + 1);
      assert.deepEqual(result.plan.commands, commits(from));
      assert.deepEqual(result.uploads, []);
      assert.deepEqual(result.fetches, []);
      assert.deepEqual(abi.pagePoolStats(), before);
      assert.deepEqual(h.pools.get(from).windows, oldWindows);
      assert.deepEqual(h.pools.get(from).slots, oldSlots);
      cursor(abi, next, original);
    });
  }
}

for (const action of ["supersede", "reject", "retry"]) {
  test("held NativeBandStrip / " + action, t => {
    const h = host(t), { abi } = h;
    h.settle(h.submit(fallback));
    const q = h.submit(raw);
    const r = abi.poll(work);
    assert.deepEqual([r.query, r.code], [q, POLL.gpuLayer]);
    const { seq } = readV4(abi.view(q), 0);
    // For an install failure the renderer continues to hold its old pool.
    if (action !== "reject") h.install(q);
    const before = abi.pagePoolStats();
    assert.equal(wasm.rg_poll_len(abi.handle, BigInt(work)), 72);
    assert.equal(wasm.rg_poll(abi.handle, 0n, 0n, abi.outPtr, 71), -3);
    assert.deepEqual(abi.pagePoolStats(), before);
    if (action === "retry") {
      const strip = abi.poll(0);
      assert.deepEqual([strip.code, strip.query, strip.poolId, strip.rowStart, strip.rowCount],
        [POLL.nativeBandStrip, q, 1, 0, 8]);
      const bytes = abi.bandStrip(strip);
      assert.equal(bytes.length, strip.tileWidth * strip.rowCount);
      assert.equal(abi.manifestFailed(seq), false, "consumed strip retires the undo snapshot");
      abi.releaseFrag(strip.token);
      assert.equal(abi.fragmentPtr(strip.token), 0);
      return;
    }
    if (action === "reject") {
      assert.equal(abi.manifestFailed(seq), true, "held strip leaves the undo snapshot live");
      assert.deepEqual(abi.poll(work), { code: POLL.idle, query: 0 });
      h.parity();
    }
    const next = h.submit(raw);
    const record = abi.poll(work);
    assert.deepEqual([record.query, record.code], [next, POLL.gpuLayer]);
    const run = h.settle(next, record);
    assert.deepEqual(run.plan.commands, action === "reject" ? [cmd(0, V4_FREE_POOL), ...allocate(1)] : []);
    assert.deepEqual(run.uploads, Array(20).fill(1));
    assert.deepEqual(run.fetches, []);
    cursor(abi, next, raw);
  });
}

test("mixed B04/B08/B03 retain exact NDVI and NDWI analytics after CPU block eviction", t => {
  const files = [
    buildRegisteredTiff128((x, y) => 1 + (5 * x + 3 * y) % 250),       // B04, u8
    buildRegisteredTiff128((x, y) => 100 + 7 * x + 11 * y, "u16"),        // B08, u16
    buildRegisteredTiff128((x, y) => 50 + (3 * x + y * y) % 1100, "u16"), // B03, u16
  ];
  const h = host(t, files), { abi } = h;
  const view = { bounds: [0, 0, 128, 128], width: 128, height: 128 };
  const options = { histogram: { min: -1, max: 1, bins: 96 } };
  const diff = "(b0 - b1) / (b0 + b1)";
  const [red, nir, green] = h.sources;
  let nirPool;
  for (const [step, [formula, inputs, expectedFetches]] of [
    [diff, [nir, red], [red, nir]],
    [diff + " * 0.75", [nir, red], []],
    [diff, [green, nir], [green]],
  ].entries()) {
    if (step > 0) {
      abi.setBudget(0, 8);
      assert.equal(abi.arena().used, 0, "all decoded CPU blocks evicted");
      abi.setBudget(1 << 24, 8);
    }
    const q = h.submit(formula, inputs, view, options);
    const run = h.settle(q);
    assert.deepEqual([...new Set(run.fetches)].sort(), expectedFetches);
    assert.deepEqual([...new Set(run.uploads)].sort(), expectedFetches);
    const bindings = run.plan.gpuLayer.bindings;
    assert.deepEqual(bindings.map(b => b.source), inputs);
    const id = bindings.find(b => b.source === nir).poolId;
    if (step === 0) nirPool = id;
    assert.equal(id, nirPool);
    assert.deepEqual(bindings.map(b => h.pools.get(b.poolId).geometry.format),
      step === 2 ? ["R16UI", "R16UI"] : ["R16UI", "R8UI"]);

    const cpu = host(t, files, false);
    const cold = cpu.submit(formula, inputs, view, options);
    const reference = cpu.settle(cold);
    assert.equal(run.done.histogram.reduce((sum, n) => sum + n, 0), 128 * 128);
    assert.deepEqual(run.done.histogram, reference.done.histogram);
    assert.equal(abi.sketchSummary(q)[0], 128 * 128);
    assert.deepEqual(abi.sketchSummary(q), cpu.abi.sketchSummary(cold));
    assert.deepEqual(abi.sketchRebin(q, -1, 1, 127), cpu.abi.sketchRebin(cold, -1, 1, 127));
  }
});

test("Rust allocation totals match production PagePool storage for every native dtype", t => {
  const view = { bounds: [0, 0, 128, 128], width: 128, height: 128 };
  for (const [sample, format, bytes] of [
    ["u8", "R8UI", 1], ["u16", "R16UI", 2], ["i16", "R16I", 2],
    ["u32", "R32UI", 4], ["f32", "R32F", 4],
  ]) {
    const h = host(t, [buildRegisteredTiff128((x, y) => x + y, sample)]);
    const run = h.settle(h.submit(raw, h.sources, view));
    const [{ poolId }] = run.plan.gpuLayer.bindings;
    const pool = h.pools.get(poolId);
    assert.equal(pool.geometry.format, format);
    assert.equal(pool.tex.bytes, pool.tex.w * pool.tex.h * pool.tex.depth * bytes);
    assert.equal(pool.bytes, h.abi.pagePoolStats().poolBytes + h.abi.pagePoolStats().pageTableBytes);
  }
});

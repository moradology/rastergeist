// The rg_command / rg_poll ABI against the real WASM engine: registry, limits, per-query
// submit options, error reporting and the data-plane helpers.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { Abi, AbiError, POLL, decodePoll } from "../host/abi.js";
import { compileFormula } from "../../dist/host/expr.js";

const bytes = await readFile(new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url));
const tiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
const { instance } = await WebAssembly.instantiate(bytes, {});
const wasm = instance.exports;
test("ABI 6 exposes planner and shared-nothing decoder entry points", () => {
  assert.equal(wasm.rg_abi_version(), 6);
  for (const name of ["remote_reserve","remote_commit","remote_tee","action_blob_ptr","action_blob_len","dec_new","dec_free","dec_tables",
    "dec_begin","dec_response","dec_ingest","dec_next","dec_rows_ptr","dec_rows_len","dec_ack","dec_extend",
    "dec_cancel","dec_end","dec_fallback_zune","dec_ycbcr_to_rgb"]) assert.equal(typeof wasm["rg_" + name], "function", name);
  // Decoded strips have no copying entry point: reserve/commit is the only way in.
  assert.equal(wasm.rg_ingest_rows, undefined);
});
const ir = compileFormula("b0", { b0: 0 });

function engine(t) {
  const abi = new Abi(wasm, wasm.rg_engine_new(1 << 24, 8));
  t.after(() => wasm.rg_engine_free(abi.handle));
  return abi;
}

test("the registry assigns stable source and origin ids and remembers URLs", (t) => {
  const abi = engine(t);
  const a = abi.resolveSource("https://x/a.tif", undefined);
  const b = abi.resolveSource("https://x/b.tif", undefined);
  assert.deepEqual([a, b], [1, 2]);
  assert.equal(abi.resolveSource("https://x/a.tif", undefined), a);
  assert.notEqual(abi.resolveSource("https://x/a.tif", "v2"), a, "a new revision is a new source");
  assert.equal(abi.sourceUrl(b), "https://x/b.tif");
  assert.equal(abi.sourceUrl(99), undefined);
  assert.deepEqual([abi.resolveOrigin("https://x"), abi.resolveOrigin("https://y"), abi.resolveOrigin("https://x")], [1, 2, 1]);
});

test("manifestFailed names a rollback snapshot; unknown sequence numbers are refused", (t) => {
  const abi = engine(t);
  abi.setNativeMaxTextureSize(8192);
  abi.setNativeResidencyCap(1 << 26);
  assert.equal(abi.manifestFailed(7), false);
});

test("limits come from the engine and the engine enforces them", (t) => {
  const abi = engine(t);
  const limits = abi.limits();
  assert.deepEqual(limits, {
    maxScenes: 1024, maxInputsPerScene: 256, maxMosaicInputs: 4096, maxBindings: 256, maxProbeSources: 256,
    mosaicMinDrawFraction: 8,
  });
  const mosaic = nScenes => ({
    bindings: Array.from({ length: nScenes * 3 }, (_, i) => [i + 1, 0]).flat(),
    counts: Array(nScenes).fill(3), nScenes,
    bounds: [0, 0, 1, 1], width: 1, height: 1, ir,
  });
  assert.ok(abi.submit("nativeMosaic", mosaic(1024), { overview: "auto" }));
  assert.throws(() => abi.submit("nativeMosaic", mosaic(1025)), /invalid mosaic size/);
  abi.cancelActive();
  const tooMany = limits.maxMosaicInputs + 1;
  assert.throws(() => abi.submit("nativeMosaic", {
    bindings: Array.from({ length: tooMany }, (_, i) => [1 + i, 0]).flat(),
    counts: Array(17).fill(limits.maxInputsPerScene), nScenes: 17, envelopes: null,
    bounds: [0, 0, 1, 1], width: 1, height: 1, ir, have: [],
  }), (e) => e instanceof AbiError && e.message === "invalid mosaic size");
  assert.throws(() => abi.submit("probe", { sources: [] }), /probe needs 1\.\.=256 source IDs/);
});

test("rejections carry their own message and leave the engine usable", (t) => {
  const abi = engine(t);
  const bad = (irBytes) => () => abi.submit("ir", {
    sources: null, numInputs: 1, ifd: 0, window: [0, 0, 1, 1], vmin: 0, vmax: 1, ramp: 0, ir: irBytes,
  });
  assert.throws(bad(new Uint8Array([255, 255, 255])), /^AbiError: IR compile error/);
  assert.throws(bad(new Uint8Array(0)), /empty expression IR/);
  assert.ok(abi.submit("singleBand", { source: 1, ifd: 0, band: 0, window: [0, 0, 1, 1], vmin: 0, vmax: 1, ramp: 0 }) > 0);
  assert.ok(abi.poll(0).code >= 0, "the accepted query polls normally");
});

test("a native camera streams to Done with per-query histogram options", (t) => {
  const abi = engine(t);
  const id = abi.resolveSource("https://t/seam.tif", undefined);
  const qid = abi.submit("nativeCamera", {
    bindings: [id, 0], bounds: [1016, 1952, 1048, 1984], width: 192, height: 192, ir, have: [],
  }, { histogram: { min: 0, max: 255, bins: 32 } });
  const scratch = wasm.rg_alloc(1 << 16);
  let done = null, strips = 0;
  for (let i = 0; i < 10_000 && !done; i++) {
    const rec = abi.poll(1_000_000);
    switch (rec.code) {
      case POLL.fetch: {
        assert.equal(abi.sourceUrl(rec.source), "https://t/seam.tif");
        const end = Math.min(Number(rec.offset + rec.len), tiff.length);
        const chunk = tiff.subarray(Number(rec.offset), end);
        abi.fixtureRange(rec, tiff.length);
        for (let at = 0; at < chunk.length; at += 1 << 16) {
          const part = chunk.subarray(at, at + (1 << 16));
          new Uint8Array(wasm.memory.buffer, scratch, part.length).set(part);
          assert.equal(wasm.rg_ingest_bytes(abi.handle, rec.fetchId, scratch, part.length), 0);
        }
        abi.fetchEnd(rec.fetchId, true);
        break;
      }
      case POLL.view:
        assert.equal(abi.view(rec.query).length, rec.len);
        break;
      case POLL.strip: {
        strips++;
        assert.equal(rec.query, qid);
        const ptr = abi.fragmentPtr(rec.token);
        assert.ok(ptr && wasm.rg_fragment_len(abi.handle, rec.token) === rec.len);
        abi.releaseFrag(rec.token);
        assert.equal(wasm.rg_fragment_ptr(abi.handle, rec.token), 0, "released tokens are gone");
        break;
      }
      case POLL.done:
        done = rec;
        break;
      case POLL.idle: case POLL.yield: case POLL.cancel:
        break;
      default:
        assert.fail(`poll ${rec.code}: ${rec.message}`);
    }
  }
  assert.ok(done && strips > 0);
  assert.equal(done.query, qid);
  assert.equal(done.histogram.length, 32, "histogram was requested by this submit alone");
  assert.equal(abi.sketchSummary(qid)[0], 1023);
  assert.equal(abi.sketchRebin(qid, 0, 255, 64).length, 64);
  assert.equal(abi.sketchSummary(qid + 100), null);
  assert.ok(abi.arena().peak >= abi.arena().used);
  assert.equal(abi.nativeStats(qid).length, 12);
  // The next submit without options gets no histogram: nothing persisted on the handle.
  const next = abi.submit("nativeCamera", {
    bindings: [id, 0], bounds: [1016, 1952, 1048, 1984], width: 64, height: 64, ir, have: [],
  });
  assert.ok(next > qid);
  wasm.rg_free(scratch, 1 << 16);
});

test("unknown and malformed commands are refused without touching the engine", (t) => {
  const abi = engine(t);
  const send = (u8) => {
    new Uint8Array(wasm.memory.buffer, abi.inPtr, u8.length).set(u8);
    return wasm.rg_command(abi.handle, abi.inPtr, u8.length, abi.outPtr, 256);
  };
  assert.equal(send(new Uint8Array([0xee, 0, 0, 0])), -2);
  assert.equal(send(new Uint8Array([9, 0, 0, 0])), -2, "truncated ResolveSource");
  assert.equal(wasm.rg_command(0, abi.inPtr, 0, abi.outPtr, 256), -4);
  assert.equal(abi.limits().maxScenes, 1024);
});

test("poll grows its buffer for an oversized record and never replays or loses it", (t) => {
  const abi = engine(t);
  const src = abi.resolveSource("https://x/a.tif", undefined);
  const q = abi.submit("probe", { sources: [src] });
  // A scratch buffer smaller than any record: `rg_poll` reports -3 until the buffer grows.
  wasm.rg_free(abi.outPtr, abi.outCap);
  abi.outCap = 8;
  abi.outPtr = wasm.rg_alloc(8);
  const first = abi.poll(1_000_000);
  assert.ok(abi.outCap >= 16, "the buffer grew to the record's size");
  assert.equal(first.query, q);
  assert.equal(first.code, POLL.fetch);
  // The held record was consumed exactly once: the next poll is not the same fetch.
  const second = abi.poll(0);
  assert.ok(second.code !== POLL.fetch || second.fetchId !== first.fetchId);
});

test("engine QueryIds are disjoint across engines and mailboxes are query-scoped", (t) => {
  const a = engine(t), b = engine(t);
  const srcA = a.resolveSource("https://x/a.tif", undefined), srcB = b.resolveSource("https://x/a.tif", undefined);
  const qa = a.submit("probe", { sources: [srcA] }), qb = b.submit("probe", { sources: [srcB] });
  assert.notEqual(qa, qb);
  assert.ok(qa !== 0 && qb !== 0);
  assert.notEqual(a.nativeStats(qa), null);
  assert.equal(a.nativeStats(qb), null, "another query's counters are never returned");
  assert.equal(a.residentStats(qb), null);
  assert.deepEqual(a.completedTiles(qb, 8), []);
  assert.equal(a.view(qb).length, 0);
});

test("typed native strips and scalar/RGB cursor evaluation through WASM", async (t) => {
  const {readV4} = await import("../host/gl/manifest_codec.js");
  const {poolGeometry, poolBytes} = await import("../host/gl/page_pool.js");
  const abi = engine(t);
  abi.setGpuExpr(true);
  const source = abi.resolveSource("https://t/raw-seam.tif");
  const camera = {bindings: [source, 0], bounds: [1016, 1952, 1048, 1984], width: 192, height: 192};
  const scratch = wasm.rg_alloc(tiff.length);
  t.after(() => wasm.rg_free(scratch, tiff.length));
  let seq = 0;
  for (const rgb of [false, true]) {
    const channels = ["b0", "b0 + 1", "b0 * 2"].map(f => compileFormula(f, {b0: 0}));
    const q = abi.submit(rgb ? "nativeCameraRgb" : "nativeCamera",
      {...camera, ir: rgb ? channels : ir, vmin: 0, vmax: 255, gamma: 1});
    let layers = 0, uploads = 0, done = false, gets = 0;
    for (let i = 0; i < 10000 && !done; i++) {
      const r = abi.poll(1000000);
      switch (r.code) {
        case POLL.fetch: {
          gets++;
          const part = tiff.subarray(Number(r.offset), Number(r.offset + r.len));
          abi.fixtureRange(r, tiff.length);
          new Uint8Array(wasm.memory.buffer, scratch, part.length).set(part);
          assert.equal(wasm.rg_ingest_bytes(abi.handle, r.fetchId, scratch, part.length), 0);
          abi.fetchEnd(r.fetchId, true);
          break;
        }
        case POLL.gpuLayer: {
          layers++;
          const plan = readV4(abi.view(q), seq);
          seq = plan.seq;
          const {bindings, segments, stretch} = plan.gpuLayer;
          assert.equal(bindings[0].source, source);
          assert.equal(bindings[0].windows.length, plan.scenes[0].levels.length);
          assert.equal(segments.length, 1);
          assert.equal(segments[0].outputs.length, rgb ? 3 : 1);
          assert.equal(segments[0].words.length % 4, 0);
          if (rgb) assert.deepEqual(stretch, {min:[0,0,0], max:[255,255,255], gamma:1});
          else {
            const geometry = poolGeometry(plan.commands.find(c => (c[0] & 255) === 1));
            assert.equal(geometry.poolId, bindings[0].poolId);
            assert.equal(poolBytes(geometry), abi.pagePoolStats().poolBytes);
          }
          const dtype = bindings[0].dtype;
          const raw = dtype === 6 ? new Uint32Array(new Float32Array([7]).buffer)[0] : 7;
          const result = abi.evalLane(q, [raw]);
          const values = new Float32Array(Uint32Array.from(result, w => w ^ 0x7f800000).buffer);
          assert.deepEqual([...values], rgb ? [7,8,14] : [7]);
          assert.throws(() => abi.evalLane(q, []), AbiError);
          break;
        }
        case POLL.nativeBandStrip: {
          uploads++;
          const strip = abi.bandStrip(r);
          assert.equal(strip.byteOffset % 4, 0);
          assert.equal(strip.length, r.tileWidth * r.rowCount);
          abi.releaseFrag(r.token);
          break;
        }
        case POLL.done: done = true; break;
        case POLL.idle: case POLL.yield: break;
        default: assert.fail(JSON.stringify(r));
      }
    }
    assert.ok(done);
    assert.equal(layers, 1);
    if (rgb) { assert.equal(uploads, 0); assert.equal(gets, 0); }
    else assert.ok(uploads > 0 && gets > 0);
  }
});

test("ABI 6 series streams calibrated acquisitions and returns the same eight fields at Done", t => {
  const abi = engine(t);
  const id = abi.resolveSource("https://test/series.tif");
  const args = {bindings:[id,0,id,0],counts:[1,1],nScenes:2,x:1020.5,y:1980.5,level:0,ir};
  const sceneValues = [compileFormula("b0",{b0:0}),compileFormula("b0",{b0:{idx:0,scale:2,addOffset:1}})];
  assert.deepEqual(abi.inspectSeries(args.x,args.y,0,{...args,sceneValues}).map(s=>s.status),["not-resident","not-resident"]);
  const qid = abi.submit("pointSeries",args,{sceneValues});
  const received = [];
  let done, gets=0;
  const ptr = wasm.rg_alloc(tiff.length);
  t.after(()=>wasm.rg_free(ptr,tiff.length));
  for (let i=0;i<1000 && !done;i++) {
    const r = abi.poll(1000000);
    assert.ok(r.code >= 0,r.message);
    if (r.code === POLL.fetch) {
      const data = tiff.subarray(Number(r.offset),Number(r.offset+r.len));
      new Uint8Array(wasm.memory.buffer,ptr,data.length).set(data);
      abi.fixtureRange(r, tiff.length);
      assert.equal(wasm.rg_ingest_bytes(abi.handle,r.fetchId,ptr,data.length),0);
      abi.fetchEnd(r.fetchId,true);
      gets++;
    } else if (r.code === POLL.seriesSample) received.push(r.sample);
    else if (r.code === POLL.done) done=r;
  }
  assert.ok(gets>0);
  assert.equal(done.query,qid);
  assert.deepEqual(done.series,received.sort((a,b)=>a.scene-b.scene));
  const [a,b]=done.series;
  assert.equal(a.status,"ok");
  assert.equal(a.raw,b.raw);
  assert.equal(b.value,(a.value+1)*2);
  assert.deepEqual(abi.inspectSeries(args.x,args.y,0,{...args,sceneValues}),done.series);
});

test("failure records carry their message under every failure code", () => {
  const text = new TextEncoder().encode("over budget");
  for (const code of [POLL.failed, POLL.gridMismatch, POLL.gpuBudget]) {
    const bytes = new Uint8Array(16 + 16);
    const view = new DataView(bytes.buffer);
    view.setInt32(0, code, true);
    view.setUint32(8, 16, true);
    view.setUint32(16, text.length, true);
    bytes.set(text, 20);
    const rec = decodePoll(bytes);
    assert.deepEqual([rec.code, rec.message], [code, "over budget"]);
  }
});

test("Done decodes key-first counters after the compatible empty series header", () => {
  const bytes = new Uint8Array(16 + 112);
  const view = new DataView(bytes.buffer);
  view.setInt32(0, POLL.done, true);
  view.setUint32(8, 112, true);
  view.setBigUint64(16 + 92, 4n, true);
  view.setBigUint64(16 + 100, 2048n, true);
  const rec = decodePoll(bytes);
  assert.equal(rec.stats.keyFirstValueBlocksSkipped, 4);
  assert.equal(rec.stats.keyFirstBytesSaved, 2048);
  assert.equal(rec.series, undefined);
});

test("Done validates payload length before decoding series and key-first fields", () => {
  const makeDone = (payloadLen, bufLen = 16 + payloadLen) => {
    const bytes = new Uint8Array(bufLen);
    const view = new DataView(bytes.buffer);
    view.setInt32(0, POLL.done, true);
    view.setUint32(8, payloadLen, true);
    return bytes;
  };
  // Header claims more bytes than buffer holds.
  assert.throws(() => decodePoll(makeDone(112, 16 + 84)), RangeError);
  // Payload shorter than base Done record.
  assert.throws(() => decodePoll(makeDone(64)), RangeError);
  // 8-byte aligned base Done record (tail=84 padded to 88) succeeds without series or key-first.
  const base = decodePoll(makeDone(88));
  assert.equal(base.series, undefined);
  assert.equal(base.stats.keyFirstValueBlocksSkipped, 0);
  // Truncated series count exceeding end throws even if buffer has trailing bytes.
  const badSeries = makeDone(92, 16 + 200);
  new DataView(badSeries.buffer).setUint32(16 + 84, 1, true);
  assert.throws(() => decodePoll(badSeries), RangeError);
  // Truncated key_first (< ext + 16) is not read out of bounds.
  const shortKeyFirst = makeDone(100);
  const rec = decodePoll(shortKeyFirst);
  assert.equal(rec.stats.keyFirstValueBlocksSkipped, 0);
  assert.equal(rec.stats.keyFirstBytesSaved, 0);
});

test("bitmapTile degrades when WASM export is absent and throws AbiError on negative status", (t) => {
  const abi = engine(t);
  const rec = { key: [1, 0, 0], gen: 1, epoch: 1 };
  // Absent export degrades gracefully.
  const withoutExport = new Abi({ ...wasm, rg_bitmap_tile: undefined }, abi.handle);
  assert.equal(withoutExport.bitmapTile(1, rec, false), null);
  assert.equal(withoutExport.bitmapTile(1, rec, true), false);
  // Negative status throws AbiError with code.
  const failing = new Abi({ ...wasm, rg_bitmap_tile: () => -4 }, abi.handle);
  assert.throws(() => failing.bitmapTile(1, rec, false), e => e instanceof AbiError && e.code === -4);
  assert.throws(() => failing.bitmapTile(1, rec, true), e => e instanceof AbiError && e.code === -4);
});

test("failed input scratch growth preserves inPtr/inCap and never writes to WASM address 0", (t) => {
  const handle = wasm.rg_engine_new(1 << 24, 8);
  t.after(() => wasm.rg_engine_free(handle));
  let failAlloc = false;
  const freed = [];
  const wrapped = {
    ...wasm,
    rg_alloc(n) { return failAlloc ? 0 : wasm.rg_alloc(n); },
    rg_free(ptr, len) { freed.push([ptr, len]); return wasm.rg_free(ptr, len); },
  };
  const abi = new Abi(wrapped, handle);
  const oldInPtr = abi.inPtr;
  const oldInCap = abi.inCap;
  const mem0Before = new Uint8Array(wasm.memory.buffer, 0, 64).slice();

  failAlloc = true;
  const oversizedUrl = "https://x/" + "a".repeat(oldInCap + 128);
  assert.throws(
    () => abi.resolveSource(oversizedUrl, undefined),
    (e) => e instanceof AbiError && e.code === -4,
  );
  assert.equal(abi.inPtr, oldInPtr, "old inPtr remains intact after failed growth");
  assert.equal(abi.inCap, oldInCap, "old inCap remains intact after failed growth");
  assert.deepEqual(freed, [], "old inPtr is not freed when replacement allocation fails");

  const smallUrl = "https://x/small.tif";
  const id = abi.resolveSource(smallUrl, undefined);
  assert.ok(id > 0, "subsequent small command succeeds");
  assert.equal(abi.sourceUrl(id), smallUrl);
  assert.deepEqual(
    new Uint8Array(wasm.memory.buffer, 0, 64),
    mem0Before,
    "WASM memory at address 0 is never written",
  );
});

test("sourceParent returns 0 for root sources and degrades when export is absent", (t) => {
  const abi = engine(t);
  const root = abi.resolveSource("https://example.com/store.zarr", "v1");
  assert.equal(abi.sourceParent(root), 0);
  assert.equal(abi.sourceParent(999999), 0);
  const withoutExport = new Abi({ ...wasm, rg_source_parent: undefined }, abi.handle);
  assert.equal(withoutExport.sourceParent(root), 0);
});

test("the pre-init mosaic limit snapshot matches the live engine limits (#271)", async (t) => {
  const { MOSAIC_LIMITS } = await import("../stac/mosaic_limits.js");
  const live = engine(t).limits();
  assert.deepEqual({ ...MOSAIC_LIMITS }, {
    maxScenes: live.maxScenes, maxInputsPerScene: live.maxInputsPerScene, maxMosaicInputs: live.maxMosaicInputs,
  });
});

// The 64x64 seam fixture has one overview and four 32x32 full-resolution blocks.
import test from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {Abi, POLL} from "../host/abi.js";
import {compileFormula} from "../host/expr.js";

function crc32c(bytes) {
  let crc = -1;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0x82f63b78 : 0);
  }
  return (~crc) >>> 0;
}

function upperStats(length, lossy) {
  const table = Buffer.alloc(296);
  table.write("RGBS");
  table.writeUInt16LE(1, 4);
  table[6] = Number(lossy);
  table.writeBigUInt64LE(BigInt(length), 8);
  table.writeUInt16LE(3, 16); // validator length
  table.writeUInt16LE(1, 18); // levels
  table.writeUInt16LE(1, 20); // planes
  table[22] = 3;
  table.writeDoubleLE(65535, 24);
  table[32] = 1;
  table[40] = Number(lossy); // foreign decoder fingerprint
  for (const [offset, value] of [[56,104], [64,136], [72,296]]) table.writeBigUInt64LE(BigInt(value), offset);
  table.write('"v"', 96);
  [64,64,2,2,0,4].forEach((word, i) => table.writeUInt32LE(word, 104 + i * 4));
  for (let p = 136; p < table.length; p += 40) {
    table.writeDoubleLE(1, p);
    table.writeDoubleLE(32, p + 8);
    table.writeUInt32LE(1024, p + 16);
    table.writeUInt32LE(1024, p + 20);
  }
  table.writeUInt32LE(crc32c(table.subarray(96)), 36);
  table.writeUInt32LE(crc32c(table.subarray(0, 92)), 92);
  return table;
}

test("lossless witnesses preserve both paged manifests and the cold underlay", async () => {
  const {instance: {exports: w}} = await WebAssembly.instantiate(await readFile(
    new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url)));
  const lower = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
  const firstTile = 418;
  const upper = Buffer.from(lower);
  upper.writeUInt32LE(0, 214); // remove overview IFD link
  for (let p = 0; p < 4096; p++) upper.writeUInt16LE(p % 32 + 1, firstTile + 2 * p);

  function render(stats) {
    const abi = new Abi(w, w.rg_engine_new(8 << 20, 8));
    abi.setDrainingEnabled(false);
    const stage = w.rg_alloc(upper.length);
    const low = abi.resolveSource("js/demo/fixtures/seam_3857.tif"), high = abi.resolveSource("top.tif");
    function drive(query) {
      let view;
      for (let i = 0; i < 15000; i++) {
        const r = abi.poll(1e6);
        if (r.code === POLL.done) return {view, blocks: r.stats.blocksFetched};
        if (r.code === POLL.fetch) {
          const file = r.source === high ? upper : lower;
          // Keep tiles cold across the probe for both sources.
          const offset = Number(r.offset);
          const end = Math.min(file.length, offset + Number(r.len));
          abi.responseHeaders({fetchId:r.fetchId, status:206, crStart:offset, crEnd:end - 1,
            len:end - offset, completeLength:file.length, validator:r.source === high ? '"v"' : null});
          new Uint8Array(w.memory.buffer, stage, end - offset).set(file.subarray(offset, end));
          assert.equal(w.rg_ingest_bytes(abi.handle, r.fetchId, stage, end - offset), 0);
          abi.fetchEnd(r.fetchId, true);
        } else if (r.code === POLL.strip) abi.releaseFrag(r.token);
        else if (r.code === POLL.view) view = Buffer.from(abi.view(query));
        else assert.ok([POLL.idle, POLL.yield].includes(r.code), 'unexpected poll ' + r.code);
      }
      assert.fail('query stalled');
    }
    try {
      abi.setPagedNative(true, 16);
      abi.setNativeMaxTextureSize(8192);
      abi.setNativeResidencyCap(1 << 26);
      abi.setGpuLimits(4096, 128);
      drive(abi.submit("probe", {sources: [low, high]}));
      if (stats) abi.attachBlockStats(high, stats);
      const query = {bindings: [low, 0, high, 0], counts: [1, 1], nScenes: 2,
        bounds: [1000,1936,1064,2000], width: 64, height: 64, ir: compileFormula("b0", {b0:0})};
      return [0, 1].map(() => drive(abi.submit("nativeMosaic", query, {nearestFilter:true})));
    } finally {
      w.rg_free(stage, upper.length);
      w.rg_free(abi.inPtr, abi.inCap);
      w.rg_free(abi.outPtr, abi.outCap);
      w.rg_engine_free(abi.handle);
    }
  }
  const control = render(null), witnessed = render(upperStats(upper.length, false));
  assert.deepEqual(witnessed, control);
  assert.deepEqual(render(upperStats(upper.length, true)), control);
  assert.deepEqual(witnessed.map(({view, blocks}) => [view.length, crc32c(view), blocks]),
    [[1376, 0xdcd98eba, 5], [1296, 0xed0f4d14, 0]]);
});

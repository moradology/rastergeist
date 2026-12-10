// Retired envelopes must fail before mutating either an installed view or its relay queue.
import assert from "node:assert/strict";
import test from "node:test";
import { NativeRenderer, createTexture } from "../host/gl_native.js";
import { MockWebGL2, relayMirror } from "./maplibre_harness.mjs";
import { mosaicStack } from "./paged_harness.mjs";

for (const version of [2, 3]) {
  test(`reject Manifest v${version} before changing the installed v4 mosaic`, () => {
    const gl = new MockWebGL2();
    const before = gl.nextId;
    const caps = { pagedNative: true, gpuBudgetBytes: 64 << 20 };
    const r = new NativeRenderer(gl, (...args) => createTexture(gl,...args), caps);
    const relay = relayMirror(caps);
    try {
      const current = mosaicStack(4);
      r.manifest(current.manifest);
      for (const strip of current.strips) r.upload(...strip);
      const words = version === 2 ? [0,8,0,1,0,0] : [0x52474d33,r.lastSeq+1,1,6,0,0,0,0,0,8,0,1,0,0];
      const retired = new Uint8Array(Uint32Array.from(words).buffer);
      const seq = r.lastSeq, bytes = r.gpuBytes, table = r.pool.mirror.slice();
      assert.throws(() => r.manifest(retired), /Manifest v4/);
      assert.equal(r.lastSeq,seq);
      assert.equal(r.gpuBytes,bytes);
      assert.deepEqual(r.pool.mirror, table);
      assert.equal(r.pagedScenes.length,4);
      assert.throws(() => relay.manifest(retired), /Unsupported native manifest/);
      assert.deepEqual(relay.sink.ops,[]);
    } finally {
      r.dispose();
      assert.deepEqual(gl.live(before),{});
    }
  });
}

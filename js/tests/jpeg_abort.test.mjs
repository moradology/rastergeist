import assert from "node:assert/strict";
import test from "node:test";
import { JpegFallback, FallbackError, openJpegResources } from "../host/jpeg_native.js";
import { serveDecoder } from "../host/decode_worker.js";

function makeRgbaFrame(width, height, rgba) {
  let closed = false;
  return {
    format: "RGBA",
    codedWidth: width,
    codedHeight: height,
    displayWidth: width,
    displayHeight: height,
    visibleRect: { x: 0, y: 0, width, height },
    rotation: 0,
    flip: false,
    colorSpace: { matrix: "rgb", fullRange: true, primaries: "bt709", transfer: "iec61966-2-1" },
    get closed() { return closed; },
    async copyTo(dst) {
      dst.set(rgba);
    },
    close() { closed = true; },
  };
}

test("JpegFallback.decode aborts hung ImageDecoder without poisoning JpegFallback.failed", async () => {
  let closedCount = 0;
  let decodeCalls = 0;
  let releaseFirst;
  const firstPending = new Promise((resolve) => { releaseFirst = resolve; });
  const goodFrame = makeRgbaFrame(1, 1, new Uint8Array([10, 20, 30, 255]));

  class MockImageDecoder {
    constructor() {
      this.closed = false;
      this.call = ++decodeCalls;
    }
    decode() {
      if (this.call === 1) return firstPending;
      return Promise.resolve({ image: goodFrame });
    }
    close() {
      if (!this.closed) {
        this.closed = true;
        closedCount++;
      }
    }
  }

  const fallback = new JpegFallback();
  const key = [7, 2, 0];
  const spec = { width: 1, height: 1, spp: 3, photometric: 6 };
  const ctrl = new AbortController();

  const p1 = fallback.decode(key, new Uint8Array([0xff, 0xd8, 0xff, 0xd9]), spec, {
    env: { ImageDecoder: MockImageDecoder },
    signal: ctrl.signal,
  });

  // Yield a tick so decode() is in flight, then abort.
  await new Promise((r) => setTimeout(r, 5));
  ctrl.abort();

  await assert.rejects(p1, (e) => e?.name === "AbortError");
  assert.equal(closedCount, 1, "active ImageDecoder must be closed on abort");
  assert.equal(fallback.failed.size, 0, "aborted decode must not blacklist IFD in JpegFallback.failed");
  assert.deepEqual(openJpegResources(), { frames: 0, decoders: 0 });

  // Even if the hung decode resolves late with a frame, that late frame must be closed.
  const lateFrame = makeRgbaFrame(1, 1, new Uint8Array([1, 2, 3, 255]));
  releaseFirst({ image: lateFrame });
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(lateFrame.closed, true, "late-resolving frame after abort must be closed");

  // Subsequent decode for the same IFD must succeed using native ImageDecoder.
  const pixels = await fallback.decode(key, new Uint8Array([0xff, 0xd8, 0xff, 0xd9]), spec, {
    env: { ImageDecoder: MockImageDecoder },
  });
  assert.deepEqual([...pixels], [10, 20, 30]);
  assert.equal(fallback.failed.size, 0);
  assert.deepEqual(openJpegResources(), { frames: 0, decoders: 0 });

  // Genuine codec failure still blacklists the IFD.
  class FailingImageDecoder {
    decode() { return Promise.reject(new Error("corrupt JPEG")); }
    close() {}
  }
  await assert.rejects(
    fallback.decode(key, new Uint8Array([0xff, 0xd8]), spec, { env: { ImageDecoder: FailingImageDecoder } }),
    FallbackError
  );
  assert.equal(fallback.failed.has("7/2"), true, "genuine codec failure must blacklist IFD");

  // Codec-thrown AbortError when caller's signal is NOT aborted must still blacklist & fall back.
  class CodecAbortImageDecoder {
    decode() { return Promise.reject(Object.assign(new Error("codec internal abort"), { name: "AbortError" })); }
    close() {}
  }
  const activeCtrl = new AbortController();
  await assert.rejects(
    fallback.decode([9, 3, 0], new Uint8Array([0xff, 0xd8]), spec, {
      env: { ImageDecoder: CodecAbortImageDecoder },
      signal: activeCtrl.signal,
    }),
    FallbackError
  );
  assert.equal(fallback.failed.has("9/3"), true, "un-aborted codec AbortError must blacklist IFD");
});

test("serveDecoder reset aborts hung epoch-1 JPEG decode, emits no jpegFallback, and lets epoch 2 succeed", async (t) => {
  const memory = new WebAssembly.Memory({ initial: 4 });
  let allocPtr = 4096;
  const events = [];
  let fallbackZuneCalls = 0;
  let externalDoneCalls = 0;
  let currentEpoch = 1;
  let nextEvents = [];

  const mockExports = {
    memory,
    rg_abi_version: () => 6,
    rg_alloc(n) {
      const p = allocPtr;
      allocPtr += (n + 15) & ~15;
      return p;
    },
    rg_free() {},
    rg_dec_new: () => 1,
    rg_dec_free() {},
    rg_dec_reset(_dec, ep) {
      currentEpoch = ep;
      nextEvents = [];
    },
    rg_dec_begin(_dec, ptr) {
      return new DataView(memory.buffer, ptr, 41).getBigUint64(8, true);
    },
    rg_dec_response: () => 0,
    rg_dec_ingest(_dec, fetchId) {
      nextEvents.push({
        kind: 2,
        fetchId,
        key: [3, 1, Number(fetchId)],
        gen: Number(fetchId),
        width: 1,
        height: 1,
        spp: 3,
        photometric: 6,
      });
      return 0;
    },
    rg_dec_end: () => 0,
    rg_dec_cancel() {
      nextEvents = [];
      return 0;
    },
    rg_dec_used: () => 0,
    rg_dec_reserved: () => 0,
    rg_dec_rows_ptr: () => 256,
    rg_dec_rows_len: () => 4,
    rg_dec_ack() {},
    rg_dec_fallback_zune() { fallbackZuneCalls++; },
    rg_dec_external_done() { externalDoneCalls++; },
    rg_dec_next(_dec, _slabBytes, hdrPtr) {
      const ev = nextEvents.shift();
      if (!ev) return 0;
      const h = new DataView(memory.buffer, hdrPtr, 64);
      h.setBigUint64(0, ev.fetchId, true);
      h.setUint32(8, ev.key[0], true);
      h.setUint32(12, ev.key[1], true);
      h.setUint32(16, ev.key[2], true);
      h.setUint32(20, ev.gen, true);
      h.setUint32(36, ev.width, true);
      h.setUint32(40, ev.height, true);
      h.setUint32(44, ev.spp, true);
      h.setUint32(48, ev.photometric, true);
      return ev.kind;
    },
  };

  t.mock.method(WebAssembly, "instantiate", async () => ({ exports: mockExports }));

  let decoderCalls = 0;
  let closedDecoders = 0;
  let epoch1Started;
  const epoch1InDecode = new Promise((r) => { epoch1Started = r; });

  class MockImageDecoder {
    constructor() {
      this.id = ++decoderCalls;
      this.closed = false;
    }
    decode() {
      if (this.id === 1) {
        epoch1Started();
        return new Promise(() => {}); // Hung forever unless aborted!
      }
      return Promise.resolve({
        image: makeRgbaFrame(1, 1, new Uint8Array([42, 84, 126, 255])),
      });
    }
    close() {
      if (!this.closed) {
        this.closed = true;
        closedDecoders++;
      }
    }
  }

  const env = {
    ImageDecoder: MockImageDecoder,
    fetch: async () => new Response(new Uint8Array([0xff, 0xd8, 0xff, 0xd9]), {
      status: 206,
      headers: { "Content-Range": "bytes 0-3/4", "Content-Length": "4" },
    }),
  };

  const port = {
    onmessage: null,
    postMessage(msg) { events.push(msg); },
    close() {},
  };

  serveDecoder(port, env);

  const send = (data) => port.onmessage({ data });
  const makeDesc = (fetchId) => {
    const buf = new ArrayBuffer(41);
    const dv = new DataView(buf);
    dv.setBigUint64(8, fetchId, true);
    dv.setBigUint64(24, 0n, true);
    dv.setBigUint64(32, 4n, true);
    return buf;
  };

  send({
    type: "hello",
    module: {},
    worker: 0,
    epoch: 1,
    timeOrigin: 0,
    slabBytes: 4096,
    slabs: [new ArrayBuffer(4096), new ArrayBuffer(4096)],
    budget: 1 << 20,
    windowRows: 16,
    diskCache: "off",
  });
  for (let i = 0; i < 50 && !events.some((e) => e.type === "ready"); i++) {
    await new Promise((r) => setTimeout(r, 5));
  }
  assert.ok(events.some((e) => e.type === "ready"));

  // Epoch 1 fetch enters hung ImageDecoder.decode().
  send({
    type: "fetch",
    epoch: 1,
    fetchId: 1n,
    url: "https://example.test/scene.tif",
    desc: makeDesc(1n),
    headerMs: 5000,
    idleMs: 5000,
  });
  await epoch1InDecode;

  // Reset to epoch 2 while epoch 1 decode is hung.
  send({ type: "reset", epoch: 2 });
  await new Promise((r) => setTimeout(r, 15));

  assert.equal(closedDecoders, 1, "epoch-1 ImageDecoder must be closed on reset");
  assert.equal(fallbackZuneCalls, 0, "aborted decode must never call rg_dec_fallback_zune");
  assert.equal(events.some((e) => e.type === "jpegFallback"), false, "aborted decode must not emit jpegFallback");

  // Epoch 2 fetch for the same IFD must decode and emit strips promptly.
  send({
    type: "fetch",
    epoch: 2,
    fetchId: 2n,
    url: "https://example.test/scene.tif",
    desc: makeDesc(2n),
    headerMs: 5000,
    idleMs: 5000,
  });
  for (let i = 0; i < 50 && !events.some((e) => e.type === "strip" && e.epoch === 2); i++) {
    await new Promise((r) => setTimeout(r, 5));
  }
  const strip = events.find((e) => e.type === "strip" && e.epoch === 2);
  assert.ok(strip, "epoch-2 JPEG decode must not be blocked by cancelled epoch-1 decode");
  assert.deepEqual([...new Uint8Array(strip.slab, 0, strip.byteLen)], [42, 84, 126]);
  assert.equal(externalDoneCalls, 1);
  assert.equal(fallbackZuneCalls, 0);
  assert.equal(events.some((e) => e.type === "jpegFallback"), false);

  send({ type: "bye", epoch: 3 });
});

test("serveDecoder reset clears JpegFallback.failed and bye posts byeAck before closing", async (t) => {
  const memory = new WebAssembly.Memory({ initial: 4 });
  let allocPtr = 4096;
  const events = [];
  let fallbackZuneCalls = 0;
  let externalDoneCalls = 0;
  let nextEvents = [];
  let portClosed = false;
  let closedAtByeAck = null;

  const mockExports = {
    memory,
    rg_abi_version: () => 6,
    rg_alloc(n) {
      const p = allocPtr;
      allocPtr += (n + 15) & ~15;
      return p;
    },
    rg_free() {},
    rg_dec_new: () => 1,
    rg_dec_free() {},
    rg_dec_reset() { nextEvents = []; },
    rg_dec_begin(_dec, ptr) {
      return new DataView(memory.buffer, ptr, 41).getBigUint64(8, true);
    },
    rg_dec_response: () => 0,
    rg_dec_ingest(_dec, fetchId) {
      nextEvents.push({
        kind: 2,
        fetchId,
        key: [3, 1, Number(fetchId)],
        gen: Number(fetchId),
        width: 1,
        height: 1,
        spp: 3,
        photometric: 6,
      });
      return 0;
    },
    rg_dec_end: () => 0,
    rg_dec_cancel() { nextEvents = []; return 0; },
    rg_dec_used: () => 0,
    rg_dec_reserved: () => 0,
    rg_dec_rows_ptr: () => 256,
    rg_dec_rows_len: () => 4,
    rg_dec_ack() {},
    rg_dec_fallback_zune() { fallbackZuneCalls++; },
    rg_dec_external_done() { externalDoneCalls++; },
    rg_dec_next(_dec, _slabBytes, hdrPtr) {
      const ev = nextEvents.shift();
      if (!ev) return 0;
      const h = new DataView(memory.buffer, hdrPtr, 64);
      h.setBigUint64(0, ev.fetchId, true);
      h.setUint32(8, ev.key[0], true);
      h.setUint32(12, ev.key[1], true);
      h.setUint32(16, ev.key[2], true);
      h.setUint32(20, ev.gen, true);
      h.setUint32(36, ev.width, true);
      h.setUint32(40, ev.height, true);
      h.setUint32(44, ev.spp, true);
      h.setUint32(48, ev.photometric, true);
      return ev.kind;
    },
  };

  t.mock.method(WebAssembly, "instantiate", async () => ({ exports: mockExports }));

  let shouldFail = true;
  let decoderCalls = 0;
  class MockImageDecoder {
    constructor() { decoderCalls++; }
    decode() {
      if (shouldFail) return Promise.reject(new Error("epoch-1 corrupt JPEG"));
      return Promise.resolve({ image: makeRgbaFrame(1, 1, new Uint8Array([9, 18, 27, 255])) });
    }
    close() {}
  }

  const env = {
    ImageDecoder: MockImageDecoder,
    fetch: async () => new Response(new Uint8Array([0xff, 0xd8, 0xff, 0xd9]), {
      status: 206,
      headers: { "Content-Range": "bytes 0-3/4", "Content-Length": "4" },
    }),
  };

  const port = {
    onmessage: null,
    postMessage(msg) {
      if (msg.type === "byeAck") closedAtByeAck = portClosed;
      events.push(msg);
    },
    close() { portClosed = true; },
  };

  serveDecoder(port, env);
  const send = (data) => port.onmessage({ data });
  const makeDesc = (fetchId) => {
    const buf = new ArrayBuffer(41);
    const dv = new DataView(buf);
    dv.setBigUint64(8, fetchId, true);
    dv.setBigUint64(24, 0n, true);
    dv.setBigUint64(32, 4n, true);
    return buf;
  };

  send({
    type: "hello",
    module: {},
    worker: 0,
    epoch: 1,
    timeOrigin: 0,
    slabBytes: 4096,
    slabs: [new ArrayBuffer(4096), new ArrayBuffer(4096)],
    budget: 1 << 20,
    windowRows: 16,
    diskCache: "off",
  });
  for (let i = 0; i < 50 && !events.some((e) => e.type === "ready"); i++) {
    await new Promise((r) => setTimeout(r, 5));
  }

  // Epoch 1: genuine codec failure blacklists IFD [3, 1] and falls back to zune.
  send({
    type: "fetch",
    epoch: 1,
    fetchId: 1n,
    url: "https://example.test/scene.tif",
    desc: makeDesc(1n),
    headerMs: 5000,
    idleMs: 5000,
  });
  for (let i = 0; i < 50 && !events.some((e) => e.type === "jpegFallback"); i++) {
    await new Promise((r) => setTimeout(r, 5));
  }
  assert.equal(fallbackZuneCalls, 1);
  assert.equal(decoderCalls, 1);

  // Reset to epoch 2 clears JpegFallback.failed so the same IFD [3, 1] can decode natively again.
  shouldFail = false;
  send({ type: "reset", epoch: 2 });
  await new Promise((r) => setTimeout(r, 10));

  send({
    type: "fetch",
    epoch: 2,
    fetchId: 2n,
    url: "https://example.test/scene.tif",
    desc: makeDesc(2n),
    headerMs: 5000,
    idleMs: 5000,
  });
  for (let i = 0; i < 50 && !events.some((e) => e.type === "strip" && e.epoch === 2); i++) {
    await new Promise((r) => setTimeout(r, 5));
  }
  const strip = events.find((e) => e.type === "strip" && e.epoch === 2);
  assert.ok(strip, "reset must clear JpegFallback.failed so epoch 2 decodes natively");
  assert.deepEqual([...new Uint8Array(strip.slab, 0, strip.byteLen)], [9, 18, 27]);
  assert.equal(decoderCalls, 2);
  assert.equal(externalDoneCalls, 1);

  // Bye posts byeAck before closing the port.
  send({ type: "bye", epoch: 3 });
  for (let i = 0; i < 50 && !events.some((e) => e.type === "byeAck"); i++) {
    await new Promise((r) => setTimeout(r, 5));
  }
  assert.equal(events.some((e) => e.type === "byeAck"), true, "bye must post byeAck");
  assert.equal(closedAtByeAck, false, "byeAck must be posted before port.close()");
  assert.equal(portClosed, true, "port must be closed after byeAck");
});

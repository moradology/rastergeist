// One compiled module, three independent WASM heaps and real transferable MessagePorts.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { setTimeout as delay } from "node:timers/promises";
import { compileFormula } from "./expr.js";
import { Abi, POLL } from "./abi.js";
import { DecodePool } from "./decode_pool.js";
import { serveDecoder } from "./decode_worker.js";
import { openJpegResources } from "./jpeg_native.js";

const compiled = await WebAssembly.compile(
  await readFile(new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url))
);
const fixture = (path) => readFile(new URL(path, import.meta.url));
const deflate = await fixture("../demo/fixtures/svalbard_deflate_3413.tif");
const jpeg = await fixture("../tests/fixtures/jpeg-tables.tif");

function plannerRange(file, { offset, len }) {
  return file.subarray(Number(offset), Number(offset + len));
}

// Count every host allocation, handle and transfer staging buffer against
// its actual WASM instance, including the resources of a crashed lane.
function trackAllocations(t) {
  const live = new Set();
  const instantiate = WebAssembly.instantiate.bind(WebAssembly);
  t.mock.method(WebAssembly, "instantiate", async (...args) => {
    const instance = await instantiate(...args);
    const x = instance.exports,
      allocations = new Map();
    live.add(allocations);
    const tracked = { ...x };
    for (const [alloc, free] of [
      ["rg_alloc", "rg_free"],
      ["rg_dec_new", "rg_dec_free"],
      ["rg_engine_new", "rg_engine_free"],
    ]) {
      tracked[alloc] = (...args) => {
        const ptr = x[alloc](...args);
        if (ptr) {
          assert.ok(!allocations.has(ptr));
          allocations.set(ptr, [free, args[0]]);
        }
        return ptr;
      };
      tracked[free] = (ptr, ...args) => {
        if (ptr) {
          const entry = allocations.get(ptr);
          assert.equal(entry?.[0], free, "wrong allocator or duplicate release");
          if (free === "rg_free") assert.equal(entry[1], args[0]);
          allocations.delete(ptr);
        }
        return x[free](ptr, ...args);
      };
    }
    return { exports: tracked };
  });
  t.after(async () => {
    for (let i = 0; i < 100 && [...live].some((a) => a.size); i++) await delay(1);
    for (const a of live) assert.deepEqual([...a.values()], []);
  });
}

// Inspect ownership on both sides of the actual MessageChannels. A sender's
// view detaches before postMessage returns, including on the credit return.
function wire(port, ledger, side) {
  const from = side === "planner" ? "p" : "d";
  const to = side === "planner" ? "d" : "p";
  const slabs = (m) => m.slabs ?? (m.slab ? [m.slab] : []);
  return {
    start: () => port.start(),
    close: () => port.close(),
    set onmessage(fn) {
      port.onmessage = (e) => {
        for (const slab of slabs(e.data)) {
          assert.ok(slab.byteLength);
          ledger.transit--;
          ledger[from]++;
        }
        ledger.verify();
        fn(e);
      };
    },
    postMessage(m, transfer) {
      const buffers = slabs(m);
      if (m.type === "hello") {
        ledger.p = buffers.length;
        ledger.total = buffers.length;
      }
      for (const slab of buffers) {
        assert.ok(slab.byteLength);
        ledger[from]--;
        ledger.transit++;
      }
      ledger.verify();
      port.postMessage(m, transfer);
      for (const slab of buffers) assert.equal(slab.byteLength, 0);
      if (to === "p" && m.type === "strip") ledger.strips++;
    },
  };
}

async function render(file, size, k, { crash = false, native = false, tee = false } = {}) {
  const wasm = (await WebAssembly.instantiate(compiled, {})).exports;
  const abi = new Abi(wasm, wasm.rg_engine_new(48 << 20, 16));
  abi.setDrainingEnabled(false); // Keep tiles cold for the decoder GET.
  const stage = wasm.rg_alloc(65536),
    output = new Uint8Array(size * size * 4);
  const ledgers = [],
    terminals = [],
    observed = [],
    assignments = new Set();
  let failure,
    crashes = 0,
    fallback = 0,
    done = null,
    emits = 0, teeBytes = 0, getCount = 0, firstGets = 0, firstOutput;
  const slabBytes = size === 16 ? 96 : 4096;
  const pool = new DecodePool({
    module: compiled,
    cap: k,
    slabs: 1,
    slabBytes,
    windowRows: 4,
    budget: 8 << 20,
    epoch: wasm.rg_decode_epoch(abi.handle),
    spawn: (_, worker) => {
      const { port1, port2 } = new MessageChannel();
      const ledger = {
        p: 0,
        d: 0,
        transit: 0,
        total: 0,
        strips: 0,
        verify() {
          assert.ok(this.p >= 0 && this.d >= 0 && this.transit >= 0);
          assert.equal(this.p + this.d + this.transit, this.total);
        },
      };
      ledgers.push(ledger);
      const env = {
        fetch: async (_, opts) => {
          assert.ok(opts.signal instanceof AbortSignal);
          const [, lo, hi] = /bytes=(\d+)-(\d+)/.exec(opts.headers.Range);
          const body = file.subarray(Number(lo), Number(hi) + 1);
          assert.equal(body.length, Number(hi) - Number(lo) + 1);
          return new Response(body, {
            status: 206,
            headers: {
              "Content-Range": `bytes ${lo}-${hi}/${file.length}`,
              "Content-Length": String(body.length),
              ETag: '"one"',
            },
          });
        },
      };
      serveDecoder(wire(port2, ledger, "decoder"), env);
      return wire(port1, ledger, "planner");
    },
    activate: (...args) => wasm.rg_activate_decoder(abi.handle, ...args),
    lost: (w) => {
      abi.decoderLost(w);
      crashes++;
    },
    consume: async (m, route) => {
      try {
        if (m.cursor !== undefined && m.cursor > route.cursor) {
          abi.remoteProgress(m.fetchId, m.cursor);
          route.cursor = m.cursor;
        }
        switch (m.type) {
          case "headers":
            abi.remoteResponse(m);
            break;
          case "tee":
            assert.ok(tee && m.byteLen > 0 && m.byteLen <= slabBytes);
            new Uint8Array(wasm.memory.buffer, stage, m.byteLen).set(new Uint8Array(m.slab, 0, m.byteLen));
            assert.ok(abi.remoteTee(m, stage, m.byteLen));
            teeBytes += m.byteLen;
            break;
          case "strip": {
            if (crash && !crashes) {
              pool.lanes.get(m.worker).port.onerror();
              break;
            }
            assert.equal(m.slab.byteLength, slabBytes);
            abi.ingestRows(m, new Uint8Array(m.slab, 0, m.byteLen));
            break;
          }
          case "block":
            abi.remoteBlock(m);
            break;
          case "cancelled":
            abi.remoteCancelled(m);
            break;
          case "jpegFallback":
            abi.externalFailed(m);
            fallback++;
            break;
          case "end":
            assert.ok(m.ok, m.cause);
            abi.fetchEnd(m.fetchId, true);
            terminals.push(m);
            break;
        }
      } catch (e) {
        failure = e;
        throw e;
      }
    },
  });
  const timeout = performance.now() + 15000;
  try {
    wasm.rg_set_external_jpeg(abi.handle, Number(native));
    for (let i = 0; i < k; i++) await pool.start();
    while ([...pool.lanes.values()].filter((l) => l.ready).length < k) {
      if (performance.now() > timeout) assert.fail("decoder startup timed out");
      await delay(1);
    }
    const source = abi.resolveSource("https://fixture.test/a.tif");
    const opts = { ifd: 0, window: [0, 0, size, size], vmin: 0, vmax: size === 16 ? 255 : 65535, ramp: 0 };
    const submit = () => {
      if (file === deflate) {
        const second = abi.resolveSource("https://second.test/b.tif");
        abi.submit("ir", {
          ...opts,
          sources: [source, second],
          numInputs: 2,
          ir: compileFormula("b0 + b1 * 0.125", { b0: 0, b1: 1 }),
        });
      } else abi.submit("singleBand", { ...opts, source, band: 0 });
    };
    // Probe before enabling the compressed cache so only remote tees populate it.
    let probing = tee;
    if (probing) abi.submit("probe", { sources: [source, abi.resolveSource("https://second.test/b.tif")] });
    else submit();
    while (!done || pool.routes.size) {
      if (failure) throw failure;
      assert.ok(performance.now() < timeout, "planner timed out: " + JSON.stringify(observed.slice(-12)));
      const r = abi.poll(1000000);
      if (r.code !== POLL.idle) observed.push(r.code);
      switch (r.code) {
        case POLL.fetch: {
          getCount++;
          abi.fixtureRange(r, file.length);
          const b = plannerRange(file, r);
          for (let off = 0; off < b.length; off += 65536) {
            const chunk = b.subarray(off, off + 65536);
            new Uint8Array(wasm.memory.buffer, stage, chunk.length).set(chunk);
            assert.equal(wasm.rg_ingest_bytes(abi.handle, r.fetchId, stage, chunk.length), 0);
          }
          abi.fetchEnd(r.fetchId, true);
          break;
        }
        case POLL.decodeFetch:
          getCount++;
          assignments.add(r.worker);
          pool.dispatch(r, { url: abi.sourceUrl(r.source) });
          break;
        case POLL.externalDecode:
          abi.externalFailed(r);
          fallback++;
          break;
        case POLL.extendDecode:
          pool.extend(r);
          break;
        case POLL.cancel:
          pool.cancel(r.fetchId);
          break;
        case POLL.emit: {
          const [x, y, w, h] = r.rect;
          const data = new Uint8Array(wasm.memory.buffer, abi.fragmentPtr(r.token), r.len);
          assert.equal(r.len, w * h * 4);
          for (let i = 0; i < h; i++)
            output.set(data.subarray(i * w * 4, (i + 1) * w * 4), ((y + i) * size + x) * 4);
          abi.releaseFrag(r.token);
          assert.equal(wasm.rg_fragment_ptr(abi.handle, r.token), 0);
          emits++;
          break;
        }
        case POLL.done:
          if (probing) {
            probing = false;
            abi.setDrainingEnabled(true);
            abi.setPrefetch({enabled: true});
            abi.cameraSample({t: 1, width: 64, height: 64, bounds: [0,0,64,64],
              motion: "program", intent: { bounds: [128,0,192,64], etaMs: 1000 }});
            abi.forecastTick(1);
            assert.equal(abi.prefetchStats().forecast.idle, false);
            submit();
            break;
          }
          done = r;
          break;
        case POLL.idle:
          await delay(1);
          break;
        case POLL.yield:
          break;
        default:
          assert.fail("unexpected poll " + r.code + " " + r.message);
      }
      if (tee && done && !pool.routes.size && !firstOutput) {
        firstOutput = output.slice();
        output.fill(0);
        firstGets = getCount;
        const stats = abi.prefetchStats();
        assert.ok(teeBytes > 0 && teeBytes === stats.compressedBytes);
        assert.ok(stats.compressedBytes <= stats.compressedBudget);
        assert.equal(stats.issuedBytes + stats.hitBytes + stats.missBytes, 0);
        // Drop every decoded tile while keeping the worker partitions intact.
        abi.setBudget(k * pool.budget, 16);
        abi.setBudget(48 << 20, 16);
        done = null;
        submit();
      }
    }
    assert.ok(emits > 0);
    assert.ok(output.some((x) => x !== 0));
    for (const lane of pool.lanes.values()) await lane.queue;
    // Let the final credit arrive.
    await delay(3);
    for (const lane of pool.lanes.values()) {
      const ledger = ledgers[lane.worker];
      assert.deepEqual([ledger.p, ledger.transit, ledger.d], [0, 0, 1]);
    }
    for (const m of terminals) {
      assert.equal(m.frames + m.decoders, 0);
      assert.ok(m.used <= m.peakUsed && m.peakUsed <= pool.budget);
    }
    if (k && !crash) {
      assert.ok(terminals.length);
      if (file === deflate && !tee)
        assert.ok(
          terminals.some((m) => m.overruns > 0),
          "retry a refused input without losing bytes"
        );
      assert.equal(terminals.at(-1).reserved, 0);
      assert.ok(ledgers.some((l) => l.strips > 1));
    }
    if (crash) assert.equal(crashes, 1);
    assert.equal(pool.routes.size, 0);
    if (tee) {
      assert.deepEqual(output, firstOutput);
      assert.equal(getCount - firstGets, 0);
      assert.ok(firstGets > 0);
    }
    return { output, stats: done.stats, assignments: assignments.size, fallback, teeBytes };
  } finally {
    pool.shrink();
    wasm.rg_free(stage, 65536);
    wasm.rg_free(abi.inPtr, abi.inCap);
    wasm.rg_free(abi.outPtr, abi.outCap);
    wasm.rg_engine_free(abi.handle);
  }
}

test("real COG DEFLATE strips survive single-credit stalls and a worker loss", async (t) => {
  trackAllocations(t);
  const local = await render(deflate, 1024, 0);
  const two = await render(deflate, 1024, 2);
  assert.equal(two.assignments, 2);
  assert.deepEqual(two.output, local.output);
  assert.deepEqual((await render(deflate, 1024, 2, { crash: true })).output, local.output);
});
test("real TIFF JPEGTables reach both JPEG fallback lanes", async (t) => {
  trackAllocations(t);
  const local = await render(jpeg, 16, 0);
  for (const k of [0, 2]) {
    const r = await render(jpeg, 16, k, { native: true });
    assert.equal(r.fallback, 1);
    assert.deepEqual(r.output, local.output);
    assert.deepEqual(r.stats.decodePaths, { nativeJpeg: 0, zuneJpeg: 1, nativeFallbacks: 1 });
    assert.deepEqual(openJpegResources(), { frames: 0, decoders: 0 });
  }
});

test("K=0 native JPEG settles block and second identical query reuses it with 0 new GETs and 0 external decodes", async (t) => {
  trackAllocations(t);
  const wasm = (await WebAssembly.instantiate(compiled, {})).exports;
  const abi = new Abi(wasm, wasm.rg_engine_new(48 << 20, 16));
  abi.setDrainingEnabled(false); // Keep tiles cold for the decoder GET.
  const stage = wasm.rg_alloc(65536);
  const source = abi.resolveSource("https://fixture.test/warm-jpeg.tif");
  wasm.rg_set_external_jpeg(abi.handle, 1);
  const runOnce = () => {
    const output = new Uint8Array(16 * 16 * 4);
    let gets = 0,
      externalDecodes = 0,
      done = null;
    abi.submit("singleBand", { source, ifd: 0, band: 0, window: [0, 0, 16, 16], vmin: 0, vmax: 255, ramp: 0 });
    for (let i = 0; i < 256 && !done; i++) {
      const r = abi.poll(1000000);
      switch (r.code) {
        case POLL.fetch: {
          gets++;
          abi.fixtureRange(r, jpeg.length);
          const b = plannerRange(jpeg, r);
          new Uint8Array(wasm.memory.buffer, stage, b.length).set(b);
          assert.equal(wasm.rg_ingest_bytes(abi.handle, r.fetchId, stage, b.length), 0);
          abi.fetchEnd(r.fetchId, true);
          break;
        }
        case POLL.externalDecode: {
          externalDecodes++;
          const { width, height, spp } = r.spec;
          const pixels = new Uint8Array(width * height * spp);
          for (let j = 0; j < pixels.length; j += spp) {
            pixels[j] = 180;
            if (spp === 3) {
              pixels[j + 1] = 90;
              pixels[j + 2] = 45;
            }
          }
          assert.ok(abi.ingestRows({ ...r, worker: 255, rowStart: 0 }, pixels));
          abi.remoteBlock({ ...r, worker: 255, end: 0, rows: height });
          break;
        }
        case POLL.emit: {
          const [x, y, w, h] = r.rect;
          const data = new Uint8Array(wasm.memory.buffer, abi.fragmentPtr(r.token), r.len);
          for (let row = 0; row < h; row++)
            output.set(data.subarray(row * w * 4, (row + 1) * w * 4), ((y + row) * 16 + x) * 4);
          abi.releaseFrag(r.token);
          break;
        }
        case POLL.done:
          done = r;
          break;
        case POLL.yield:
        case POLL.idle:
          break;
        default:
          assert.fail("unexpected poll " + r.code + " " + r.message);
      }
    }
    assert.ok(done, "query did not finish");
    return { output, gets, externalDecodes, stats: done.stats };
  };
  try {
    const first = runOnce();
    assert.ok(first.gets > 0);
    assert.equal(first.externalDecodes, 1);
    assert.deepEqual(first.stats.decodePaths, { nativeJpeg: 1, zuneJpeg: 0, nativeFallbacks: 0 });
    const second = runOnce();
    assert.equal(second.gets, 0);
    assert.equal(second.externalDecodes, 0);
    assert.deepEqual(second.output, first.output);
  } finally {
    wasm.rg_free(stage, 65536);
    wasm.rg_free(abi.inPtr, abi.inCap);
    wasm.rg_free(abi.outPtr, abi.outCap);
    wasm.rg_engine_free(abi.handle);
  }
});

test("decode_worker jumbo-row JPEG emission completes without spinning and conserves slabs", async (t) => {
  trackAllocations(t);
  const wasm = (await WebAssembly.instantiate(compiled, {})).exports;
  const abi = new Abi(wasm, wasm.rg_engine_new(48 << 20, 16));
  abi.setDrainingEnabled(false); // Keep tiles cold for the decoder GET.
  const stage = wasm.rg_alloc(65536);
  const slabBytes = 32; // smaller than 16 * 3 = 48 byte stride -> forces jumbo rows
  const ledger = {
    p: 0,
    d: 0,
    transit: 0,
    total: 0,
    strips: 0,
    verify() {
      assert.ok(this.p >= 0 && this.d >= 0 && this.transit >= 0);
      assert.equal(this.p + this.d + this.transit, this.total);
    },
  };
  let jumboStrips = 0,
    done = null;
  const pool = new DecodePool({
    module: compiled,
    cap: 1,
    slabs: 1,
    slabBytes,
    windowRows: 4,
    budget: 8 << 20,
    epoch: wasm.rg_decode_epoch(abi.handle),
    spawn: () => {
      const { port1, port2 } = new MessageChannel();
      const env = {
        ImageDecoder: class {
          async decode() {
            return {
              image: {
                format: "RGBA",
                codedWidth: 16,
                codedHeight: 16,
                async copyTo(dst) {
                  for (let i = 0; i < dst.length; i += 4) dst.set([200, 100, 50, 255], i);
                },
                close() {},
              },
            };
          }
          close() {}
        },
        fetch: async (_, opts) => {
          const [, lo, hi] = /bytes=(\d+)-(\d+)/.exec(opts.headers.Range);
          const body = jpeg.subarray(Number(lo), Number(hi) + 1);
          return new Response(body, {
            status: 206,
            headers: {
              "Content-Range": `bytes ${lo}-${hi}/${jpeg.length}`,
              "Content-Length": String(body.length),
              ETag: '"jumbo"',
            },
          });
        },
      };
      // Only track non-jumbo slabs in the credit conservation ledger.
      const wrap = (port, side) => {
        const from = side === "planner" ? "p" : "d";
        const slabs = (m) => (m.jumbo ? [] : (m.slabs ?? (m.slab ? [m.slab] : [])));
        return {
          start: () => port.start(),
          close: () => port.close(),
          set onmessage(fn) {
            port.onmessage = (e) => {
              for (const s of slabs(e.data)) {
                ledger.transit--;
                ledger[from]++;
              }
              ledger.verify();
              fn(e);
            };
          },
          postMessage(m, transfer) {
            const bufs = slabs(m);
            if (m.type === "hello") {
              ledger.p = bufs.length;
              ledger.total = bufs.length;
            }
            for (const s of bufs) {
              ledger[from]--;
              ledger.transit++;
            }
            ledger.verify();
            port.postMessage(m, transfer);
          },
        };
      };
      serveDecoder(wrap(port2, "decoder"), env);
      return wrap(port1, "planner");
    },
    activate: (w, budget, _slab, slabs, rows) => wasm.rg_activate_decoder(abi.handle, w, budget, 96, slabs, rows),
    lost: (w) => abi.decoderLost(w),
    consume: async (m, route) => {
      if (m.cursor !== undefined && m.cursor > route.cursor) {
        abi.remoteProgress(m.fetchId, m.cursor);
        route.cursor = m.cursor;
      }
      switch (m.type) {
        case "headers":
          abi.remoteResponse(m);
          break;
        case "strip":
          assert.equal(m.jumbo, true);
          assert.equal(m.rows, 1);
          assert.equal(m.byteLen, 48);
          jumboStrips++;
          abi.ingestRows(m, new Uint8Array(m.slab, 0, m.byteLen));
          break;
        case "block":
          abi.remoteBlock(m);
          break;
        case "end":
          assert.ok(m.ok, m.cause);
          abi.fetchEnd(m.fetchId, true);
          break;
      }
    },
  });
  try {
    wasm.rg_set_external_jpeg(abi.handle, 1);
    await pool.start();
    while (!pool.lanes.get(0)?.ready) await delay(1);
    const source = abi.resolveSource("https://fixture.test/jumbo.tif");
    abi.submit("singleBand", { source, ifd: 0, band: 0, window: [0, 0, 16, 16], vmin: 0, vmax: 255, ramp: 0 });
    while (!done || pool.routes.size) {
      const r = abi.poll(1000000);
      if (r.code === POLL.fetch) {
        abi.fixtureRange(r, jpeg.length);
        const b = plannerRange(jpeg, r);
        new Uint8Array(wasm.memory.buffer, stage, b.length).set(b);
        assert.equal(wasm.rg_ingest_bytes(abi.handle, r.fetchId, stage, b.length), 0);
        abi.fetchEnd(r.fetchId, true);
      } else if (r.code === POLL.decodeFetch) {
        pool.dispatch(r, { url: abi.sourceUrl(r.source) });
      } else if (r.code === POLL.emit) {
        abi.releaseFrag(r.token);
      } else if (r.code === POLL.done) {
        done = r;
      } else if (r.code === POLL.idle) {
        await delay(1);
      }
    }
    await pool.lanes.get(0).queue;
    await delay(3);
    assert.equal(jumboStrips, 16);
    assert.deepEqual([ledger.p, ledger.transit, ledger.d], [0, 0, 1]);
    assert.equal(pool.lanes.get(0).held, 0);
    assert.deepEqual(done.stats.decodePaths, { nativeJpeg: 1, zuneJpeg: 0, nativeFallbacks: 0 });
    assert.deepEqual(openJpegResources(), { frames: 0, decoders: 0 });
  } finally {
    pool.shrink();
    wasm.rg_free(stage, 65536);
    wasm.rg_free(abi.inPtr, abi.inCap);
    wasm.rg_free(abi.outPtr, abi.outCap);
    wasm.rg_engine_free(abi.handle);
  }
});

for (const inverted of [false, true]) test(inverted ?
  "inverted RGB renders evaluated strips with direct bitmap enabled" :
  "identity RGB commits once and is reusable by the next camera", async (t) => {

  const wasm = (await WebAssembly.instantiate(compiled, {})).exports;
  const abi = new Abi(wasm, wasm.rg_engine_new(48 << 20, 4)), stage = wasm.rg_alloc(Math.max(jpeg.length, 768));
  abi.setDrainingEnabled(false); // Keep tiles cold for the decoder GET.
  t.after(() => {
    wasm.rg_free(stage, Math.max(jpeg.length, 768));
    wasm.rg_free(abi.inPtr, abi.inCap);
    wasm.rg_free(abi.outPtr, abi.outCap);
    wasm.rg_engine_free(abi.handle);
  });
  wasm.rg_set_external_jpeg(abi.handle, 1);
  abi.setPagedNative(true, 8);
  abi.setGpuExpr(!inverted);
  wasm.rg_set_bitmap_upload(abi.handle, 1);
  const source = abi.resolveSource("https://fixture.test/display-jpeg.tif");
  const ir = [0, 1, 2].map(i => compileFormula((inverted ? "255-b" : "b") + i, { ["b" + i]: i }));
  const opts = {bindings: [source, 0, source, 1, source, 2], bounds: [0, 0, 16, 16],
    width: 16, height: 16, ir, vmin: 0, vmax: 255, gamma: 1};
  for (let view = 0; view < (inverted ? 1 : 2); view++) {
    const q = abi.submit("nativeCameraRgb", opts);
    let offers = 0, stripBytes = 0, finished = false;
    for (let i = 0; i < 512 && !finished; i++) {
      const rec = abi.poll(1000000);
      if (rec.code === POLL.fetch) {
        assert.equal(view, 0);
        const portion = plannerRange(jpeg, rec);
        abi.fixtureRange(rec, jpeg.length);
        new Uint8Array(wasm.memory.buffer, stage, portion.length).set(portion);
        assert.equal(wasm.rg_ingest_bytes(abi.handle, rec.fetchId, stage, portion.length), 0);
        abi.fetchEnd(rec.fetchId, true);
      } else if (rec.code === POLL.externalDecode) {
        offers++;
        assert.equal(abi.bitmapTile(q+1, rec), null);
        assert.equal(abi.bitmapTile(q, {...rec, gen: rec.gen+1}), null);
        assert.equal(abi.bitmapTile(q, {...rec, epoch: rec.epoch+1}), null);
        const target = abi.bitmapTile(q, rec);
        if (inverted) {
          assert.equal(target, null);
          reserveCommitContract(wasm, abi, {...rec, worker: 255});
          abi.remoteBlock({...rec, worker: 255, end: 0, rows: 16});
          continue;
        }
        assert.ok(target);
        assert.deepEqual(target.slice(0,10), [q,0,0,0,0,0,16,16,16,0]);
        assert.equal(abi.bitmapTile(q, rec, true), true);
        assert.equal(abi.bitmapTile(q, rec, true), false);
      } else if (rec.code === POLL.strip) {
        const bytes = new Uint8Array(wasm.memory.buffer, abi.fragmentPtr(rec.token), rec.len);
        assert.ok(bytes.every((v, i) => v === (i % 4 === 3 ? 255 : 142)));
        stripBytes += rec.len;
        abi.releaseFrag(rec.token);
      } else if (rec.code === POLL.done) {
        finished = true;
      } else {
        assert.ok([POLL.view, POLL.idle, POLL.yield].includes(rec.code), "unexpected action " + JSON.stringify(rec, (_,v) => typeof v === "bigint" ? String(v) : v));
      }
    }
    assert.ok(finished);
    assert.equal(stripBytes, inverted ? 1024 : 0);
    assert.equal(offers, view === 0 ? 1 : 0);
  }
});

// Drive the raw reserve/commit exports over one 16x16 RGB block (stride 48).
function reserveCommitContract(wasm, abi, strip) {
  const {worker, epoch, key, gen} = strip;
  const pixels = new Uint8Array(768).fill(113);
  const reserve = (s, len) => {
    new Uint32Array(wasm.memory.buffer, abi.inPtr, 3).set(s.key);
    const rc = wasm.rg_remote_reserve(abi.handle, s.worker, s.epoch, abi.inPtr, s.gen, s.rowStart, len, abi.outPtr);
    return rc === 0 ? new DataView(wasm.memory.buffer).getUint32(abi.outPtr, true) : rc;
  };
  const commit = (s, len) =>
    wasm.rg_remote_commit(abi.handle, s.worker, s.epoch, abi.inPtr, s.gen, s.rowStart, len);
  const first = {worker, epoch, key, gen, rowStart: 0};

  // Stale identities and out-of-order rows keep the slab with the host.
  for (const stale of [{epoch: epoch + 1}, {gen: gen + 1}, {worker: 0}, {rowStart: 1}, {key: [key[0], key[1], key[2] + 1]}]) {
    assert.equal(reserve({...first, ...stale}, 48), 1);
    assert.equal(abi.ingestRows({...first, ...stale}, pixels.subarray(0, 48)), false);
  }
  // Partial rows, an empty strip and rows past the block are protocol errors.
  for (const len of [0, 47, 816]) {
    assert.ok(reserve(first, len) < 0);
    assert.ok(commit(first, len) < 0);
  }
  assert.throws(() => abi.ingestRows(first, pixels.subarray(0, 47)), /invalid decoded strip/);
  assert.ok(commit(first, 48) < 0, "commit needs a reservation");

  // The reserved address is inside the block and repeats until it is committed.
  const ptr = reserve(first, 384);
  assert.ok(ptr > 1 && ptr + 768 <= wasm.memory.buffer.byteLength);
  assert.ok(commit(first, 48) < 0, "commit must match the reserved length");
  assert.ok(commit(first, 384) < 0, "a failed commit consumes the reservation");

  // Worker IDs outside u8 must return ERR_BAD_ARGS (-4), never alias worker 255.
  assert.equal(reserve(first, 384), ptr);
  assert.equal(
    wasm.rg_remote_reserve(abi.handle, 511, epoch, abi.inPtr, gen, 0, 384, abi.outPtr),
    -4,
    "out-of-range worker ID must return ERR_BAD_ARGS"
  );
  assert.equal(commit(first, 384), -1, "bad-arg reserve must consume prior reservation");

  assert.equal(reserve(first, 384), ptr);
  assert.equal(
    wasm.rg_remote_commit(abi.handle, 511, epoch, abi.inPtr, gen, 0, 384),
    -4,
    "out-of-range worker ID on commit must return ERR_BAD_ARGS"
  );
  assert.equal(commit(first, 384), -1, "bad-arg commit must consume prior reservation");

  // Null out on reserve or null key on commit must consume any prior reservation.
  assert.equal(reserve(first, 384), ptr);
  assert.equal(
    wasm.rg_remote_reserve(abi.handle, worker, epoch, abi.inPtr, gen, 0, 384, 0),
    -4,
    "null out pointer must return ERR_BAD_ARGS"
  );
  assert.equal(commit(first, 384), -1, "null-out reserve must consume prior reservation");

  assert.equal(reserve(first, 384), ptr);
  assert.equal(
    wasm.rg_remote_commit(abi.handle, worker, epoch, 0, gen, 0, 384),
    -4,
    "null key pointer must return ERR_BAD_ARGS"
  );
  assert.equal(commit(first, 384), -1, "null-key commit must consume prior reservation");

  assert.equal(reserve(first, 384), ptr);
  new Uint8Array(wasm.memory.buffer, ptr, 384).set(pixels.subarray(0, 384));
  assert.equal(commit(first, 384), 0);
  assert.equal(reserve(first, 384), 1, "a repeated strip is stale");
  assert.ok(commit(first, 384) < 0);

  // The wrapper survives a heap that grew, and moved its buffer, since the last strip.
  const before = wasm.memory.buffer, grown = wasm.rg_alloc(32 << 20);
  assert.ok(grown && before.byteLength === 0 && wasm.memory.buffer !== before);
  const second = {...first, rowStart: 8};
  assert.equal(abi.ingestRows(second, pixels.subarray(384)), true);
  assert.deepEqual(new Uint8Array(wasm.memory.buffer, ptr, 768), pixels);
  assert.equal(abi.ingestRows(second, pixels.subarray(384)), false);
  wasm.rg_free(grown, 32 << 20);
}

test("remote compressed tee replays after complete planner eviction on a single shared slab per lane", async (t) => {
  trackAllocations(t);
  const baseline = await render(deflate, 1024, 0);
  const active = await render(deflate, 1024, 2, {tee: true});
  assert.deepEqual(active.output, baseline.output);
  assert.ok(active.teeBytes > 0);
  t.diagnostic(`Replayed ${active.teeBytes} compressed bytes after eviction with 0 additional GETs`);
});

test("DecodePool.prime() awaits admitted capacity for in-flight lanes or drops them on timeout", async (t) => {
  const ports = [], admitted = [];
  const pool = new DecodePool({
    cap: 2,
    epoch: 1,
    spawn() {
      const port = { closed: false, close() { this.closed = true; }, postMessage() {} };
      ports.push(port);
      return port;
    },
    activate(w) {
      admitted.push(w);
      return true;
    },
    lost() {},
  });
  t.after(() => pool.shrink());

  // Lane 0 is starting (in-flight, not yet ready): prime(1) must NOT resolve early.
  await pool.start();
  assert.equal(pool.lanes.size, 1);
  assert.equal(pool.lanes.get(0).ready, false);
  let settled1 = false;
  const p1 = pool.prime(1, 5000).then(() => { settled1 = true; });
  await delay(5);
  assert.equal(settled1, false, "prime(1) must wait while lane 0 is still starting");
  ports[0].onmessage({ data: { type: "ready", epoch: 1 } });
  await p1;
  assert.equal(settled1, true);
  assert.deepEqual(admitted, [0]);
  assert.equal(pool.lanes.get(0).ready, true);

  // Lane 0 is ready and lane 1 is starting (lanes.size === 2, readyCount === 1): prime(2) must await lane 1.
  await pool.start();
  assert.equal(pool.lanes.size, 2);
  assert.equal(pool.lanes.get(1).ready, false);
  let settled2 = false;
  const p2 = pool.prime(2, 5000).then(() => { settled2 = true; });
  await delay(5);
  assert.equal(settled2, false, "prime(2) must wait while lane 1 is still starting");
  ports[1].onmessage({ data: { type: "ready", epoch: 1 } });
  await p2;
  assert.equal(settled2, true);
  assert.deepEqual(admitted, [0, 1]);
  assert.equal(pool.readyCount(), 2);

  // Timeout while awaiting an already-starting lane drops it cleanly.
  const silentPorts = [];
  const timeoutPool = new DecodePool({
    cap: 1,
    epoch: 1,
    spawn() {
      const port = { closed: false, close() { this.closed = true; }, postMessage() {} };
      silentPorts.push(port);
      return port;
    },
    activate() { return true; },
    lost() {},
  });
  t.after(() => timeoutPool.shrink());
  await timeoutPool.start();
  assert.equal(timeoutPool.lanes.size, 1);
  await timeoutPool.prime(1, 15);
  assert.equal(timeoutPool.lanes.size, 0, "timed-out starting lane must be dropped");
  assert.equal(timeoutPool.readyCount(), 0);
  assert.equal(silentPorts[0].closed, true);
});

test("DecodePool.reset() fences late ready and late async spawn activation", async (t) => {
  // 1. Late ready after reset() must not activate or spawn another lane.
  const ports = [], admitted = [];
  const pool = new DecodePool({
    cap: 2,
    epoch: 1,
    spawn() {
      const port = { postMessage() {} };
      ports.push(port);
      return port;
    },
    activate(w) {
      admitted.push(w);
      return true;
    },
    lost() {},
  });
  t.after(() => pool.shrink());

  const p = pool.prime(2, 5000);
  await delay(5);
  assert.equal(ports.length, 1);
  pool.reset(2);
  ports[0].onmessage({ data: { type: "ready", epoch: 1 } });
  await p;
  assert.deepEqual(admitted, [], "late ready after reset must not activate");
  assert.equal(ports.length, 1, "reset must prevent spawning subsequent lanes");
  assert.equal(pool.lanes.size, 0);

  // 2. Late async spawn resolution after reset() must close the port without sending hello or activating.
  let resolveSpawn;
  const asyncMessages = [];
  let asyncClosed = false;
  const asyncPool = new DecodePool({
    cap: 1,
    epoch: 1,
    spawn: () => new Promise((r) => { resolveSpawn = r; }),
    activate(w) {
      admitted.push(w);
      return true;
    },
    lost() {},
  });
  t.after(() => asyncPool.shrink());

  const pAsync = asyncPool.prime(1, 5000);
  await delay(5);
  asyncPool.reset(2);
  resolveSpawn({
    postMessage(m) { asyncMessages.push(m.type); },
    close() { asyncClosed = true; },
  });
  await pAsync;
  await delay(5);
  assert.deepEqual(admitted, [], "late spawn after reset must not activate");
  assert.equal(asyncMessages.includes("hello"), false, "stale spawned port must not receive hello");
  assert.equal(asyncClosed, true, "stale spawned port must be closed");
  assert.equal(asyncPool.lanes.size, 0);
});

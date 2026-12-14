// Remote decoded-strip ingestion through the real planner WASM, DecodePool and
// decode workers (issue #86). Run after ./scripts/build-pages.sh:
//
//   node js/tests/bench_remote_strips.mjs [--reps 40] [--json]
//
// Decoders share the planner's thread over real MessagePorts, so "planner
// ingest" isolates exactly the time the planner spends accepting strips, and
// "pipeline" is the single-core cost of fetch, decode, transfer and render.
import { readFile } from "node:fs/promises";
import { compileFormula } from "../host/expr.js";
import { Abi, POLL } from "../host/abi.js";
import { DecodePool } from "../host/decode_pool.js";
import { serveDecoder } from "../host/decode_worker.js";

const args = process.argv.slice(2);
const option = (name, fallback) => {
  const i = args.indexOf(name);
  return i < 0 ? fallback : Number(args[i + 1]);
};
const reps = option("--reps", 40);
const MIB = 1 << 20;

const compiled = await WebAssembly.compile(await readFile(new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url)));
// 1024x1024 float32 in 512x512 DEFLATE tiles: 1 MiB blocks of 2048-byte rows.
const file = await readFile(new URL("../demo/fixtures/svalbard_deflate_3413.tif", import.meta.url));
const SIZE = 1024, STRIDE = 2048;

async function render(workers, slabBytes) {
  const wasm = (await WebAssembly.instantiate(compiled, {})).exports;
  const abi = new Abi(wasm, wasm.rg_engine_new(128 << 20, 16));
  abi.setDrainingEnabled(false);
  const stage = wasm.rg_alloc(65536);
  const m = { strips: 0, bytes: 0, ingestMs: 0, firstStripMs: null, held: 0, peakHeld: 0 };
  let failure, done = null, start = 0;
  const pool = new DecodePool({
    module: compiled,
    cap: workers,
    slabs: 2,
    slabBytes,
    // Let one strip fill a whole slab.
    windowRows: Math.ceil(slabBytes / STRIDE),
    budget: 8 << 20,
    epoch: wasm.rg_decode_epoch(abi.handle),
    spawn: () => {
      const { port1, port2 } = new MessageChannel();
      const env = {
        fetch: async (_, opts) => {
          const [, lo, hi] = /bytes=(\d+)-(\d+)/.exec(opts.headers.Range);
          const body = file.subarray(Number(lo), Number(hi) + 1);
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
      serveDecoder(port2, env);
      // Count the transfer slabs the planner holds between a strip and its credit.
      return {
        start: () => port1.start(),
        close: () => port1.close(),
        set onmessage(fn) {
          port1.onmessage = (e) => {
            if (e.data.slab) m.peakHeld = Math.max(m.peakHeld, ++m.held);
            fn(e);
          };
        },
        set onmessageerror(fn) { port1.onmessageerror = fn; },
        postMessage(msg, transfer) {
          if (msg.type === "credit") m.held -= msg.slabs.length;
          port1.postMessage(msg, transfer);
        },
      };
    },
    activate: (...a) => wasm.rg_activate_decoder(abi.handle, ...a),
    lost: () => { failure = new Error("decoder lost"); },
    consume: async (msg, route) => {
      try {
        if (msg.cursor !== undefined && msg.cursor > route.cursor) {
          abi.remoteProgress(msg.fetchId, msg.cursor);
          route.cursor = msg.cursor;
        }
        switch (msg.type) {
          case "headers": abi.remoteResponse(msg); break;
          case "strip": {
            const rows = new Uint8Array(msg.slab, 0, msg.byteLen);
            const t = performance.now();
            const accepted = abi.ingestRows(msg, rows);
            const now = performance.now();
            m.ingestMs += now - t;
            if (!accepted) throw new Error("strip rejected");
            m.firstStripMs ??= now - start;
            m.strips++;
            m.bytes += msg.byteLen;
            break;
          }
          case "block": abi.remoteBlock(msg); break;
          case "cancelled": abi.remoteCancelled(msg); break;
          case "end":
            if (!msg.ok) throw new Error(msg.cause);
            abi.fetchEnd(msg.fetchId, true);
            break;
        }
      } catch (e) {
        failure = e;
        throw e;
      }
    },
  });
  try {
    wasm.rg_set_external_jpeg(abi.handle, 0);
    await pool.prime(workers, 10000);
    if (pool.readyCount() < workers) {
      throw new Error(`decoder startup failed: ${pool.readyCount()}/${workers} ready`);
    }
    const sources = ["https://fixture.test/a.tif", "https://second.test/b.tif"].map((u) => abi.resolveSource(u));
    start = performance.now();
    abi.submit("ir", {
      ifd: 0, window: [0, 0, SIZE, SIZE], vmin: 0, vmax: 65535, ramp: 0,
      sources, numInputs: 2, ir: compileFormula("b0 + b1 * 0.125", { b0: 0, b1: 1 }),
    });
    const deadline = start + 30000;
    while (!done || pool.routes.size) {
      if (failure) throw failure;
      if (performance.now() > deadline) throw new Error("render timed out");
      const r = abi.poll(1000000);
      switch (r.code) {
        case POLL.fetch: {
          abi.fixtureRange(r, file.length);
          const b = file.subarray(Number(r.offset), Number(r.offset + r.len));
          for (let off = 0; off < b.length; off += 65536) {
            const chunk = b.subarray(off, off + 65536);
            new Uint8Array(wasm.memory.buffer, stage, chunk.length).set(chunk);
            if (wasm.rg_ingest_bytes(abi.handle, r.fetchId, stage, chunk.length) !== 0) throw new Error("ingest");
          }
          abi.fetchEnd(r.fetchId, true);
          break;
        }
        case POLL.decodeFetch: pool.dispatch(r, { url: abi.sourceUrl(r.source) }); break;
        case POLL.extendDecode: pool.extend(r); break;
        case POLL.cancel: pool.cancel(r.fetchId); break;
        case POLL.emit: abi.releaseFrag(r.token); break;
        case POLL.done: done = r; break;
        case POLL.idle: await new Promise(setImmediate); break;
        case POLL.yield: break;
        default: throw new Error("unexpected poll " + r.code + " " + r.message);
      }
    }
    m.wallMs = performance.now() - start;
    for (const lane of pool.lanes.values()) await lane.queue;
    return m;
  } finally {
    pool.shrink();
    wasm.rg_free(stage, 65536);
    wasm.rg_free(abi.inPtr, abi.inCap);
    wasm.rg_free(abi.outPtr, abi.outCap);
    wasm.rg_engine_free(abi.handle);
  }
}

const median = (v) => v.toSorted((a, b) => a - b)[v.length >> 1];
const rows = [];
for (const workers of [0, 1, 2, 4]) {
  for (const slabKiB of workers ? [32, 128, 512] : [128]) {
    const runs = [];
    for (let i = 0; i < reps + 3; i++) {
      const run = await render(workers, slabKiB << 10);
      if (i >= 3) runs.push(run); // The first renders warm the JIT and the WASM tiers.
    }
    const of = (f) => median(runs.map(f));
    rows.push({
      workers,
      slabKiB,
      strips: of((r) => r.strips),
      decodedMiB: +of((r) => r.bytes / MIB).toFixed(2),
      stripKiB: +of((r) => (r.strips ? r.bytes / r.strips / 1024 : 0)).toFixed(1),
      ingestMs: +of((r) => r.ingestMs).toFixed(3),
      ingestMiBps: Math.round(of((r) => (r.ingestMs ? r.bytes / MIB / (r.ingestMs / 1000) : 0))),
      pipelineMiBps: +of((r) => (r.bytes || 8 * MIB) / MIB / (r.wallMs / 1000)).toFixed(1),
      wallMs: +of((r) => r.wallMs).toFixed(2),
      firstStripMs: +of((r) => r.firstStripMs ?? 0).toFixed(2),
      peakCredits: Math.max(...runs.map((r) => r.peakHeld)),
    });
  }
}
if (args.includes("--json")) console.log(JSON.stringify(rows));
else console.table(rows);

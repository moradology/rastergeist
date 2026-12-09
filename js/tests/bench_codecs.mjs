// blosc.wasm decode throughput in Node (V8 Liftoff->TurboFan, simd128), single thread.
//
//   node js/tests/bench_codecs.mjs [iters=200] [reps=9]
//   BLOSC_WASM=target/codecs/blosc.wasm node js/tests/bench_codecs.mjs   # wasm-opt build
//
// Each chunk is verified bit-exact (FNV-1a-64 vs the C-Blosc input) before timing. Timed
// region = one `codec_decode` call on buffers already resident in wasm memory (the copy
// in/out a host does is reported separately as "end-to-end", via Codec.decode()).

import { readFile } from "node:fs/promises";
import { createCodecRegistry } from "../host/codecs.js";
import { bloscWasmUrl, fnv1a64, loadBenchChunks } from "./codec_fixtures.mjs";

const iters = Number(process.argv[2] ?? 200);
const reps = Number(process.argv[3] ?? 9);
const url = bloscWasmUrl();
const bytes = await readFile(new URL(url));
const reg = createCodecRegistry({ urls: { blosc: url }, load: async () => bytes });
const codec = await reg.get("blosc");
const ex = codec.exports;

const median = (xs) => xs.slice().sort((a, b) => a - b)[xs.length >> 1];
console.log(`blosc.wasm ${bytes.length} bytes, node ${process.version}, ${iters} iters x ${reps} reps`);
console.log("chunk".padEnd(30), "nbytes".padStart(8), "ratio".padStart(7), "best MB/s".padStart(10),
  "median MB/s".padStart(12), "e2e MB/s".padStart(9));
for (const c of loadBenchChunks()) {
  const out = codec.decode(c.comp);
  if (fnv1a64(out) !== c.fnv) throw Error(`${c.file}: not bit-exact`);

  const sp = ex.codec_alloc(c.comp.length), dp = ex.codec_alloc(c.nbytes);
  new Uint8Array(ex.memory.buffer, sp, c.comp.length).set(c.comp);
  for (let i = 0; i < 50; i++) ex.codec_decode(sp, c.comp.length, dp, c.nbytes); // warm up / tier up
  const times = [];
  for (let r = 0; r < reps; r++) {
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) {
      if (ex.codec_decode(sp, c.comp.length, dp, c.nbytes) !== c.nbytes) throw Error("decode failed");
    }
    times.push((performance.now() - t0) / iters);
  }
  ex.codec_free(sp, c.comp.length);
  ex.codec_free(dp, c.nbytes);

  const reuse = new Uint8Array(c.nbytes);
  const e2e = [];
  for (let r = 0; r < reps; r++) {
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) codec.decode(c.comp, { out: reuse });
    e2e.push((performance.now() - t0) / iters);
  }
  const mbs = (ms) => (c.nbytes / (ms / 1000) / 1e6).toFixed(1);
  console.log(c.file.padEnd(30), String(c.nbytes).padStart(8), `${(c.nbytes / c.comp.length).toFixed(2)}x`.padStart(7),
    mbs(Math.min(...times)).padStart(10), mbs(median(times)).padStart(12), mbs(median(e2e)).padStart(9));
}

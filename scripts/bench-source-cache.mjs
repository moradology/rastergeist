// node scripts/bench-source-cache.mjs [baseline.wasm] [candidate.wasm]
// Render the same small window through 500 distinct URLs, then revisit URL 1.
// Linear memory includes the block pools, URL registry and allocator high water.
// Time to first emit includes planning and decode, excluding host range delivery.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Abi, POLL } from "../js/host/abi.js";

const file = readFileSync(new URL("../js/demo/fixtures/seam_3857.tif", import.meta.url));
const paths = process.argv.slice(2);
if (!paths.length) paths.push("target/wasm32-unknown-unknown/release/rg_wasm.wasm");
const median = values => values.sort((a, b) => a - b)[Math.floor(values.length / 2)];

async function run(module) {
  const { exports: wasm } = await WebAssembly.instantiate(module);
  const handle = wasm.rg_engine_new(16 << 20, 16);
  const abi = new Abi(wasm, handle);
  const ptr = wasm.rg_alloc(file.length);
  new Uint8Array(wasm.memory.buffer, ptr, file.length).set(file);

  function render(n) {
    const source = abi.resolveSource(`https://example.org/${n}.tif`);
    let start = performance.now(), ms = 0, pixels, metadata = 0;
    abi.submit("singleBand", { source, ifd: 0, band: 0, window: [0, 0, 8, 8], vmin: 0, vmax: 255, ramp: 2 });
    for (let step = 0; step < 100; step++) {
      const r = abi.poll(100_000_000);
      if (r.code === POLL.fetch) {
        ms += performance.now() - start;
        assert.equal(r.source, source);
        if (wasm.rg_fetch_is_metadata(handle, r.fetchId)) metadata++;
        abi.fixtureRange(r, file.length);
        const offset = Number(r.offset), len = Math.min(Number(r.len), file.length - offset);
        assert.equal(wasm.rg_ingest_bytes(handle, r.fetchId, ptr + offset, len), 0);
        abi.fetchEnd(r.fetchId, true);
        start = performance.now();
      } else if (r.code === POLL.emit) {
        ms += performance.now() - start;
        assert.equal(pixels, undefined);
        pixels = new Uint8Array(wasm.memory.buffer, abi.fragmentPtr(r.token), r.len).slice();
        abi.releaseFrag(r.token);
      } else if (r.code === POLL.done) {
        assert.ok(pixels?.length);
        return { ms, pixels, metadata };
      } else {
        assert.equal(r.code, POLL.yield);
      }
    }
    assert.fail("render did not complete");
  }

  const memory = [], times = [];
  const first = render(1);
  for (let n = 2; n <= 500; n++) {
    const frame = render(n);
    assert.deepEqual(frame.pixels, first.pixels);
    if (n % 100 === 0) memory.push(wasm.memory.buffer.byteLength);
    if (n > 400) times.push(frame.ms);
  }
  const revisit = render(1);
  assert.deepEqual(revisit.pixels, first.pixels);
  assert.equal(render(1).metadata, 0);
  return { memory, revisitMetadataGets: revisit.metadata, ms: median(times) };
}

const modules = await Promise.all(paths.map(path => WebAssembly.compile(readFileSync(path))));
const samples = paths.map(() => []);
for (let round = 0; round < 5; round++) {
  for (const [i, module] of modules.entries()) samples[i].push(await run(module));
}
for (const [i, path] of paths.entries()) {
  const { memory, revisitMetadataGets } = samples[i][0];
  console.log(path, { memory, revisitMetadataGets, medianMs: median(samples[i].map(r => r.ms)) });
}

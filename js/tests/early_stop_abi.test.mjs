// Early-stop telemetry through the raw WASM ABI: a 16-row window over one 256-row
// tile stops decoding at its horizon, the engine cancels the rest of the HTTP range
// (rg_poll code 5), and rg_last_early_stop reports the saved rows and bytes.
// Uses dist/wasm (scripts/build-pages.sh) or the cargo release artifact.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const candidates = ["../../dist/wasm/rg_wasm.wasm", "../../target/wasm32-unknown-unknown/release/rg_wasm.wasm"]
  .map((p) => fileURLToPath(new URL(p, import.meta.url)));
const wasmPath = candidates.find(existsSync);

const TILE = 256;

// Minimal little-endian tiled TIFF: one uncompressed uint16 band, one 256×256 tile.
function tiff() {
  const tileBytes = TILE * TILE * 2;
  const dataStart = 4096;
  const entries = [
    [256, 4, 1, TILE], [257, 4, 1, TILE], [258, 3, 1, 16], [259, 3, 1, 1], [262, 3, 1, 1],
    [277, 3, 1, 1], [284, 3, 1, 1], [322, 4, 1, TILE], [323, 4, 1, TILE],
    [324, 4, 1, dataStart], [325, 4, 1, tileBytes], [339, 3, 1, 1],
  ];
  const file = new Uint8Array(dataStart + tileBytes);
  const dv = new DataView(file.buffer);
  file.set([0x49, 0x49, 42, 0]);
  dv.setUint32(4, 8, true);
  dv.setUint16(8, entries.length, true);
  entries.forEach(([tag, type, count, value], i) => {
    const at = 10 + i * 12;
    dv.setUint16(at, tag, true);
    dv.setUint16(at + 2, type, true);
    dv.setUint32(at + 4, count, true);
    if (type === 3) dv.setUint16(at + 8, value, true);
    else dv.setUint32(at + 8, value, true);
  });
  dv.setUint32(10 + entries.length * 12, 0, true);
  for (let i = 0; i < TILE * TILE; i++) dv.setUint16(dataStart + 2 * i, 1000 + (i % 977), true);
  return { file, dataStart, tileBytes };
}

test("a shallow window stops at its row horizon and cancels the range tail", { skip: !wasmPath && "release WASM not built" }, async () => {
  const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), {});
  const wasm = instance.exports;
  const mem = () => wasm.memory.buffer;
  const { file, dataStart, tileBytes } = tiff();
  const handle = wasm.rg_engine_new(16 << 20, 16);
  const scratch = wasm.rg_alloc(64);
  const ingest = wasm.rg_alloc(4096);
  // A deterministic host clock: 1000 ms at submission, +1 ms per poll.
  let now = 1000;
  wasm.rg_set_clock_ms(handle, now);
  assert.ok(wasm.rg_submit_single_band(handle, 0, 0, 0, 0, 0, TILE, 16, 0, 2000, 0) > 0);

  const live = new Map(); // id -> { cursor, end, headers }
  let cancelled = null, done = false, emitted = 0;
  for (let guard = 0; guard < 100_000 && !done; guard++) {
    wasm.rg_set_clock_ms(handle, ++now);
    const code = wasm.rg_poll(handle, 1_000_000n);
    if (code === 1) {
      wasm.rg_last_fetch_info(handle, scratch);
      const [id, , offset, len] = new BigUint64Array(mem(), scratch, 4);
      live.set(id, { cursor: Number(offset), end: Number(offset + len), headers: false });
    } else if (code === 5) {
      wasm.rg_last_fetch_info(handle, scratch);
      const [id] = new BigUint64Array(mem(), scratch, 1);
      cancelled = { id, cursor: live.get(id).cursor };
      live.delete(id);
    } else if (code === 2) {
      emitted++;
      wasm.rg_release_frag(handle, wasm.rg_last_emit_rect(handle, scratch));
    } else if (code === 3) {
      done = true;
    } else if (code === 0) {
      // Idle: deliver the next 4 KiB of the oldest live range.
      const [id, s] = live.entries().next().value;
      if (!s.headers) {
        s.headers = true;
        assert.equal(wasm.rg_response_begin(handle, id, 206, 1, BigInt(s.cursor)), 0);
      }
      const chunk = file.subarray(s.cursor, Math.min(s.cursor + 4096, s.end));
      new Uint8Array(mem(), ingest, chunk.length).set(chunk);
      assert.equal(wasm.rg_ingest_bytes(handle, id, ingest, chunk.length), 0);
      s.cursor += chunk.length;
      if (s.cursor === s.end) {
        live.delete(id);
        wasm.rg_fetch_end(handle, id, 1);
      }
    } else if (code !== 4) {
      assert.fail(`rg_poll returned ${code}`);
    }
  }
  assert.ok(done, "query completed");
  assert.equal(emitted, 1, "one 16-row band");
  assert.ok(cancelled, "the tile's range was cancelled");
  // 16 rows of 512 bytes are inside the first 4 KiB chunk past the tile start.
  const delivered = cancelled.cursor - dataStart;
  assert.ok(delivered < tileBytes / 8, `${delivered} bytes before the cancel`);

  assert.equal(wasm.rg_last_early_stop(handle, scratch), 1);
  const [blocks, rowsSaved, rowsDecoded, fetches, bytes, refetches] = Array.from(new BigUint64Array(mem(), scratch, 6), Number);
  assert.deepEqual({ blocks, rowsSaved, rowsDecoded, fetches, refetches }, { blocks: 1, rowsSaved: 240, rowsDecoded: 16, fetches: 1, refetches: 0 });
  assert.equal(bytes, tileBytes - delivered);

  assert.equal(wasm.rg_last_timeline(handle, scratch), 1);
  const [firstEmit, coarse, complete] = new Float64Array(mem(), scratch, 3);
  assert.ok(firstEmit > 0 && firstEmit <= complete, `${firstEmit} / ${complete}`);
  assert.equal(complete, now - 1000, "Done is stamped on the last poll's clock");
  assert.ok(Number.isNaN(coarse), "a window query has no coarse underlay");
  wasm.rg_engine_free(handle);
});

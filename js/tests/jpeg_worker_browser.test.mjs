// Exercise the shipped dedicated worker, including real browser JPEG decode and
// Range GETs against a Blob URL. File-backed harness needs no listening socket.
import test from "node:test";
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { sandbox, runInChrome } from "./swiftshader.mjs";

test("Chromium JPEG worker agrees with zune for YCbCr and marker-injected RGB", async (t) => {
  const box = await sandbox(t);
  if (!box) return t.skip("Chromium is unavailable");
  const page = join(box.dir, "jpeg.html");
  const host = new URL("../../dist/host/", import.meta.url);
  await writeFile(page,`<meta http-equiv="Content-Security-Policy" content="worker-src 'self' file:">
<script type="module">
import { DecodeWorkerBridge } from "${host}decode_pool.js";
const bridge=new DecodeWorkerBridge({decodeWorkerFactory:url=>new Worker(url,{type:"module"})});
const planner=new Worker("./planner.mjs",{type:"module"});
const timer=setTimeout(()=>console.log("RGJPEG",JSON.stringify({error:"worker timeout"})),15000);
planner.onerror=e=>console.log("RGJPEG",JSON.stringify({error:e.message}));
planner.onmessage=({data})=>{
  if(bridge.handle(data,planner)) return;
  clearTimeout(timer);
  console.log("RGJPEG",JSON.stringify(data));
  bridge.close();planner.terminate();
};
</script>`);
  await writeFile(join(box.dir,"planner.mjs"),`
import { Abi, POLL } from "${host}abi.js";
const record = x => self.postMessage(x);
const W = 32, H = 32;
async function makeColorJpeg() {
  const c = new OffscreenCanvas(W, H);
  const ctx = c.getContext("2d");
  // Four distinct patches: Red, Green, Blue, and a sharp chroma edge.
  ctx.fillStyle = "rgb(220,30,50)"; ctx.fillRect(0, 0, 16, 16);
  ctx.fillStyle = "rgb(30,210,40)"; ctx.fillRect(16, 0, 16, 16);
  ctx.fillStyle = "rgb(40,60,230)"; ctx.fillRect(0, 16, 16, 16);
  ctx.fillStyle = "rgb(220,30,50)"; ctx.fillRect(16, 16, 8, 16);
  ctx.fillStyle = "rgb(30,210,230)"; ctx.fillRect(24, 16, 8, 16);
  return new Uint8Array(await (await c.convertToBlob({ type: "image/jpeg", quality: 0.95 })).arrayBuffer());
}
function splitJpegTables(full) {
  // Split DQT(0xDB)/DHT(0xC4) into JPEGTables and keep SOF/SOS/scan in tile,
  // stripping JFIF APP0 so Photometric=2 APP14 injection is unambiguous.
  const tables = [0xff, 0xd8], tile = [0xff, 0xd8];
  let i = 2;
  while (i + 1 < full.length) {
    if (full[i] !== 0xff) break;
    const marker = full[i + 1];
    if (marker === 0xd9) { tile.push(0xff, 0xd9); break; }
    if (marker === 0xda) { tile.push(...full.subarray(i)); break; }
    const len = (full[i + 2] << 8) | full[i + 3];
    const seg = full.subarray(i, i + 2 + len);
    if (marker === 0xdb || marker === 0xc4) tables.push(...seg);
    else if (marker !== 0xe0) tile.push(...seg);
    i += 2 + len;
  }
  tables.push(0xff, 0xd9);
  return { tables: new Uint8Array(tables), tile: new Uint8Array(tile) };
}
function buildJpegTiff(tables, tile, photo) {
  // Minimal little-endian tiled GeoTIFF (15 IFD tags).
  const numTags = 15, ifdOff = 8, afterIfd = ifdOff + 2 + numTags * 12 + 4;
  const bpsOff = afterIfd, tablesOff = bpsOff + 6;
  const scaleOff = (tablesOff + tables.length + 7) & ~7;
  const tieOff = scaleOff + 24, geoOff = tieOff + 48, tileOff = geoOff + 32;
  const buf = new ArrayBuffer(tileOff + tile.length);
  const v = new DataView(buf), u8 = new Uint8Array(buf);
  v.setUint16(0, 0x4949, false); v.setUint16(2, 42, true); v.setUint32(4, ifdOff, true);
  v.setUint16(ifdOff, numTags, true);
  let p = ifdOff + 2;
  const tag = (id, typ, cnt, val) => {
    v.setUint16(p, id, true); v.setUint16(p + 2, typ, true);
    v.setUint32(p + 4, cnt, true); v.setUint32(p + 8, val, true); p += 12;
  };
  tag(256, 4, 1, W); tag(257, 4, 1, H); tag(258, 3, 3, bpsOff);
  tag(259, 3, 1, 7); tag(262, 3, 1, photo); tag(277, 3, 1, 3);
  tag(284, 3, 1, 1); tag(322, 4, 1, W); tag(323, 4, 1, H);
  tag(324, 4, 1, tileOff); tag(325, 4, 1, tile.length);
  tag(347, 7, tables.length, tablesOff);
  tag(33550, 12, 3, scaleOff); tag(33922, 12, 6, tieOff); tag(34735, 3, 16, geoOff);
  v.setUint32(p, 0, true);
  v.setUint16(bpsOff, 8, true); v.setUint16(bpsOff + 2, 8, true); v.setUint16(bpsOff + 4, 8, true);
  u8.set(tables, tablesOff);
  v.setFloat64(scaleOff, 1, true); v.setFloat64(scaleOff + 8, 1, true); v.setFloat64(scaleOff + 16, 0, true);
  v.setFloat64(tieOff + 32, H, true);
  const gk = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857];
  gk.forEach((n, idx) => v.setUint16(geoOff + idx * 2, n, true));
  u8.set(tile, tileOff);
  return u8;
}
try {
  const module = await WebAssembly.compile(await (await fetch("${host}../wasm/rg_wasm.wasm")).arrayBuffer());
  const x = (await WebAssembly.instantiate(module)).exports;
  const { tables, tile } = splitJpegTables(await makeColorJpeg());
  async function run(photo, native, handoff) {
    const file = buildJpegTiff(tables, tile, photo);
    const url = URL.createObjectURL(new Blob([file]));
    const pixels = new Uint8Array(W * H * 3);
    const abi = new Abi(x, x.rg_engine_new(16 << 20, 16)), stage = x.rg_alloc(8192);
    let port;
    if (handoff) {
      port = await new Promise(resolve => {
        self.onmessage = ({ data }) => resolve(data.ports[0]);
        self.postMessage({ type: "requestDecodePort", token: 1, url: "${host}decode_worker.js" });
      });
    } else port = new Worker("${host}decode_worker.js", { type: "module" });
    try {
      abi.setDecodePool(1, 2 << 20, 192, 1, 4);
      x.rg_set_external_jpeg(abi.handle, native);
      abi.submit("singleBand", { source: abi.resolveSource(url), ifd: 0, band: 0, window: [0, 0, W, H], vmin: 0, vmax: 255, ramp: 0 });
      let rec;
      for (let i = 0; i < 128; i++) {
        rec = abi.poll(1000000);
        if (rec.code === POLL.decodeFetch) break;
        if (rec.code === POLL.fetch) {
          abi.responseBegin(rec.fetchId, 206, rec.offset);
          const data = file.subarray(Number(rec.offset), Number(rec.offset + rec.len));
          new Uint8Array(x.memory.buffer, stage, data.length).set(data);
          if (x.rg_ingest_bytes(abi.handle, rec.fetchId, stage, data.length)) throw Error("metadata ingest");
          abi.fetchEnd(rec.fetchId, true);
        }
      }
      if (rec.code !== POLL.decodeFetch) throw Error("no remote JPEG");
      // Native JPEG selects bit 0. The software decoder retains the input via bit 1.
      if (rec.blob.at(-1) !== (native ? 1 : 2)) throw Error("unexpected JPEG path or retention flag");
      const { worker: id, epoch, fetchId } = rec;
      return await new Promise((resolve, reject) => {
        const slabs = [new ArrayBuffer(192)];
        port.onerror = e => reject(Error(e.message));
        port.onmessage = ({ data: m }) => {
          try {
            if (m.type === "ready") {
              for (const table of rec.tables) port.postMessage({ type: "tables", epoch, ...table }, [table.bytes]);
              const desc = rec.blob.buffer;
              port.postMessage({ type: "fetch", epoch, fetchId, desc, url }, [desc]);
            } else if (m.type === "tee") {
              if (native || !m.byteLen) throw Error("unexpected compressed copy");
              port.postMessage({ type: "credit", epoch, slabs: [m.slab] }, [m.slab]);
            } else if (m.type === "strip") {
              pixels.set(new Uint8Array(m.slab, 0, m.byteLen), m.rowStart * W * 3);
              if (!m.jumbo) port.postMessage({ type: "credit", epoch, slabs: [m.slab] }, [m.slab]);
            } else if (m.type === "lost" || m.type === "jpegFallback") throw Error(m.cause ?? "unexpected JPEG fallback");
            else if (m.type === "end") {
              if (!m.ok || m.frames || m.decoders || m.reserved) throw Error(m.cause ?? "decoder leak");
              resolve(pixels);
            }
          } catch (e) { reject(e); }
        };
        port.postMessage({
          type: "hello", worker: id, epoch, module, budget: 2 << 20, windowRows: 4, slabBytes: 192,
          timeOrigin: performance.timeOrigin, slabs
        }, slabs);
      });
    } finally {
      if (handoff) { port.close(); self.postMessage({ type: "releaseDecodePort", token: 1 }); } else port.terminate();
      URL.revokeObjectURL(url); x.rg_free(stage, 8192);
      x.rg_free(abi.inPtr, abi.inCap); x.rg_free(abi.outPtr, abi.outCap); x.rg_engine_free(abi.handle);
    }
  }
  const pxAt = (buf, x, y) => { const o = (y * W + x) * 3; return [buf[o], buf[o + 1], buf[o + 2]]; };
  const scores = [];
  for (const photo of [2, 6]) {
    const ref = await run(photo, false, false);
    // Verify genuine multi-patch color separation (channel swap or constant image would fail).
    const red = pxAt(ref, 8, 8), green = pxAt(ref, 24, 8), blue = pxAt(ref, 8, 24);
    const edgeL = pxAt(ref, 20, 24), edgeR = pxAt(ref, 28, 24);
    const spread = Math.max(
      Math.abs(red[0] - green[0]), Math.abs(red[1] - green[1]), Math.abs(red[2] - blue[2]),
      Math.abs(edgeL[0] - edgeR[0]), Math.abs(edgeL[2] - edgeR[2])
    );
    if (spread < 60) throw Error("fixture lacks chroma/channel separation for photo=" + photo);
    for (const handoff of [false, true]) {
      const pixels = await run(photo, true, handoff);
      let max = 0, sum = 0, squares = 0;
      pixels.forEach((v, i) => { const d = Math.abs(v - ref[i]); max = Math.max(d, max); sum += d; squares += d * d; });
      scores.push({ photo, handoff, max, mean: sum / pixels.length, psnr: squares ? 10 * Math.log10(255 ** 2 * pixels.length / squares) : 999 });
    }
  }
  record({ isolated: crossOriginIsolated, scores });
} catch (e) { record({ error: e.stack ?? String(e) }); }
`
  );
  const result = await runInChrome(t, box.chrome, box.dir, page, "RGJPEG");
  assert.ok(result && !result.error, result?.error ?? "Chromium closed");
  t.diagnostic(JSON.stringify(result.scores));
  assert.equal(result.isolated, false);
  assert.equal(result.scores.length, 4);
  for (const s of result.scores) {
    assert.ok(s.max <= 3 && s.mean <= 0.5 && s.psnr >= 45, JSON.stringify(s));
  }
});

// cargo run --release -p rg-sim --example mosaic_bench -- --webgl-fixtures js/demo/fixtures
// Start js/demo/server.mjs after scripts/build-pages.sh, then:
// node js/tests/native_mosaic.mjs http://127.0.0.1:8787
import { runBrowser } from "./native_stage3.mjs";

export async function verifyMosaic(worker, canvas, compileFormula, base) {
  async function request(expect, message, transfer = []) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error("Timed out waiting for " + expect)), 30000);
      worker.onmessage = ({ data }) => {
        if (data.type !== expect && data.type !== "error") return;
        clearTimeout(timer);
        if (data.type === "error") reject(Error(data.message));
        else resolve(data);
      };
      worker.postMessage(message, transfer);
    });
  }
  await request("ready", { type: "init", canvas, testHooks: true }, [canvas]);
  const catalog = await (await fetch(base + "/fixtures/mosaic.json")).json();
  const scenes = catalog.scenes.map(s => ({ url: base + "/fixtures/" + s.file, bounds3857: s.bounds3857 }));
  const query = {
    bounds: catalog.bounds, width: 1024, height: 1024, irBytes: compileFormula("b0", { b0: 0 }),
    resample: 0, vmin: 1000, vmax: 5000, rampKind: 0, arenaBytes: 16 << 20, mesh: false,
  };
  const frame = async () => (await request("pixels", { type: "readPixels" })).pixels;
  // Independent framebuffer oracle: read four separate native layers, then
  // select the highest valid pixel. The grayscale LUT cannot produce the blue background.
  const expected = new Uint8Array(query.width * query.height * 4);
  let overlap = 0;
  for (const [idx, scene] of scenes.slice(0, 4).entries()) {
    await request("done", { ...query, type: "nativeTiles3857", sources: [scene.url] });
    const rgba = await frame();
    for (let i = 0; i < rgba.length; i += 4) {
      if (idx && rgba[i] === rgba[i + 2] && expected[i] === expected[i + 2]) overlap++;
      if (idx === 0 || rgba[i] === rgba[i + 2]) expected.set(rgba.subarray(i, i + 4), i);
    }
  }
  if (!overlap) throw Error("Missing valid overlap control");
  // A metadata or block GET for the fifth entry must fail the test.
  scenes[4].url = base + "/fixtures/intentionally-absent-offscreen.tif";
  const message = { ...query, type: "nativeMosaic3857", scenes };
  await request("done", message);
  const check = async () => {
    const rgba = await frame();
    const mismatch = rgba.findIndex((value, i) => value !== expected[i]);
    if (mismatch >= 0) throw Error("Painter mismatch at pixel " + (mismatch >>> 2));
  };
  await check();
  const resident = await request("done", message);
  if (resident.httpGets || resident.fragsEmitted) throw Error("Resident mosaic refetched or reuploaded");
  await check();
  const gpuBytes = 8 << 20;
  const limited = await request("done", { ...message, gpuBytes });
  if (limited.proof.gpuBytes > gpuBytes || limited.proof.visible >= resident.proof.visible) {
    throw Error("Shared GPU budget failed to downgrade the visible mosaic");
  }
  return { pixels: expected.length / 4, validOverlap: overlap, mismatches: 0,
    limitedGpuBytes: limited.proof.gpuBytes };
}

if (typeof process !== "undefined" && import.meta.url === new URL("file://" + process.argv[1]).href) {
  await runBrowser(verifyMosaic);
}

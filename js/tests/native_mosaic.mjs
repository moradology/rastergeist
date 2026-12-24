// cargo run --release -p rg-sim --example mosaic_bench -- --webgl-fixtures js/demo/fixtures
// Start js/demo/server.mjs after scripts/build-pages.sh, then:
// node js/tests/native_mosaic.mjs http://127.0.0.1:8787
import { runBrowser } from "./native_stage3.mjs";

export async function verifyMosaic(worker, canvas, compileFormula, base) {
  let renders = 0;
  async function request(expect, message, transfer = [], target = worker) {
    return new Promise((resolve, reject) => {
      if (expect === "done") renders++;
      let strips = 0;
      // Synchronous readPixels drains queued full-resolution draws on the
      // software GPU. Keep the streaming deadline independent of that drain.
      const timeoutMs = expect === "pixels" ? 120_000 : 30_000;
      const timer = setTimeout(() => reject(Error(
        `Timed out waiting for ${expect} on render ${renders} (${message.type}, ${strips} strips)`
      )), timeoutMs);
      target.onmessage = ({ data }) => {
        if (data.type === "progress") strips = data.fragsEmitted;
        if (data.type !== expect && data.type !== "error" && data.type !== "pixelsUnavailable") return;
        clearTimeout(timer);
        if (data.type !== expect) reject(Error(data.message ?? data.reason));
        else resolve(data);
      };
      target.postMessage(message, transfer);
    });
  }
  await request("ready", { type: "init", canvas, testHooks: true, settledFramesOnly: true }, [canvas]);
  const catalog = await (await fetch(base + "/fixtures/mosaic.json")).json();
  const scenes = catalog.scenes.map(s => ({ url: base + "/fixtures/" + s.file, bounds3857: s.bounds3857 }));
  // This oracle compares settled pixels. Batch uploads to avoid repainting
  // the full 1024² SwiftShader canvas for every small strip during setup.
  const query = {
    bandRows: 256, sliceMs: 50,
    bounds: catalog.bounds, width: 1024, height: 1024, irBytes: compileFormula("b0", { b0: 0 }),
    resample: 0, vmin: 1000, vmax: 5000, rampKind: 0, arenaBytes: 16 << 20, mesh: false,
  };
  // Compare only full-quality frames: under load the mobile governor may shed
  // resolution or taps, and recovers once the paused renderer goes idle.
  const frame = async (target = worker) => {
    for (let i = 0; ; i++) {
      const f = await request("pixels", { type: "readPixels" }, [], target);
      if (f.glError) throw Error("Mosaic readback GL error " + f.glError);
      const taps = f.counters?.maxTaps;
      if ((taps === undefined || taps === 24) && f.width === query.width) return f.pixels;
      if (i >= 100) throw Error(`Renderer did not recover full quality (maxTaps ${taps}, width ${f.width})`);
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
  };
  // Independent framebuffer oracle: read four separate native layers, then
  // select the highest valid pixel. The grayscale LUT cannot produce the blue background.
  //
  // The layers come from a second worker without a pan ring (`singleViewport`), so they draw into
  // the canvas framebuffer, which has stencil like the mosaic's ring. A single view's own ring has
  // none, and Mesa's llvmpipe (Firefox on Linux) interpolates v_px with other low bits when the
  // target has a depth-stencil attachment: a few dozen of these 1024² pixel centres lie close
  // enough to a texel edge to pick the neighbouring texel. GL promises equal fragments only for
  // equal state, so the oracle matches the state instead of tolerating the difference.
  // gpu_pan_cache.test.mjs compares ring frames with direct draws.
  const expected = new Uint8Array(query.width * query.height * 4);
  let overlap = 0, bottomUploads;
  const layers = new Worker(base + "/host/worker.js", { type: "module" });
  try {
    const surface = document.createElement("canvas");
    document.body.append(surface);
    const offscreen = surface.transferControlToOffscreen();
    await request("ready", { type: "init", canvas: offscreen, testHooks: true, settledFramesOnly: true,
      singleViewport: true }, [offscreen], layers);
    for (const [idx, scene] of scenes.slice(0, 4).entries()) {
      const single = await request("done", { ...query, type: "nativeTiles3857", sources: [scene.url] }, [], layers);
      if (single.proof.panCacheBytes !== 0) throw Error("The layer oracle must draw without a pan ring");
      if (idx === 0) bottomUploads = single.fragsEmitted;
      const rgba = await frame(layers);
      for (let i = 0; i < rgba.length; i += 4) {
        if (idx && rgba[i] === rgba[i + 2] && expected[i] === expected[i + 2]) overlap++;
        if (idx === 0 || rgba[i] === rgba[i + 2]) expected.set(rgba.subarray(i, i + 4), i);
      }
    }
  } finally {
    layers.terminate();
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
  // Insert a distinct visible source with identical bytes beneath the old bottom
  // scene. The small pan preserves the set of intersecting TIFF tiles.
  const moved = query.bounds.map((v, i) => v + (i % 2 === 0 ? 0.01 : 0));
  const panned = { ...message, bounds: moved };
  const warmPan = await request("done", panned);
  if (warmPan.httpGets || warmPan.fragsEmitted) throw Error("Expected resident pan control");
  const before = await frame();
  // Use a distinct path rather than a query string because `fetchedUrls` strips query params.
  const bottom = { ...scenes[0], url: scenes[0].url.replace(/\/fixtures\/([^/]+)$/, "/fixtures/inserted/$1") };
  const inserted = await request("done", { ...panned, scenes: [bottom, ...scenes] });
  // The copy lies beneath identical valid data in resident textures, so
  // dynamic coverage may cancel any of its tiles before they are fetched.
  if (inserted.fragsEmitted > bottomUploads || inserted.fetchedUrls.length !== 1 ||
      inserted.fetchedUrls[0] !== bottom.url) {
    throw Error("Insertion should fetch and upload only the new source");
  }
  const after = await frame();
  if (!after.every((v, i) => v === before[i])) throw Error("Insertion changed existing painters");
  const back = await request("done", panned);
  if (back.httpGets || back.fragsEmitted) throw Error("Existing sources lost residency after insertion");
  const gpuBytes = 8 << 20;
  const limited = await request("done", { ...message, gpuBytes });
  // Smaller pages or coarser levels can satisfy the cap without truncating any requests.
  const pool = limited.proof.pagedLedger;
  if (limited.proof.gpuBytes > gpuBytes ||
      limited.proof.gpuBytes - (limited.proof.panCacheBytes ?? 0) !== pool.gpuBytes ||
      pool.poolBytes >= resident.proof.pagedLedger.poolBytes || !pool.mapped || pool.complete < pool.mapped) {
    throw Error("Invalid limited mosaic allocation: " + JSON.stringify({ gpuBytes, host: limited.proof.gpuBytes,
      pool, original: resident.proof.pagedLedger }));
  }
  // Restoring the budget must recover the original full-quality painter.
  await request("done", message);
  await check();
  // Each scene binds two distinct URLs on the same physical grid. Equal bands
  // produce NDVI zero at every valid pixel, with the original validity mask.
  const ndviScenes = scenes.map(({ url, bounds3857 }) => ({
    inputs: [{ url }, { url: url + "?nir=1" }], bounds3857,
  }));
  const ndviQuery = { ...message, scenes: ndviScenes, vmin: 0, vmax: 1,
    irBytes: compileFormula("(nir-red)/(nir+red)", { red: 0, nir: 1 }) };
  await request("done", ndviQuery);
  const ndvi = await frame();
  for (let i = 0; i < ndvi.length; i += 4) {
    const valid = expected[i] === expected[i + 2];
    if (ndvi[i] !== (valid ? 0 : expected[i]) || ndvi[i+1] !== (valid ? 0 : expected[i+1]) ||
        ndvi[i+2] !== (valid ? 0 : expected[i+2]) || ndvi[i+3] !== 255) {
      throw Error("NDVI or validity mismatch at pixel " + (i >>> 2));
    }
  }
  return { pixels: expected.length / 4, validOverlap: overlap, mismatches: 0,
    limitedGpuBytes: limited.proof.gpuBytes };
}

if (typeof process !== "undefined" && import.meta.url === new URL("file://" + process.argv[1]).href) {
  await runBrowser(verifyMosaic);
}

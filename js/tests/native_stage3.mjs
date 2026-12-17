// From the repository root, run the demo server and scripts/build-pages.sh, then:
// node js/tests/native_stage3.mjs http://127.0.0.1:8787 (requires Playwright).
// seam_3857.tif is a 64x64 uint16 TIFF with 32x32 tiles and a 2x nearest
// overview. Sample (x,y) = 1+x+2y except nodata at (31,31). Top left = (1000,2000).
export async function verifyNative(worker, canvas, compileFormula, base, testContext = true) {
  const assert = (ok, message) => {
    if (!ok) throw Error(message);
  };
  const waiters = new Map();
  let failure;
  worker.onmessage = ({ data }) => {
    if (data.type === "error") {
      failure = Error(data.message);
      for (const { reject } of waiters.values()) reject(failure);
    }
    waiters.get(data.type)?.resolve(data);
  };
  async function receive(type, action) {
    if (failure) throw failure;
    let timer;
    try {
      return await new Promise((resolve, reject) => {
        waiters.set(type, { resolve, reject });
        timer = setTimeout(() => reject(Error("Timed out waiting for " + type)), 30000);
        action();
      });
    } finally {
      clearTimeout(timer);
      waiters.delete(type);
    }
  }
  const send = (type, payload = {}) => worker.postMessage({ type, ...payload });
  // The bilinear oracle assumes full quality. Under load the mobile governor may
  // shed taps (maxTaps 1 disables bilinear) or resolution, so wait for it to
  // recover on the paused stream before comparing. Older workers report no level.
  async function pixels() {
    for (let i = 0; ; i++) {
      const frame = await receive("pixels", () => send("readPixels"));
      assert(frame.glError === 0, `Native draw/readPixels GL error ${frame.glError}`); // gl.NO_ERROR
      const taps = frame.counters?.maxTaps;
      if ((taps === undefined || taps === 24) && frame.width === W) return frame;
      assert(i < 100, `Renderer did not recover full quality (maxTaps ${taps}, width ${frame.width})`);
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
  }
  const W = 256;
  const sources = [base + "/fixtures/seam_3857.tif"];
  const style = { resample: 1, vmin: 76, vmax: 114, rampKind: 0 };
  const query = {
    sources,
    irBytes: compileFormula("b0", { b0: 0 }),
    bounds: [1016, 1952, 1048, 1984],
    width: W,
    height: W,
    ...style,
    arenaBytes: 1 << 24,
    mesh: false,
    slowMo: "off",
  };
  const run = (edits = {}) => receive("done", () => send("nativeTiles3857", { ...query, ...edits }));
  // Align pages with the TIFF grid to expose independently predictable row frontiers.
  const ready = await receive("ready", () => worker.postMessage({ type: "init", canvas, pagedNative: {pageSize:32}, testHooks: true }, [canvas]));
  await receive("nativeView", () => send("nativeTiles3857", { ...query, slowMo: "step" }));

  // Independent oracle in global IFD texels, including provisional taps and the coarse
  // fallback. GL readPixels starts at the bottom of the viewport.
  function checkFrame(frame, bias = 0) {
    const rows = new Map(frame.pages.map(p => [[p.ifd,p.px,p.py].join("/"), p.ready]));
    const ready = (ifd, x, y) => {
      const key = [ifd, Math.floor(x / 32), Math.floor(y / 32)].join("/");
      return y % 32 < (rows.get(key) ?? 0);
    };
    let holes = 0, fine = 0, coarse = 0;
    for (let py = 0; py < W; py++) {
      for (let px = 0; px < W; px++) {
        let u = frame.bounds[0] - 1000 + (px + 0.5) / 8;
        let v = 2000 - frame.bounds[3] + (W - py - 0.5) / 8;
        const ifd = ready(0, Math.floor(u), Math.floor(v)) ? 0 : 1;
        const factor = ifd ? 2 : 1;
        u /= factor;
        v /= factor;
        const valid = (x, y) => !!ifd || x !== 31 || y !== 31;
        let expected = [11, 15, 23];
        if (ready(ifd, Math.floor(u), Math.floor(v)) && valid(Math.floor(u), Math.floor(v))) {
          let sum = 0, weights = 0;
          const x0 = Math.floor(u - 0.5), y0 = Math.floor(v - 0.5);
          for (const x of [x0, x0 + 1]) {
            for (const y of [y0, y0 + 1]) {
              if (!valid(x, y) || !ready(ifd, x, y)) continue;
              const w = (1 - Math.abs(x + 0.5 - u)) * (1 - Math.abs(y + 0.5 - v));
              weights += w;
              sum += w * (1 + factor * (x + 2 * y) + bias);
            }
          }
          const c = Math.trunc(
            Math.max(0, Math.min(255, (sum / weights - style.vmin) * 255 / (style.vmax - style.vmin))),
          );
          expected = [c, c, c];
          if (ifd) coarse++;
          else fine++;
        } else if (!ifd) holes++;
        const off = 4 * (py * W + px);
        const actual = frame.pixels.subarray(off, off + 4);
        assert(
          expected.every((c, i) =>
            Math.abs(actual[i] - c) <= (expected[0] === 11 && expected[1] === 15 ? 0 : 1)
          ) &&
            actual[3] === 255,
          `pixel (${px},${py}) IFD ${ifd}: got ${actual}, expected ${expected}`,
        );
      }
    }
    return { fine, coarse, holes };
  }

  let frontier;
  for (let n = 0; n < 40 && !frontier; n++) {
    send("netStep");
    // Step gates ingest. Wait until the worker has delivered the slice before sampling.
    await new Promise((resolve) => setTimeout(resolve, 12));
    const frame = await pixels();
    if (frame.pages.some(p => p.ifd === 0 && p.ready > 0)) {
      const observed = checkFrame(frame);
      if (observed.fine && observed.coarse) frontier = observed;
    }
  }
  assert(frontier, "No frame showed both arrived fine rows and exposed underlay");
  const resumed = await run(); // interrupt the stepped generation, keep verified textures
  assert(resumed.proof.rows <= 128, "interrupted query re-evaluated its complete underlay");
  const cold = await pixels();
  const full = checkFrame(cold);
  assert(full.holes === 64 && full.coarse === 0, "Nodata must own exactly one source pixel");
  const pan = await run({ bounds: [1016.125, 1952, 1048.125, 1984] });
  assert(!pan.httpGets && !pan.proof.rows && !pan.fragsEmitted, "resident pan performed work");
  const { sketch } = pan;
  const count = bins => bins.reduce((sum, n) => sum + n, 0);
  assert(sketch.valid === 1023 && sketch.invalid === 1 && sketch.min === 49 && sketch.max === 142,
    "viewport sketch counts or extrema differ from source pixels");
  assert(sketch.bins.length === 64 && count(sketch.bins) === sketch.valid &&
    count(pan.histogram) === sketch.valid, "sketch and fixed bins must cover the same pixels");
  assert(JSON.stringify(sketch) === JSON.stringify(resumed.sketch), "subpixel pan changed the sketch");
  const values = [];
  for (let y = 16; y < 48; y++) for (let x = 16; x < 48; x++) {
    if (x !== 31 || y !== 31) values.push(1 + x + 2 * y);
  }
  values.sort((a,b) => a-b);
  const mean = count(values) / values.length;
  const stddev = Math.sqrt(count(values.map(v => (v-mean)**2)) / values.length);
  assert(Math.abs(sketch.mean - mean) < 1e-12 && Math.abs(sketch.stddev - stddev) < 1e-12,
    "WASM viewport moments differ from two-pass oracle");
  for (const [q, p] of [[0.02, sketch.p2], [0.5, sketch.p50], [0.98, sketch.p98]]) {
    const truth = values[Math.floor(q*(values.length-1))];
    assert(Math.abs(p/truth - 1) < 0.004, "worker percentile differs from source pixels");
  }
  const before = await pixels();
  checkFrame(before);
  const samePixels = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  let stretchMs;
  for (const change of [{ vmin: sketch.p2, vmax: sketch.p98 }, { rampKind: 1 }, { rampKind: 2 }, { rampKind: 3 }, { vmin: 80 }, { vmax: 105 }, { resample: 0 }]) {
    const nextStyle = { ...style, ...change };
    const delta = await receive("nativeStyled", () => send("nativeStyle", { style: nextStyle }));
    assert(delta.bins.length === 64 && count(delta.bins) === sketch.valid, "style rebin lost counts");
    if (change.vmin === sketch.p2) {
      assert(!samePixels(sketch.bins, delta.bins), "auto stretch did not rebin");
      stretchMs = delta.styleMs;
    }
    const next = await pixels();
    assert(
      !delta.uploads && !delta.rows && !delta.gets &&
        JSON.stringify(before.totals) === JSON.stringify(next.totals),
      "style edit performed raster work",
    );
    assert(!samePixels(next.pixels, before.pixels), "style edit did not change pixels");
  }
  // A single padded 32x32 R32UI tile plus its mesh, the LUT, the world-copy origins and a small drawable fit this cap. Rust's
  // ledger plans against the real cap and the renderer only executes, so there is no JS-side shrinking
  // to rescue a cap that cannot hold even one tile (that fails explicitly instead).
  const coarse = await run({ gpuBytes: 4 << 20 });
  assert(
    coarse.proof.pagedLedger.poolBytes > 0 && coarse.proof.gpuBytes <= (4 << 20),
    "GPU budget failed to downgrade and evict fine tiles " + JSON.stringify({ ifd: coarse.stats.resolvedIfd, proof: coarse.proof }),
  );
  const subset = await run({ bounds: [1004, 1992, 1008, 1996] });
  assert(subset.proof.rows === 0, "the subset reuses warm pages");
  const expanded = await run();
  assert(expanded.proof.rows === 0, "resident edge donor re-uploaded");
  checkFrame(await pixels()); // new gutters must pull the resident tile's edges and corner
  // The interrupted cold run can leave decoded source blocks absent even when all GPU
  // pages are warm. Complete an expression over those blocks before checking cache reuse.
  await run({ irBytes: compileFormula("b0 + 3", { b0: 0 }) });
  const expr = await run({ irBytes: compileFormula("b0 + 7", { b0: 0 }) });
  assert(!expr.httpGets && (ready.capabilities.gpuExpr ? expr.proof.rows === 0 && expr.fragsEmitted === 0 : expr.proof.rows === 160 && expr.fragsEmitted > 0), "warm expression failed "+JSON.stringify([expr.httpGets,expr.proof.rows,expr.fragsEmitted,expr.stats]));
  assert(expr.stripBytes === (ready.capabilities.gpuExpr ? 0 : 5 * 32 * 32 * 4), "unexpected native interior upload size");
  const edited = await pixels();
  checkFrame(edited, 7);

  if (testContext) {
    const restored = await receive("done", () => send("testContextLoss"));
    assert(restored.proof.rows === 160 && restored.fragsEmitted > 0, "restore reused lost textures");
    assert(samePixels((await pixels()).pixels, edited.pixels), "restore changed the evaluated frame");
  }
  const revised = await run({ sourceRevision: "replacement" });
  assert(revised.httpGets > 0 && revised.proof.rows === 160, "new revision reused old results");
  assert(samePixels((await pixels()).pixels, cold.pixels), "cold revision differs from initial render");

  const fallback = receive("fallback", () => {});
  const patched = await run({
    inputs: [{ url: sources[0], band: 0 }, {
      url: base + "/fixtures/svalbard_deflate_3413.tif",
      band: 0,
    }],
    sources: undefined,
    irBytes: compileFormula("b0 + b1", { b0: 0, b1: 1 }),
  });
  assert(
    (await fallback).reason.includes("grid mismatch") && patched.proof.resident === 0 &&
      patched.proof.warpCalls > 0,
    "missing Screen Patches fallback",
  );
  return {
    pixels: W * W,
    holes: full.holes,
    frontier,
    stretchMs,
    panGets: pan.httpGets,
    panUploads: pan.fragsEmitted,
    expressionGets: expr.httpGets,
    expressionRows: expr.proof.rows,
    contextRestore: testContext,
  };
}

export async function runBrowser(verify, helpers = [], bindings = {}) {
  const { launchBrowser } = await import("./playwright_launcher.mjs");
  const base = process.argv[2] ?? "http://127.0.0.1:8787";
  // RG_BROWSER picks the engine; the forced-off extension (like SwiftShader) is Chromium-only.
  const { browser } = await launchBrowser({ chromiumArgs: ["--disable-gl-extensions=GL_OES_texture_float_linear"] });
  try {
    const page = await browser.newPage();
    await page.goto(base + "/host/expr.js");
    await page.evaluate(values => Object.assign(window, values), bindings);
    for (const helper of helpers) {
      await page.addScriptTag({ content: "window." + helper.name + " = " + helper.toString() });
    }
    await page.addScriptTag({ content: "window.verifyNative = " + verify.toString() });
    console.log(
      await page.evaluate(async (base) => {
        const { compileFormula } = await import(base + "/host/expr.js");
        const worker = new Worker(base + "/host/worker.js", { type: "module" });
        try {
          // A transferred DOM canvas supplies the worker's animation frame clock.
          const canvas = document.createElement("canvas");
          document.body.append(canvas);
          return await window.verifyNative(
            worker,
            canvas.transferControlToOffscreen(),
            compileFormula,
            base,
          );
        } finally {
          worker.terminate();
        }
      }, base),
    );
    // Only the native streaming suite owns the demo controls. The framebuffer
    // oracles above keep their original dimensions and independent timeouts.
    if (verify !== verifyNative) return;
    await page.setViewportSize({ width: 640, height: 720 });
    const pageErrors = [];
    page.on("pageerror", (e) => pageErrors.push(String(e)));
    page.on("console", (m) => { if (m.type() === "error") pageErrors.push(m.text()); });
    // Observe the real worker without changing the demo's scheduling or test flags.
    await page.addInitScript(() => {
      const trace = window.stretchTrace = { frames: 0, maxGapMs: 0, progress: [], done: null };
      let previous = performance.now();
      function frame() {
        const now = performance.now();
        trace.frames++;
        trace.maxGapMs = Math.max(trace.maxGapMs, Math.round(now - previous));
        trace.lastFrameMs = Math.round(now);
        previous = now;
        requestAnimationFrame(frame);
      }
      requestAnimationFrame(frame);
      window.Worker = class extends Worker {
        constructor(...args) {
          super(...args);
          this.addEventListener("message", ({data: m}) => {
            if (m?.type !== "progress" && m?.type !== "done") return;
            const {qid, viewportId, elapsedMs, fragsEmitted, httpGets, sketch} = m;
            const entry = {atMs: Math.round(performance.now()), qid, viewportId, elapsedMs, fragsEmitted, httpGets};
            if (m.type === "progress") {
              trace.progress.push(entry);
              if (trace.progress.length > 4) trace.progress.shift();
            } else {
              trace.done = {...entry, sketch: sketch && {valid: sketch.valid, p2: sketch.p2, p98: sketch.p98}};
            }
          });
        }
      };
    });
    // Keep the tilted DEM and its real viewport sketch. A fixed inset avoids
    // repainting the entire DEM on each strip in the software renderer.
    await page.goto(base + "/map#scene=tilted&mode=native&mesh=0&camera=1484080,14710670,12");
    const auto = page.getByRole("button", { name: "Auto P2–P98" });
    try {
      await page.waitForFunction(() => !document.getElementById("autoStretch").disabled);
    } catch (err) {
      const diag = await page.evaluate(() => ({
        ...window.stretchTrace, nowMs: Math.round(performance.now()),
        status: document.getElementById("status")?.textContent,
        hist: document.getElementById("histogramStats")?.textContent,
        fallback: !document.getElementById("fallback")?.hidden,
        nativePressed: document.getElementById("native")?.getAttribute("aria-pressed"),
      })).catch(() => null);
      throw Error(`${err.message} | diag=${JSON.stringify(diag)} | errors=${JSON.stringify(pageErrors)}`);
    }
    console.log("Auto Stretch ready", await page.evaluate(() => window.stretchTrace));
    const spark = page.locator("#histogramSpark");
    const before = await spark.evaluate(canvas => canvas.toDataURL());
    await auto.click();
    await page.waitForFunction(() =>
      document.getElementById("status").textContent.includes("0 SIMD rows · 0 strip uploads · 0 GETs")
    );
    const after = await spark.evaluate(canvas => canvas.toDataURL());
    if (before === after) throw Error("Auto stretch did not repaint the HUD histogram");
  } finally {
    await browser.close();
  }
}

if (typeof process !== "undefined" && import.meta.url === new URL("file://" + process.argv[1]).href) {
  await runBrowser(verifyNative);
}

import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { runInChrome, sandbox } from "./swiftshader.mjs";

async function render(base) {
  const mod = (p) => import(new URL(p, base));
  const { NativeRenderer, GpuLedger, createTexture } = await mod("../host/gl_native.js");
  const { drawGrid, sampleSize } = await mod("../host/gl/viewport_stats.js");
  const { WORLD } = await mod("../geo/mercator.js");
  const { boundsRegion } = await mod("../host/gl/coverage.js");
  const { POLL } = await mod("../host/abi.js");
  const { compileFormula } = await mod("../host/expr.js");
  const { NativeSession } = await mod("./raw_expr_harness.mjs");
  const { wideFixture } = await mod("./stac_wide_fixture.mjs");
  const { bboxTo3857 } = await mod("../stac/mosaic.js");
  const { utmForward } = await mod("./utm_fixture.mjs");
  const { buildRegisteredTiff128 } = await mod("./registered_tiff.mjs");
  const wasm = (
    await WebAssembly.instantiate(await (await fetch(new URL("../../dist/wasm/rg_wasm.wasm", base))).arrayBuffer())
  ).instance.exports;
  const check = (ok, msg) => {
    if (!ok) throw Error(msg);
  };
  const width = 1440,
    height = 900;
  const gl = Object.assign(document.createElement("canvas"), { width, height }).getContext("webgl2", {
    alpha: false,
    antialias: false,
    stencil: true,
  });
  const caps = NativeRenderer.capabilities(gl, {}, new GpuLedger(), { pagedNative: true });
  check(caps.gpuExpr, "WebGL2 raw support required");
  const lut = Uint8Array.from({ length: 1024 }, (_, i) => [i >> 2, 255 - (i >> 2), 180, 255][i % 4]);

  const background = 0xff170f0b;

  // A finite top scene overflows the filter sum at 8:1 minification.
  // Its fragments must leave stencil open to the lower scene in both paths.
  {
    const { mosaicStack, encodeR32ui } = await mod("./paged_harness.mjs");
    const r = new NativeRenderer(gl, (...a) => createTexture(gl, ...a), caps);
    const bounds = [0, -32, 32, 0];
    const stack = mosaicStack(2);
    r.layer("mosaic", "b0");
    r.style(0, 255, false, lut);
    r.beginOverview(1, bounds, 4, 4);
    r.manifest(stack.manifest);
    for (const [desc, words] of stack.strips) {
      words.fill(encodeR32ui(desc[10] ? 2e38 : 7));
      r.upload(desc, words);
    }
    const pixels = new Uint32Array(16);
    const checkRed = (red, label) => {
      gl.readPixels(0, 0, 4, 4, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(pixels.buffer));
      check(pixels.every(v => (v & 255) === red), label + " " + pixels[0].toString(16));
    };
    r.drawDirect(bounds, 4, 4, false, performance.now());
    checkRed(255, "finite nearest control");
    r.style(0, 255, true, lut);
    r.drawDirect(bounds, 4, 4, false, performance.now());
    checkRed(7, "direct filter overflow");
    r.compositeOverview(1, 1, true);
    r.publishOverview(1);
    r.draw(bounds, 4, 4, false, true);
    checkRed(7, "Overview filter overflow");
    r.dispose();
  }

  // Place a real U16 TIFF around each STAC polygon in its own UTM zone.
  // Leave overlapping margins with nodata cutouts to expose cross-batch order.
  function file({ bbox: [w, s, e, n], properties }, index, band) {
    const epsg = properties["proj:epsg"];
    const corners = [w, e].flatMap((x) => [s, n].map((y) => utmForward(x, y, epsg - 32600)));
    const xs = corners.map((c) => c[0]),
      ys = corners.map((c) => c[1]);
    const dx = (Math.max(...xs) - Math.min(...xs)) / 116,
      dy = (Math.max(...ys) - Math.min(...ys)) / 116;
    return buildRegisteredTiff128(
      (x, y) => (x < 5 && y % 9 < 4 ? 0 : 1000 + ((index * 139 + band * 677 + x * 3 + y * 7) % 2400)),
      "u16",
      0,
      { epsg, dx, dy, left: Math.min(...xs) - 6 * dx, top: Math.max(...ys) + 6 * dy },
    );
  }

  async function run(count, batch, raw = true, rgb = false, height = 900) {
    if (gl.canvas.height !== height) gl.canvas.height = height;
    const data = new Uint32Array(width * height);
    const tight = batch && height === 1146;
    const { items, bbox } = wideFixture(count, {
      seamWidthDegrees: count === 16 ? undefined : (24 * (count === 170 ? 1 : 3)) / width,
    });
    check(items.length === count && new Set(items.map(i => i.id)).size === count, "fixture count");
    const bounds = bboxTo3857(bbox);
    const auto = batch === "auto";
    const bands = rgb ? 3 : 2;
    const files = items.flatMap((item, i) => Array.from({ length: bands }, (_, b) => file(item, i, b)));
    const session = new NativeSession(wasm, files, raw),
      { abi } = session;
    const cap = (tight ? 32 : batch ? 96 : 512) * 2 ** 20;
    const r = new NativeRenderer(
      gl,
      (...a) => createTexture(gl, ...a),
      { ...caps, gpuBudgetBytes: cap },
      undefined,
      { rawCpuMirror: false },
    );
    r.layer("wide", "utm", rgb);
    r.setScenes(items.map((i) => i.id));
    const bilinear = count === 16;
    const initial = () => r.style(-1, 1, bilinear, lut);
    const alternate = lut.map((v, i) => i % 4 === 3 ? 160 : 255 - v);
    const restyle = () => {
      r.style(-.35, .25, bilinear, alternate);
      if (!r.overview) r.restylePublishedOverview();
    };
    function checkState(work) {
      const marker = gl.createTexture();
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, marker);
      gl.activeTexture(gl.TEXTURE3);
      gl.colorMask(false, true, false, true);
      const dither = gl.isEnabled(gl.DITHER);
      try {
        work();
        check(gl.isEnabled(gl.DITHER) === dither, "Overview leaked dither state");
        check(gl.getParameter(gl.COLOR_WRITEMASK).join() === "false,true,false,true", "Overview leaked color mask");
        check(gl.getParameter(gl.ACTIVE_TEXTURE) === gl.TEXTURE3, "Overview leaked active unit");
        gl.activeTexture(gl.TEXTURE1);
        check(gl.getParameter(gl.TEXTURE_BINDING_2D) === marker, "Overview leaked unit 1 binding");
      } finally {
        gl.deleteTexture(marker);
        gl.activeTexture(gl.TEXTURE0);
        gl.colorMask(true, true, true, true);
      }
    }
    initial();
    if (raw) r.enableRaw();
    abi.setPagedNative(true, 256);
    abi.setNativeGpuBudget(cap);
    abi.setNativeResidencyCap(cap);
    r.fixedChanged = () => abi.setNativeFixedGpuBytes(r.fixedGpuBytes());
    r.fixedChanged();
    const formula = (f) => compileFormula(f, { x: 0, y: 1, z: 2 });
    const ir = rgb ? ["x", "y", "z"].map(formula) : formula("(y-x)/(y+x)");
    const args = {
      bindings: session.sources.flatMap((id) => [id, 0]),
      counts: items.map(() => bands),
      nScenes: count,
      bounds,
      width,
      height,
      ir,
      vmin: 0,
      vmax: 4000,
      gamma: 1.1,
    };
    const overview = auto ? "auto" : batch ? { maxBatchScenes: batch, scratchCap: 48 * 2 ** 20 } : null;
    const submit = (camera = bounds) =>
      abi.submit(rgb ? "nativeMosaicRgb" : "nativeMosaic", { ...args, bounds: camera }, { nearestFilter: !bilinear, overview });
    let q, begins = 0, ledgerDiff = 0;
    const read = (liveOnly = false) => {
      if (liveOnly) r.drawDirect(bounds, width, height, false, performance.now());
      else r.draw(bounds, width, height, false, true);
      gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(data.buffer));
      check(!gl.isContextLost() && !gl.getError(), "GL readback");
    };
    const oracle = new Uint32Array(data.length).fill(background);
    let batches = 0,
      last = false,
      expected = count,
      fetched = 0,
      uploaded = 0;
    let start;
    let grid, firstBatchMs, styled, transparent;
    const rejected = (fn) => {
      try {
        fn();
      } catch {
        return true;
      }
      return false;
    };
    const prior = 0xffff00ff;
    let locked, partial = 0;
    function pump(cancel = false, progressive = false) {
      for (let step = 0; step < 200000; step++) {
        const rec = abi.poll(1000000);
        switch (rec.code) {
          case POLL.fetch: {
            const bytes = files[rec.source - 1];
            const part = bytes.subarray(Number(rec.offset), Number(rec.offset + rec.len));
            abi.fixtureRange(rec, bytes.length);
            new Uint8Array(wasm.memory.buffer, session.ptr, part.length).set(part);
            check(!wasm.rg_ingest_bytes(abi.handle, rec.fetchId, session.ptr, part.length), "ingest");
            abi.fetchEnd(rec.fetchId, true);
            fetched += part.length;
            break;
          }
          case POLL.overviewBegin:
            check(auto && rec.query === q && !r.overview, "unexpected strategy switch");
            begins++;
            r.beginOverview(q, bounds, width, height, !rgb);
            break;
          case POLL.view:
          case POLL.gpuLayer:
            check((rec.code === POLL.gpuLayer) === raw, "wrong shader route");
            r.manifest(abi.view(rec.query));
            break;
          case POLL.nativeBandStrip:
          case POLL.strip: {
            const desc = rec.desc ?? [
              rec.query,
              rec.tileId,
              rec.ifd,
              rec.tx,
              rec.ty,
              rec.rowStart,
              rec.rowCount,
              rec.tileWidth,
              rec.tileHeight,
              rec.dtype,
              rec.poolId,
            ];
            const pixels = rec.desc
              ? new Uint32Array(wasm.memory.buffer, abi.fragmentPtr(rec.token), rec.len / 4)
              : abi.bandStrip(rec);
            // Force a frame mid-strip even if the engine emits a whole tile.
            if (progressive && batches < 2 && !partial && desc[6] > 1) {
              const half = [...desc];
              half[6] = Math.floor(desc[6] / 2);
              r.upload(half, pixels.subarray(0, half[6] * desc[7]));
              read();
              for (let i = 0; i < data.length; i++) {
                if (locked && locked[i] !== prior) check(data[i] === locked[i], "partial strip overwrote claim");
                else if (data[i] !== prior) {
                  check(data[i] !== background, "preview cleared base");
                  partial++;
                }
              }
              check(r.stripVisible(half, boundsRegion(bounds)) === (partial > 0), "raw strip paint timing");
            }
            r.upload(desc, pixels);
            uploaded += rec.len;
            abi.releaseFrag(rec.token);
            if (cancel) return;
            break;
          }
          case POLL.overviewBatchReady:
            check(!last && rec.query === q && rec.seq === ++batches, "batch order");
            ledgerDiff = Math.max(ledgerDiff, Math.abs(rec.gpuBytes - r.gpuBytes));
            check(rec.gpuBytes === r.gpuBytes, `ledger ${rec.gpuBytes} vs ${r.gpuBytes}`);
            for (const scene of r.pagedScenes) check(scene.index === --expected, "canonical scene order");
            check(
              rejected(() => abi.acknowledgeOverview(q, rec.seq + 1)),
              "accepted future ack",
            );
            if (progressive && batches <= 2) {
              check(!rec.last && partial > 0, "no live partial strip in batch " + batches);
              read(true);
              const live = data.slice();
              if (batches === 1) {
                // Zoom out from a narrower build across a world boundary. The live
                // scene spans both sides of its right edge, as does the old image.
                let left = width, right = 0;
                live.forEach((v, i) => {
                  if (v !== background) {
                    left = Math.min(left, i % width);
                    right = Math.max(right, i % width);
                  }
                });
                const edge = Math.floor((left + right) / 2);
                check(left < edge && edge < right, "preview must straddle edge");
                const original = r.overview.bounds;
                const [l, b, e, t] = bounds;
                r.overview.bounds = [l, b, l + (e - l) * edge / width, t];
                r.draw([l + WORLD, b, e + WORLD, t], width, height, false, true);
                gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(data.buffer));
                check(!gl.isEnabled(gl.SCISSOR_TEST), "preview leaked scissor");
                check(data.every((v, i) => i % width < edge || v === prior), "preview escaped build");
                check(data.some((v, i) => i % width < edge && v !== prior && v !== background), "missing clipped preview");
                r.overview.bounds = original;
              }
              read();
              let fresh = 0, conflicts = 0, retained = 0;
              for (let i = 0; i < data.length; i++) {
                if (locked && locked[i] !== prior) {
                  if (live[i] !== background && live[i] !== locked[i]) conflicts++;
                  check(data[i] === locked[i], "live batch overwrote claim");
                } else if (live[i] !== background) {
                  fresh++;
                  check(data[i] === live[i], "hidden live batch");
                } else {
                  retained++;
                  check(data[i] === prior, "lost prior publication");
                }
              }
              check(fresh > partial && retained && (!locked || conflicts), "missing progressive coverage or overlap");
              locked = data.slice();
              partial = 0;
            }
            if (progressive && batches === 2) {
              const direct = r.drawDirect;
              r.maxTaps = 1;
              let taps;
              r.drawDirect = function (...args) {
                if (gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING) === this.overview.image.fbo) taps = this.maxTaps;
                return direct.apply(this, args);
              };
              checkState(() => r.compositeOverview(q, rec.seq, rec.last));
              delete r.drawDirect;
              check(taps === 24 && r.maxTaps === 1, "permanent draw must isolate adaptive taps");
              r.maxTaps = 24;
            } else r.compositeOverview(q, rec.seq, rec.last);
            if (progressive && batches <= 2) {
              read();
              check(data.every((v, i) => v === locked[i]), "batch flickered on completion");
              if (batches === 2) {
                restyle();
                read();
                check(data.some((v, i) => v !== locked[i]), "completed batches did not restyle");
              }
            }
            if (rec.last) {
              const sample = r.publishOverview(q);
              if (grid && !r.discrete) check(grid.every((v, i) => v === sample.bytes[i]), "warm replay changed samples");
              grid ??= sample?.bytes;
            } else
              check(
                rejected(() => r.publishOverview(q)),
                "early publication",
              );
            abi.acknowledgeOverview(q, rec.seq);
            check(
              rejected(() => abi.acknowledgeOverview(q, rec.seq)),
              "accepted duplicate ack",
            );
            check(!r.bytes && abi.pagePoolStats().gpuBytes === r.gpuBytes, "release drift");
            firstBatchMs ??= performance.now() - start;
            last = rec.last;
            break;
          case POLL.done:
            check(!cancel, "no upload to cancel");
            return rec.stats;
          case POLL.idle:
          case POLL.yield:
          case POLL.cancel:
            break;
          default:
            throw Error("Unexpected poll " + rec.code + " " + rec.message);
        }
      }
      throw Error("No completion");
    }
    function zoomIn() {
      const [w, s, e, n] = items[0].bbox;
      const dx = (e - w) / 4, dy = (n - s) / 4;
      const camera = bboxTo3857([w + dx, s + dy, e - dx, n - dy]);
      const before = begins;
      q = submit(camera);
      pump();
      check(begins === before && !r.publishedOverview && r.pagedScenes.length === 1, "zoom must use native");
      check(abi.pagePoolStats().gpuBytes === r.gpuBytes, "native ledger drift");
    }
    if (auto) zoomIn();
    fetched = uploaded = 0;
    start = performance.now();
    q = submit();
    if (overview && !auto) r.beginOverview(q, bounds, width, height, !rgb);
    const stats = pump();
    const metrics = { uploaded, fetched, arena: stats.peakArenaBytes, firstBatchMs };
    if (overview) {
      check(last && expected === 0 && batches >= Math.ceil(count / (auto ? 16 : batch)), "premature completion");
      read();
      oracle.set(data);
      metrics.coldMs = performance.now() - start;
      const warm = performance.now();
      const progressive = count === 16;
      if (progressive) {
        restyle();
        read();
        styled = data.slice();
        // An incompatible scalar replacement must not restyle the retained winners.
        const before = r.gpuBytes;
        const replacement = lut.slice();
        replacement[3] = 0;
        r.style(0, 255, false, replacement, true);
        checkState(() => r.beginOverview(q, bounds, width, height));
        checkState(() => read());
        const frozen = r.publishedLut;
        check(frozen && data.every((v, i) => v === styled[i]), "scalar replacement changed retained pixels");
        r.cancelOverview();
        read();
        check(data.every((v, i) => v === styled[i]), "cancel changed retained style");
        check(r.gpuBytes === before + lut.byteLength && abi.pagePoolStats().gpuBytes === r.gpuBytes,
          "retained LUT ledger drift");
        r.style(50, 100, false, lut);
        r.createClaimTarget = () => null;
        checkState(() => check(rejected(() => r.beginOverview(q, bounds, width, height)),
          "replacement allocation should fail"));
        delete r.createClaimTarget;
        read();
        check(r.publishedLut === frozen && data.every((v, i) => v === styled[i]), "failed replay changed retained style");
        // An empty RGB replacement must neither reinterpret nor recolor the scalar base.
        r.layer("wide", "rgb", true);
        r.style(100, 4000, false, null);
        r.beginOverview(q, bounds, width, height);
        read();
        check(data.every((v, i) => v === styled[i]), "RGB stretch changed the scalar publication");
        r.cancelOverview();
        r.layer("wide", "utm", false);
        // Alpha byte zero is not a coverage mask. Check zero, outside,
        // and discrete rounding/range before replacing the base with magenta.
        r.style(0, 255, false, lut, true);
        r.restylePublishedOverview(); // Synthetic fixture below replaces the packed image too.
        gl.bindTexture(gl.TEXTURE_2D, r.publishedOverview.tex);
        const values = new Float32Array([0, 0, 1.6, 256]);
        new Uint32Array(values.buffer)[1] = 0xffffffff;
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 4, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(values.buffer));
        read();
        check(data[0] === 0xffb4ff00 && data[1] === background &&
          data[2] === 0xffb4fd02 && data[3] === background, "scalar sentinel or discrete lookup");
        initial();
        r.publishedOverview.scalar = false; // the magenta fixture is ordinary RGBA
        gl.bindTexture(gl.TEXTURE_2D, r.publishedOverview.tex);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE,
          new Uint8Array(data.fill(prior).buffer));
      }
      q = submit();
      if (!auto) r.beginOverview(q, bounds, width, height, !rgb);
      if (tight) check(!r.publishedOverview, "warm publication starved scratch");
      expected = count;
      last = false;
      batches = 0;
      pump(false, progressive);
      read();
      if (progressive) {
        check(data.every((v, i) => v === styled[i]), "mid-stream and published restyles differ");
        initial();
        r.restylePublishedOverview();
        read();
      }
      metrics.warmMs = performance.now() - warm;
      check(
        data.every((v, i) => v === oracle[i]),
        "warm replay changed pixels",
      );
      if (tight) {
        const peak = r.peakGpuBytes;
        check(peak <= cap, "32 MiB cap exceeded");
        r.dispose();
        session.dispose();
        check(r.gpuBytes === width * height * 8, "tight renderer leak");
        return { oracle, grid, peak, batches, ledgerDiff, ...metrics };
      }
      const settled = r.gpuBytes;
      // A preview must leave the published texture intact for cancellation.
      q = submit();
      const next = q;
      if (!auto) r.beginOverview(next, bounds, width, height, !rgb);
      pump(true);
      read();
      abi.supersedeActive();
      r.cancelOverview();
      read();
      check(data.every((v, i) => v === oracle[i]), "preview changed publication");
      check(abi.pagePoolStats().gpuBytes === r.gpuBytes, "supersession drift");
      q = submit();
      const replacement = q;
      if (!auto) r.beginOverview(replacement, bounds, width, height, !rgb);
      check(
        rejected(() => abi.acknowledgeOverview(next, 1)) && rejected(() => r.compositeOverview(next, 1)),
        "stale supersession",
      );
      pump(true);
      abi.cancelActive();
      r.cancelOverview();
      check(
        rejected(() => abi.acknowledgeOverview(next, 1)) && rejected(() => r.publishOverview(next)),
        "stale publication",
      );
      read();
      check(
        data.every((v, i) => v === oracle[i]) &&
          r.gpuBytes === settled &&
          abi.pagePoolStats().gpuBytes === settled,
        "cancel leak",
      );
    } else {
      if (!rgb) {
        // Synchronous reference readback, like the pixel oracle below. SwiftShader
        // can exceed the interactive worker's five-second sample deadline.
        const [w, h] = sampleSize(width, height);
        const target = r.createClaimTarget(w, h);
        check(target && r.drawsPaged, "native grid unavailable");
        gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
        drawGrid(r, bounds, w, h);
        grid = new Uint8Array(w * h * 4);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, grid);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        r.destroyClaimTarget(target);
        check(!gl.getError(), "native sample readback");
      }
      // Render one scene at a time with the original native pass. CPU owns
      // first-valid selection, completely independently of the batch stencil.
      const scenes = r.pagedScenes;
      check(scenes.length === count, "native scene count");
      for (const scene of [...scenes].sort((a, b) => b.index - a.index)) {
        r.pagedScenes = [scene];
        read();
        for (let i = 0; i < data.length; i++) if (oracle[i] === background) oracle[i] = data[i];
      }
      r.pagedScenes = scenes;
    }
    if (!raw) {
      restyle();
      read();
      styled = data.slice();
      check(styled.some((v, i) => v !== oracle[i]), "paged restyle control had no effect");
    }
    if (count === 16) {
      if (!overview) {
        restyle();
        read();
        styled = data.slice();
      }
      check(styled.some((v, i) => v !== oracle[i]), "restyle control had no effect");
      // Rebuild with holes in the continuous LUT. Transparent top scenes
      // must leave stencil open for the next visible scene, even across batches.
      const holes = lut.map((v, i) => i % 4 === 3 && (i >> 2) % 3 === 0 ? 0 : v);
      r.style(-1, 1, bilinear, holes);
      if (overview) {
        q = submit();
        r.beginOverview(q, bounds, width, height, true);
        expected = count;
        last = false;
        batches = 0;
        pump();
      }
      read();
      transparent = data.slice();
      check(transparent.some((v, i) => v !== background && v !== oracle[i]), "no lower scene exposed");
    }
    let discrete;
    if (count === 16) {
      // Real fractional categories from TIFF samples, with transparent indices
      // and overlapping donors in separate batches.
      r.style(0, 1, false, lut.map((v, i) => i % 4 === 3 && (i >> 2) % 5 === 0 ? 0 : v), true);
      q = abi.submit("nativeMosaic", { ...args, ir: formula("x/16") },
        { nearestFilter: true, overview, lutOpaque: false });
      if (overview) r.beginOverview(q, bounds, width, height);
      expected = count;
      last = false;
      batches = 0;
      pump();
      read();
      discrete = data.slice();
      check(new Set(discrete).size > 50 && discrete.includes(background), "discrete control lacks categories or holes");
    }
    if (auto) {
      check(begins === 4, "one overview begin per wide query");
      zoomIn();
    }
    const peak = r.peakGpuBytes;
    r.dispose();
    session.dispose();
    check(r.gpuBytes === width * height * 8, "renderer leak " + r.gpuBytes);
    return { oracle, grid, styled, transparent, discrete, peak, batches, ledgerDiff, ...metrics };
  }
  const results = [];
  for (const [count, batch, raw, rgb, height = 900] of [
    [170, 16, true, false, 1146],
    [16, 1, true, false],
    [64, 7, false, false],
    [64, 3, true, true],
    [170, 16, true, false],
    [256, 16, true, false],
    [1024, "auto", true, false],
  ]) {
    const native = await run(count, 0, raw, rgb, height);
    const { oracle, grid, styled, transparent, discrete, ...metrics } = await run(count, batch, raw, rgb, height);
    if (!raw) check(styled.every((v, i) => v === native.styled[i]), "paged restyle differs from direct");
    if (count === 16) {
      check(styled.every((v, i) => v === native.styled[i]), "filtered NDVI restyle differs from direct");
      check(discrete.every((v, i) => v === native.discrete[i]), "discrete accumulation differs from direct");
      check(transparent.every((v, i) => v === native.transparent[i]), "transparent LUT replay differs from direct");
    }
    if (!rgb)
      check(
        grid.length === native.grid.length && grid.every((v, i) => v === native.grid[i]),
        "sample grid differs " + count,
      );
    let uncovered = 0,
      different = 0;
    for (let i = 0; i < oracle.length; i++) {
      if (oracle[i] === background) uncovered++;
      if (oracle[i] !== native.oracle[i]) different++;
    }
    results.push({ count, batch, raw, rgb, height, uncovered, different, nativePeak: native.peak, ...metrics });
  }
  return { results };
}

test("WASM overview batches match independent WebGL2 scene contributions", { timeout: 360000 }, async (t) => {
  const box = await sandbox(t);
  if (!box) return t.skip("Set CHROME_BIN to run SwiftShader");
  const page = join(box.dir, "overview.html");
  await writeFile(
    page,
    `<script type="module">
    try { console.log("RG_OV " + JSON.stringify(await (${render})(${JSON.stringify(new URL("./", import.meta.url).href)}))); }
    catch(e) { console.log("RG_OV " + JSON.stringify({error:String(e.stack??e)})); }
  </script>`,
  );
  const result = await runInChrome(t, box.chrome, box.dir, page, "RG_OV");
  assert.ok(result && !result.error, result?.error ?? "Chrome exited early");
  for (const row of result.results) {
    t.diagnostic(JSON.stringify(row));
    assert.equal(row.uncovered, 0);
    assert.equal(row.different, 0);
    assert.equal(row.ledgerDiff, 0);
    assert.ok(row.peak < 100 * 2 ** 20);
  }
});

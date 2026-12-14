// Stack analytics readback (issue #93), before vs after, in headless Chrome.
//
//   node js/tests/bench_stack_readback.mjs [--rev HEAD] [--gpu] [--rounds 40] [--json]
//
// `--rev` (default HEAD) is exported with `git archive` next to the working tree; both copies of
// PagedView.readAnalytics run against the same R32UI page pool (one 256² page per scene, P = 256),
// interleaved round by round. Per scene count (1, 4, 8, 16) it reports:
//   readBytes   bytes readPixels wrote (RGBA_INTEGER: 16 B per texel, RED_INTEGER: 4 B)
//   allocBytes  Uint32Array bytes allocated per call, counted by a constructor proxy
//                (the returned band included; it is transferred to the worker so it must be fresh)
//   calls       readPixels calls per readAnalytics
//   p50 / p95   wall time of one readAnalytics call, ms (the synchronous stall in the frame)
//   diffs       words that differ between the two revisions (must be 0)
// Default backend: SwiftShader (CPU WebGL2). `--gpu` asks ANGLE for the platform GPU
// (Metal on macOS) — real driver readback, if the headless shell can reach the GPU.
import { execFileSync, spawn } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import { acquireChromeLock } from "./chrome_lock.mjs";

const { values: args } = parseArgs({ options: {
  rev: { type: "string", default: "HEAD" }, gpu: { type: "boolean", default: false },
  rounds: { type: "string", default: "40" }, json: { type: "boolean", default: false } } });

async function page(urls, rounds) {
  const versions = await Promise.all(urls.map(async (root) => ({
    pool: await import(root + "host/gl/page_pool.js"),
    view: await import(root + "host/gl/paged_view.js"),
    codec: await import(root + "host/gl/manifest_codec.js"),
  })));
  const canvas = Object.assign(document.createElement("canvas"), { width: 4, height: 4 });
  const gl = canvas.getContext("webgl2", { antialias: false, depth: false, stencil: false, powerPreference: "high-performance" });
  const dbg = gl.getExtension("WEBGL_debug_renderer_info");
  const renderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  // readPixels accounting, shared by both versions.
  const io = { bytes: 0, calls: 0 };
  const readPixels = gl.readPixels.bind(gl);
  gl.readPixels = (x, y, w, h, format, type, dst, off) => {
    io.calls++;
    io.bytes += w * h * 4 * (format === gl.RED_INTEGER ? 1 : 4);
    return off === undefined ? readPixels(x, y, w, h, format, type, dst) : readPixels(x, y, w, h, format, type, dst, off);
  };
  const Native = Uint32Array, alloc = { bytes: 0, count: 0 };
  const Counting = new Proxy(Native, { construct(target, a, nt) {
    const v = Reflect.construct(target, a, nt);
    alloc.bytes += v.byteLength;
    alloc.count++;
    return v;
  } });
  const P = 256, results = [];
  for (const n of [1, 4, 8, 16]) {
    let setupIndex = 0;
    const setups = versions.map(({ pool: { PagePool, poolGeometry }, view: { PagedView, RENDERER_STATE }, codec: { V4_POOL, V4_WIN } }) => {
      const pool = new PagePool(gl, () => {}, null, () => {});
      const g = poolGeometry([V4_POOL, 8, n, 0 | (4 << 16), 1]);
      pool.create(g);
      const scenes = Array.from({ length: n }, (_, t) => ({ group: t, levels: [{ ifd: 0, dims: [P, P], tile: [P, P], window: t }] }));
      pool.setScenes(scenes);
      for (let t = 0; t < n; t++) {
        pool.execute([V4_WIN, t, t, 0, 0]);
        pool.map(t, 0, 0, t, 0);
        const values = new Native(P * P);
        for (let i = 0; i < values.length; i++) values[i] = (Math.imul(i + 1, 0x9e3779b1) ^ (t * 0x85ebca6b)) >>> 0;
        pool.upload(0, 0, 0, 0, P, P, P, values, t);
      }
      // The third copy is the working tree held to the mandatory RGBA_INTEGER pair.
      if (setupIndex++ === 2) pool.readFormat = gl.RGBA_INTEGER;
      const self = { availability: RENDERER_STATE.INSTALLED, pool, stack: { op: 1 }, pagedScenes: scenes };
      return { pool, call: () => PagedView.prototype.readAnalytics.call(self, [0, 0, 0, 0], 0, P, P) };
    });
    // Warm up (and probe), and check bit-exactness between revisions.
    const outs = setups.map((s) => s.call());
    let diffs = 0;
    for (const o of outs.slice(1)) for (let i = 0; i < outs[0].length; i++) diffs += outs[0][i] !== o[i];
    const stats = setups.map(() => ({ ms: [], bytes: 0, calls: 0, alloc: 0, allocs: 0 }));
    for (let r = 0; r < rounds; r++) {
      for (let v = 0; v < setups.length; v++) {
        const k = (v + r) % setups.length;
        io.bytes = io.calls = alloc.bytes = alloc.count = 0;
        globalThis.Uint32Array = Counting;
        const t0 = performance.now();
        try { setups[k].call(); } finally { globalThis.Uint32Array = Native; }
        stats[k].ms.push(performance.now() - t0);
        Object.assign(stats[k], { bytes: io.bytes, calls: io.calls, alloc: alloc.bytes, allocs: alloc.count });
      }
    }
    const q = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
    results.push({ scenes: n, diffs, versions: stats.map((s, v) => ({ readBytes: s.bytes, calls: s.calls, allocBytes: s.alloc,
      allocs: s.allocs, p50: q(s.ms, 0.5), p95: q(s.ms, 0.95), format: setups[v].pool.readFormat === gl.RED_INTEGER ? "RED_INTEGER" : "RGBA_INTEGER",
      heldScratch: setups[v].pool.readScratch?.byteLength ?? 0 })) });
    for (const s of setups) s.pool.release();
  }
  return { renderer, error: gl.getError(), results };
}

const repo = fileURLToPath(new URL("../../", import.meta.url));
const dir = await mkdtemp(join(tmpdir(), "rg-bench93-"));
const release = await acquireChromeLock();
try {
  execFileSync("sh", ["-c", `git -C "${repo}" archive ${args.rev} js | tar -x -C "${dir}"`]);
  const here = new URL("../", import.meta.url).href;
  const urls = [pathToFileURL(join(dir, "js") + "/").href, here, here];
  const html = join(dir, "bench.html");
  await writeFile(html, `<script type="module">
    try { console.log("RG_BENCH93 " + JSON.stringify(await (${page})(${JSON.stringify(urls)}, ${Number(args.rounds)}))); }
    catch (e) { console.log("RG_BENCH93 " + JSON.stringify({ error: String(e.stack ?? e) })); }</script>`);
  const { glob } = await import("node:fs/promises");
  const { homedir } = await import("node:os");
  const shells = process.platform === "darwin" ? await Array.fromAsync(glob(join(homedir(),
    "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac-*/chrome-headless-shell"))) : [];
  const chrome = process.env.CHROME_BIN ?? shells.sort().reverse()[0] ?? "/usr/bin/chromium";
  const backend = args.gpu ? ["--use-angle=" + (process.platform === "darwin" ? "metal" : "default"), "--enable-gpu", "--ignore-gpu-blocklist"]
    : ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"];
  const processFlags = process.platform === "darwin" ? ["--no-zygote", "--single-process", "--in-process-gpu"] : [];
  const browser = spawn(chrome, ["--headless", "--no-sandbox", ...processFlags, "--use-gl=angle", ...backend,
    "--allow-file-access-from-files", "--enable-logging=stderr", "--user-data-dir=" + join(dir, "profile"),
    pathToFileURL(html).href], { stdio: ["ignore", "ignore", "pipe"] });
  let out = null;
  for await (const line of createInterface({ input: browser.stderr })) {
    const m = line.match(/RG_BENCH93 (\{.*\})", source:/);
    if (m) { out = JSON.parse(m[1]); break; }
  }
  browser.kill();
  if (!out || out.error) throw Error(out?.error ?? "Chrome exited without a result");
  if (args.json) console.log(JSON.stringify(out, null, 2));
  else {
    console.log(`renderer: ${out.renderer}  (${args.rev} vs working tree, ${args.rounds} rounds, P = 256, 256x256 band per scene)`);
    console.log("scenes | rev  | format       | readPixels | read bytes | alloc bytes (count) | held scratch | p50 ms | p95 ms | diffs");
    for (const r of out.results) for (const [i, v] of r.versions.entries()) {
      console.log([String(r.scenes).padStart(6), ["base", "new ", "new*"][i], v.format.padEnd(12), String(v.calls).padStart(10),
        String(v.readBytes).padStart(10), `${v.allocBytes} (${v.allocs})`.padStart(19), String(v.heldScratch).padStart(12),
        v.p50.toFixed(2).padStart(6), v.p95.toFixed(2).padStart(6), String(r.diffs).padStart(5)].join(" | "));
    }
    console.log("new* = working tree forced onto the RGBA_INTEGER fallback (drivers that offer no RED_INTEGER read)");
    if (out.error) console.log("GL error " + out.error);
  }
} finally {
  await release();
  await rm(dir, { recursive: true, force: true, maxRetries: 4 });
}

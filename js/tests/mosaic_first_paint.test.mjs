// First-paint gate for native mosaics with viewport analytics (Track 15, pillar 1).
// Runs the release-WASM benchmark scenarios and checks that
//  * the rg_poll that publishes NativeView stays within the frame budget, and
//  * analytics converge to the exact histogram of the brute-force engine.
// Uses dist/wasm (scripts/build-pages.sh) or the cargo release artifact.
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { GOLDEN, SCENARIOS, loadEngine, runOnce } from "./bench_mosaic_first_paint.mjs";
import { acquireChromeLock } from "./chrome_lock.mjs";

const candidates = ["../../dist/wasm/rg_wasm.wasm", "../../target/wasm32-unknown-unknown/release/rg_wasm.wasm"]
  .map((p) => fileURLToPath(new URL(p, import.meta.url)));
const wasmPath = candidates.find(existsSync);
const median = (v) => v.toSorted((a, b) => a - b)[v.length >> 1];
// Every single rg_poll during planning (metadata, scene fits, NativeView,
// masks, schedule) must stay under the brief's 10 ms frame gate locally, up to 32
// overlapping scenes (allow headroom on shared 2-vCPU CI runners running parallel
// test files); the NativeView poll itself must meet the audit gates locally.
const POLL_BUDGET_MS = process.env.CI ? 35 : 10;
const VIEW_POLL_MS = process.env.CI ? { audit4: 35, audit2: 18 } : { audit4: 10, audit2: 5 };

test("every mosaic planning poll fits a frame, up to 32 scenes, and analytics stay exact", { skip: !wasmPath && "release WASM not built" }, async (t) => {
  // Wall-clock gates: never time polls while a SwiftShader test rasterises on the CPU.
  const release = await acquireChromeLock();
  t.after(release);
  const wasm = await loadEngine(wasmPath);
  for (const name of Object.keys(SCENARIOS)) {
    await t.test(name, () => {
      const full = runOnce(wasm, name);
      assert.equal(full.valid, GOLDEN[name].valid, "sketch valid count");
      assert.deepEqual(full.histogram, GOLDEN[name].histogram, "32-bin histogram");
      const runs = Array.from({ length: 5 }, () => runOnce(wasm, name, { complete: false }));
      const worst = median(runs.map((r) => r.planMax));
      const paint = median(runs.map((r) => r.total));
      const view = median(runs.map((r) => r.view));
      t.diagnostic(`${name}: slowest planning poll ${worst.toFixed(2)} ms over ${runs[0].planPolls} polls; ` +
        `submit->NativeView ${paint.toFixed(2)} ms`);
      assert.ok(worst < POLL_BUDGET_MS, `${name}: a planning poll took ${worst.toFixed(2)} ms`);
      if (VIEW_POLL_MS[name]) {
        assert.ok(view < VIEW_POLL_MS[name], `${name}: NativeView poll ${view.toFixed(2)} ms`);
      }
    });
  }
});

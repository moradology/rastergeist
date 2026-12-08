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

const candidates = ["../../dist/wasm/rg_wasm.wasm", "../../target/wasm32-unknown-unknown/release/rg_wasm.wasm"]
  .map((p) => fileURLToPath(new URL(p, import.meta.url)));
const wasmPath = candidates.find(existsSync);
const median = (v) => v.toSorted((a, b) => a - b)[v.length >> 1];
// Audit gates from the brief; stress scenarios (4-5 ms layout alone) get a loose ceiling.
const BUDGET_MS = { audit4: 10, audit2: 5, heavy4: 30, narrow2: 20 };

test("mosaic NativeView is published within budget and analytics stay exact", { skip: !wasmPath && "release WASM not built" }, async (t) => {
  const wasm = await loadEngine(wasmPath);
  for (const name of Object.keys(SCENARIOS)) {
    await t.test(name, () => {
      const full = runOnce(wasm, name);
      assert.equal(full.valid, GOLDEN[name].valid, "sketch valid count");
      assert.deepEqual(full.histogram, GOLDEN[name].histogram, "32-bin histogram");
      // The manifest poll is geometry only; the following poll builds the masks.
      assert.ok(Number.isFinite(full.plan));
      const views = Array.from({ length: 7 }, () => runOnce(wasm, name, { complete: false }).view);
      const ms = median(views);
      t.diagnostic(`${name}: NativeView poll median ${ms.toFixed(2)} ms (min ${Math.min(...views).toFixed(2)})`);
      assert.ok(ms < BUDGET_MS[name], `${name} NativeView poll ${ms.toFixed(2)} ms >= ${BUDGET_MS[name]} ms`);
    });
  }
});

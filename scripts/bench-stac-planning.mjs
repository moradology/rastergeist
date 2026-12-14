// Run with node scripts/bench-stac-planning.mjs. No network, rendering or STAC ingestion in the timed region.
import { LazyStacCatalog, bboxTo3857 } from "../js/stac/mosaic.js";
import { wideFixture } from "../js/tests/stac_wide_fixture.mjs";
import assert from "node:assert/strict";

for (const count of [64, 170, 256]) {
  const { items, bbox, options } = wideFixture(count);
  const catalog = new LazyStacCatalog();
  catalog.addItems(items);
  const bounds = bboxTo3857(bbox);
  const plan = () => catalog.buildVisibleMosaic(bounds, options);
  for (let i = 0; i < 50; i++) assert.equal(plan().scenes.length, count);
  const times = Array.from({ length: 501 }, () => {
    const start = performance.now();
    const built = plan();
    const ms = performance.now() - start;
    assert.equal(built.scenes.length, count);
    assert.equal(built.footprintCoverage, 1);
    return ms;
  }).sort((a, b) => a - b);
  console.log(`${count} scenes: median ${times[250].toFixed(4)} ms, p95 ${times[475].toFixed(4)} ms`);
}

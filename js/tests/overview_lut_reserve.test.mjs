// A replacement overview reserves a palette texture for the overview still on screen. Losing the
// optional sample grid must not give that reservation back (a later palette edit draws through it),
// and the loss is still reported.
import assert from "node:assert/strict";
import test from "node:test";
import { NativeRenderer, createTexture } from "../host/gl_native.js";
import { MockWebGL2 } from "./maplibre_harness.mjs";

function replaceWithFailedSample() {
  const gl = new MockWebGL2();
  const renderer = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), { pagedNative: true });
  renderer.byteCap = 64 << 20;
  const lutBytes = new Uint8Array(1024).fill(255);
  renderer.publishedOverview = { style: { lutBytes }, bytes: 0 };
  const { createClaimTarget } = renderer;
  let targets = 0;
  renderer.createClaimTarget = function (...args) {
    const target = createClaimTarget.apply(this, args);
    if (++targets === 2) gl.getError = () => { delete gl.getError; return gl.OUT_OF_MEMORY; };
    return target;
  };
  renderer.allocateOverview(1, [0, 0, 1, 1], 8, 8, true);
  assert.equal(targets, 2);
  assert.match(renderer.overview.sampleError?.message ?? "", /Overview sample failed/);
  assert.equal(renderer.overview.sample, null);
  return { renderer, lutBytes };
}

test("a failed overview sample keeps the published palette reservation", () => {
  const { renderer, lutBytes } = replaceWithFailedSample();
  assert.ok(renderer.publishedLut, "the reservation survives the lost sample");
  // At a full budget the published overview can still switch to its own palette.
  renderer.byteCap = renderer.gpuBytes;
  assert.equal(renderer.overviewLut({ lutBytes }), renderer.publishedLut);
  renderer.cancelOverview();
  assert.ok(renderer.publishedLut, "a palette in use outlives the cancelled build");
});

test("cancelling the build releases a palette reservation that was never used", () => {
  const { renderer } = replaceWithFailedSample();
  renderer.cancelOverview();
  assert.equal(renderer.publishedLut, null);
});

test("a sample lost during allocation is reported once when the overview publishes", () => {
  for (const cancelled of [false, true]) {
    const { renderer } = replaceWithFailedSample();
    renderer.style(0, 255, false, new Uint8Array(1024));
    renderer.overview.complete = true;
    renderer.overview.sampleCancelled = cancelled;
    const errors = [];
    assert.equal(renderer.publishOverview(1, (error) => errors.push(error.message)), null);
    assert.deepEqual(errors, cancelled ? [] : ["Overview sample failed"]);
  }
});

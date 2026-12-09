// Worker host: test-only messages, enabled by `init` with `testHooks: true`
// (readPixels framebuffer readback, testContextLoss).

// Install the test hooks on the worker runtime `rt`.
export function createTestHooks(rt) {
  rt.testHooks = false;
  // Test-only messages (`init` with `testHooks: true`). Returns whether `msg` was handled.
  function handleTestHook(msg) {
    if (msg.type === "testContextLoss" && rt.gl) {
      const loss = rt.gl.getExtension("WEBGL_lose_context");
      rt.canvas.addEventListener("webglcontextlost", () => {
        const epoch = rt.generation;
        setTimeout(() => { if (rt.contextState !== "active" && epoch === rt.generation) loss.restoreContext(); }, 10);
      }, {once:true});
      loss.loseContext();
      return true;
    }
    // Mid-install the draw list may reference evicted tiles and the plan's floor
    // is not yet promoted; frames are paused then, and so is readback.
    if (msg.type === "readPixels" && (rt.hidden || rt.contextState !== "active" || !rt.nativeMode || !rt.native || rt.native.installing)) {
      self.postMessage({ type: "pixelsUnavailable", reason: "Native framebuffer unavailable" });
      return true;
    }
    if (msg.type === "readPixels" && rt.nativeMode && rt.native && !rt.hidden && rt.contextState === "active") {
      rt.sizeNative();
      // A coarse preview below the floor is not painted for inspection.
      const painted = !rt.frameCleared && rt.meetsFloor();
      const preview = !rt.frameCleared && rt.paintMode() === "coarse";
      if (rt.frameCleared) rt.drawFrame(rt.generation, performance.now());
      else rt.drawNative(true);
      // The next frame republishes labels if this readback crossed the floor.
      if (painted !== rt.labelsPainted) rt.requestDraw();
      rt.lastPainted = painted;
      const pixels = new Uint8Array(rt.canvas.width * rt.canvas.height * 4);
      rt.gl.readPixels(0, 0, rt.canvas.width, rt.canvas.height, rt.gl.RGBA, rt.gl.UNSIGNED_BYTE, pixels);
      self.postMessage({
        type: "pixels",
        glError: rt.gl.getError(),
        pixels,
        width: rt.canvas.width,
        height: rt.canvas.height,
        bounds: rt.curBounds,
        painted,
        preview,
        needsDrawFloor: rt.displayedPlan ? rt.displayedPlan.needsDrawFloor : null,
        coarsePreview: rt.displayedPlan ? rt.displayedPlan.coarsePreview : null,
        coarseDropped: rt.native.coarseDroppedViews.has(rt.native.viewSerial),
        counters: rt.liveCounters(), totals: rt.totals,
        activeControllers: rt.activeControllers.size,
        tiles: rt.native.visible.filter(Boolean).map((t) => ({ key: t.key, rows: t.readyRows, level: t.level })),
      }, [pixels.buffer]);
      return true;
    }
    return false;
  }

  Object.assign(rt, { handleTestHook });
}

// Forward ordered Manifest v4 commands, strips and styles to the MapLibre context.
import { PAN_TELEMETRY_IDLE, RENDERER_BYTES } from "./gl_native.js";
import { V4_FLAG_MOSAIC, V4_FLAG_ROW_STREAMING, V4_FLAG_STACK, manifestVersion } from "./gl/manifest_codec.js";

const copy = (view) => view.slice();

// Forwards renderer calls to `sink.op(op, transfer, bytes)`. It implements the
// subset of NativeRenderer the worker drives; every query on resident tiles is the host's.
export class RelayForwarder {
  constructor(sink) {
    this.sink = sink;
    this.cpuBytes = 0;
    this.claimBytes = 0;
    this.plannedClaimBytes = 0;
    this.streaming = false;
    this.installing = false;
    this.rowStreaming = false;
    this.cells = undefined;
    this.panCacheBytes = 0;
    this.frame = { labels: [], flashing: false, draws: 0, instances: 0, scenesDrawn: 0 };
  }

  panTelemetry() { return { ...PAN_TELEMETRY_IDLE }; }
  releasePan() {}
  resetPanStats() {}
  reservePan() {}

  /** GPU bytes the host renderer holds outside tiles: its colour ramp and world-copy origins (the drawable is MapLibre's). */
  fixedGpuBytes() { return RENDERER_BYTES + (this.rawFixedBytes ?? 0) + (this.claimBytes ?? 0) + (this.viewportBytes ?? 0); }

  setScenes(keys) {
    if (this.sink.suspended) return;
    this.sink.op({ op: "scenes", keys });
  }

  layer(sources, expr, isRgba = false) {
    if (this.sink.suspended) return;
    this.sink.op({ op: "layer", sources, expr, rgba: Boolean(isRgba) });
  }

  style(min, max, bilinear, lut, discrete = false) {
    this.bilinear = Boolean(bilinear);
    if (this.sink.suspended) return;
    const table = lut ? copy(lut) : null;
    this.sink.op({ op: "style", min, max, bilinear: Boolean(bilinear), discrete: Boolean(discrete), lut: table },
      table ? [table.buffer] : [], table ? table.byteLength : 0);
  }

  *manifestSteps(bytes) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (manifestVersion(bytes) !== 4) throw Error("Unsupported native manifest");
    const flags = dv.getUint32(8, true);
    this.rowStreaming = Boolean(flags & V4_FLAG_ROW_STREAMING);
    this.viewportBytes = 0;
    this.streaming = true;
    const blob = copy(bytes);
    const needsClaim = Boolean(flags & V4_FLAG_MOSAIC) && !(flags & V4_FLAG_STACK) && dv.getUint32(16, true) >= 2;
    this.sink.op({ op: "manifest", bytes: blob, query: this.rawQuery }, [blob.buffer], blob.byteLength);
    this.claimBytes = needsClaim ? this.plannedClaimBytes : 0;
  }

  // `query` is the engine query the composite belongs to: the host credits a patch to the plan
  // that emitted it, never to the plan that happens to be current when it arrives.
  beginViewportComposite(bounds,width,height,query) {
    this.viewportBytes = width*height*4;
    this.sink.op({op:"viewportComposite",bounds,width,height,query});
  }

  uploadCompositePatch(rect,words,query) {
    const values = copy(words);
    this.sink.op({op:"compositePatch",rect,values,query},[values.buffer],values.byteLength);
  }

  upload(desc, values) {
    const pixels = copy(values);
    this.sink.op({ op: "strip", desc: Array.from(desc), values: pixels }, [pixels.buffer], pixels.byteLength);
    return true;
  }

  commit() { this.streaming = false; }

  clear() {
    this.viewportBytes = 0;
    this.claimBytes = 0;
    if (!this.sink.suspended) this.sink.op({ op: "clear" });
  }

  // The host renderer answers value lookups from the tiles it holds.
  lookup() { return null; }

  // A replacement engine restarts its manifest sequence.
  resetSequence() {
    if (!this.sink.suspended) this.sink.op({ op: "resetSequence" });
  }

  dispose() {}

  // Nothing to draw here; the main thread renders. Keep the frame contract.
  draw() { return this.frame; }
}

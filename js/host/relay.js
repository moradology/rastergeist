// Worker-side relay for hosts that own the WebGL2 context on the main thread
// (the MapLibre custom layer). The worker keeps planning, fetching and decoding
// exactly as in standalone native mode, but holds no tile cache: Rust's residency
// ledger decides every evict/alloc/commit, and this forwarder passes the engine's
// Manifest v3 command stream (and the strips and style that go with it) to the host
// as ordered ops. The host executes them with the same NativeRenderer code that runs
// standalone, so there is nothing here to mirror, budget or fingerprint.
//
// Ordering is carried by the monotonic sequence number inside each manifest. A paged
// engine's single views arrive as Manifest v4 (the page-pool command stream) and are
// forwarded the same way: the pool and its page table live in the host's context.

import { PAN_TELEMETRY_IDLE, RENDERER_BYTES } from "./gl_native.js";
import { V3_COMMAND_WORDS, V3_HEADER_WORDS, V4_FLAG_ROW_STREAMING, manifestVersion } from "./gl/manifest_codec.js";

const copy = (view) => view.slice();

// Forwards renderer calls to `sink.op(op, transfer, bytes)`. It implements the
// subset of NativeRenderer the worker drives; every query on resident tiles is the host's.
export class RelayForwarder {
  constructor(sink) {
    this.sink = sink;
    this.tiles = new Map();   // never populated: the host holds the tiles
    this.visible = [];
    this.cpuBytes = 0;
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
  fixedGpuBytes() { return RENDERER_BYTES; }

  // Mosaics are not relayed: the host renderer is single-view.
  setScenes() {}

  layer(sources, expr, isRgba = false) {
    this.sink.op({ op: "layer", sources, expr, rgba: Boolean(isRgba) });
  }

  style(min, max, bilinear, lut, discrete = false) {
    this.bilinear = Boolean(bilinear);
    const table = lut ? copy(lut) : null;
    this.sink.op({ op: "style", min, max, bilinear: Boolean(bilinear), discrete: Boolean(discrete), lut: table },
      table ? [table.buffer] : [], table ? table.byteLength : 0);
  }

  *manifestSteps(bytes) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (manifestVersion(bytes) === 4) {
      // Manifest v4 header: [magic, seq, flags, ...]; the scene (and its mesh cells) is the host's.
      this.cells = undefined;
      this.rowStreaming = Boolean(dv.getUint32(8, true) & V4_FLAG_ROW_STREAMING);
    } else {
      const geometry = 4 * (V3_HEADER_WORDS + V3_COMMAND_WORDS * dv.getUint32(8, true));
      // Single-view geometry header: [count, cells, _, rowStreaming, ifd, ...].
      this.cells = dv.getUint32(geometry + 4, true);
      this.rowStreaming = !!dv.getUint32(geometry + 12, true);
    }
    this.streaming = true;
    const blob = copy(bytes);
    this.sink.op({ op: "manifest", bytes: blob }, [blob.buffer], blob.byteLength);
  }

  upload(desc, values) {
    const pixels = copy(values);
    this.sink.op({ op: "strip", desc: Array.from(desc), values: pixels }, [pixels.buffer], pixels.byteLength);
    return true;
  }

  commit() { this.streaming = false; }

  clear() { this.sink.op({ op: "clear" }); }

  // The host renderer answers value lookups from the tiles it holds.
  lookup() { return null; }

  // A replacement engine restarts its Manifest v3 sequence.
  resetSequence() { this.sink.op({ op: "resetSequence" }); }

  dispose() {}

  // Nothing to draw here; the main thread renders. Keep the frame contract.
  draw() { return this.frame; }
}

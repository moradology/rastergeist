// Worker-side relay for hosts that own the WebGL2 context on the main thread
// (the MapLibre custom layer). The worker keeps planning, fetching and decoding
// exactly as in standalone native mode, but its NativeRenderer runs against an
// inert GL. That mirror keeps the authoritative tile-cache bookkeeping (budget
// decisions, residency, `have()` lists, value lookups) and forwards every cache
// mutation as an ordered op. The main thread replays the same ops through the
// same NativeRenderer code on the shared context, so both caches stay identical.
//
// The base class is injected so the worker and the mirror share one module
// instance of gl_native.js (the Pages build versions the worker's import).

// Inert WebGL2 stand-in: constants resolve to their names, object factories return
// fresh tokens and every state call is a no-op. No pixels are ever stored.
export function headlessGL() {
  const target = {
    canvas: { width: 1, height: 1 },
    NO_ERROR: 0,
    getError: () => 0,
    isContextLost: () => false,
    getParameter: () => null,
    getExtension: () => null,
    getShaderParameter: () => true,
    getProgramParameter: (_, pname) => (pname === "ACTIVE_UNIFORMS" ? 0 : true),
    getShaderInfoLog: () => "",
    getProgramInfoLog: () => "",
  };
  return new Proxy(target, {
    get(gl, key) {
      if (key in gl) return gl[key];
      if (typeof key !== "string") return undefined;
      if (/^[A-Z0-9_]+$/.test(key)) return key;
      if (key.startsWith("create")) return () => ({ headless: key.slice(6) });
      return () => {};
    },
  });
}

const copy = (view) => view.slice();

// Returns a NativeRenderer subclass whose cache mutations are forwarded to `sink.op(op, transfer, bytes)`.
export function relayRendererClass(NativeRenderer) {
  return class RelayRenderer extends NativeRenderer {
    constructor(gl, createTexture, caps, ledger, sink) {
      super(gl, createTexture, caps, ledger, { programs: false });
      this.sink = sink;
    }

    // Fingerprint of the cache after a mutation, checked by the replaying host.
    check() {
      return { tiles: this.tiles.size, bytes: this.bytes, gpuBytes: this.gpuBytes, ifd: this.ifd ?? null };
    }

    layer(sources, expr, isRgba = false) {
      super.layer(sources, expr, isRgba);
      this.sink.op({ op: "layer", sources, expr, rgba: Boolean(isRgba) });
    }

    style(min, max, bilinear, lut, discrete = false) {
      super.style(min, max, bilinear, lut, discrete);
      const table = lut ? copy(lut) : null;
      this.sink.op({ op: "style", min, max, bilinear: Boolean(bilinear), discrete: Boolean(discrete), lut: table },
        table ? [table.buffer] : [], table ? table.byteLength : 0);
    }

    *manifestSteps(bytes, fitFramebuffer) {
      const before = this.lastSeq;
      yield* super.manifestSteps(bytes, fitFramebuffer);
      const blob = copy(bytes);
      // Only a v3 manifest advances the sequence; a v2 fallback carries none.
      const seq = this.lastSeq !== before ? this.lastSeq : undefined;
      this.sink.op({ op: "manifest", bytes: blob, byteCap: this.byteCap, seq, check: this.check() },
        [blob.buffer], blob.byteLength);
    }

    upload(desc, values) {
      if (!super.upload(desc, values)) return false;
      const pixels = copy(values);
      this.sink.op({ op: "strip", desc: Array.from(desc), values: pixels }, [pixels.buffer], pixels.byteLength);
      return true;
    }

    trim(bounds) {
      super.trim(bounds);
      this.sink.op({ op: "trim", bounds: bounds ? Array.from(bounds) : null });
    }

    clear() {
      super.clear();
      this.sink.op({ op: "clear" });
    }

    // A replacement engine restarts its Manifest v3 sequence.
    resetSequence() {
      super.resetSequence();
      this.sink.op({ op: "resetSequence" });
    }

    // Nothing to draw here; the main thread renders. Keep the frame contract.
    draw() {
      this.frame.flashing = false;
      return this.frame;
    }
  };
}

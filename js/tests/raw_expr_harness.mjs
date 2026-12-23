// Browser harness: drive the shipped WASM session from GeoTIFF bytes. Both
// ports receive identical native camera submissions and actual range responses.
import { Abi, POLL } from "../host/abi.js";
import { compileFormula } from "../host/expr.js";

export const bounds = [0, 0, 128, 128];
export class NativeSession {
  constructor(wasm, files, raw) {
    this.wasm = wasm;
    this.files = files;
    this.abi = new Abi(wasm, wasm.rg_engine_new(1 << 24, 16));
    this.sources = files.map((_, i) => this.abi.resolveSource("https://fixture.test/" + i));
    this.ptr = wasm.rg_alloc(Math.max(...files.map(f => f.length)));
    this.abi.setGpuExpr(raw);
    this.abi.setPagedNative(true, 32);
    this.fetches = 0;
  }

  async run(formulas, slots, renderer, options = {}) {
    const { abi, wasm } = this,
      env = { x: 0, y: 1, z: 2 };
    const rgb = Array.isArray(formulas);
    const ir = rgb ? formulas.map(f => compileFormula(f, env)) : compileFormula(formulas, env);
    const bindings = slots.flatMap((i, k) => [this.sources[i], options.bands?.[k] ?? 0]);
    const args = {
      bounds,
      width: 128,
      height: 128,
      ir,
      bindings,
      vmin: 0,
      vmax: 255,
      gamma: options.gamma ?? 1,
    };
    const mosaic = options.counts;
    if (mosaic) Object.assign(args, { counts: mosaic, nScenes: mosaic.length });
    const kind = mosaic ? "nativeMosaicRgb" : rgb ? "nativeCameraRgb" : "nativeCamera";
    const q = abi.submit(kind, args, { nearestFilter: true, ...options });
    if (renderer) {
      renderer.layer(mosaic ? "mosaic" : slots.join(","), String(formulas), rgb);
      renderer.setScenes(mosaic ? mosaic.map((_, i) => String(i)) : null);
      renderer.evalLane = (samples, scene) => abi.evalLane(q, mosaic ? [scene.index, ...samples] : samples);
    }
    const words = new Uint32Array(128 * 128);
    for (let i = 0; i < 10000; i++) {
      const r = abi.poll(1000000);
      if (r.code === POLL.fetch) {
        const file = this.files[this.sources.indexOf(r.source)];
        const blob = new Blob([file.subarray(Number(r.offset), Number(r.offset + r.len))]);
        const url = URL.createObjectURL(blob);
        this.fetches++;
        let bytes;
        try {
          bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
        } finally {
          URL.revokeObjectURL(url);
        }
        abi.fixtureRange(r, file.length);
        new Uint8Array(wasm.memory.buffer, this.ptr, bytes.length).set(bytes);
        if (wasm.rg_ingest_bytes(abi.handle, r.fetchId, this.ptr, bytes.length) !== 0)
          throw Error("ingest");
        abi.fetchEnd(r.fetchId, true);
      } else if (r.code === POLL.gpuLayer || r.code === POLL.view) {
        const blob = abi.view(q);
        renderer?.manifest(blob);
      } else if (r.code === POLL.nativeBandStrip) {
        try {
          renderer.upload(
            [
              q,
              r.tileId,
              r.ifd,
              r.tx,
              r.ty,
              r.rowStart,
              r.rowCount,
              r.tileWidth,
              r.tileHeight,
              r.dtype,
              r.poolId,
            ],
            abi.bandStrip(r)
          );
        } finally {
          abi.releaseFrag(r.token);
        }
      } else if (r.code === POLL.strip) {
        const [, , , tx, ty, start, count, w, h, format] = r.desc;
        try {
          const p = abi.fragmentPtr(r.token);
          const pixels =
            format === 0
              ? new Uint8Array(wasm.memory.buffer, p, r.len)
              : new Uint32Array(wasm.memory.buffer, p, r.len / 4);
          if (renderer) renderer.upload(r.desc, pixels);
          if (!renderer || options.collectWords)
            for (let j = 0; j < count; j++)
              words.set(pixels.subarray(j * w, (j + 1) * w), (ty * h + start + j) * 128 + tx * w);
        } finally {
          abi.releaseFrag(r.token);
        }
      } else if (r.code === POLL.done) return words;
      else if (r.code !== POLL.yield)
        throw Error(
          "Unexpected poll " + JSON.stringify(r, (_, v) => (typeof v === "bigint" ? String(v) : v))
        );
    }
    throw Error("Incomplete session");
  }

  dispose() {
    const a = this.abi,
      w = this.wasm;
    w.rg_free(this.ptr, Math.max(...this.files.map(f => f.length)));
    w.rg_free(a.inPtr, a.inCap);
    w.rg_free(a.outPtr, a.outCap);
    w.rg_engine_free(a.handle);
  }
}

// Manifest v3 (Rust-decided evict/alloc/commit) on the direct renderer and the MapLibre relay.
// Run: node --test js/tests/manifest_v3.test.mjs
import assert from "node:assert/strict";
import test, { describe } from "node:test";

import { ManifestSequenceError, NativeRenderer } from "../host/gl_native.js";
import { SharedTileRenderer } from "../maplibre/internals.js";
import { MockWebGL2, buildManifest, encodeR32ui, relayMirror, stripDesc } from "./maplibre_harness.mjs";

const COMMIT = 1, EVICT = 2, SKIP = 3, ALLOC = 4;
const MAGIC = 0x52474d33;
const CAPS = { maxTextureSize: 8192, gpuBudgetBytes: 1 << 26, tested: true, reason: null };

/** rg_exec::manifest_v3 wire: [magic, seq, n, n x [op, a, b, c, d], ...v2 blob]. */
function v3(seq, commands, blob) {
  const head = new Uint32Array([MAGIC, seq, commands.length, ...commands.flat()]);
  const out = new Uint8Array(head.byteLength + blob.byteLength);
  out.set(new Uint8Array(head.buffer), 0);
  out.set(blob, head.byteLength);
  return out;
}

const tile = (id, tx, extra = {}) => ({
  id, ifd: 0, tx, ty: 0, w: 64, h: 64, origin: [tx * 640, 0], extent: [0, -640, 640, 0], ...extra,
});
const alloc = (id, group = 0) => [ALLOC, id, group, 0, 0];
const evict = (tx, group = 0) => [EVICT, group, 0, tx, 0];
const commit = (tx, group = 0) => [COMMIT, group, 0, tx, 0];

function stream(r, t) {
  const values = new Uint32Array(t.w * t.h).fill(encodeR32ui(1));
  r.upload(stripDesc(t, 0, t.h), values);
}

const direct = () => {
  const mirror = relayMirror(CAPS);
  mirror.layer("src", "b0", false);
  mirror.style(0, 1, false, new Uint8Array(1024), false);
  return mirror;
};
const resident = (r) => [...r.tiles.values()].map((t) => t.tx).sort();

describe("direct executor", () => {
  test("executes alloc/evict/commit verbatim, with no eviction search of its own", () => {
    const r = direct();
    const [a, b, c] = [tile(0, 0), tile(1, 1), tile(0, 2)];
    r.manifest(v3(1, [alloc(0), alloc(1)], buildManifest([a, b])));
    assert.deepEqual(resident(r), [0, 1]);
    stream(r, a); stream(r, b);
    // A byte cap that would make the v2 path throw is irrelevant: Rust already decided.
    r.byteCap = 1;
    r.manifest(v3(2, [commit(0), commit(1), evict(1), alloc(0)], buildManifest([c])));
    assert.deepEqual(resident(r), [0, 2], "only the named tile is evicted");
    assert.deepEqual(r.have(), [0, 0, 0], "commit acknowledged tile 0; tile 2 has no rows yet");
    assert.deepEqual(r.v3, { manifests: 2, commands: 6, divergences: 0 });
    assert.equal(r.lastSeq, 2);
    // The budget accounting stays exact after executing evictions.
    assert.equal(r.gpuBytes - r.fixedGpuBytes(), r.bytes + r.sharedBytes);
  });

  test("a skipped underlay is never installed", () => {
    const r = direct();
    const under = tile(0, 0, { underlay: true }), fine = tile(1, 1);
    r.manifest(v3(1, [[SKIP, 0, 0, 0, 0], alloc(1)], buildManifest([under, fine])));
    assert.deepEqual(resident(r), [1]);
    assert.equal(r.visible[0], null);
  });

  test("a resized tile is evicted then allocated again", () => {
    const r = direct();
    r.manifest(v3(1, [alloc(0)], buildManifest([tile(0, 0)])));
    const small = tile(0, 0, { w: 32, h: 32 });
    r.manifest(v3(2, [evict(0), alloc(0)], buildManifest([small])));
    assert.equal(r.tiles.get("0/0/0").w, 32);
    assert.equal(r.v3.divergences, 0);
  });

  test("sequence numbers must strictly increase and a rejected manifest changes nothing", () => {
    const r = direct();
    r.manifest(v3(5, [alloc(0)], buildManifest([tile(0, 0)])));
    const before = { tiles: r.tiles.size, bytes: r.bytes, seq: r.lastSeq };
    for (const seq of [5, 4, 1]) {
      assert.throws(() => r.manifest(v3(seq, [evict(0), alloc(0)], buildManifest([tile(0, 1)]))), ManifestSequenceError);
    }
    assert.deepEqual({ tiles: r.tiles.size, bytes: r.bytes, seq: r.lastSeq }, before);
    // Gaps are fine (a manifest dropped before delivery never consumes its number for good).
    r.manifest(v3(9, [alloc(0)], buildManifest([tile(0, 1)])));
    assert.equal(r.lastSeq, 9);
    // A replacement engine restarts at 1.
    r.resetSequence();
    r.manifest(v3(1, [], buildManifest([tile(0, 1)])));
    assert.equal(r.lastSeq, 1);
  });

  test("drift is counted, healed and never fatal", () => {
    const r = direct();
    r.manifest(v3(1, [alloc(0)], buildManifest([tile(0, 0)])));
    stream(r, tile(0, 0));
    // Rust names a tile this renderer lost (hidden-page trim) and omits an alloc the tile needs.
    r.trim([1e9, 1e9, 2e9, 2e9]);
    r.manifest(v3(2, [evict(0)], buildManifest([tile(0, 0)])));
    assert.equal(r.v3.divergences, 2, "evict of an unknown tile, and a missing alloc");
    assert.ok(r.tiles.get("0/0/0").tex, "healed: the tile is drawable");
  });

  test("manifest v2 still installs, including after v3", () => {
    const r = direct();
    r.manifest(v3(1, [alloc(0)], buildManifest([tile(0, 0)])));
    r.manifest(buildManifest([tile(0, 0), tile(1, 1)]));
    assert.deepEqual(resident(r), [0, 1]);
    assert.equal(r.lastSeq, 1, "v2 carries no sequence");
    r.byteCap = 1;
    assert.throws(() => r.manifest(buildManifest([tile(0, 5)])), /GPU cache budget/);
  });

  test("a v3 blob is recognised by magic, truncated streams are rejected", () => {
    const r = direct();
    const blob = v3(1, [alloc(0)], buildManifest([tile(0, 0)]));
    assert.throws(() => r.manifest(blob.subarray(0, 20)), /Truncated Manifest v3/);
    assert.equal(r.tiles.size, 0);
  });

  test("fixedGpuBytes excludes tiles and shared grids", () => {
    const r = direct();
    const base = r.fixedGpuBytes();
    assert.ok(base >= 1024, "at least the LUT");
    r.manifest(v3(1, [alloc(0)], buildManifest([tile(0, 0)])));
    assert.equal(r.fixedGpuBytes(), base);
  });
});

describe("MapLibre relay", () => {
  const caps = CAPS;
  const host = () => new SharedTileRenderer(new MockWebGL2(), caps);

  test("forwards the command stream with monotonic sequence numbers and the main thread replays it", () => {
    const mirror = direct();
    const shared = host();
    mirror.sink.ops.length = 0;
    const [a, b, c] = [tile(0, 0), tile(1, 1), tile(0, 2)];
    mirror.layer("src", "b0", false);
    mirror.manifest(v3(1, [alloc(0), alloc(1)], buildManifest([a, b])));
    mirror.manifest(v3(2, [evict(1), alloc(0)], buildManifest([c])));
    const ops = mirror.sink.ops.filter((op) => op.op === "manifest");
    assert.deepEqual(ops.map((op) => op.seq), [1, 2]);
    for (const op of mirror.sink.ops) shared.apply(op);
    assert.equal(shared.lastSeq, 2);
    assert.deepEqual(resident(shared), resident(mirror));
    assert.equal(shared.v3.divergences, 0);
  });

  test("replaying out of order or twice throws before anything is applied", () => {
    const mirror = direct();
    mirror.manifest(v3(1, [alloc(0)], buildManifest([tile(0, 0)])));
    mirror.manifest(v3(2, [alloc(0)], buildManifest([tile(0, 1)])));
    const [m1, m2] = mirror.sink.ops.filter((op) => op.op === "manifest");
    const shared = host();
    for (const op of mirror.sink.ops.filter((o) => o.op === "layer")) shared.apply(op);
    shared.apply(m1);
    shared.apply(m2);
    assert.throws(() => shared.apply(m1), ManifestSequenceError);
    assert.throws(() => shared.apply(m2), ManifestSequenceError);
    assert.equal(shared.lastSeq, 2);
  });

  test("a v2 manifest op carries no sequence and the main thread accepts it", () => {
    const mirror = direct();
    mirror.manifest(v3(3, [alloc(0)], buildManifest([tile(0, 0)])));
    mirror.manifest(buildManifest([tile(0, 0), tile(1, 1)]));
    const ops = mirror.sink.ops.filter((op) => op.op === "manifest");
    assert.deepEqual(ops.map((op) => op.seq), [3, undefined]);
    const shared = host();
    for (const op of mirror.sink.ops) shared.apply(op);
    assert.deepEqual(resident(shared), [0, 1]);
  });

  test("a replacement engine's sequence reset is forwarded", () => {
    const mirror = direct();
    mirror.manifest(v3(7, [alloc(0)], buildManifest([tile(0, 0)])));
    mirror.clear();
    mirror.resetSequence();
    mirror.manifest(v3(1, [alloc(0)], buildManifest([tile(0, 0)])));
    const shared = host();
    for (const op of mirror.sink.ops) shared.apply(op);
    assert.equal(shared.lastSeq, 1);
  });
});

test("NativeRenderer exposes the v3 surface", () => {
  for (const name of ["fixedGpuBytes", "resetSequence"]) assert.equal(typeof NativeRenderer.prototype[name], "function");
});

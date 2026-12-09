// Manifest v3 (Rust-decided evict/alloc/commit) on the direct renderer and the MapLibre relay.
// Run: node --test js/tests/manifest_v3.test.mjs
import assert from "node:assert/strict";
import test, { describe } from "node:test";

import {
  GpuAllocationError, GpuLedger, INSTANCE_BUFFER_BYTES, LUT_BYTES, ManifestSequenceError, NativeRenderer, createTexture,
  sceneGeometryBytes,
} from "../host/gl_native.js";
import { SharedTileRenderer } from "../maplibre/internals.js";
import { MockWebGL2, buildManifest, encodeR32ui, relayMirror, stripDesc, v3Wrap } from "./maplibre_harness.mjs";

const COMMIT = 1, EVICT = 2, SKIP = 3, ALLOC = 4, CLEAR_LAYER = 6, DROP_TEXTURES = 7;
const CAPS = { maxTextureSize: 8192, gpuBudgetBytes: 1 << 26, tested: true, reason: null };

const v3 = v3Wrap;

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

const direct = (gl = new MockWebGL2()) => {
  const r = new NativeRenderer(gl, (f, w, h) => createTexture(gl, f, w, h), CAPS, new GpuLedger(), { programs: false });
  r.layer("src", "b0", false);
  r.style(0, 1, false, new Uint8Array(1024), false);
  return r;
};
const forwarder = () => relayMirror(CAPS);
const resident = (r) => [...r.tiles.values()].map((t) => t.tx).sort();

// Rust's byte model of the resident tiles (rg-exec residency.rs): padded four-byte texels per
// texture, and each scene's merged geometry priced as a whole.
function modelBytes(r) {
  let bytes = 0;
  const scenes = new Map();
  for (const t of r.tiles.values()) {
    if (t.tex) bytes += (t.w + 2) * (t.h + 2) * 4;
    const scene = scenes.get(t.prefix) ?? scenes.set(t.prefix, [0, 0]).get(t.prefix);
    scene[0] += t.vertices.length / 6;
    scene[1] += t.indices.length;
  }
  for (const [vertices, indices] of scenes.values()) bytes += sceneGeometryBytes(vertices, indices);
  return bytes;
}
// What the mock context actually holds: every live buffer and (four bytes per texel) texture.
const glBytes = (gl) => gl.objects.filter((o) => gl.alive(o))
  .reduce((sum, o) => sum + (o.type === "Buffer" ? o.bytes ?? 0 : o.type === "Texture" ? o.w * o.h * 4 : 0), 0);
// The renderer's ledger, Rust's model and the GL context agree to the byte.
function assertExactBytes(r) {
  assert.equal(r.bytes, modelBytes(r), "tile bytes follow Rust's model");
  assert.equal(r.fixedGpuBytes(), LUT_BYTES + INSTANCE_BUFFER_BYTES, "everything else is fixed");
  assert.equal(r.gpuBytes, glBytes(r.gl), "the ledger counts exactly what GL holds");
}

describe("direct executor", () => {
  test("a rejected submit leaves residency alone: resubmitting the first layer finds its tiles (no blanks)", () => {
    const r = direct();
    const a = tile(0, 0);
    r.manifest(v3(1, [alloc(0)], buildManifest([a])));
    stream(r, a);
    r.commit(64, 64);
    assert.equal(r.drawTiles.length, 1);
    // Layer S2 is configured, but the engine rejects its submit: Rust never sees it, so no
    // manifest follows. The renderer evicts nothing (that is Rust's CLEAR_LAYER's job) and draws
    // none of the stale tiles.
    r.layer("other", "b0", false);
    assert.equal(r.stale, true);
    assert.equal(resident(r).length, 1, "nothing evicted before the submit is accepted");
    assert.deepEqual(r.drawTiles, []);
    assert.equal(r.upload(stripDesc(a, 0, a.h), new Uint32Array(a.w * a.h)), false, "no strip lands on stale tiles");
    // S1 again: the ledger still holds the tile, so its manifest carries a COMMIT and no ALLOC.
    r.layer("src", "b0", false);
    assert.equal(r.stale, false);
    assert.equal(r.drawTiles.length, 1, "the resident tile draws again");
    r.manifest(v3(2, [commit(0)], buildManifest([a])));
    assert.equal(r.v3.divergences, 0, "renderer and ledger agree: no blank, diverged tile");
    assert.equal(r.drawTiles.length, 1);
    assert.equal(r.tiles.get("0/0/0").tex !== null, true);
  });

  test("CLEAR_LAYER drops every tile and DROP_TEXTURES every texture before later commands", () => {
    const r = direct();
    const [a, b] = [tile(0, 0), tile(1, 1)];
    r.manifest(v3(1, [alloc(0), alloc(1)], buildManifest([a, b])));
    // New sources: the stale tiles stay until the accepted submit's manifest clears them.
    r.layer("other", "b0", false);
    assert.equal(resident(r).length, 2);
    r.manifest(v3(2, [[CLEAR_LAYER, 0, 0, 0, 0], alloc(0, 1)], buildManifest([a])));
    assert.deepEqual(resident(r), [0], "the clear dropped both tiles, the alloc re-created one");
    assert.equal(r.stale, false);
    assert.equal(r.v3.divergences, 0);
    // A new expression keeps geometry and drops textures.
    r.layer("other", "b1", false);
    r.manifest(v3(3, [[DROP_TEXTURES, 0, 0, 0, 0], alloc(0, 1)], buildManifest([a])));
    assert.equal(r.v3.divergences, 0);
    assert.equal(r.tiles.get("0/0/0").genRows, 0, "a fresh texture restarts its rows");
    assertExactBytes(r);
  });

  test("executes alloc/evict/commit verbatim, with no eviction search of its own", () => {
    const r = direct();
    const [a, b, c] = [tile(0, 0), tile(1, 1), tile(0, 2)];
    r.manifest(v3(1, [alloc(0), alloc(1)], buildManifest([a, b])));
    assert.deepEqual(resident(r), [0, 1]);
    stream(r, a); stream(r, b);
    // A byte cap far below the resident set is irrelevant: Rust already decided, the renderer never budgets.
    r.byteCap = 1;
    r.manifest(v3(2, [commit(0), commit(1), evict(1), alloc(0)], buildManifest([c])));
    assert.deepEqual(resident(r), [0, 2], "only the named tile is evicted");
    assert.equal(r.v3.divergences, 0, "the commits named tiles whose rows had all arrived");
    assert.equal(typeof r.have, "undefined", "the renderer no longer reports what it holds");
    assert.deepEqual(r.v3, { manifests: 2, commands: 6, divergences: 0 });
    assert.equal(r.lastSeq, 2);
    // The budget accounting stays exact after executing evictions.
    assertExactBytes(r);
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
    // Rust names a tile this renderer lost (context loss) and omits an alloc the tile needs.
    r.clear();
    r.manifest(v3(2, [evict(0)], buildManifest([tile(0, 0)])));
    assert.equal(r.v3.divergences, 2, "evict of an unknown tile, and a missing alloc");
    assert.ok(r.tiles.get("0/0/0").tex, "healed: the tile is drawable");
  });

  test("a bare (Manifest v2) blob is rejected: there is no v2 path", () => {
    const r = direct();
    assert.throws(() => r.manifest(buildManifest([tile(0, 0)])), /Manifest v3/);
    assert.equal(r.tiles.size, 0);
  });

  test("a truncated command stream is rejected before anything is applied", () => {
    const r = direct();
    const blob = v3(1, [alloc(0), alloc(1)], buildManifest([tile(0, 0)]));
    assert.throws(() => r.manifest(blob.subarray(0, 20)), /Truncated Manifest v3/);
    assert.equal(r.tiles.size, 0);
  });

  test("a tile beyond MAX_TEXTURE_SIZE is a terminal allocation error, not a budget retry", () => {
    const r = direct();
    assert.throws(() => r.manifest(v3(1, [alloc(0)], buildManifest([tile(0, 0, { w: 9000, h: 64 })]))), GpuAllocationError);
  });

  test("GL out of memory while allocating a tile texture raises GpuAllocationError", () => {
    const gl = new MockWebGL2();
    gl.OUT_OF_MEMORY = 0x505;
    const r = direct(gl);
    // The next texStorage2D (the tile's) leaves GL_OUT_OF_MEMORY behind, as a real driver does.
    const storage = gl.texStorage2D.bind(gl);
    let failing = false;
    gl.texStorage2D = (...args) => { storage(...args); failing = true; };
    gl.getError = () => { const e = failing ? gl.OUT_OF_MEMORY : gl.NO_ERROR; failing = false; return e; };
    assert.throws(() => r.manifest(v3(1, [alloc(0)], buildManifest([tile(0, 0)]))), GpuAllocationError);
  });

  test("fixedGpuBytes excludes tiles and their scene geometry", () => {
    const r = direct();
    const base = r.fixedGpuBytes();
    assert.equal(base, LUT_BYTES + INSTANCE_BUFFER_BYTES, "the LUT and the world-copy origins");
    r.manifest(v3(1, [alloc(0)], buildManifest([tile(0, 0)])));
    assert.equal(r.fixedGpuBytes(), base);
    assertExactBytes(r);
  });
});

describe("MapLibre relay", () => {
  const caps = CAPS;
  const host = () => new SharedTileRenderer(new MockWebGL2(), caps);

  test("forwards the command stream verbatim and the main thread executes it", () => {
    const mirror = forwarder();
    const shared = host();
    const [a, b, c] = [tile(0, 0), tile(1, 1), tile(0, 2)];
    mirror.layer("src", "b0", false);
    mirror.manifest(v3(1, [alloc(0), alloc(1)], buildManifest([a, b])));
    mirror.manifest(v3(2, [evict(1), alloc(0)], buildManifest([c])));
    const ops = mirror.sink.ops.filter((op) => op.op === "manifest");
    assert.equal(ops.length, 2);
    for (const op of mirror.sink.ops) shared.apply(op);
    assert.equal(shared.lastSeq, 2);
    assert.deepEqual(resident(shared), [0, 2], "tile 1 was evicted by Rust's command; nothing was searched");
    assert.equal(shared.v3.divergences, 0);
    assert.equal(mirror.tiles.size, 0, "the relay holds no tile cache of its own");
  });

  test("replaying out of order or twice throws before anything is applied", () => {
    const mirror = forwarder();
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

  test("a replacement engine's sequence reset is forwarded", () => {
    const mirror = forwarder();
    mirror.manifest(v3(7, [alloc(0)], buildManifest([tile(0, 0)])));
    mirror.clear();
    mirror.resetSequence();
    mirror.manifest(v3(1, [alloc(0)], buildManifest([tile(0, 0)])));
    const shared = host();
    for (const op of mirror.sink.ops) shared.apply(op);
    assert.equal(shared.lastSeq, 1);
  });
});

test("NativeRenderer exposes the v3 surface and no residency report", () => {
  for (const name of ["fixedGpuBytes", "resetSequence"]) assert.equal(typeof NativeRenderer.prototype[name], "function");
  for (const name of ["have", "trim"]) assert.equal(typeof NativeRenderer.prototype[name], "undefined", name);
});

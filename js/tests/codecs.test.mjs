// blosc.wasm through the lazy codec registry, end to end in Node:
// bit-exact against every C-Blosc 1.21.6 reference vector, lazy/once instantiation,
// and typed errors on malformed input.
// Run: node --test js/tests/codecs.test.mjs   (builds blosc.wasm with cargo if needed)

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { CodecError, CODEC_ERRORS, createCodecRegistry } from "../host/codecs.js";
import { bloscWasmUrl, fnv1a64, loadBenchChunks, loadVectors } from "./codec_fixtures.mjs";

const url = bloscWasmUrl();
const vectors = loadVectors();

function registry() {
  const loads = [];
  const reg = createCodecRegistry({
    urls: { blosc: url },
    load: async (u) => { loads.push(u); return readFile(new URL(u)); },
  });
  return { reg, loads };
}

const reason = (fn) => {
  try { fn(); } catch (e) { assert.ok(e instanceof CodecError, String(e)); return e.reason; }
  assert.fail("expected a CodecError");
};

test("blosc.wasm is instantiated lazily, exactly once, on first decode", async () => {
  const { reg, loads } = registry();
  assert.deepEqual(reg.names(), ["blosc"]);
  assert.equal(reg.isLoaded("blosc"), false);
  assert.equal(loads.length, 0, "nothing fetched before first use");
  const [a, b] = await Promise.all([reg.decode("blosc", vectors[0].comp), reg.decode("blosc", vectors[1].comp)]);
  assert.deepEqual(a, vectors[0].raw);
  assert.deepEqual(b, vectors[1].raw);
  assert.equal(loads.length, 1, "concurrent first decodes share one instantiation");
  assert.equal(reg.isLoaded("blosc"), true);
  reg.evict("blosc");
  assert.equal(reg.isLoaded("blosc"), false);
  await reg.decode("blosc", vectors[2].comp);
  assert.equal(loads.length, 2);
});

test("all C-Blosc reference vectors decode bit-exact in wasm", async () => {
  const { reg } = registry();
  const codec = await reg.get("blosc");
  assert.equal(vectors.length, 285);
  for (const v of vectors) {
    assert.equal(codec.decodedLength(v.comp), v.raw.length, v.name);
    const got = codec.decode(v.comp);
    assert.equal(got.length, v.raw.length, v.name);
    assert.ok(Buffer.from(got).equals(Buffer.from(v.raw)), `${v.name}: bytes differ`);
  }
});

test("decode into a caller buffer writes exactly nbytes", async () => {
  const { reg } = registry();
  const codec = await reg.get("blosc");
  const v = vectors.find((c) => c.name.startsWith("signal4501/zstd/c5/s2/t2/b2048/nosplit/"));
  const out = new Uint8Array(v.raw.length + 8).fill(0xaa);
  const got = codec.decode(v.comp, { out });
  assert.equal(got.buffer, out.buffer);
  assert.deepEqual(got, v.raw);
  assert.deepEqual(out.subarray(v.raw.length), new Uint8Array(8).fill(0xaa));
});

test("microscopy bench chunks decode bit-exact (FNV-1a-64 of the C-Blosc input)", async () => {
  const { reg } = registry();
  for (const c of loadBenchChunks()) {
    const out = await reg.decode("blosc", c.comp);
    assert.equal(out.length, c.nbytes, c.file);
    assert.equal(fnv1a64(out), c.fnv, c.file);
  }
});

test("malformed input returns typed errors, never traps", async () => {
  const { reg } = registry();
  const codec = await reg.get("blosc");
  const good = vectors.find((c) => c.name.startsWith("signal4501/lz4/c5/s1/t2/b2048/nosplit/")).comp;
  const patched = (at, bytes) => { const b = good.slice(); b.set(bytes, at); return b; };
  const le = (v) => new Uint8Array(new Uint32Array([v]).buffer);

  for (let n = 0; n < 16; n++) assert.equal(reason(() => codec.decode(good.subarray(0, n))), "Truncated");
  assert.equal(reason(() => codec.decode(good.subarray(0, good.length - 1))), "Truncated");
  assert.equal(reason(() => codec.decode(patched(3, [0]))), "BadTypesize");
  assert.equal(reason(() => codec.decode(patched(0, [9]))), "BadVersion");
  assert.equal(reason(() => codec.decode(patched(2, [good[2] | 0x08]))), "BadFlags");
  assert.equal(reason(() => codec.decode(patched(2, [(good[2] & 0x1f) | 0x40]))), "UnsupportedCodec");
  assert.equal(reason(() => codec.decode(patched(8, le(0)))), "BadBlocksize");
  assert.equal(reason(() => codec.decode(good, { out: new Uint8Array(4500) })), "DstTooSmall");
  assert.equal(reason(() => codec.decode(good, { maxBytes: 100 })), "DstTooSmall");
  // Out-of-bounds and overlapping block offsets.
  assert.equal(reason(() => codec.decode(patched(16, le(good.length)))), "BadOffset");
  assert.equal(reason(() => codec.decode(patched(20, good.subarray(16, 20)))), "OverlappingBlocks");
  // OOM bomb: 2 GiB claimed by a 2.7 KB buffer is refused before any allocation.
  assert.equal(reason(() => codec.decode(patched(4, le(0x7fff0000)))), "Truncated");

  // Corrupt codec payloads (every byte of block 0, xor 0xff) for each inner codec.
  for (const [prefix, want] of [["blosclz", "BloscLz"], ["lz4", "Lz4"], ["lz4hc", "Lz4"], ["zlib", "Zlib"], ["zstd", "Zstd"]]) {
    const v = vectors.find((c) => c.name.startsWith(`signal4501/${prefix}/c5/s1/t2/b2048/nosplit/`));
    const dv = new DataView(v.comp.buffer, v.comp.byteOffset);
    const s0 = dv.getUint32(16, true), csize = dv.getUint32(s0, true);
    const seen = new Set();
    for (let i = s0 + 4; i < s0 + 4 + csize; i++) {
      const bad = v.comp.slice();
      bad[i] ^= 0xff;
      try { codec.decode(bad); } catch (e) { assert.ok(e instanceof CodecError); seen.add(e.reason); }
    }
    assert.ok(seen.has(want), `${prefix}: expected ${want}, saw ${[...seen]}`);
    for (const r of seen) assert.ok([want, "SizeMismatch", "OverlappingBlocks"].includes(r), `${prefix}: ${r}`);
  }
  // The instance is still healthy after all of that.
  assert.deepEqual(codec.decode(good), vectors.find((c) => c.comp === good).raw);
});

test("unknown codecs and failed loads reject, and a failed load can be retried", async () => {
  let fail = true;
  const reg = createCodecRegistry({
    urls: { blosc: url },
    load: async (u) => { if (fail) throw Error("offline"); return readFile(new URL(u)); },
  });
  await assert.rejects(reg.decode("jpeg", new Uint8Array(1)), (e) => e instanceof CodecError);
  await assert.rejects(reg.decode("blosc", vectors[0].comp), /offline/);
  fail = false;
  assert.deepEqual(await reg.decode("blosc", vectors[0].comp), vectors[0].raw);
});

test("a trapped instance is retired and the next decode reloads a fresh one", async () => {
  let loads = 0;
  const reg = createCodecRegistry({ urls: { blosc: url }, load: async (u) => { loads++; return readFile(new URL(u)); } });
  const codec = await reg.get("blosc");
  const frees = [];
  codec.exports = {
    ...codec.exports,
    codec_decode: () => { throw new WebAssembly.RuntimeError("unreachable"); },
    codec_free: (...a) => { frees.push(a); return codec.exports.codec_free(...a); },
  };
  frees.length = 0;
  await assert.rejects(reg.decode("blosc", vectors[0].comp), WebAssembly.RuntimeError);
  assert.ok(codec.broken);
  assert.equal(frees.length, 0, "a trapped instance is never re-entered");
  assert.equal(reg.isLoaded("blosc"), false);
  assert.deepEqual(await reg.decode("blosc", vectors[0].comp), vectors[0].raw);
  assert.equal(loads, 2);
});

test("a module without the codec ABI is rejected", async () => {
  // (module (memory (export "memory") 1))
  const bytes = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 5, 3, 1, 0, 1, 7, 10, 1, 6, 109, 101, 109, 111, 114, 121, 2, 0]);
  const reg = createCodecRegistry({ urls: { fake: "file:///fake.wasm" }, load: async () => bytes });
  await assert.rejects(reg.get("fake"), /missing export codec_abi_version/);
});

test("JS error table mirrors the Rust codes", () => {
  // rg_codec_blosc::Error codes -1..=-17 plus the ABI's -100.
  assert.deepEqual(Object.keys(CODEC_ERRORS).map(Number).sort((a, b) => b - a),
    [...Array.from({ length: 17 }, (_, i) => -1 - i), -100]);
});

test("worker.js loads blosc.wasm only on the first codecDecode message", async (t) => {
  const wasm = await readFile(new URL(url));
  const fetched = [];
  t.mock.method(globalThis, "fetch", async (u) => {
    fetched.push(String(u));
    if (String(u).endsWith("/wasm/blosc.wasm")) {
      return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
    }
    return new Response(null, { status: 404 });
  });
  const replies = [];
  const scope = { location: new URL("../host/worker.js", import.meta.url), postMessage: (m, transfer) => replies.push({ m, transfer }) };
  globalThis.self = scope;
  globalThis.requestAnimationFrame = () => 0;
  t.after(() => { delete globalThis.self; delete globalThis.requestAnimationFrame; });
  await import(new URL(`../host/worker.js?codecs=${Date.now()}`, import.meta.url).href);
  assert.equal(fetched.length, 0, "importing the worker fetches no codec");

  const v = vectors.find((c) => c.name.startsWith("signal24000/zstd/c5/s2/t2/b4096/nosplit/th4"));
  await scope.onmessage({ data: { type: "codecDecode", id: 1, codec: "blosc", bytes: v.comp.slice().buffer } });
  await scope.onmessage({ data: { type: "codecDecode", id: 2, codec: "blosc", bytes: v.comp.subarray(0, 10) } });
  await scope.onmessage({ data: { type: "codecDecode", id: 3, codec: "blosc", bytes: v.comp, maxBytes: 100 } });
  assert.deepEqual(fetched.filter((u) => u.endsWith("blosc.wasm")).length, 1);
  const [ok, trunc, capped] = replies.map((r) => r.m);
  assert.equal(ok.type, "codecDecoded");
  assert.equal(ok.id, 1);
  assert.deepEqual(new Uint8Array(ok.bytes), v.raw);
  assert.deepEqual(replies[0].transfer, [ok.bytes], "decoded buffer is transferred, not copied");
  assert.deepEqual([trunc.type, trunc.id, trunc.code], ["codecError", 2, -1]);
  assert.deepEqual([capped.type, capped.id, capped.code], ["codecError", 3, -6]);
});

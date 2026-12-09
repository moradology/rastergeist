// Shared helpers for the codec tests/bench: locate (and build) blosc.wasm, read the C-Blosc
// reference vectors and microscopy bench chunks from crates/rg-codec-blosc.

import { readFileSync, existsSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";
import { join } from "node:path";

export const REPO = fileURLToPath(new URL("../..", import.meta.url));
const CRATE = join(REPO, "crates/rg-codec-blosc");

/**
 * file: URL of blosc.wasm. `BLOSC_WASM=<path>` tests a prebuilt artifact (e.g. the
 * wasm-opt output of scripts/build-codec-wasm.sh); otherwise cargo builds it (no-op when
 * up to date) so the test always exercises the current sources.
 */
export function bloscWasmUrl() {
  if (process.env.BLOSC_WASM) return pathToFileURL(process.env.BLOSC_WASM).href;
  const r = spawnSync("cargo", ["build", "--locked", "--release", "--target", "wasm32-unknown-unknown",
    "-p", "rg-codec-blosc-wasm"], { cwd: REPO, stdio: ["ignore", "ignore", "pipe"], encoding: "utf8" });
  if (r.status !== 0) throw Error(`cargo build blosc.wasm failed:\n${r.stderr}`);
  const path = join(REPO, "target/wasm32-unknown-unknown/release/rg_codec_blosc_wasm.wasm");
  if (!existsSync(path)) throw Error(`missing ${path}`);
  return pathToFileURL(path).href;
}

/** [{ name, raw, comp }] from tests/data/vectors.bin (format: tools/gen_vectors.c). */
export function loadVectors() {
  const b = readFileSync(join(CRATE, "tests/data/vectors.bin"));
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (b.subarray(0, 8).toString("latin1") !== "RGBLOSC1") throw Error("bad vectors magic");
  let at = 8;
  const u32 = () => { const v = dv.getUint32(at, true); at += 4; return v; };
  const datasets = [];
  for (let i = 0, n = u32(); i < n; i++) { const len = u32(); datasets.push(b.subarray(at, at + len)); at += len; }
  const cases = [];
  for (let i = 0, n = u32(); i < n; i++) {
    const nl = b[at];
    const name = b.subarray(at + 1, at + 1 + nl).toString("latin1");
    at += 1 + nl;
    const raw = datasets[u32()];
    const cl = u32();
    cases.push({ name, raw: new Uint8Array(raw), comp: new Uint8Array(b.subarray(at, at + cl)) });
    at += cl;
  }
  if (at !== b.length) throw Error("trailing bytes in vectors.bin");
  return cases;
}

/** [{ file, nbytes, comp, fnv }] microscopy chunks + FNV-1a-64 of the C-Blosc input. */
export function loadBenchChunks() {
  const dir = join(CRATE, "benches/data");
  return readFileSync(join(dir, "manifest.tsv"), "utf8").trim().split("\n").slice(1).map((line) => {
    const [file, nbytes, , fnv] = line.split("\t");
    return { file, nbytes: Number(nbytes), comp: new Uint8Array(readFileSync(join(dir, file))), fnv: BigInt("0x" + fnv) };
  });
}

export function fnv1a64(bytes) {
  // 32-bit halves keep this fast enough for 512 KiB chunks without BigInt per byte.
  let lo = 0x84222325, hi = 0xcbf29ce4;
  for (let i = 0; i < bytes.length; i++) {
    lo = (lo ^ bytes[i]) >>> 0;
    // h *= 0x100000001b3  ->  (hi:lo) * (0x100:0x1b3)
    const l = lo * 0x1b3;
    const carry = Math.floor(l / 0x100000000);
    hi = (Math.imul(hi, 0x1b3) + Math.imul(lo, 0x100) + carry) >>> 0;
    lo = l >>> 0;
  }
  return (BigInt(hi) << 32n) | BigInt(lo);
}

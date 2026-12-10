import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { GPU_ABI, GPU_OP, GPU_FACTS, GPU_DTYPE, decodeGpuHeader, decodeGpuInsn } from "../host/gl/expr_glsl.js";

const read = path => readFileSync(new URL(path, import.meta.url), "utf8");
const fixture = name => read(`../../crates/rg-expr/tests/data/${name}.hex`).trim();
const golden = fixture("gpu-abi").split(/\s+/).map(x => parseInt(x, 16));
const entries = (src, pattern) => Object.fromEntries(
  Array.from(src.matchAll(pattern), ([, key, n]) => [key, Number(n)]));

test("all opcodes, facts, dtypes and layout constants agree with Rust", () => {
  const rust = read("../../crates/rg-expr/src/gpu.rs");
  const block = name => rust.split(name + " {")[1].split("\n}")[0];
  const constants = /pub const (\w+): u8 = (\d+);/g;
  const ir = read("../host/expr.js").split("const TAG = {")[1].split("};")[0];
  assert.deepEqual(GPU_OP, entries(ir, /(\w+): (\d+)/g));
  assert.deepEqual(GPU_OP, entries(block("pub mod opcode"), constants));
  assert.deepEqual(GPU_FACTS, entries(block("pub mod fact_bits"), constants));
  assert.deepEqual(GPU_DTYPE, entries(block("pub enum GpuDtype"), /(\w+) = (\d+),/g));
  assert.deepEqual(GPU_ABI, entries(rust, /pub const GPU_(\w+): (?:usize|u32) = (\d+);/g));
});

test("decode Rust golden segment including facts and aligned parameter table", () => {
  const { codeOffset, paramsOffset, ...header } = decodeGpuHeader(golden);
  assert.deepEqual(header, { count: 4, outputs: [0, 1, 2], numRegs: 3, numInputs: 256 });
  const { IDENTITY_BAND, MAY_NAN, MAY_INF, IMM_NAN } = GPU_FACTS;
  const code = golden.slice(codeOffset, codeOffset + header.count).map(decodeGpuInsn);
  assert.deepEqual(code, [
    { op: GPU_OP.BAND, dst: 0, a: 0, b: 0, c: 0, facts: IDENTITY_BAND | MAY_NAN | MAY_INF, paramWords: 3 },
    { op: GPU_OP.CONST, dst: 1, a: 0, b: 0, c: 0, facts: IMM_NAN | MAY_NAN, paramWords: 1 },
    { op: GPU_OP.CLAMP, dst: 2, a: 1, b: 0, c: 0, facts: MAY_NAN, paramWords: 2 },
    { op: GPU_OP.SELECT, dst: 2, a: 0, b: 1, c: 2, facts: MAY_NAN, paramWords: 0 },
  ]);
  assert.deepEqual(golden.slice(paramsOffset), [255, 0x3f800000, 0x80000000, 0x7fc01234, 0x40000000, 0xbf800000, 0, 0]);
});

test("reject the same reserved header, operand and flag bits as Rust decode_gpu", () => {
  for (const row of fixture("gpu-reserved").split("\n")) {
    const [index, mask] = row.split(" ").map(x => parseInt(x, 16));
    const bad = Uint32Array.from(golden);
    bad[index] |= mask;
    if (index < GPU_ABI.HEADER_WORDS) {
      assert.throws(() => decodeGpuHeader(bad), RangeError, row);
    } else {
      assert.throws(() => decodeGpuInsn(bad[index]), RangeError, row);
    }
  }
});

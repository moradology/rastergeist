// Expression UBO ABI. A segment is a std140 uvec4[] of little-endian words.
// Header: count, packed output bytes in RGB order, channel count, regs | inputs << 8.
// Code starts in the next uvec4. Parameters start after code rounded up to a
// whole uvec4: Band = [slot, scale, offset], Const = [value], Clamp = [lo, hi].
// Float parameters are raw binary32 bits. Pad the segment end with zero words.
// Instruction bits 24..29 carry GPU_FACTS for the current parameters and inputs.
export const GPU_ABI = Object.freeze({
  HEADER_WORDS: 4,
  COUNT_WORD: 0,
  OUTPUTS_WORD: 1,
  CHANNELS_WORD: 2,
  BINDINGS_WORD: 3,
  INPUT_COUNT_SHIFT: 8,
  INSN_WORDS: 1,
  MAX_INSNS: 256,
  DST_SHIFT: 8,
  A_SHIFT: 12,
  B_SHIFT: 16,
  C_SHIFT: 20,
  FACTS_SHIFT: 24,
});

export const GPU_OP = Object.freeze({
  BAND: 0,
  CONST: 1,
  ADD: 2,
  SUB: 3,
  MUL: 4,
  DIV: 5,
  ABS: 6,
  SQRT: 7,
  LOG10: 8,
  CLAMP: 9,
  CMP_GT: 10,
  CMP_LT: 11,
  SELECT: 12,
  COALESCE: 13,
  IS_VALID: 14,
});

export const GPU_FACTS = Object.freeze({
  IDENTITY_BAND: 1,
  MAY_NAN: 2,
  MAY_INF: 4,
  DEN_NONZERO: 8,
  ROUND_BARRIER: 16,
  IMM_NAN: 32,
});

export const GPU_DTYPE = Object.freeze({
  U8: 0,
  I8: 1,
  U16: 2,
  I16: 3,
  U32: 4,
  I32: 5,
  F32: 6,
  F64: 7,
});

// Offsets are u32 indices relative to the supplied segment.
export function decodeGpuHeader(words) {
  const count = words[GPU_ABI.COUNT_WORD];
  const packed = words[GPU_ABI.OUTPUTS_WORD];
  const channels = words[GPU_ABI.CHANNELS_WORD];
  const bindings = words[GPU_ABI.BINDINGS_WORD];
  const codeOffset = GPU_ABI.HEADER_WORDS;
  const paramsOffset = codeOffset + Math.ceil(count / 4) * 4;
  if (words.length < codeOffset || count === 0 || count > GPU_ABI.MAX_INSNS ||
      (channels !== 1 && channels !== 3) || packed >>> (channels * 8) || bindings >>> 24 ||
      words.length < paramsOffset) {
    throw new RangeError("invalid GPU segment header");
  }
  const outputs = Array.from({ length: channels }, (_, i) => (packed >>> (8 * i)) & 255);
  const numRegs = bindings & 255;
  if (numRegs > 16 || outputs.some(r => r >= numRegs)) throw new RangeError("invalid GPU registers");
  return { count, outputs, numRegs, numInputs: bindings >>> GPU_ABI.INPUT_COUNT_SHIFT, codeOffset, paramsOffset };
}

const factMask = Object.values(GPU_FACTS).reduce((mask, flag) => mask | flag, 0);
const arity = [0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 3, 2, 1]; // Indexed by GPU_OP.
const paramCount = { [GPU_OP.BAND]: 3, [GPU_OP.CONST]: 1, [GPU_OP.CLAMP]: 2 };

// Advance the parameter cursor by paramWords after consuming each instruction.
export function decodeGpuInsn(word) {
  const op = word & 255;
  const facts = word >>> GPU_ABI.FACTS_SHIFT;
  const operands = (word >>> GPU_ABI.A_SHIFT) & 0xfff;
  if (op >= arity.length || (facts & ~factMask) || (operands >>> (4 * arity[op]))) {
    throw new RangeError("noncanonical GPU instruction");
  }
  const reg = shift => (word >>> shift) & 15;
  return {
    op, dst: reg(GPU_ABI.DST_SHIFT), a: reg(GPU_ABI.A_SHIFT),
    b: reg(GPU_ABI.B_SHIFT), c: reg(GPU_ABI.C_SHIFT), facts, paramWords: paramCount[op] ?? 0,
  };
}

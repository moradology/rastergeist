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

// Three independently register-allocated RGB segments fit in the WebGL2 minimum
// 16 KiB block. Each segment has a header and at most 256 (opcode + 3 parameters).
export const EXPR_BLOCK_BYTES = 3 * (4 + GPU_ABI.MAX_INSNS * 4) * 4;
export const MAX_RAW_INPUTS = 7; // two samplers per input plus a colour ramp

const operations = [
  "band(p)", "literal(word(p))", "plus(a,b)", "minus(a,b)", "times(a,b)", "divide(a,b)",
  "Lane(uintBitsToFloat(mag(a.x)),a.ok,a.nan)", "root(a)", "logarithm(a)", "clip(a,p)",
  "compare(a,b,true)", "compare(a,b,false)", "choose(a,b,c)", "coalesce(a,b)",
  "Lane(float(a.ok),true,false)",
];

export function expressionShape(segments) {
  return segments.map(({words}) => {
    const h = decodeGpuHeader(words);
    // Data-flow, opcodes and outputs alone affect specialization. Proofs in the
    // high byte describe current parameters and can change on a slider tick.
    return [h.outputs.join(","), ...words.subarray(4,4+h.count).map(w => w & 0xffffff)].join("/");
  }).join("|");
}

export function expressionGLSL(inputCount, segments = null) {
  const common = `
layout(std140) uniform Expression { uvec4 code[${EXPR_BLOCK_BYTES / 16}]; };
uniform uint u_round_mask;
uniform ivec3 u_segments;
uint word(int i) { return code[i >> 2][i & 3]; }
float rounded(float x) { return uintBitsToFloat(floatBitsToUint(x) ^ u_round_mask); }
uint mag(float x) { return floatBitsToUint(x) & 0x7fffffffu; }
struct Lane { float x; bool ok; bool nan; };
Lane inputs[${inputCount}];
Lane literal(uint bits) { return Lane(uintBitsToFloat(bits),true,(bits & 0x7fffffffu)>0x7f800000u); }
Lane missing() { return Lane(0.,false,false); }
bool zero(Lane a) { return !a.nan && mag(a.x)==0u; }
bool infinite(Lane a) { return !a.nan && mag(a.x)==0x7f800000u; }
Lane arith(Lane a,Lane b,float x,bool n) { return Lane(rounded(x),a.ok && b.ok,a.nan || b.nan || n); }
Lane plus(Lane a,Lane b) { return arith(a,b,a.x+b.x,infinite(a)&&infinite(b)&&floatBitsToUint(a.x)!=floatBitsToUint(b.x)); }
Lane minus(Lane a,Lane b) { return arith(a,b,a.x-b.x,infinite(a)&&infinite(b)&&floatBitsToUint(a.x)==floatBitsToUint(b.x)); }
Lane times(Lane a,Lane b) { return arith(a,b,a.x*b.x,(infinite(a)&&zero(b))||(infinite(b)&&zero(a))); }
Lane divide(Lane a,Lane b) { if(zero(b)) return missing(); return arith(a,b,a.x/b.x,infinite(a)&&infinite(b)); }
Lane band(int p) {
  Lane a=inputs[int(word(p))], s=literal(word(p+1)), off=literal(word(p+2));
  if(word(p+1)==0x3f800000u && zero(off)) return a; return times(plus(a,off),s);
}
Lane root(Lane a) { if(a.nan || zero(a)) return a; if(a.x<0.) return missing(); return Lane(sqrt(a.x),a.ok,false); }
Lane logarithm(Lane a) { if(a.nan) return a; if(a.x<=0.) return missing(); return Lane(log2(a.x)*0.301029995664,a.ok,false); }
Lane clip(Lane a,int p) {
  Lane lo=literal(word(p)), hi=literal(word(p+1));
  a.x=!a.nan && !lo.nan && a.x<lo.x ? lo.x : !a.nan && !hi.nan && a.x>hi.x ? hi.x : a.x;
  return a;
}
Lane compare(Lane a,Lane b,bool gt) { return Lane(float(!a.nan&&!b.nan&&(gt?a.x>b.x:a.x<b.x)),a.ok&&b.ok,false); }
Lane choose(Lane a,Lane b,Lane c) { Lane r=b; if(zero(a)) r=c; r.ok=r.ok&&a.ok; return r; }
Lane coalesce(Lane a,Lane b) { if(a.ok) return a; return b; }
uint packedWord(Lane a) { return a.ok && !a.nan && mag(a.x)<0x7f800000u ? floatBitsToUint(a.x)^0x7f800000u : 0u; }`;
  // Two 64-byte register arrays, not one Lane[16]. Apple's OpenGL driver (Firefox 159 on macOS)
  // discards every fragment of a program that discards after dynamically indexing a local
  // array of more than 128 bytes, even when no discard condition holds.
  if (!segments) return common + `
uvec3 interpret(int base) {
  float regX[16];
  uint regFlags[16]; // 1: ok, 2: nan
  for (int j=0;j<16;j++) { regX[j]=0.; regFlags[j]=0u; }
  #define REG(i) Lane(regX[i],(regFlags[i]&1u)!=0u,(regFlags[i]&2u)!=0u)
  int count=int(word(base)), p=base+4+((count+3)&~3);
  for (int i=0;i<count;i++) {
    uint w=word(base+4+i);
    uint dst=(w>>8)&15u;
    Lane a=REG((w>>12)&15u), b=REG((w>>16)&15u), c=REG((w>>20)&15u), r;
    switch (int(w&255u)) {
      ${operations.map((expr,i)=>`case ${i}: r=${expr}; ${paramCount[i] ? "p+="+paramCount[i]+";" : ""} break;`).join("\n")}
      default: r=missing(); break;
    }
    regX[dst]=r.x;
    regFlags[dst]=uint(r.ok)|(uint(r.nan)<<1);
  }
  uint indices=word(base+1);
  uvec3 values=uvec3(0);
  for(int j=0;j<int(word(base+2));j++) values[j]=packedWord(REG((indices>>(8*j))&255u));
  return values;
}
uvec3 evaluate() {
  uvec3 result=interpret(u_segments.x);
  for(int i=1;i<3;i++) if(u_segments[i]>=0) result[i]=interpret(u_segments[i]).x;
  return result;
}`;
  const lines = ["uvec3 evaluate() {", "uvec3 result=uvec3(0);"];
  let base = 0;
  segments.forEach(({words}, channel) => {
    const hdr = decodeGpuHeader(words), names = [];
    let param = base + hdr.paramsOffset;
    for (let i=0; i<hdr.count; i++) {
      const {op,dst,a,b,c,paramWords} = decodeGpuInsn(words[4+i]);
      const vars = {a:names[a], b:names[b], c:names[c], p:String(param)};
      const expr = operations[op].replace(/\b[abcp]\b/g, k=>vars[k]);
      const name = `v${channel}_${i}`;
      lines.push(`Lane ${name}=${expr};`);
      names[dst] = name;
      param += paramWords;
    }
    hdr.outputs.forEach((reg,j)=>lines.push(`result[${channel+j}]=packedWord(${names[reg]});`));
    base += words.length;
  });
  return common + lines.join("\n") + "\nreturn result; }";
}

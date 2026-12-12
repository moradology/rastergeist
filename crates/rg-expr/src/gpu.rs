//! Expression UBO ABI (little-endian u32, uploaded as a std140 `uvec4[]`).
//! Each independently executable segment starts at a uvec4 boundary:
//! - Header: instruction count, output registers packed low byte first, channel
//!   count (1 or 3), and register count | (declared input count << 8).
//! - One word per instruction: opcode byte followed by dst, a, b, c nibbles
//!   (c is Select's else register). Bits 24..29 carry per-definition analysis
//!   flags. Bits 30..31, unused operands and alignment padding are zero.
//! - A separate, uvec4-aligned parameter table in instruction order. Band
//!   consumes [slot, scale bits, offset bits], Const [bits], Clamp [lo, hi].
//!   No value interning: moving a slider cannot change a parameter address.
//!   Both tables are padded to whole uvec4s. Even 256 Bands fit in 4112 B.
//!
//! Sequential RGB segments can be concatenated in one UBO. Capture the output
//! at each segment end, then reuse the register file for the next segment.

use crate::{CompileError, Dag, Expr, F32Bits, Insn, Op, Program};
use CompileError::InvalidProgram;

pub(crate) mod analysis;
pub use analysis::{
    Analysis, BandInterval, Facts, InstructionFacts, Interval, ValidityFact, analyze,
};

pub const GPU_HEADER_WORDS: usize = 4;
pub const GPU_COUNT_WORD: usize = 0;
pub const GPU_OUTPUTS_WORD: usize = 1;
pub const GPU_CHANNELS_WORD: usize = 2;
pub const GPU_BINDINGS_WORD: usize = 3;
pub const GPU_INPUT_COUNT_SHIFT: u32 = 8;
pub const GPU_INSN_WORDS: usize = 1;
pub const GPU_MAX_INSNS: usize = 256;
pub const GPU_DST_SHIFT: u32 = 8;
pub const GPU_A_SHIFT: u32 = 12;
pub const GPU_B_SHIFT: u32 = 16;
pub const GPU_C_SHIFT: u32 = 20;

pub const GPU_FACTS_SHIFT: u32 = 24;

/// Wire bits in the high byte of an instruction, excluded from GpuShape.
pub mod fact_bits {
    pub const IDENTITY_BAND: u8 = 1;
    pub const MAY_NAN: u8 = 2;
    pub const MAY_INF: u8 = 4;
    pub const DEN_NONZERO: u8 = 8;
    pub const ROUND_BARRIER: u8 = 16;
    pub const IMM_NAN: u8 = 32;
    pub const MASK: u8 = IDENTITY_BAND | MAY_NAN | MAY_INF | DEN_NONZERO | ROUND_BARRIER | IMM_NAN;
}

/// Source sample type before conversion to the VM's f32 lanes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GpuDtype {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    F64 = 7,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GpuInputSig {
    pub dtype: GpuDtype,
    pub nearest: bool,
    pub has_nodata: bool,
    pub nodata_nan: bool,
}

pub mod opcode {
    pub const BAND: u8 = 0;
    pub const CONST: u8 = 1;
    pub const ADD: u8 = 2;
    pub const SUB: u8 = 3;
    pub const MUL: u8 = 4;
    pub const DIV: u8 = 5;
    pub const ABS: u8 = 6;
    pub const SQRT: u8 = 7;
    pub const LOG10: u8 = 8;
    pub const CLAMP: u8 = 9;
    pub const CMP_GT: u8 = 10;
    pub const CMP_LT: u8 = 11;
    pub const SELECT: u8 = 12;
    pub const COALESCE: u8 = 13;
    pub const IS_VALID: u8 = 14;
}

/// Lower all channels into the same CSE arena. Return one shared segment when
/// possible, otherwise three independently register-allocated scalar segments.
pub fn compile_multi(channels: &[Expr]) -> Result<Vec<Program>, CompileError> {
    if !matches!(channels.len(), 1 | 3) {
        return Err(InvalidProgram("expected one or three outputs"));
    }
    let mut dag = Dag::new();
    let roots: Vec<_> = channels.iter().map(|e| e.lower(&mut dag)).collect();
    match dag.compile_multi(&roots) {
        Err(CompileError::RegisterOverflow) if roots.len() == 3 => {
            // Earlier channels can move shared leaves far ahead of their users.
            // Re-lower each scalar to recover its independent allocation schedule.
            channels.iter().map(Program::compile).collect()
        }
        result => Ok(vec![result?]),
    }
}

/// Reconstruct shared SSA from already-allocated scalar channel programs.
pub fn join_rgb(channels: &[Program; 3]) -> Option<Program> {
    let mut dag = Dag::new();
    let roots = channels.each_ref().map(|p| {
        let mut defs = [crate::NodeId(0); crate::MAX_REGS];
        for insn in p.insns() {
            let op = insn.op.map(|r| defs[usize::from(r)]);
            defs[usize::from(insn.dst)] = dag.insert(op);
        }
        defs[usize::from(p.output_reg())]
    });
    dag.compile_multi(&roots)
        .ok()
        .filter(|p| p.insns().len() <= GPU_MAX_INSNS)
}

fn instruction(Insn { dst, op }: Insn) -> u32 {
    use opcode::*;
    let tag = match op {
        Op::Band { .. } => BAND,
        Op::Const(_) => CONST,
        Op::Add(..) => ADD,
        Op::Sub(..) => SUB,
        Op::Mul(..) => MUL,
        Op::Div(..) => DIV,
        Op::Abs(_) => ABS,
        Op::Sqrt(_) => SQRT,
        Op::Log10(_) => LOG10,
        Op::Clamp { .. } => CLAMP,
        Op::CmpGt(..) => CMP_GT,
        Op::CmpLt(..) => CMP_LT,
        Op::Select { .. } => SELECT,
        Op::Coalesce(..) => COALESCE,
        Op::IsValid(_) => IS_VALID,
    };
    let mut word = u32::from(tag) | u32::from(dst) << GPU_DST_SHIFT;
    for (&reg, shift) in op.operands().zip([GPU_A_SHIFT, GPU_B_SHIFT, GPU_C_SHIFT]) {
        word |= u32::from(reg) << shift;
    }
    word
}

/// Collision-free structural key. Input signatures can be paired with this at
/// pipeline selection time. Any specialization on numeric facts needs its own key.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct GpuShape {
    code: Vec<u32>,
    outputs: [u8; 3],
}

pub fn gpu_shape(p: &Program) -> GpuShape {
    GpuShape {
        code: p.insns().iter().copied().map(instruction).collect(),
        outputs: p.outputs,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuProgram {
    words: Vec<u32>,
}

impl GpuProgram {
    pub fn from_words(words: Vec<u32>) -> Result<Self, CompileError> {
        decode_gpu(&words)?;
        Ok(Self { words })
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub(crate) fn instructions(&self) -> impl Iterator<Item = Insn> + '_ {
        let count = self.words[GPU_COUNT_WORD] as usize;
        let (code, mut params) = tables(&self.words, count);
        code.iter()
            .map(move |&word| unpack(word, &mut params).expect("validated GPU segment"))
    }

    pub fn outputs(&self) -> impl Iterator<Item = u8> + '_ {
        self.words[GPU_OUTPUTS_WORD]
            .to_le_bytes()
            .into_iter()
            .take(self.words[GPU_CHANNELS_WORD] as usize)
    }

    pub fn num_inputs(&self) -> usize {
        (self.words[GPU_BINDINGS_WORD] >> GPU_INPUT_COUNT_SHIFT) as usize
    }
}

pub fn encode_gpu(p: &Program) -> Result<GpuProgram, CompileError> {
    encode_gpu_with_bands(p, &[])
}

/// Encode proofs for these input domains. A consumer must update the words
/// whenever the bindings or numeric parameters change, even on a shape hit.
pub fn encode_gpu_with_bands(
    p: &Program,
    bands: &[BandInterval],
) -> Result<GpuProgram, CompileError> {
    let n = p.insns().len();
    if n > GPU_MAX_INSNS {
        return Err(InvalidProgram("GPU segment exceeds instruction budget"));
    }
    let mut outputs = [0u8; 4];
    outputs[..p.outputs().len()].copy_from_slice(p.outputs());
    let mut words = vec![
        n as u32,
        u32::from_le_bytes(outputs),
        p.outputs().len() as u32,
        u32::from(p.num_regs()) | u32::from(p.num_inputs()) << GPU_INPUT_COUNT_SHIFT,
    ];
    let analysis = analyze(p, bands);
    for (&insn, facts) in p.insns().iter().zip(analysis.instructions) {
        words.push(instruction(insn) | u32::from(facts.bits()) << GPU_FACTS_SHIFT);
    }
    words.resize(words.len().next_multiple_of(4), 0);
    for i in p.insns() {
        match i.op {
            Op::Band {
                input_idx,
                scale,
                add_offset,
            } => words.extend([input_idx.into(), scale.0, add_offset.0]),
            Op::Const(x) => words.push(x.0),
            Op::Clamp { lo, hi, .. } => words.extend([lo.0, hi.0]),
            _ => {}
        }
    }
    words.resize(words.len().next_multiple_of(4), 0);
    Ok(GpuProgram { words })
}

fn tables(words: &[u32], n: usize) -> (&[u32], &[u32]) {
    let body = &words[GPU_HEADER_WORDS..];
    (&body[..n], &body[n.next_multiple_of(4)..])
}

fn unpack(word: u32, params: &mut &[u32]) -> Result<Insn, CompileError> {
    use opcode::*;
    let reg = |shift: u32| ((word >> shift) & 15) as u8;
    let (dst, a, b, c) = (
        reg(GPU_DST_SHIFT),
        reg(GPU_A_SHIFT),
        reg(GPU_B_SHIFT),
        reg(GPU_C_SHIFT),
    );
    let mut param = || {
        let (&value, rest) = params
            .split_first()
            .ok_or(InvalidProgram("missing GPU parameter"))?;
        *params = rest;
        Ok::<u32, CompileError>(value)
    };
    let op = match word as u8 {
        BAND => Op::Band {
            input_idx: u8::try_from(param()?).map_err(|_| InvalidProgram("invalid GPU slot"))?,
            scale: F32Bits(param()?),
            add_offset: F32Bits(param()?),
        },
        CONST => Op::Const(F32Bits(param()?)),
        ADD => Op::Add(a, b),
        SUB => Op::Sub(a, b),
        MUL => Op::Mul(a, b),
        DIV => Op::Div(a, b),
        ABS => Op::Abs(a),
        SQRT => Op::Sqrt(a),
        LOG10 => Op::Log10(a),
        CLAMP => Op::Clamp {
            x: a,
            lo: F32Bits(param()?),
            hi: F32Bits(param()?),
        },
        CMP_GT => Op::CmpGt(a, b),
        CMP_LT => Op::CmpLt(a, b),
        SELECT => Op::Select {
            cond: a,
            then_v: b,
            else_v: c,
        },
        COALESCE => Op::Coalesce(a, b),
        IS_VALID => Op::IsValid(a),
        _ => return Err(InvalidProgram("unknown GPU opcode")),
    };
    Ok(Insn { dst, op })
}

/// Decode one canonical segment. Reject undefined reads, bad output registers,
/// unknown tags, nonzero reserved bits, truncation and trailing words.
pub fn decode_gpu(words: &[u32]) -> Result<Program, CompileError> {
    let &[n, packed, channels, counts, ..] = words else {
        return Err(InvalidProgram("short GPU header"));
    };
    let n = n as usize;
    if n > GPU_MAX_INSNS
        || !matches!(channels, 1 | 3)
        || words.len() < GPU_HEADER_WORDS + n.next_multiple_of(4)
        || counts >> 24 != 0
        || packed >> (8 * channels) != 0
    {
        return Err(InvalidProgram("invalid GPU header"));
    }
    let (code, mut params) = tables(words, n);
    let mut insns = Vec::with_capacity(n);
    for &word in code {
        let insn = unpack(word, &mut params)?;
        let facts_mask = u32::from(fact_bits::MASK) << GPU_FACTS_SHIFT;
        if instruction(insn) != word & !facts_mask {
            return Err(InvalidProgram("noncanonical GPU instruction"));
        }
        insns.push(insn);
    }
    if !words.len().is_multiple_of(4)
        || params.len() >= 4
        || params.iter().any(|&v| v != 0)
        || words[GPU_HEADER_WORDS + n..GPU_HEADER_WORDS + n.next_multiple_of(4)]
            .iter()
            .any(|&v| v != 0)
    {
        return Err(InvalidProgram("invalid GPU alignment padding"));
    }
    let regs = packed.to_le_bytes();
    let mut p = Program::new(
        insns,
        regs[0],
        counts as u8,
        (counts >> GPU_INPUT_COUNT_SHIFT) as u16,
    )?;
    if channels == 3 {
        if regs[1..3].iter().any(|&r| r >= p.num_regs()) {
            return Err(InvalidProgram("invalid GPU channel register"));
        }
        p.outputs.copy_from_slice(&regs[..3]);
        p.linear_form = None;
        p.validate()?;
    }
    Ok(p)
}

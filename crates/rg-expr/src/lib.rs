//! Arena-indexed SSA DAG, automatic Common Subexpression Elimination (CSE),
//! constant folding, liveness-based register allocation, and compact binary IR decoding.
//!
//! Users compose expressions from primitives (`+`, `-`, `*`, `/`, `clamp`, `abs`, `sqrt`,
//! `log10`, `where`, `coalesce`, etc.); the compiler deduplicates band loads via CSE and
//! compiles to register-allocated 256-lane SIMD bytecode.

use std::collections::BTreeMap;
use thiserror::Error;

pub mod gpu;
pub mod gpu_ref;
pub mod interval;
#[cfg(feature = "stencils")]
pub mod spatial;
pub use interval::{AbsVal, Prune, Validity3, decide};
#[cfg(feature = "stencils")]
pub use spatial::{
    CompiledExpr, MAX_EFFECTIVE_HALO, MAX_SPATIAL_INSNS, MAX_STENCIL_RADIUS, SPATIAL_WIRE_VERSION,
    SpatialDag, SpatialNode, SpatialNodeId, SpatialProgram, Stage, StageId, StageInput, StageKind,
    Stencil,
};

pub const MAX_REGS: usize = 16;

#[derive(Debug, Error)]
pub enum CompileError {
    #[error("expression requires more than {MAX_REGS} live registers")]
    RegisterOverflow,
    #[error("empty SSA DAG")]
    EmptyDag,
    #[error("invalid binary IR: {0}")]
    InvalidIr(&'static str),
    #[error("invalid program: {0}")]
    InvalidProgram(&'static str),
}

/// Handle to an immutable SSA node inside a [`Dag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// An `f32` immediate stored as raw bits, so equality and ordering are exact:
/// signed zeros and NaN payloads stay distinct, which CSE and bytecode reuse need.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct F32Bits(u32);

impl F32Bits {
    pub fn new(v: f32) -> Self {
        Self(v.to_bits())
    }

    #[inline]
    pub fn get(self) -> f32 {
        f32::from_bits(self.0)
    }
}

impl std::fmt::Debug for F32Bits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.get().fmt(f)
    }
}

/// One expression operation, generic over how its operands are named:
/// [`NodeId`] in the SSA DAG, a register in [`Insn`], a subtree in [`Expr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Op<T> {
    /// `(input + add_offset) * scale`; the identity transform copies the sample.
    Band {
        input_idx: u8,
        scale: F32Bits,
        add_offset: F32Bits,
    },
    Const(F32Bits),
    Add(T, T),
    Sub(T, T),
    Mul(T, T),
    Div(T, T),
    Abs(T),
    Sqrt(T),
    Log10(T),
    Clamp {
        x: T,
        lo: F32Bits,
        hi: F32Bits,
    },
    /// `lhs > rhs` -> `1.0` else `0.0` (with `va & vb`).
    CmpGt(T, T),
    /// `lhs < rhs` -> `1.0` else `0.0` (with `va & vb`).
    CmpLt(T, T),
    /// Where `cond != 0.0`, pick `then_v`, else `else_v`. Validity: `v_cond & select(c, v_then, v_else)`.
    Select {
        cond: T,
        then_v: T,
        else_v: T,
    },
    /// Pick `a` where valid, else `b`. Validity: `va | vb`.
    Coalesce(T, T),
    /// `1.0` where `x` is valid, `0.0` where invalid; result is always valid.
    IsValid(T),
}

impl<T> Op<T> {
    /// Rename every operand, visiting them left to right.
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> Op<U> {
        match self {
            Self::Band {
                input_idx,
                scale,
                add_offset,
            } => Op::Band {
                input_idx,
                scale,
                add_offset,
            },
            Self::Const(v) => Op::Const(v),
            Self::Add(a, b) => Op::Add(f(a), f(b)),
            Self::Sub(a, b) => Op::Sub(f(a), f(b)),
            Self::Mul(a, b) => Op::Mul(f(a), f(b)),
            Self::Div(a, b) => Op::Div(f(a), f(b)),
            Self::Abs(x) => Op::Abs(f(x)),
            Self::Sqrt(x) => Op::Sqrt(f(x)),
            Self::Log10(x) => Op::Log10(f(x)),
            Self::Clamp { x, lo, hi } => Op::Clamp { x: f(x), lo, hi },
            Self::CmpGt(a, b) => Op::CmpGt(f(a), f(b)),
            Self::CmpLt(a, b) => Op::CmpLt(f(a), f(b)),
            Self::Select {
                cond,
                then_v,
                else_v,
            } => Op::Select {
                cond: f(cond),
                then_v: f(then_v),
                else_v: f(else_v),
            },
            Self::Coalesce(a, b) => Op::Coalesce(f(a), f(b)),
            Self::IsValid(x) => Op::IsValid(f(x)),
        }
    }

    /// The same operation over borrowed operands.
    pub fn each_ref(&self) -> Op<&T> {
        match *self {
            Self::Band {
                input_idx,
                scale,
                add_offset,
            } => Op::Band {
                input_idx,
                scale,
                add_offset,
            },
            Self::Const(v) => Op::Const(v),
            Self::Add(ref a, ref b) => Op::Add(a, b),
            Self::Sub(ref a, ref b) => Op::Sub(a, b),
            Self::Mul(ref a, ref b) => Op::Mul(a, b),
            Self::Div(ref a, ref b) => Op::Div(a, b),
            Self::Abs(ref x) => Op::Abs(x),
            Self::Sqrt(ref x) => Op::Sqrt(x),
            Self::Log10(ref x) => Op::Log10(x),
            Self::Clamp { ref x, lo, hi } => Op::Clamp { x, lo, hi },
            Self::CmpGt(ref a, ref b) => Op::CmpGt(a, b),
            Self::CmpLt(ref a, ref b) => Op::CmpLt(a, b),
            Self::Select {
                ref cond,
                ref then_v,
                ref else_v,
            } => Op::Select {
                cond,
                then_v,
                else_v,
            },
            Self::Coalesce(ref a, ref b) => Op::Coalesce(a, b),
            Self::IsValid(ref x) => Op::IsValid(x),
        }
    }

    /// Operands from left to right.
    pub fn operands(&self) -> impl Iterator<Item = &T> {
        let mut out = [None; 3];
        let mut slots = out.iter_mut();
        self.each_ref().map(|operand| {
            if let Some(slot) = slots.next() {
                *slot = Some(operand);
            }
        });
        out.into_iter().flatten()
    }
}

/// Canonical SSA node inside a [`Dag`].
pub type Node = Op<NodeId>;

/// Deterministic SSA DAG builder with automatic Common Subexpression Elimination (CSE)
/// and constant folding.
#[derive(Debug, Default, Clone)]
pub struct Dag {
    nodes: Vec<Node>,
    intern: BTreeMap<Node, NodeId>,
}

impl Dag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Intern a node with deterministic CSE (identical subexpressions return the same `NodeId`).
    pub fn push(&mut self, node: Node) -> NodeId {
        if let Some(&id) = self.intern.get(&node) {
            return id;
        }
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(node);
        self.intern.insert(node, id);
        id
    }

    pub fn band(&mut self, input_idx: u8) -> NodeId {
        self.band_scaled(input_idx, 1.0, 0.0)
    }

    pub fn band_scaled(&mut self, input_idx: u8, scale: f32, add_offset: f32) -> NodeId {
        self.push(Node::Band {
            input_idx,
            scale: F32Bits::new(scale),
            add_offset: F32Bits::new(add_offset),
        })
    }

    pub fn constant(&mut self, v: f32) -> NodeId {
        self.push(Node::Const(F32Bits::new(v)))
    }

    pub fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        if let (Node::Const(ab), Node::Const(bb)) =
            (self.nodes[a.0 as usize], self.nodes[b.0 as usize])
        {
            return self.constant(ab.get() + bb.get());
        }
        // Canonicalize commutative operand order for better CSE.
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.push(Node::Add(x, y))
    }

    pub fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        if let (Node::Const(ab), Node::Const(bb)) =
            (self.nodes[a.0 as usize], self.nodes[b.0 as usize])
        {
            return self.constant(ab.get() - bb.get());
        }
        self.push(Node::Sub(a, b))
    }

    pub fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        if let (Node::Const(ab), Node::Const(bb)) =
            (self.nodes[a.0 as usize], self.nodes[b.0 as usize])
        {
            return self.constant(ab.get() * bb.get());
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.push(Node::Mul(x, y))
    }

    pub fn div(&mut self, a: NodeId, b: NodeId) -> NodeId {
        if let (Node::Const(ab), Node::Const(bb)) =
            (self.nodes[a.0 as usize], self.nodes[b.0 as usize])
        {
            let denom = bb.get();
            if denom != 0.0 {
                return self.constant(ab.get() / denom);
            }
        }
        self.push(Node::Div(a, b))
    }

    pub fn abs(&mut self, x: NodeId) -> NodeId {
        self.push(Node::Abs(x))
    }

    pub fn sqrt(&mut self, x: NodeId) -> NodeId {
        self.push(Node::Sqrt(x))
    }

    pub fn log10(&mut self, x: NodeId) -> NodeId {
        self.push(Node::Log10(x))
    }

    pub fn clamp(&mut self, x: NodeId, lo: f32, hi: f32) -> NodeId {
        self.push(Node::Clamp {
            x,
            lo: F32Bits::new(lo),
            hi: F32Bits::new(hi),
        })
    }

    pub fn cmp_gt(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.push(Node::CmpGt(a, b))
    }

    pub fn cmp_lt(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.push(Node::CmpLt(a, b))
    }

    pub fn select(&mut self, cond: NodeId, then_v: NodeId, else_v: NodeId) -> NodeId {
        self.push(Node::Select {
            cond,
            then_v,
            else_v,
        })
    }

    pub fn coalesce(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.push(Node::Coalesce(a, b))
    }

    pub fn is_valid(&mut self, x: NodeId) -> NodeId {
        self.push(Node::IsValid(x))
    }

    /// Intern `op` through its builder, so folding and canonicalization apply.
    fn insert(&mut self, op: Node) -> NodeId {
        match op {
            Op::Add(a, b) => self.add(a, b),
            Op::Sub(a, b) => self.sub(a, b),
            Op::Mul(a, b) => self.mul(a, b),
            Op::Div(a, b) => self.div(a, b),
            _ => self.push(op),
        }
    }

    /// Decode a compact binary IR stream produced by the JS/TS fluent builder or formula parser.
    ///
    /// Wire format:
    /// - `count: u16` (LE) number of nodes
    /// - For each node: `tag: u8` followed by fixed little-endian operands:
    ///   - `0 = Band(input_idx: u8, scale: f32, add_offset: f32)`
    ///   - `1 = Const(val: f32)`
    ///   - `2 = Add(a: u16, b: u16)`
    ///   - `3 = Sub(a: u16, b: u16)`
    ///   - `4 = Mul(a: u16, b: u16)`
    ///   - `5 = Div(a: u16, b: u16)`
    ///   - `6 = Abs(x: u16)`
    ///   - `7 = Sqrt(x: u16)`
    ///   - `8 = Log10(x: u16)`
    ///   - `9 = Clamp(x: u16, lo: f32, hi: f32)`
    ///   - `10 = CmpGt(a: u16, b: u16)`
    ///   - `11 = CmpLt(a: u16, b: u16)`
    ///   - `12 = Select(cond: u16, then_v: u16, else_v: u16)`
    ///   - `13 = Coalesce(a: u16, b: u16)`
    ///   - `14 = IsValid(x: u16)`
    ///
    /// The last decoded node is the root output. Bytes after it are rejected.
    pub fn decode_ir(bytes: &[u8]) -> Result<(Self, NodeId), CompileError> {
        let mut cur = 0usize;
        let read_u8 = |c: &mut usize| -> Result<u8, CompileError> {
            let b = *bytes
                .get(*c)
                .ok_or(CompileError::InvalidIr("unexpected EOF"))?;
            *c += 1;
            Ok(b)
        };
        let read_u16 = |c: &mut usize| -> Result<u16, CompileError> {
            let slice = bytes
                .get(*c..*c + 2)
                .ok_or(CompileError::InvalidIr("unexpected EOF reading u16"))?;
            *c += 2;
            Ok(u16::from_le_bytes([slice[0], slice[1]]))
        };
        let read_f32 = |c: &mut usize| -> Result<F32Bits, CompileError> {
            let slice = bytes
                .get(*c..*c + 4)
                .ok_or(CompileError::InvalidIr("unexpected EOF reading f32"))?;
            *c += 4;
            Ok(F32Bits::new(f32::from_le_bytes([
                slice[0], slice[1], slice[2], slice[3],
            ])))
        };

        let count = read_u16(&mut cur)? as usize;
        if count == 0 {
            return Err(CompileError::EmptyDag);
        }

        let mut dag = Dag::new();
        let mut id_map: Vec<NodeId> = Vec::with_capacity(count);

        for _ in 0..count {
            let tag = read_u8(&mut cur)?;
            let node = |c: &mut usize| -> Result<NodeId, CompileError> {
                id_map
                    .get(usize::from(read_u16(c)?))
                    .copied()
                    .ok_or(CompileError::InvalidIr("node reference out of range"))
            };
            // Struct and tuple fields are read in the order written: the wire order.
            let c = &mut cur;
            let op = match tag {
                0 => Op::Band {
                    input_idx: read_u8(c)?,
                    scale: read_f32(c)?,
                    add_offset: read_f32(c)?,
                },
                1 => Op::Const(read_f32(c)?),
                2 => Op::Add(node(c)?, node(c)?),
                3 => Op::Sub(node(c)?, node(c)?),
                4 => Op::Mul(node(c)?, node(c)?),
                5 => Op::Div(node(c)?, node(c)?),
                6 => Op::Abs(node(c)?),
                7 => Op::Sqrt(node(c)?),
                8 => Op::Log10(node(c)?),
                9 => Op::Clamp {
                    x: node(c)?,
                    lo: read_f32(c)?,
                    hi: read_f32(c)?,
                },
                10 => Op::CmpGt(node(c)?, node(c)?),
                11 => Op::CmpLt(node(c)?, node(c)?),
                12 => Op::Select {
                    cond: node(c)?,
                    then_v: node(c)?,
                    else_v: node(c)?,
                },
                13 => Op::Coalesce(node(c)?, node(c)?),
                14 => Op::IsValid(node(c)?),
                _ => return Err(CompileError::InvalidIr("unknown opcode tag")),
            };
            let id = dag.insert(op);
            id_map.push(id);
        }

        if cur != bytes.len() {
            return Err(CompileError::InvalidIr("trailing bytes after last node"));
        }

        let root = *id_map.last().ok_or(CompileError::EmptyDag)?;
        Ok((dag, root))
    }

    /// Compile the reachable subgraph rooted at `root` into register-allocated SIMD bytecode.
    /// Automatically reuses registers via liveness analysis (`last_use`).
    pub fn compile(&self, root: NodeId) -> Result<Program, CompileError> {
        self.compile_roots([root])
    }

    /// Allocate a single segment, keeping every channel live to the end. Identical
    /// roots can name the same output register. See [`gpu::compile_multi`] for
    /// automatic segmentation when the combined live set exceeds MAX_REGS.
    pub fn compile_multi(&self, roots: &[NodeId]) -> Result<Program, CompileError> {
        match roots {
            [r] => self.compile(*r),
            [r, g, b] => self.compile_roots([*r, *g, *b]),
            _ => Err(CompileError::InvalidProgram(
                "expected one or three outputs",
            )),
        }
    }

    fn compile_roots<const N: usize>(&self, roots: [NodeId; N]) -> Result<Program, CompileError> {
        // 1. Collect reachable nodes in topological order (since NodeIds are monotonically ordered,
        //    sorting reachable NodeIds is already a valid topological schedule!).
        let mut reachable = vec![false; self.nodes.len()];
        let mut stack = roots.to_vec();
        while let Some(id) = stack.pop() {
            let idx = id.0 as usize;
            if idx >= reachable.len() {
                return Err(CompileError::InvalidProgram("node out of range"));
            }
            if reachable[idx] {
                continue;
            }
            reachable[idx] = true;
            stack.extend(self.nodes[idx].operands().copied());
        }

        let order: Vec<NodeId> = (0..self.nodes.len())
            .filter(|&i| reachable[i])
            .map(|i| NodeId(i as u32))
            .collect();

        // 2. Compute last-use position in `order` for every node (liveness intervals).
        let mut last_use: BTreeMap<NodeId, usize> = BTreeMap::new();
        for (pos, &nid) in order.iter().enumerate() {
            for &child in self.nodes[nid.0 as usize].operands() {
                last_use.insert(child, pos);
            }
        }
        for root in roots {
            last_use.insert(root, order.len());
        }

        // 3. Linear-scan register allocation over `order` (at most MAX_REGS = 16 live registers).
        let mut node_reg: BTreeMap<NodeId, u8> = BTreeMap::new();
        let mut reg_in_use = [false; MAX_REGS];
        let mut max_reg = 0u8;
        let mut num_inputs = 0u16;
        let mut ratios = Vec::new();
        let mut insns: Vec<Insn> = Vec::with_capacity(order.len());

        for (pos, &nid) in order.iter().enumerate() {
            let node = self.nodes[nid.0 as usize];

            // Look up operand registers BEFORE freeing dead operands (allows safe in-place reuse).
            let op = node.map(|child| node_reg[&child]);

            // Free any child whose last use is THIS instruction!
            for child in node.operands() {
                if last_use.get(child).copied() == Some(pos) {
                    reg_in_use[usize::from(node_reg[child])] = false;
                }
            }

            // Allocate lowest free register for `dst`.
            let dst = reg_in_use
                .iter()
                .position(|&used| !used)
                .ok_or(CompileError::RegisterOverflow)? as u8;
            reg_in_use[dst as usize] = true;
            max_reg = max_reg.max(dst + 1);
            node_reg.insert(nid, dst);

            if let Op::Band { input_idx, .. } = op {
                num_inputs = num_inputs.max(u16::from(input_idx) + 1);
            }
            if matches!(op, Op::Div(..)) {
                if let Some(form) = LinearForm::recognize(&self.nodes, nid) {
                    ratios.push((pos, form));
                }
            }
            insns.push(Insn { dst, op });
        }

        // Recognize while SSA ids exist; register reuse discards the DAG.
        let linear_form = if N == 1 {
            LinearForm::recognize(&self.nodes, roots[0])
        } else {
            None
        };
        let mut outputs = [u8::MAX; 3];
        for (out, root) in outputs.iter_mut().zip(roots) {
            *out = node_reg[&root];
        }
        let program = Program {
            insns,
            outputs,
            num_regs: max_reg,
            num_inputs,
            linear_form,
            ratios,
        };
        debug_assert!(program.validate().is_ok(), "{program:?}");
        Ok(program)
    }
}

/// Ergonomic Rust expression tree that lowers into [`Dag`] with automatic CSE.
#[derive(Debug, Clone)]
pub struct Expr(pub Op<Box<Expr>>);

impl Expr {
    pub fn band(input_idx: u8) -> Self {
        Self::band_scaled(input_idx, 1.0, 0.0)
    }

    pub fn band_scaled(input_idx: u8, scale: f32, add_offset: f32) -> Self {
        Self(Op::Band {
            input_idx,
            scale: F32Bits::new(scale),
            add_offset: F32Bits::new(add_offset),
        })
    }

    pub fn constant(v: f32) -> Self {
        Self(Op::Const(F32Bits::new(v)))
    }

    pub fn add(a: Self, b: Self) -> Self {
        Self(Op::Add(Box::new(a), Box::new(b)))
    }

    pub fn sub(a: Self, b: Self) -> Self {
        Self(Op::Sub(Box::new(a), Box::new(b)))
    }

    pub fn mul(a: Self, b: Self) -> Self {
        Self(Op::Mul(Box::new(a), Box::new(b)))
    }

    pub fn div(a: Self, b: Self) -> Self {
        Self(Op::Div(Box::new(a), Box::new(b)))
    }

    /// Convenience helper built purely from primitives: `(a - b) / (a + b)`.
    /// CSE automatically deduplicates `a` and `b` so each band is loaded only once!
    pub fn norm_diff(a: Self, b: Self) -> Self {
        Self::div(Self::sub(a.clone(), b.clone()), Self::add(a, b))
    }

    pub fn abs(x: Self) -> Self {
        Self(Op::Abs(Box::new(x)))
    }

    pub fn sqrt(x: Self) -> Self {
        Self(Op::Sqrt(Box::new(x)))
    }

    pub fn log10(x: Self) -> Self {
        Self(Op::Log10(Box::new(x)))
    }

    pub fn clamp(x: Self, lo: f32, hi: f32) -> Self {
        Self(Op::Clamp {
            x: Box::new(x),
            lo: F32Bits::new(lo),
            hi: F32Bits::new(hi),
        })
    }

    pub fn cmp_gt(a: Self, b: Self) -> Self {
        Self(Op::CmpGt(Box::new(a), Box::new(b)))
    }

    pub fn cmp_lt(a: Self, b: Self) -> Self {
        Self(Op::CmpLt(Box::new(a), Box::new(b)))
    }

    pub fn select(cond: Self, then_v: Self, else_v: Self) -> Self {
        Self(Op::Select {
            cond: Box::new(cond),
            then_v: Box::new(then_v),
            else_v: Box::new(else_v),
        })
    }

    pub fn where_gt(lhs: Self, rhs: Self, then_v: Self, else_v: Self) -> Self {
        Self::select(Self::cmp_gt(lhs, rhs), then_v, else_v)
    }

    pub fn coalesce(a: Self, b: Self) -> Self {
        Self(Op::Coalesce(Box::new(a), Box::new(b)))
    }

    pub fn is_valid(x: Self) -> Self {
        Self(Op::IsValid(Box::new(x)))
    }

    pub fn lower(&self, dag: &mut Dag) -> NodeId {
        let op = self.0.each_ref().map(|child| child.lower(dag));
        dag.insert(op)
    }
}

/// Linear register-machine bytecode instruction executed over 256-lane SIMD chunks.
///
/// Register aliasing: `dst` may be the same register as any operand, and operands
/// may repeat. [`Dag::compile`] does this to reuse dead registers. An executor must
/// therefore read everything it needs from an operand (values, mask and summary)
/// before overwriting it through `dst`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Insn {
    pub dst: u8,
    pub op: Op<u8>,
}

/// Compiled expression program ready for `rg-kernel`. Every instance satisfies
/// [`Program::validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    insns: Vec<Insn>,
    outputs: [u8; 3],
    num_regs: u8,
    num_inputs: u16,
    linear_form: Option<LinearForm>,
    ratios: Vec<(usize, LinearForm)>,
}

/// A band load `(input + offset) * scale` used by a [`LinearForm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearBand {
    pub input: u8,
    pub scale: F32Bits,
    pub offset: F32Bits,
}

/// The terminal form `clamp?( [k * (l - r)] / )? (w0*l + w1*r + bias)` over at most two
/// bands, where the numerator (if any) is over the same two bands as the sum.
/// Without `right`, `weights[1]` is `1` and the sum is `w0*l + bias`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearForm {
    pub left: LinearBand,
    pub right: Option<LinearBand>,
    pub weights: [F32Bits; 2],
    pub bias: F32Bits,
    pub numerator_scale: Option<F32Bits>,
    pub bounds: Option<(F32Bits, F32Bits)>,
}

impl LinearForm {
    /// Match the form on SSA nodes (`nodes[id.0]`), identifying bands by node id.
    fn recognize(nodes: &[Node], root: NodeId) -> Option<Self> {
        let op = |id: NodeId| nodes[id.0 as usize];
        let constant_operand = |a: NodeId, b: NodeId| match (op(a), op(b)) {
            (Op::Const(v), _) => Some((b, v)),
            (_, Op::Const(v)) => Some((a, v)),
            _ => None,
        };
        let weighted = |id: NodeId| match op(id) {
            Op::Mul(a, b) => constant_operand(a, b),
            _ => Some((id, F32Bits::new(1.))),
        };
        let band = |id: NodeId| match op(id) {
            Op::Band {
                input_idx,
                scale,
                add_offset,
            } => Some(LinearBand {
                input: input_idx,
                scale,
                offset: add_offset,
            }),
            _ => None,
        };

        let mut cur = root;
        let mut bounds = None;
        if let Op::Clamp { x, lo, hi } = op(cur) {
            bounds = Some((lo, hi));
            cur = x;
        }

        // A ratio has a (possibly scaled) difference numerator and a linear
        // denominator over the same two bands. This includes EVI.
        let mut numerator = None;
        if let Op::Div(a, b) = op(cur) {
            let (diff, scale) = weighted(a)?;
            let Op::Sub(l, r) = op(diff) else {
                return None;
            };
            numerator = Some((l, r, scale));
            cur = b;
        }

        // Adding -0 is the IEEE identity for both signs of zero.
        let neg_zero = F32Bits::new(-0.);
        let (sum, bias) = match op(cur) {
            Op::Add(a, b) => constant_operand(a, b).unwrap_or((cur, neg_zero)),
            _ => (cur, neg_zero),
        };
        let (left, right, weights) = if let Op::Add(a, b) = op(sum) {
            let (mut left, mut lw) = weighted(a)?;
            let (mut right, mut rw) = weighted(b)?;
            if let Some((l, r, _)) = numerator {
                if (l, r) == (right, left) {
                    std::mem::swap(&mut left, &mut right);
                    std::mem::swap(&mut lw, &mut rw);
                } else if (l, r) != (left, right) {
                    return None;
                }
            }
            (band(left)?, Some(band(right)?), [lw, rw])
        } else {
            if numerator.is_some() {
                return None;
            }
            let (id, weight) = weighted(sum)?;
            (band(id)?, None, [weight, F32Bits::new(1.)])
        };
        Some(Self {
            left,
            right,
            weights,
            bias,
            numerator_scale: numerator.map(|(_, _, k)| k),
            bounds,
        })
    }
}

impl Program {
    /// Assemble hand-written bytecode, rejecting anything [`Program::validate`] does.
    pub fn new(
        insns: Vec<Insn>,
        output_reg: u8,
        num_regs: u8,
        num_inputs: u16,
    ) -> Result<Self, CompileError> {
        let mut program = Self {
            insns,
            outputs: [output_reg, u8::MAX, u8::MAX],
            num_regs,
            num_inputs,
            linear_form: None,
            ratios: Vec::new(),
        };
        program.validate()?;
        // Rename registers forward into SSA ids, one per definition, so hand-written
        // bytecode is recognized exactly like compiled bytecode.
        let mut def = [NodeId(0); MAX_REGS];
        let mut nodes = Vec::with_capacity(program.insns.len());
        for insn in &program.insns {
            nodes.push(insn.op.map(|r| def[usize::from(r)]));
            let id = NodeId(nodes.len() as u32 - 1);
            def[usize::from(insn.dst)] = id;
            if matches!(insn.op, Op::Div(..)) {
                if let Some(form) = LinearForm::recognize(&nodes, id) {
                    program.ratios.push((nodes.len() - 1, form));
                }
            }
        }
        program.linear_form = LinearForm::recognize(&nodes, def[usize::from(output_reg)]);
        Ok(program)
    }

    /// Retained allocations for bytecode and recognized ratio expressions.
    pub fn heap_bytes(&self) -> usize {
        self.insns.capacity() * size_of::<Insn>()
            + self.ratios.capacity() * size_of::<(usize, LinearForm)>()
    }

    pub fn insns(&self) -> &[Insn] {
        &self.insns
    }

    /// The linear/R32UI fast-path form of this program, recognized at construction.
    pub fn linear_form(&self) -> Option<&LinearForm> {
        self.linear_form.as_ref()
    }

    pub fn output_reg(&self) -> u8 {
        self.outputs[0]
    }

    /// Channel order. All registers remain live at segment end.
    pub fn outputs(&self) -> &[u8] {
        if self.outputs[1] == u8::MAX {
            &self.outputs[..1]
        } else {
            &self.outputs
        }
    }

    pub fn num_regs(&self) -> u8 {
        self.num_regs
    }

    /// Number of input rows an executor must bind.
    pub fn num_inputs(&self) -> u16 {
        self.num_inputs
    }

    /// Check that `num_regs <= MAX_REGS`, every register is below `num_regs`,
    /// every input index is below `num_inputs`, and every operand and the output
    /// are written by an earlier instruction.
    pub fn validate(&self) -> Result<(), CompileError> {
        use CompileError::InvalidProgram;
        if usize::from(self.num_regs) > MAX_REGS {
            return Err(InvalidProgram("too many registers"));
        }
        let mut defined = [false; MAX_REGS];
        for insn in &self.insns {
            for &r in insn.op.operands() {
                if r >= self.num_regs {
                    return Err(InvalidProgram("operand register out of range"));
                }
                if !defined[usize::from(r)] {
                    return Err(InvalidProgram("operand register used before definition"));
                }
            }
            if let Op::Band { input_idx, .. } = insn.op
                && u16::from(input_idx) >= self.num_inputs
            {
                return Err(InvalidProgram("input index out of range"));
            }
            if insn.dst >= self.num_regs {
                return Err(InvalidProgram("destination register out of range"));
            }
            defined[usize::from(insn.dst)] = true;
        }
        if self
            .outputs()
            .iter()
            .any(|&r| r >= self.num_regs || !defined[usize::from(r)])
        {
            return Err(InvalidProgram("output register is never defined"));
        }
        Ok(())
    }

    /// Compare executable instructions for reuse of previously evaluated results.
    /// Immediates compare by bits (see [`F32Bits`]).
    pub fn same_bytecode(&self, other: &Self) -> bool {
        self == other
    }

    /// Lower an `Expr` into an SSA `Dag` (with automatic CSE & constant folding) and compile.
    pub fn compile(expr: &Expr) -> Result<Self, CompileError> {
        let mut dag = Dag::new();
        let root = expr.lower(&mut dag);
        dag.compile(root)
    }

    /// Decode binary IR bytes into an SSA `Dag` (with CSE) and compile.
    pub fn compile_ir(bytes: &[u8]) -> Result<Self, CompileError> {
        let (dag, root) = Dag::decode_ir(bytes)?;
        dag.compile(root)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(hex: &str) -> Vec<u8> {
        let digits: Vec<u8> = hex
            .chars()
            .filter_map(|c| c.to_digit(16))
            .map(|d| d as u8)
            .collect();
        digits
            .chunks(2)
            .map(|pair| pair[0] << 4 | pair[1])
            .collect()
    }

    /// The wire format is shared with `js/host/expr.js`. Do not regenerate these
    /// bytes to make a failure pass: a mismatch means the format drifted.
    #[test]
    fn decode_ir_golden_bytes() {
        // clamp((b1 - b0) / (b1 + b0), -1, 1), bands scaled by 0.5 with offset -1000.
        let ndvi = unhex(
            "0600
             00 01 0000003f 00007ac4
             00 00 0000003f 00007ac4
             03 0000 0100
             02 0000 0100
             05 0200 0300
             09 0400 000080bf 0000803f",
        );
        let (dag, root) = Dag::decode_ir(&ndvi).unwrap();
        let mut want = Dag::new();
        let nir = want.band_scaled(1, 0.5, -1000.0);
        let red = want.band_scaled(0, 0.5, -1000.0);
        let diff = want.sub(nir, red);
        let sum = want.add(nir, red);
        let ratio = want.div(diff, sum);
        let want_root = want.clamp(ratio, -1.0, 1.0);
        assert_eq!((dag.nodes(), root), (want.nodes(), want_root));

        // Every opcode once, in tag order after the two leaves.
        let all = unhex(
            "0f00
             00 07 00000040 0000c03f
             01 00004040
             02 0000 0100
             03 0200 0000
             04 0300 0100
             05 0400 0200
             06 0500
             07 0600
             08 0700
             09 0800 000000c0 00002041
             0a 0900 0100
             0b 0a00 0000
             0c 0b00 0a00 0900
             0d 0c00 0100
             0e 0d00",
        );
        let (dag, root) = Dag::decode_ir(&all).unwrap();
        let mut want = Dag::new();
        let band = want.band_scaled(7, 2.0, 1.5);
        let three = want.constant(3.0);
        let add = want.add(band, three);
        let sub = want.sub(add, band);
        let mul = want.mul(sub, three);
        let div = want.div(mul, add);
        let abs = want.abs(div);
        let sqrt = want.sqrt(abs);
        let log = want.log10(sqrt);
        let clamp = want.clamp(log, -2.0, 10.0);
        let gt = want.cmp_gt(clamp, three);
        let lt = want.cmp_lt(gt, band);
        let select = want.select(lt, gt, clamp);
        let coalesce = want.coalesce(select, three);
        let want_root = want.is_valid(coalesce);
        assert_eq!((dag.nodes(), root), (want.nodes(), want_root));
        assert_eq!(dag.nodes().len(), 15);
    }

    #[test]
    fn last_u8_expression_slot_requires_256_bindings() {
        let program = Program::compile(&Expr::band(255)).unwrap();
        assert_eq!(program.num_inputs(), 256);
    }

    #[test]
    fn decode_ir_rejects_trailing_bytes() {
        // One node: Const(1.0).
        let mut ir = vec![1, 0, 1];
        ir.extend_from_slice(&1.0f32.to_le_bytes());
        assert!(Dag::decode_ir(&ir).is_ok());

        ir.push(0xff);
        assert!(matches!(
            Dag::decode_ir(&ir),
            Err(CompileError::InvalidIr("trailing bytes after last node"))
        ));
    }

    #[test]
    fn same_bytecode_compares_float_immediate_bits() {
        let constant = |v| Program::compile(&Expr::constant(v)).unwrap();
        assert!(!constant(-0.0).same_bytecode(&constant(0.0)));
        let nan = f32::from_bits(0x7fc0_0001);
        assert!(constant(nan).same_bytecode(&constant(nan)));
        assert!(!constant(nan).same_bytecode(&constant(f32::from_bits(0x7fc0_0002))));
    }

    #[test]
    fn primitive_ndvi_deduplicates_band_loads_via_cse() {
        let red = Expr::band_scaled(0, 1.0, -1000.0);
        let nir = Expr::band_scaled(1, 1.0, -1000.0);
        // Written purely from primitives: (nir - red) / (nir + red)
        let ndvi = Expr::div(Expr::sub(nir.clone(), red.clone()), Expr::add(nir, red));
        let prog = Program::compile(&ndvi).unwrap();

        let loads = prog
            .insns()
            .iter()
            .filter(|i| matches!(i.op, Op::Band { .. }))
            .count();
        assert_eq!(
            loads,
            2,
            "CSE must load each band exactly once: {:?}",
            prog.insns()
        );
        assert_eq!(prog.insns().len(), 5, "expected 2 loads + sub + add + div");
        assert!(
            prog.num_regs() <= 4,
            "expected tight regalloc, got {}",
            prog.num_regs()
        );
    }

    #[test]
    fn validate_rejects_malformed_programs() {
        let load = |dst, input_idx| Insn {
            dst,
            op: Op::Band {
                input_idx,
                scale: F32Bits::new(1.0),
                add_offset: F32Bits::new(0.0),
            },
        };
        let abs = |dst, a| Insn {
            dst,
            op: Op::Abs(a),
        };
        let reject = |insns: Vec<Insn>, output, regs, inputs, why: &str| {
            let got = Program::new(insns, output, regs, inputs);
            assert!(
                matches!(got, Err(CompileError::InvalidProgram(m)) if m == why),
                "want {why:?}, got {got:?}"
            );
        };

        // Destination aliasing an operand is legal.
        assert!(Program::new(vec![load(0, 0), abs(0, 0)], 0, 1, 1).is_ok());

        reject(
            vec![load(0, 0)],
            0,
            MAX_REGS as u8 + 1,
            1,
            "too many registers",
        );
        reject(
            vec![load(1, 0)],
            0,
            1,
            1,
            "destination register out of range",
        );
        reject(
            vec![load(0, 0), abs(0, 1)],
            0,
            1,
            1,
            "operand register out of range",
        );
        reject(vec![load(0, 1)], 0, 1, 1, "input index out of range");
        reject(
            vec![load(0, 0), abs(0, 1)],
            0,
            2,
            1,
            "operand register used before definition",
        );
        reject(
            vec![abs(0, 0)],
            0,
            1,
            0,
            "operand register used before definition",
        );
        reject(
            vec![load(0, 0)],
            1,
            2,
            1,
            "output register is never defined",
        );
        reject(vec![], 0, 0, 0, "output register is never defined");
        // Every operand position is checked, not only the first.
        let select = Insn {
            dst: 0,
            op: Op::Select {
                cond: 0,
                then_v: 0,
                else_v: 1,
            },
        };
        reject(
            vec![load(0, 0), select],
            0,
            2,
            1,
            "operand register used before definition",
        );
    }

    /// `js/host/expr.js` and `decode_ir` must agree on every opcode number.
    #[test]
    fn js_opcode_table_matches_decode_ir() {
        let js = include_str!("../../../js/host/expr.js");
        let (_, table) = js
            .split_once("const TAG = {")
            .expect("TAG table in expr.js");
        let (table, _) = table.split_once("};").expect("end of TAG table");
        let tags: Vec<(&str, u8)> = table
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
            .map(|entry| {
                let (name, tag) = entry.split_once(':').expect("NAME: number");
                (name.trim(), tag.trim().parse().expect("opcode number"))
            })
            .collect();

        // Two distinct band leaves, so no binary op can be constant-folded.
        let leaves = unhex("00 00 0000803f 00000000  00 01 0000803f 00000000");
        for &(name, tag) in &tags {
            let (operands, want): (&str, fn(Node) -> bool) = match name {
                "BAND" => ("02 0000803f 00000000", |n| {
                    matches!(n, Op::Band { input_idx: 2, .. })
                }),
                "CONST" => ("0000803f", |n| matches!(n, Op::Const(_))),
                "ADD" => ("0000 0100", |n| matches!(n, Op::Add(..))),
                "SUB" => ("0000 0100", |n| matches!(n, Op::Sub(..))),
                "MUL" => ("0000 0100", |n| matches!(n, Op::Mul(..))),
                "DIV" => ("0000 0100", |n| matches!(n, Op::Div(..))),
                "ABS" => ("0000", |n| matches!(n, Op::Abs(_))),
                "SQRT" => ("0000", |n| matches!(n, Op::Sqrt(_))),
                "LOG10" => ("0000", |n| matches!(n, Op::Log10(_))),
                "CLAMP" => ("0000 00000000 0000803f", |n| matches!(n, Op::Clamp { .. })),
                "CMP_GT" => ("0000 0100", |n| matches!(n, Op::CmpGt(..))),
                "CMP_LT" => ("0000 0100", |n| matches!(n, Op::CmpLt(..))),
                "SELECT" => ("0000 0100 0000", |n| matches!(n, Op::Select { .. })),
                "COALESCE" => ("0000 0100", |n| matches!(n, Op::Coalesce(..))),
                "IS_VALID" => ("0000", |n| matches!(n, Op::IsValid(_))),
                _ => panic!("expr.js has an opcode unknown to this test: {name}"),
            };
            let mut ir = vec![3, 0];
            ir.extend(&leaves);
            ir.push(tag);
            ir.extend(unhex(operands));
            let (dag, root) = Dag::decode_ir(&ir).unwrap_or_else(|e| panic!("{name}={tag}: {e}"));
            let node = dag.nodes()[root.0 as usize];
            assert!(want(node), "{name}={tag} decoded as {node:?}");
            let program = dag.compile(root).unwrap();
            let gpu = gpu::encode_gpu(&program).unwrap();
            let last = gpu::GPU_HEADER_WORDS + (program.insns().len() - 1) * gpu::GPU_INSN_WORDS;
            assert_eq!(gpu.words()[last] as u8, tag, "{name} GPU wire tag");
        }

        let mut numbers: Vec<u8> = tags.iter().map(|&(_, tag)| tag).collect();
        numbers.sort_unstable();
        assert_eq!(numbers, (0..15).collect::<Vec<u8>>(), "expr.js opcodes");
        assert!(matches!(
            Dag::decode_ir(&[1, 0, 15]),
            Err(CompileError::InvalidIr("unknown opcode tag"))
        ));
    }

    #[cfg(not(feature = "stencils"))]
    #[test]
    fn spatial_envelope_cleanly_rejected_without_stencils_feature() {
        // Spatial envelope: u16=0, version=1, count=2, band(0), slope(0).
        let spatial_ir = unhex("0000 01 0200 00 00 0000803f 00000000 13 0000");
        assert!(matches!(
            Program::compile_ir(&spatial_ir),
            Err(CompileError::EmptyDag)
        ));
    }
}

//! Arena-indexed SSA DAG, automatic Common Subexpression Elimination (CSE),
//! constant folding, liveness-based register allocation, and compact binary IR decoding.
//!
//! Users compose expressions from primitives (`+`, `-`, `*`, `/`, `clamp`, `abs`, `sqrt`,
//! `log10`, `where`, `coalesce`, etc.); the compiler deduplicates band loads via CSE and
//! compiles to register-allocated 256-lane SIMD bytecode.

use std::collections::BTreeMap;
use thiserror::Error;

pub const MAX_REGS: usize = 16;

#[derive(Debug, Error)]
pub enum CompileError {
    #[error("expression requires more than {MAX_REGS} live registers")]
    RegisterOverflow,
    #[error("empty SSA DAG")]
    EmptyDag,
    #[error("invalid binary IR: {0}")]
    InvalidIr(&'static str),
}

/// Handle to an immutable SSA node inside a [`Dag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// Canonical, hashable/orderable SSA node (floats keyed by `to_bits()` for deterministic CSE).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Node {
    Band {
        input_idx: u8,
        scale_bits: u32,
        add_offset_bits: u32,
    },
    Const(u32),
    Add(NodeId, NodeId),
    Sub(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Div(NodeId, NodeId),
    Abs(NodeId),
    Sqrt(NodeId),
    Log10(NodeId),
    Clamp {
        x: NodeId,
        lo_bits: u32,
        hi_bits: u32,
    },
    /// `lhs > rhs` -> `1.0` else `0.0` (with `va & vb`).
    CmpGt(NodeId, NodeId),
    /// `lhs < rhs` -> `1.0` else `0.0` (with `va & vb`).
    CmpLt(NodeId, NodeId),
    /// Where `cond != 0.0`, pick `then_v`, else `else_v`. Validity: `v_cond & select(c, v_then, v_else)`.
    Select {
        cond: NodeId,
        then_v: NodeId,
        else_v: NodeId,
    },
    /// Pick `a` where valid, else `b`. Validity: `va | vb`.
    Coalesce(NodeId, NodeId),
    /// `1.0` where `x` is valid, `0.0` where invalid; result is always valid.
    IsValid(NodeId),
}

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
            scale_bits: scale.to_bits(),
            add_offset_bits: add_offset.to_bits(),
        })
    }

    pub fn constant(&mut self, v: f32) -> NodeId {
        self.push(Node::Const(v.to_bits()))
    }

    pub fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        if let (Node::Const(ab), Node::Const(bb)) = (self.nodes[a.0 as usize], self.nodes[b.0 as usize]) {
            return self.constant(f32::from_bits(ab) + f32::from_bits(bb));
        }
        // Canonicalize commutative operand order for better CSE.
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.push(Node::Add(x, y))
    }

    pub fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        if let (Node::Const(ab), Node::Const(bb)) = (self.nodes[a.0 as usize], self.nodes[b.0 as usize]) {
            return self.constant(f32::from_bits(ab) - f32::from_bits(bb));
        }
        self.push(Node::Sub(a, b))
    }

    pub fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        if let (Node::Const(ab), Node::Const(bb)) = (self.nodes[a.0 as usize], self.nodes[b.0 as usize]) {
            return self.constant(f32::from_bits(ab) * f32::from_bits(bb));
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.push(Node::Mul(x, y))
    }

    pub fn div(&mut self, a: NodeId, b: NodeId) -> NodeId {
        if let (Node::Const(ab), Node::Const(bb)) = (self.nodes[a.0 as usize], self.nodes[b.0 as usize]) {
            let denom = f32::from_bits(bb);
            if denom != 0.0 {
                return self.constant(f32::from_bits(ab) / denom);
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
            lo_bits: lo.to_bits(),
            hi_bits: hi.to_bits(),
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
    /// The last decoded node is the root output. Bytes after it are rejected.
    pub fn decode_ir(bytes: &[u8]) -> Result<(Self, NodeId), CompileError> {
        let mut cur = 0usize;
        let read_u8 = |c: &mut usize| -> Result<u8, CompileError> {
            let b = *bytes.get(*c).ok_or(CompileError::InvalidIr("unexpected EOF"))?;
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
        let read_f32 = |c: &mut usize| -> Result<f32, CompileError> {
            let slice = bytes
                .get(*c..*c + 4)
                .ok_or(CompileError::InvalidIr("unexpected EOF reading f32"))?;
            *c += 4;
            Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
        };

        let count = read_u16(&mut cur)? as usize;
        if count == 0 {
            return Err(CompileError::EmptyDag);
        }

        let mut dag = Dag::new();
        let mut id_map: Vec<NodeId> = Vec::with_capacity(count);
        let resolve = |idx: u16, map: &[NodeId]| -> Result<NodeId, CompileError> {
            map.get(idx as usize)
                .copied()
                .ok_or(CompileError::InvalidIr("node reference out of range"))
        };

        for _ in 0..count {
            let tag = read_u8(&mut cur)?;
            let id = match tag {
                0 => {
                    let inp = read_u8(&mut cur)?;
                    let scale = read_f32(&mut cur)?;
                    let offset = read_f32(&mut cur)?;
                    dag.band_scaled(inp, scale, offset)
                }
                1 => {
                    let v = read_f32(&mut cur)?;
                    dag.constant(v)
                }
                2 => {
                    let a = resolve(read_u16(&mut cur)?, &id_map)?;
                    let b = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.add(a, b)
                }
                3 => {
                    let a = resolve(read_u16(&mut cur)?, &id_map)?;
                    let b = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.sub(a, b)
                }
                4 => {
                    let a = resolve(read_u16(&mut cur)?, &id_map)?;
                    let b = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.mul(a, b)
                }
                5 => {
                    let a = resolve(read_u16(&mut cur)?, &id_map)?;
                    let b = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.div(a, b)
                }
                6 => {
                    let x = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.abs(x)
                }
                7 => {
                    let x = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.sqrt(x)
                }
                8 => {
                    let x = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.log10(x)
                }
                9 => {
                    let x = resolve(read_u16(&mut cur)?, &id_map)?;
                    let lo = read_f32(&mut cur)?;
                    let hi = read_f32(&mut cur)?;
                    dag.clamp(x, lo, hi)
                }
                10 => {
                    let a = resolve(read_u16(&mut cur)?, &id_map)?;
                    let b = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.cmp_gt(a, b)
                }
                11 => {
                    let a = resolve(read_u16(&mut cur)?, &id_map)?;
                    let b = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.cmp_lt(a, b)
                }
                12 => {
                    let cond = resolve(read_u16(&mut cur)?, &id_map)?;
                    let tv = resolve(read_u16(&mut cur)?, &id_map)?;
                    let ev = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.select(cond, tv, ev)
                }
                13 => {
                    let a = resolve(read_u16(&mut cur)?, &id_map)?;
                    let b = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.coalesce(a, b)
                }
                14 => {
                    let x = resolve(read_u16(&mut cur)?, &id_map)?;
                    dag.is_valid(x)
                }
                _ => return Err(CompileError::InvalidIr("unknown opcode tag")),
            };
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
        // 1. Collect reachable nodes in topological order (since NodeIds are monotonically ordered,
        //    sorting reachable NodeIds is already a valid topological schedule!).
        let mut reachable = vec![false; self.nodes.len()];
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            let idx = id.0 as usize;
            if reachable[idx] {
                continue;
            }
            reachable[idx] = true;
            for child in node_children(self.nodes[idx]) {
                stack.push(child);
            }
        }

        let order: Vec<NodeId> = (0..self.nodes.len())
            .filter(|&i| reachable[i])
            .map(|i| NodeId(i as u32))
            .collect();

        // 2. Compute last-use position in `order` for every node (liveness intervals).
        let mut last_use: BTreeMap<NodeId, usize> = BTreeMap::new();
        for (pos, &nid) in order.iter().enumerate() {
            for child in node_children(self.nodes[nid.0 as usize]) {
                last_use.insert(child, pos);
            }
        }
        last_use.insert(root, order.len());

        // 3. Linear-scan register allocation over `order` (at most MAX_REGS = 16 live registers).
        let mut node_reg: BTreeMap<NodeId, u8> = BTreeMap::new();
        let mut reg_in_use = [false; MAX_REGS];
        let mut max_reg = 0u8;
        let mut num_inputs = 0u16;
        let mut insns: Vec<Insn> = Vec::with_capacity(order.len());

        for (pos, &nid) in order.iter().enumerate() {
            let node = self.nodes[nid.0 as usize];

            // Look up operand registers BEFORE freeing dead operands (allows safe in-place reuse).
            let children = node_children(node);
            let child_regs: Vec<u8> = children.iter().map(|c| node_reg[c]).collect();

            // Free any child whose last use is THIS instruction!
            for (c, &r) in children.iter().zip(&child_regs) {
                if last_use.get(c).copied() == Some(pos) {
                    reg_in_use[r as usize] = false;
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

            let insn = match node {
                Node::Band {
                    input_idx,
                    scale_bits,
                    add_offset_bits,
                } => {
                    num_inputs = num_inputs.max(u16::from(input_idx) + 1);
                    Insn::LoadBand {
                        dst,
                        input_idx,
                        scale: f32::from_bits(scale_bits),
                        add_offset: f32::from_bits(add_offset_bits),
                    }
                }
                Node::Const(bits) => Insn::Splat {
                    dst,
                    val: f32::from_bits(bits),
                },
                Node::Add(_, _) => Insn::Add {
                    dst,
                    a: child_regs[0],
                    b: child_regs[1],
                },
                Node::Sub(_, _) => Insn::Sub {
                    dst,
                    a: child_regs[0],
                    b: child_regs[1],
                },
                Node::Mul(_, _) => Insn::Mul {
                    dst,
                    a: child_regs[0],
                    b: child_regs[1],
                },
                Node::Div(_, _) => Insn::Div {
                    dst,
                    a: child_regs[0],
                    b: child_regs[1],
                },
                Node::Abs(_) => Insn::Abs {
                    dst,
                    a: child_regs[0],
                },
                Node::Sqrt(_) => Insn::Sqrt {
                    dst,
                    a: child_regs[0],
                },
                Node::Log10(_) => Insn::Log10 {
                    dst,
                    a: child_regs[0],
                },
                Node::Clamp { lo_bits, hi_bits, .. } => Insn::Clamp {
                    dst,
                    a: child_regs[0],
                    lo: f32::from_bits(lo_bits),
                    hi: f32::from_bits(hi_bits),
                },
                Node::CmpGt(_, _) => Insn::CmpGt {
                    dst,
                    a: child_regs[0],
                    b: child_regs[1],
                },
                Node::CmpLt(_, _) => Insn::CmpLt {
                    dst,
                    a: child_regs[0],
                    b: child_regs[1],
                },
                Node::Select { .. } => Insn::Select {
                    dst,
                    cond: child_regs[0],
                    then_v: child_regs[1],
                    else_v: child_regs[2],
                },
                Node::Coalesce(_, _) => Insn::Coalesce {
                    dst,
                    a: child_regs[0],
                    b: child_regs[1],
                },
                Node::IsValid(_) => Insn::IsValid {
                    dst,
                    a: child_regs[0],
                },
            };
            insns.push(insn);
        }

        Ok(Program {
            insns,
            output_reg: node_reg[&root],
            num_regs: max_reg,
            num_inputs,
        })
    }
}

fn node_children(node: Node) -> Vec<NodeId> {
    match node {
        Node::Band { .. } | Node::Const(_) => Vec::new(),
        Node::Abs(x) | Node::Sqrt(x) | Node::Log10(x) | Node::Clamp { x, .. } | Node::IsValid(x) => {
            vec![x]
        }
        Node::Add(a, b)
        | Node::Sub(a, b)
        | Node::Mul(a, b)
        | Node::Div(a, b)
        | Node::CmpGt(a, b)
        | Node::CmpLt(a, b)
        | Node::Coalesce(a, b) => vec![a, b],
        Node::Select {
            cond,
            then_v,
            else_v,
        } => vec![cond, then_v, else_v],
    }
}

/// Ergonomic Rust expression tree that lowers into [`Dag`] with automatic CSE.
#[derive(Debug, Clone)]
pub enum Expr {
    Band {
        input_idx: u8,
        scale: f32,
        add_offset: f32,
    },
    Const(f32),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Abs(Box<Expr>),
    Sqrt(Box<Expr>),
    Log10(Box<Expr>),
    Clamp {
        x: Box<Expr>,
        lo: f32,
        hi: f32,
    },
    CmpGt(Box<Expr>, Box<Expr>),
    CmpLt(Box<Expr>, Box<Expr>),
    Select {
        cond: Box<Expr>,
        then_v: Box<Expr>,
        else_v: Box<Expr>,
    },
    Coalesce(Box<Expr>, Box<Expr>),
    IsValid(Box<Expr>),
}

impl Expr {
    pub fn band(input_idx: u8) -> Self {
        Self::Band {
            input_idx,
            scale: 1.0,
            add_offset: 0.0,
        }
    }

    pub fn band_scaled(input_idx: u8, scale: f32, add_offset: f32) -> Self {
        Self::Band {
            input_idx,
            scale,
            add_offset,
        }
    }

    pub fn constant(v: f32) -> Self {
        Self::Const(v)
    }

    pub fn add(a: Self, b: Self) -> Self {
        Self::Add(Box::new(a), Box::new(b))
    }

    pub fn sub(a: Self, b: Self) -> Self {
        Self::Sub(Box::new(a), Box::new(b))
    }

    pub fn mul(a: Self, b: Self) -> Self {
        Self::Mul(Box::new(a), Box::new(b))
    }

    pub fn div(a: Self, b: Self) -> Self {
        Self::Div(Box::new(a), Box::new(b))
    }

    /// Convenience helper built purely from primitives: `(a - b) / (a + b)`.
    /// CSE automatically deduplicates `a` and `b` so each band is loaded only once!
    pub fn norm_diff(a: Self, b: Self) -> Self {
        Self::div(Self::sub(a.clone(), b.clone()), Self::add(a, b))
    }

    pub fn abs(x: Self) -> Self {
        Self::Abs(Box::new(x))
    }

    pub fn sqrt(x: Self) -> Self {
        Self::Sqrt(Box::new(x))
    }

    pub fn log10(x: Self) -> Self {
        Self::Log10(Box::new(x))
    }

    pub fn clamp(x: Self, lo: f32, hi: f32) -> Self {
        Self::Clamp {
            x: Box::new(x),
            lo,
            hi,
        }
    }

    pub fn where_gt(lhs: Self, rhs: Self, then_v: Self, else_v: Self) -> Self {
        Self::Select {
            cond: Box::new(Self::CmpGt(Box::new(lhs), Box::new(rhs))),
            then_v: Box::new(then_v),
            else_v: Box::new(else_v),
        }
    }

    pub fn coalesce(a: Self, b: Self) -> Self {
        Self::Coalesce(Box::new(a), Box::new(b))
    }

    pub fn lower(&self, dag: &mut Dag) -> NodeId {
        match self {
            Self::Band {
                input_idx,
                scale,
                add_offset,
            } => dag.band_scaled(*input_idx, *scale, *add_offset),
            Self::Const(v) => dag.constant(*v),
            Self::Add(a, b) => {
                let ra = a.lower(dag);
                let rb = b.lower(dag);
                dag.add(ra, rb)
            }
            Self::Sub(a, b) => {
                let ra = a.lower(dag);
                let rb = b.lower(dag);
                dag.sub(ra, rb)
            }
            Self::Mul(a, b) => {
                let ra = a.lower(dag);
                let rb = b.lower(dag);
                dag.mul(ra, rb)
            }
            Self::Div(a, b) => {
                let ra = a.lower(dag);
                let rb = b.lower(dag);
                dag.div(ra, rb)
            }
            Self::Abs(x) => {
                let rx = x.lower(dag);
                dag.abs(rx)
            }
            Self::Sqrt(x) => {
                let rx = x.lower(dag);
                dag.sqrt(rx)
            }
            Self::Log10(x) => {
                let rx = x.lower(dag);
                dag.log10(rx)
            }
            Self::Clamp { x, lo, hi } => {
                let rx = x.lower(dag);
                dag.clamp(rx, *lo, *hi)
            }
            Self::CmpGt(a, b) => {
                let ra = a.lower(dag);
                let rb = b.lower(dag);
                dag.cmp_gt(ra, rb)
            }
            Self::CmpLt(a, b) => {
                let ra = a.lower(dag);
                let rb = b.lower(dag);
                dag.cmp_lt(ra, rb)
            }
            Self::Select {
                cond,
                then_v,
                else_v,
            } => {
                let rc = cond.lower(dag);
                let rt = then_v.lower(dag);
                let re = else_v.lower(dag);
                dag.select(rc, rt, re)
            }
            Self::Coalesce(a, b) => {
                let ra = a.lower(dag);
                let rb = b.lower(dag);
                dag.coalesce(ra, rb)
            }
            Self::IsValid(x) => {
                let rx = x.lower(dag);
                dag.is_valid(rx)
            }
        }
    }
}

/// Linear register-machine bytecode instruction executed over 256-lane SIMD chunks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Insn {
    LoadBand {
        dst: u8,
        input_idx: u8,
        scale: f32,
        add_offset: f32,
    },
    Splat {
        dst: u8,
        val: f32,
    },
    Add {
        dst: u8,
        a: u8,
        b: u8,
    },
    Sub {
        dst: u8,
        a: u8,
        b: u8,
    },
    Mul {
        dst: u8,
        a: u8,
        b: u8,
    },
    Div {
        dst: u8,
        a: u8,
        b: u8,
    },
    Abs {
        dst: u8,
        a: u8,
    },
    Sqrt {
        dst: u8,
        a: u8,
    },
    Log10 {
        dst: u8,
        a: u8,
    },
    Clamp {
        dst: u8,
        a: u8,
        lo: f32,
        hi: f32,
    },
    CmpGt {
        dst: u8,
        a: u8,
        b: u8,
    },
    CmpLt {
        dst: u8,
        a: u8,
        b: u8,
    },
    Select {
        dst: u8,
        cond: u8,
        then_v: u8,
        else_v: u8,
    },
    Coalesce {
        dst: u8,
        a: u8,
        b: u8,
    },
    IsValid {
        dst: u8,
        a: u8,
    },
}

/// Compiled expression program ready for `rg-kernel`.
#[derive(Debug, Clone)]
pub struct Program {
    pub insns: Vec<Insn>,
    pub output_reg: u8,
    pub num_regs: u8,
    pub num_inputs: u16,
}

impl Program {
    /// Compare executable instructions for reuse of previously evaluated results.
    pub fn same_bytecode(&self, other: &Self) -> bool {
        // Move immediate values into integer fields to preserve signed zeros
        // and NaN payloads in the equality comparison.
        fn key(mut op: Insn) -> (Insn, [u32; 2]) {
            let take_bits = |v: &mut f32| std::mem::take(v).to_bits();
            let bits = match &mut op {
                Insn::LoadBand { scale, add_offset, .. } => [take_bits(scale), take_bits(add_offset)],
                Insn::Clamp { lo, hi, .. } => [take_bits(lo), take_bits(hi)],
                Insn::Splat { val, .. } => [take_bits(val), 0],
                _ => [0; 2],
            };
            (op, bits)
        }
        self.output_reg == other.output_reg
            && self.num_inputs == other.num_inputs
            && self.num_regs == other.num_regs
            && self.insns.len() == other.insns.len()
            && self
                .insns
                .iter()
                .zip(&other.insns)
                .all(|(a, b)| key(*a) == key(*b))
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

    #[test]
    fn last_u8_expression_slot_requires_256_bindings() {
        let program = Program::compile(&Expr::band(255)).unwrap();
        assert_eq!(program.num_inputs, 256);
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
        let constant = |v| Program::compile(&Expr::Const(v)).unwrap();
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
            .insns
            .iter()
            .filter(|i| matches!(i, Insn::LoadBand { .. }))
            .count();
        assert_eq!(loads, 2, "CSE must load each band exactly once: {:?}", prog.insns);
        assert_eq!(prog.insns.len(), 5, "expected 2 loads + sub + add + div");
        assert!(prog.num_regs <= 4, "expected tight regalloc, got {}", prog.num_regs);
    }
}

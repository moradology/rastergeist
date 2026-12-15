//! Spatial expression IR, stage partitioning, halo propagation, and wire decoding.
//!
//! Spatial expressions keep stencil operations completely outside the pointwise
//! [`Op`] instruction set so the existing bytecode VM, SIMD kernels, and GPU ABI
//! remain untouched. A spatial expression is lowered into a topological DAG of
//! [`Stage`]s — alternating pointwise [`Program`]s and single-input [`Stencil`]s —
//! with exact per-stage and per-input halo requirements propagated backwards from
//! the root.

use std::collections::BTreeMap;

use crate::{CompileError, Dag, F32Bits, NodeId, Op, Program};

/// Wire format version for the spatial IR envelope (`0u16`, `version: u8`, `count: u16`, ...).
pub const SPATIAL_WIRE_VERSION: u8 = 1;

/// Maximum allowed radius for any single stencil operator (up to a 129×129 window).
pub const MAX_STENCIL_RADIUS: u16 = 64;

/// Maximum allowed cumulative halo across nested stencil stages.
pub const MAX_EFFECTIVE_HALO: u32 = 256;

/// Maximum allowed cumulative compiled instructions across all stages of a [`SpatialProgram`].
pub const MAX_SPATIAL_INSNS: usize = 65_536;

/// Handle to an immutable SSA node inside a [`SpatialDag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpatialNodeId(pub u32);

/// Handle to a compiled [`Stage`] inside a [`SpatialProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StageId(pub u32);

/// Scalar spatial neighborhood operator applied to a single producer stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stencil {
    Mean { radius: u16 },
    Min { radius: u16 },
    Max { radius: u16 },
    Std { radius: u16 },

    Slope,
    Aspect,
    Tri,
    Tpi { radius: u16 },
    Roughness,

    Lee { radius: u16, looks: F32Bits },
    GammaMap { radius: u16, looks: F32Bits },
}

impl Stencil {
    /// Neighborhood radius in pixels (window diameter is `2 * radius + 1`).
    #[inline]
    pub const fn radius(self) -> u16 {
        match self {
            Self::Mean { radius }
            | Self::Min { radius }
            | Self::Max { radius }
            | Self::Std { radius }
            | Self::Tpi { radius }
            | Self::Lee { radius, .. }
            | Self::GammaMap { radius, .. } => radius,
            Self::Slope | Self::Aspect | Self::Tri | Self::Roughness => 1,
        }
    }

    /// Whether this stencil requires physical ground spacing (`dx_m`, `dy_m`) from
    /// the resolved IFD georeferencing.
    #[inline]
    pub const fn requires_spacing(self) -> bool {
        matches!(self, Self::Slope | Self::Aspect)
    }

    /// Spatial wire opcode tag (`15..=25`).
    #[inline]
    pub const fn wire_tag(self) -> u8 {
        match self {
            Self::Mean { .. } => 15,
            Self::Min { .. } => 16,
            Self::Max { .. } => 17,
            Self::Std { .. } => 18,
            Self::Slope => 19,
            Self::Aspect => 20,
            Self::Tri => 21,
            Self::Tpi { .. } => 22,
            Self::Roughness => 23,
            Self::Lee { .. } => 24,
            Self::GammaMap { .. } => 25,
        }
    }

    /// Validate stencil radius and operator parameters.
    pub fn validate(self) -> Result<(), CompileError> {
        let r = self.radius();
        if r == 0 {
            return Err(CompileError::InvalidProgram(
                "stencil radius must be positive",
            ));
        }
        if r > MAX_STENCIL_RADIUS {
            return Err(CompileError::InvalidProgram(
                "stencil radius exceeds maximum",
            ));
        }
        match self {
            Self::Lee { looks, .. } | Self::GammaMap { looks, .. } => {
                let l = looks.get();
                if !l.is_finite() || l <= 0.0 {
                    return Err(CompileError::InvalidProgram(
                        "speckle filter looks must be finite and positive",
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// One node in a [`SpatialDag`]: either a pointwise [`Op`] or a [`Stencil`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SpatialNode {
    Pointwise(Op<SpatialNodeId>),
    Stencil { op: Stencil, input: SpatialNodeId },
}

impl SpatialNode {
    /// Child node references in evaluation order.
    pub fn operands(&self) -> impl Iterator<Item = SpatialNodeId> {
        let mut out = [None; 3];
        match self {
            Self::Pointwise(op) => {
                for (slot, &child) in out.iter_mut().zip(op.operands()) {
                    *slot = Some(child);
                }
            }
            Self::Stencil { input, .. } => {
                out[0] = Some(*input);
            }
        }
        out.into_iter().flatten()
    }
}

/// Binding for one input slot of a pointwise [`Stage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StageInput {
    /// Physical raster input band `input_idx`.
    Band(u8),
    /// Output of an earlier stage in [`SpatialProgram::stages`].
    Stage(StageId),
}

/// Execution kind for a single [`Stage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageKind {
    /// Pointwise bytecode program evaluated over rows padded by `required_halo`.
    /// `inputs[i]` supplies local band slot `i` of `program`.
    Pointwise {
        program: Program,
        inputs: Vec<StageInput>,
    },
    /// Spatial neighborhood operator consuming one producer stage.
    Stencil { op: Stencil, input: StageId },
}

/// One stage in a compiled [`SpatialProgram`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage {
    pub kind: StageKind,
    /// Required pixel halo around the core output rectangle that this stage must
    /// produce so all downstream stencil consumers have sufficient neighborhood.
    pub required_halo: u32,
}

/// Compiled multi-stage spatial expression program. Every instance satisfies
/// [`SpatialProgram::validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpatialProgram {
    stages: Vec<Stage>,
    root: StageId,
    input_halos: Vec<u32>,
    requires_spacing: bool,
}

impl SpatialProgram {
    /// Construct and validate a [`SpatialProgram`] from explicit stages and metadata.
    pub fn new(
        stages: Vec<Stage>,
        root: StageId,
        input_halos: Vec<u32>,
        requires_spacing: bool,
    ) -> Result<Self, CompileError> {
        let program = Self {
            stages,
            root,
            input_halos,
            requires_spacing,
        };
        program.validate()?;
        Ok(program)
    }

    /// Validate DAG structure, stage references, stencil parameters, halo propagation,
    /// input bindings, and spacing metadata.
    pub fn validate(&self) -> Result<(), CompileError> {
        use CompileError::InvalidProgram;

        if self.stages.is_empty() {
            return Err(InvalidProgram("empty spatial program"));
        }
        if self.input_halos.len() > 256 {
            return Err(InvalidProgram("too many input halos"));
        }
        let root_idx = self.root.0 as usize;
        if root_idx >= self.stages.len() {
            return Err(InvalidProgram("root stage out of range"));
        }

        // 1. Structural & topological DAG checks on every stage.
        let mut total_insns: usize = 0;
        let mut expected_num_inputs: usize = 0;
        for (idx, stage) in self.stages.iter().enumerate() {
            match &stage.kind {
                StageKind::Stencil { op, input } => {
                    op.validate()?;
                    total_insns = total_insns.saturating_add(1);
                    let dep = input.0 as usize;
                    if dep >= self.stages.len() {
                        return Err(InvalidProgram("stage reference out of range"));
                    }
                    if dep >= idx {
                        return Err(InvalidProgram("non-DAG or cyclic stage reference"));
                    }
                }
                StageKind::Pointwise { program, inputs } => {
                    program.validate()?;
                    if program.outputs().len() != 1 {
                        return Err(InvalidProgram("pointwise stage must have single output"));
                    }
                    total_insns = total_insns.saturating_add(program.insns().len());
                    if inputs.len() != usize::from(program.num_inputs()) {
                        return Err(InvalidProgram("stage input count mismatch"));
                    }
                    for &inp in inputs {
                        match inp {
                            StageInput::Stage(dep_id) => {
                                let dep = dep_id.0 as usize;
                                if dep >= self.stages.len() {
                                    return Err(InvalidProgram("stage reference out of range"));
                                }
                                if dep >= idx {
                                    return Err(InvalidProgram(
                                        "non-DAG or cyclic stage reference",
                                    ));
                                }
                            }
                            StageInput::Band(b) => {
                                let slot = usize::from(b);
                                if slot >= self.input_halos.len() {
                                    return Err(InvalidProgram("band index out of range"));
                                }
                                expected_num_inputs = expected_num_inputs.max(slot + 1);
                            }
                        }
                    }
                }
            }
            if total_insns > MAX_SPATIAL_INSNS {
                return Err(InvalidProgram("spatial program exceeds instruction budget"));
            }
        }
        if self.input_halos.len() != expected_num_inputs {
            return Err(InvalidProgram("input halo length mismatch"));
        }

        // 2. Reachability from root, backwards halo propagation, and spacing check.
        let mut reachable = vec![false; self.stages.len()];
        let mut stack = vec![root_idx];
        while let Some(idx) = stack.pop() {
            if reachable[idx] {
                continue;
            }
            reachable[idx] = true;
            match &self.stages[idx].kind {
                StageKind::Stencil { input, .. } => stack.push(input.0 as usize),
                StageKind::Pointwise { inputs, .. } => {
                    for &inp in inputs {
                        if let StageInput::Stage(dep) = inp {
                            stack.push(dep.0 as usize);
                        }
                    }
                }
            }
        }

        let mut expected_stage_halos = vec![0u32; self.stages.len()];
        let mut expected_requires_spacing = false;
        for idx in (0..self.stages.len()).rev() {
            if !reachable[idx] {
                continue;
            }
            let h = expected_stage_halos[idx];
            match &self.stages[idx].kind {
                StageKind::Stencil { op, input } => {
                    if op.requires_spacing() {
                        expected_requires_spacing = true;
                    }
                    let next_h = h
                        .checked_add(u32::from(op.radius()))
                        .ok_or(InvalidProgram("effective halo overflow"))?;
                    if next_h > MAX_EFFECTIVE_HALO {
                        return Err(InvalidProgram("effective halo exceeds maximum"));
                    }
                    let dep = input.0 as usize;
                    expected_stage_halos[dep] = expected_stage_halos[dep].max(next_h);
                }
                StageKind::Pointwise { inputs, .. } => {
                    for &inp in inputs {
                        if let StageInput::Stage(dep_id) = inp {
                            let dep = dep_id.0 as usize;
                            expected_stage_halos[dep] = expected_stage_halos[dep].max(h);
                        }
                    }
                }
            }
        }

        let mut expected_input_halos = vec![0u32; self.input_halos.len()];
        for (idx, stage) in self.stages.iter().enumerate() {
            if stage.required_halo != expected_stage_halos[idx] {
                return Err(InvalidProgram("stage halo mismatch"));
            }
            if !reachable[idx] {
                continue;
            }
            if let StageKind::Pointwise { inputs, .. } = &stage.kind {
                for &inp in inputs {
                    if let StageInput::Band(b) = inp {
                        let slot = usize::from(b);
                        expected_input_halos[slot] =
                            expected_input_halos[slot].max(expected_stage_halos[idx]);
                    }
                }
            }
        }

        if self.input_halos != expected_input_halos {
            return Err(InvalidProgram("input halo mismatch"));
        }
        if self.requires_spacing != expected_requires_spacing {
            return Err(InvalidProgram("spacing requirement mismatch"));
        }

        Ok(())
    }

    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    pub fn root(&self) -> StageId {
        self.root
    }

    /// Required physical halo in pixels for each input band `0..num_inputs()`.
    /// Independent pointwise branches have halo `0`.
    pub fn input_halos(&self) -> &[u32] {
        &self.input_halos
    }

    /// Required physical halo for a single band (`0` if unused).
    pub fn input_halo(&self, input_idx: u8) -> u32 {
        self.input_halos
            .get(usize::from(input_idx))
            .copied()
            .unwrap_or(0)
    }

    /// Number of physical input band slots required by this program.
    pub fn num_inputs(&self) -> u16 {
        self.input_halos.len() as u16
    }

    /// Maximum required halo across all physical input bands.
    pub fn max_input_halo(&self) -> u32 {
        self.input_halos.iter().copied().max().unwrap_or(0)
    }

    /// Maximum required halo across all internal stages.
    pub fn max_stage_halo(&self) -> u32 {
        self.stages
            .iter()
            .map(|s| s.required_halo)
            .max()
            .unwrap_or(0)
    }

    /// Whether any reachable stage requires physical ground spacing (`Slope` or `Aspect`).
    pub fn requires_spacing(&self) -> bool {
        self.requires_spacing
    }

    /// Exact structural equality for derived-page and histogram cache identity.
    pub fn same_program(&self, other: &Self) -> bool {
        self == other
    }

    /// Retained heap allocations across all stages and metadata.
    pub fn heap_bytes(&self) -> usize {
        let mut bytes = self.stages.capacity() * size_of::<Stage>()
            + self.input_halos.capacity() * size_of::<u32>();
        for stage in &self.stages {
            if let StageKind::Pointwise { program, inputs } = &stage.kind {
                bytes += program.heap_bytes() + inputs.capacity() * size_of::<StageInput>();
            }
        }
        bytes
    }
}

/// Result of compiling a general expression IR stream: either the existing fast-path
/// pointwise [`Program`] or a multi-stage [`SpatialProgram`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompiledExpr {
    Pointwise(Program),
    Spatial(Box<SpatialProgram>),
}

impl CompiledExpr {
    /// Decode and compile either a legacy pointwise IR stream or a spatial IR
    /// envelope (`u16 0`, `version: u8`, `count: u16`, nodes...).
    pub fn compile_ir(bytes: &[u8]) -> Result<Self, CompileError> {
        if bytes.len() >= 2 && bytes[0] == 0 && bytes[1] == 0 {
            if bytes.len() == 2 {
                return Err(CompileError::EmptyDag);
            }
            let (dag, root) = SpatialDag::decode_ir(bytes)?;
            dag.compile(root)
        } else {
            Program::compile_ir(bytes).map(Self::Pointwise)
        }
    }

    pub fn is_spatial(&self) -> bool {
        matches!(self, Self::Spatial(_))
    }

    pub fn as_pointwise(&self) -> Option<&Program> {
        match self {
            Self::Pointwise(p) => Some(p),
            Self::Spatial(_) => None,
        }
    }

    pub fn as_spatial(&self) -> Option<&SpatialProgram> {
        match self {
            Self::Pointwise(_) => None,
            Self::Spatial(s) => Some(s),
        }
    }

    pub fn num_inputs(&self) -> u16 {
        match self {
            Self::Pointwise(p) => p.num_inputs(),
            Self::Spatial(s) => s.num_inputs(),
        }
    }

    pub fn input_halo(&self, input_idx: u8) -> u32 {
        match self {
            Self::Pointwise(_) => 0,
            Self::Spatial(s) => s.input_halo(input_idx),
        }
    }

    pub fn requires_spacing(&self) -> bool {
        match self {
            Self::Pointwise(_) => false,
            Self::Spatial(s) => s.requires_spacing(),
        }
    }
}

/// Deterministic spatial SSA DAG builder with automatic CSE and constant folding
/// for pointwise subexpressions.
#[derive(Debug, Default, Clone)]
pub struct SpatialDag {
    nodes: Vec<SpatialNode>,
    intern: BTreeMap<SpatialNode, SpatialNodeId>,
}

impl SpatialDag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn nodes(&self) -> &[SpatialNode] {
        &self.nodes
    }

    /// Intern a node with deterministic CSE.
    pub fn push(&mut self, node: SpatialNode) -> SpatialNodeId {
        if let Some(&id) = self.intern.get(&node) {
            return id;
        }
        let id = SpatialNodeId(self.nodes.len() as u32);
        self.nodes.push(node);
        self.intern.insert(node, id);
        id
    }

    pub fn band(&mut self, input_idx: u8) -> SpatialNodeId {
        self.band_scaled(input_idx, 1.0, 0.0)
    }

    pub fn band_scaled(&mut self, input_idx: u8, scale: f32, add_offset: f32) -> SpatialNodeId {
        self.push(SpatialNode::Pointwise(Op::Band {
            input_idx,
            scale: F32Bits::new(scale),
            add_offset: F32Bits::new(add_offset),
        }))
    }

    pub fn constant(&mut self, v: f32) -> SpatialNodeId {
        self.push(SpatialNode::Pointwise(Op::Const(F32Bits::new(v))))
    }

    pub fn add(&mut self, a: SpatialNodeId, b: SpatialNodeId) -> SpatialNodeId {
        if let (
            Some(SpatialNode::Pointwise(Op::Const(ab))),
            Some(SpatialNode::Pointwise(Op::Const(bb))),
        ) = (self.nodes.get(a.0 as usize), self.nodes.get(b.0 as usize))
        {
            return self.constant(ab.get() + bb.get());
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.push(SpatialNode::Pointwise(Op::Add(x, y)))
    }

    pub fn sub(&mut self, a: SpatialNodeId, b: SpatialNodeId) -> SpatialNodeId {
        if let (
            Some(SpatialNode::Pointwise(Op::Const(ab))),
            Some(SpatialNode::Pointwise(Op::Const(bb))),
        ) = (self.nodes.get(a.0 as usize), self.nodes.get(b.0 as usize))
        {
            return self.constant(ab.get() - bb.get());
        }
        self.push(SpatialNode::Pointwise(Op::Sub(a, b)))
    }

    pub fn mul(&mut self, a: SpatialNodeId, b: SpatialNodeId) -> SpatialNodeId {
        if let (
            Some(SpatialNode::Pointwise(Op::Const(ab))),
            Some(SpatialNode::Pointwise(Op::Const(bb))),
        ) = (self.nodes.get(a.0 as usize), self.nodes.get(b.0 as usize))
        {
            return self.constant(ab.get() * bb.get());
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.push(SpatialNode::Pointwise(Op::Mul(x, y)))
    }

    pub fn div(&mut self, a: SpatialNodeId, b: SpatialNodeId) -> SpatialNodeId {
        if let (
            Some(SpatialNode::Pointwise(Op::Const(ab))),
            Some(SpatialNode::Pointwise(Op::Const(bb))),
        ) = (self.nodes.get(a.0 as usize), self.nodes.get(b.0 as usize))
        {
            let denom = bb.get();
            if denom != 0.0 {
                return self.constant(ab.get() / denom);
            }
        }
        self.push(SpatialNode::Pointwise(Op::Div(a, b)))
    }

    pub fn abs(&mut self, x: SpatialNodeId) -> SpatialNodeId {
        self.push(SpatialNode::Pointwise(Op::Abs(x)))
    }

    pub fn sqrt(&mut self, x: SpatialNodeId) -> SpatialNodeId {
        self.push(SpatialNode::Pointwise(Op::Sqrt(x)))
    }

    pub fn log10(&mut self, x: SpatialNodeId) -> SpatialNodeId {
        self.push(SpatialNode::Pointwise(Op::Log10(x)))
    }

    pub fn clamp(&mut self, x: SpatialNodeId, lo: f32, hi: f32) -> SpatialNodeId {
        self.push(SpatialNode::Pointwise(Op::Clamp {
            x,
            lo: F32Bits::new(lo),
            hi: F32Bits::new(hi),
        }))
    }

    pub fn cmp_gt(&mut self, a: SpatialNodeId, b: SpatialNodeId) -> SpatialNodeId {
        self.push(SpatialNode::Pointwise(Op::CmpGt(a, b)))
    }

    pub fn cmp_lt(&mut self, a: SpatialNodeId, b: SpatialNodeId) -> SpatialNodeId {
        self.push(SpatialNode::Pointwise(Op::CmpLt(a, b)))
    }

    pub fn select(
        &mut self,
        cond: SpatialNodeId,
        then_v: SpatialNodeId,
        else_v: SpatialNodeId,
    ) -> SpatialNodeId {
        self.push(SpatialNode::Pointwise(Op::Select {
            cond,
            then_v,
            else_v,
        }))
    }

    pub fn coalesce(&mut self, a: SpatialNodeId, b: SpatialNodeId) -> SpatialNodeId {
        self.push(SpatialNode::Pointwise(Op::Coalesce(a, b)))
    }

    pub fn is_valid(&mut self, x: SpatialNodeId) -> SpatialNodeId {
        self.push(SpatialNode::Pointwise(Op::IsValid(x)))
    }

    pub fn stencil(&mut self, op: Stencil, input: SpatialNodeId) -> SpatialNodeId {
        self.push(SpatialNode::Stencil { op, input })
    }

    pub fn focal_mean(&mut self, input: SpatialNodeId, radius: u16) -> SpatialNodeId {
        self.stencil(Stencil::Mean { radius }, input)
    }

    pub fn focal_min(&mut self, input: SpatialNodeId, radius: u16) -> SpatialNodeId {
        self.stencil(Stencil::Min { radius }, input)
    }

    pub fn focal_max(&mut self, input: SpatialNodeId, radius: u16) -> SpatialNodeId {
        self.stencil(Stencil::Max { radius }, input)
    }

    pub fn focal_std(&mut self, input: SpatialNodeId, radius: u16) -> SpatialNodeId {
        self.stencil(Stencil::Std { radius }, input)
    }

    pub fn slope(&mut self, input: SpatialNodeId) -> SpatialNodeId {
        self.stencil(Stencil::Slope, input)
    }

    pub fn aspect(&mut self, input: SpatialNodeId) -> SpatialNodeId {
        self.stencil(Stencil::Aspect, input)
    }

    pub fn tri(&mut self, input: SpatialNodeId) -> SpatialNodeId {
        self.stencil(Stencil::Tri, input)
    }

    pub fn tpi(&mut self, input: SpatialNodeId, radius: u16) -> SpatialNodeId {
        self.stencil(Stencil::Tpi { radius }, input)
    }

    pub fn roughness(&mut self, input: SpatialNodeId) -> SpatialNodeId {
        self.stencil(Stencil::Roughness, input)
    }

    pub fn lee(&mut self, input: SpatialNodeId, radius: u16, looks: f32) -> SpatialNodeId {
        self.stencil(
            Stencil::Lee {
                radius,
                looks: F32Bits::new(looks),
            },
            input,
        )
    }

    pub fn gamma_map(&mut self, input: SpatialNodeId, radius: u16, looks: f32) -> SpatialNodeId {
        self.stencil(
            Stencil::GammaMap {
                radius,
                looks: F32Bits::new(looks),
            },
            input,
        )
    }

    fn insert(&mut self, node: SpatialNode) -> SpatialNodeId {
        match node {
            SpatialNode::Pointwise(Op::Add(a, b)) => self.add(a, b),
            SpatialNode::Pointwise(Op::Sub(a, b)) => self.sub(a, b),
            SpatialNode::Pointwise(Op::Mul(a, b)) => self.mul(a, b),
            SpatialNode::Pointwise(Op::Div(a, b)) => self.div(a, b),
            _ => self.push(node),
        }
    }

    /// Decode a spatial IR envelope:
    /// - `envelope: u16` (LE) = `0`
    /// - `version: u8` = `1`
    /// - `count: u16` (LE) > `0`
    /// - `count` nodes using tags `0..=14` (pointwise) and `15..=25` (stencils):
    ///   - `15 = Mean(input: u16, radius: u16)`
    ///   - `16 = Min(input: u16, radius: u16)`
    ///   - `17 = Max(input: u16, radius: u16)`
    ///   - `18 = Std(input: u16, radius: u16)`
    ///   - `19 = Slope(input: u16)`
    ///   - `20 = Aspect(input: u16)`
    ///   - `21 = Tri(input: u16)`
    ///   - `22 = Tpi(input: u16, radius: u16)`
    ///   - `23 = Roughness(input: u16)`
    ///   - `24 = Lee(input: u16, radius: u16, looks: f32)`
    ///   - `25 = GammaMap(input: u16, radius: u16, looks: f32)`
    ///
    /// The last decoded node is the root output. Trailing bytes are rejected.
    pub fn decode_ir(bytes: &[u8]) -> Result<(Self, SpatialNodeId), CompileError> {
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

        let envelope = read_u16(&mut cur)?;
        if envelope != 0 {
            return Err(CompileError::InvalidIr(
                "expected spatial envelope discriminator 0",
            ));
        }
        let version = read_u8(&mut cur)?;
        if version != SPATIAL_WIRE_VERSION {
            return Err(CompileError::InvalidIr("unsupported spatial IR version"));
        }
        let count = read_u16(&mut cur)? as usize;
        if count == 0 {
            return Err(CompileError::EmptyDag);
        }

        let mut dag = SpatialDag::new();
        let mut id_map: Vec<SpatialNodeId> = Vec::with_capacity(count);

        for _ in 0..count {
            let tag = read_u8(&mut cur)?;
            let node_ref = |c: &mut usize| -> Result<SpatialNodeId, CompileError> {
                id_map
                    .get(usize::from(read_u16(c)?))
                    .copied()
                    .ok_or(CompileError::InvalidIr("node reference out of range"))
            };
            let read_radius = |c: &mut usize| -> Result<u16, CompileError> {
                let r = read_u16(c)?;
                if r == 0 {
                    return Err(CompileError::InvalidIr("stencil radius must be positive"));
                }
                if r > MAX_STENCIL_RADIUS {
                    return Err(CompileError::InvalidIr("stencil radius exceeds maximum"));
                }
                Ok(r)
            };
            let read_looks = |c: &mut usize| -> Result<F32Bits, CompileError> {
                let looks = read_f32(c)?;
                let l = looks.get();
                if !l.is_finite() || l <= 0.0 {
                    return Err(CompileError::InvalidIr(
                        "speckle filter looks must be finite and positive",
                    ));
                }
                Ok(looks)
            };

            let c = &mut cur;
            let node = match tag {
                0 => SpatialNode::Pointwise(Op::Band {
                    input_idx: read_u8(c)?,
                    scale: read_f32(c)?,
                    add_offset: read_f32(c)?,
                }),
                1 => SpatialNode::Pointwise(Op::Const(read_f32(c)?)),
                2 => SpatialNode::Pointwise(Op::Add(node_ref(c)?, node_ref(c)?)),
                3 => SpatialNode::Pointwise(Op::Sub(node_ref(c)?, node_ref(c)?)),
                4 => SpatialNode::Pointwise(Op::Mul(node_ref(c)?, node_ref(c)?)),
                5 => SpatialNode::Pointwise(Op::Div(node_ref(c)?, node_ref(c)?)),
                6 => SpatialNode::Pointwise(Op::Abs(node_ref(c)?)),
                7 => SpatialNode::Pointwise(Op::Sqrt(node_ref(c)?)),
                8 => SpatialNode::Pointwise(Op::Log10(node_ref(c)?)),
                9 => SpatialNode::Pointwise(Op::Clamp {
                    x: node_ref(c)?,
                    lo: read_f32(c)?,
                    hi: read_f32(c)?,
                }),
                10 => SpatialNode::Pointwise(Op::CmpGt(node_ref(c)?, node_ref(c)?)),
                11 => SpatialNode::Pointwise(Op::CmpLt(node_ref(c)?, node_ref(c)?)),
                12 => SpatialNode::Pointwise(Op::Select {
                    cond: node_ref(c)?,
                    then_v: node_ref(c)?,
                    else_v: node_ref(c)?,
                }),
                13 => SpatialNode::Pointwise(Op::Coalesce(node_ref(c)?, node_ref(c)?)),
                14 => SpatialNode::Pointwise(Op::IsValid(node_ref(c)?)),
                15 => SpatialNode::Stencil {
                    input: node_ref(c)?,
                    op: Stencil::Mean {
                        radius: read_radius(c)?,
                    },
                },
                16 => SpatialNode::Stencil {
                    input: node_ref(c)?,
                    op: Stencil::Min {
                        radius: read_radius(c)?,
                    },
                },
                17 => SpatialNode::Stencil {
                    input: node_ref(c)?,
                    op: Stencil::Max {
                        radius: read_radius(c)?,
                    },
                },
                18 => SpatialNode::Stencil {
                    input: node_ref(c)?,
                    op: Stencil::Std {
                        radius: read_radius(c)?,
                    },
                },
                19 => SpatialNode::Stencil {
                    input: node_ref(c)?,
                    op: Stencil::Slope,
                },
                20 => SpatialNode::Stencil {
                    input: node_ref(c)?,
                    op: Stencil::Aspect,
                },
                21 => SpatialNode::Stencil {
                    input: node_ref(c)?,
                    op: Stencil::Tri,
                },
                22 => SpatialNode::Stencil {
                    input: node_ref(c)?,
                    op: Stencil::Tpi {
                        radius: read_radius(c)?,
                    },
                },
                23 => SpatialNode::Stencil {
                    input: node_ref(c)?,
                    op: Stencil::Roughness,
                },
                24 => SpatialNode::Stencil {
                    input: node_ref(c)?,
                    op: Stencil::Lee {
                        radius: read_radius(c)?,
                        looks: read_looks(c)?,
                    },
                },
                25 => SpatialNode::Stencil {
                    input: node_ref(c)?,
                    op: Stencil::GammaMap {
                        radius: read_radius(c)?,
                        looks: read_looks(c)?,
                    },
                },
                _ => return Err(CompileError::InvalidIr("unknown opcode tag")),
            };
            let id = dag.insert(node);
            id_map.push(id);
        }

        if cur != bytes.len() {
            return Err(CompileError::InvalidIr("trailing bytes after last node"));
        }

        let root = *id_map.last().ok_or(CompileError::EmptyDag)?;
        Ok((dag, root))
    }

    /// Encode the reachable subgraph rooted at `root` into the spatial wire envelope.
    pub fn encode_ir(&self, root: SpatialNodeId) -> Result<Vec<u8>, CompileError> {
        let order = self.reachable_order(root)?;
        if order.is_empty() {
            return Err(CompileError::EmptyDag);
        }
        if order.len() > usize::from(u16::MAX) {
            return Err(CompileError::InvalidProgram(
                "spatial IR exceeds u16 node limit",
            ));
        }

        let mut wire_idx: BTreeMap<SpatialNodeId, u16> = BTreeMap::new();
        for (pos, &nid) in order.iter().enumerate() {
            wire_idx.insert(nid, pos as u16);
        }

        let mut out = Vec::new();
        out.extend_from_slice(&0u16.to_le_bytes());
        out.push(SPATIAL_WIRE_VERSION);
        out.extend_from_slice(&(order.len() as u16).to_le_bytes());

        let push_ref = |buf: &mut Vec<u8>, id: SpatialNodeId| {
            buf.extend_from_slice(&wire_idx[&id].to_le_bytes());
        };
        let push_f32 = |buf: &mut Vec<u8>, v: F32Bits| {
            buf.extend_from_slice(&v.get().to_le_bytes());
        };

        for &nid in &order {
            match self.nodes[nid.0 as usize] {
                SpatialNode::Pointwise(op) => match op {
                    Op::Band {
                        input_idx,
                        scale,
                        add_offset,
                    } => {
                        out.push(0);
                        out.push(input_idx);
                        push_f32(&mut out, scale);
                        push_f32(&mut out, add_offset);
                    }
                    Op::Const(v) => {
                        out.push(1);
                        push_f32(&mut out, v);
                    }
                    Op::Add(a, b) => {
                        out.push(2);
                        push_ref(&mut out, a);
                        push_ref(&mut out, b);
                    }
                    Op::Sub(a, b) => {
                        out.push(3);
                        push_ref(&mut out, a);
                        push_ref(&mut out, b);
                    }
                    Op::Mul(a, b) => {
                        out.push(4);
                        push_ref(&mut out, a);
                        push_ref(&mut out, b);
                    }
                    Op::Div(a, b) => {
                        out.push(5);
                        push_ref(&mut out, a);
                        push_ref(&mut out, b);
                    }
                    Op::Abs(x) => {
                        out.push(6);
                        push_ref(&mut out, x);
                    }
                    Op::Sqrt(x) => {
                        out.push(7);
                        push_ref(&mut out, x);
                    }
                    Op::Log10(x) => {
                        out.push(8);
                        push_ref(&mut out, x);
                    }
                    Op::Clamp { x, lo, hi } => {
                        out.push(9);
                        push_ref(&mut out, x);
                        push_f32(&mut out, lo);
                        push_f32(&mut out, hi);
                    }
                    Op::CmpGt(a, b) => {
                        out.push(10);
                        push_ref(&mut out, a);
                        push_ref(&mut out, b);
                    }
                    Op::CmpLt(a, b) => {
                        out.push(11);
                        push_ref(&mut out, a);
                        push_ref(&mut out, b);
                    }
                    Op::Select {
                        cond,
                        then_v,
                        else_v,
                    } => {
                        out.push(12);
                        push_ref(&mut out, cond);
                        push_ref(&mut out, then_v);
                        push_ref(&mut out, else_v);
                    }
                    Op::Coalesce(a, b) => {
                        out.push(13);
                        push_ref(&mut out, a);
                        push_ref(&mut out, b);
                    }
                    Op::IsValid(x) => {
                        out.push(14);
                        push_ref(&mut out, x);
                    }
                },
                SpatialNode::Stencil { op, input } => {
                    op.validate()?;
                    out.push(op.wire_tag());
                    push_ref(&mut out, input);
                    match op {
                        Stencil::Mean { radius }
                        | Stencil::Min { radius }
                        | Stencil::Max { radius }
                        | Stencil::Std { radius }
                        | Stencil::Tpi { radius } => {
                            out.extend_from_slice(&radius.to_le_bytes());
                        }
                        Stencil::Slope | Stencil::Aspect | Stencil::Tri | Stencil::Roughness => {}
                        Stencil::Lee { radius, looks } | Stencil::GammaMap { radius, looks } => {
                            out.extend_from_slice(&radius.to_le_bytes());
                            push_f32(&mut out, looks);
                        }
                    }
                }
            }
        }

        Ok(out)
    }

    /// Collect reachable nodes from `root` in topological order, validating bounds
    /// and acyclicity (`child.0 < parent.0`).
    fn reachable_order(&self, root: SpatialNodeId) -> Result<Vec<SpatialNodeId>, CompileError> {
        if self.nodes.is_empty() {
            return Err(CompileError::EmptyDag);
        }
        let mut reachable = vec![false; self.nodes.len()];
        let mut stack = vec![root];
        while let Some(nid) = stack.pop() {
            let idx = nid.0 as usize;
            if idx >= self.nodes.len() {
                return Err(CompileError::InvalidProgram("node out of range"));
            }
            if reachable[idx] {
                continue;
            }
            reachable[idx] = true;
            for child in self.nodes[idx].operands() {
                if child.0 as usize >= self.nodes.len() {
                    return Err(CompileError::InvalidProgram("node out of range"));
                }
                if child.0 >= nid.0 {
                    return Err(CompileError::InvalidProgram(
                        "non-DAG or cyclic node reference",
                    ));
                }
                stack.push(child);
            }
        }

        Ok((0..self.nodes.len())
            .filter(|&i| reachable[i])
            .map(|i| SpatialNodeId(i as u32))
            .collect())
    }

    /// Compile the reachable subgraph rooted at `root`.
    ///
    /// If no stencil is reachable from `root`, compiles directly into
    /// [`CompiledExpr::Pointwise`]. Otherwise partitions the graph into
    /// topologically ordered pointwise and stencil stages with exact per-input
    /// halo requirements.
    pub fn compile(&self, root: SpatialNodeId) -> Result<CompiledExpr, CompileError> {
        let order = self.reachable_order(root)?;

        // Validate stencils and check whether any stencil is reachable.
        let mut has_stencil = false;
        for &nid in &order {
            if let SpatialNode::Stencil { op, .. } = self.nodes[nid.0 as usize] {
                op.validate()?;
                has_stencil = true;
            }
        }

        // Fast path: purely pointwise subgraph compiles to a regular Program.
        if !has_stencil {
            let mut dag = Dag::new();
            let mut map: BTreeMap<SpatialNodeId, NodeId> = BTreeMap::new();
            for &nid in &order {
                let SpatialNode::Pointwise(op) = self.nodes[nid.0 as usize] else {
                    unreachable!();
                };
                let mapped = op.map(|c| map[&c]);
                let id = dag.push(mapped);
                map.insert(nid, id);
            }
            let program = dag.compile(map[&root])?;
            return Ok(CompiledExpr::Pointwise(program));
        }

        // Mark stage boundaries:
        // - Every reachable stencil node.
        // - Every direct input of a reachable stencil node.
        // - The root node.
        // - Every non-leaf pointwise node consumed by more than one distinct stage,
        //   preventing quadratic re-compilation/duplication of shared pointwise chains.
        let mut is_stage = vec![false; self.nodes.len()];
        is_stage[root.0 as usize] = true;
        for &nid in &order {
            if let SpatialNode::Stencil { input, .. } = self.nodes[nid.0 as usize] {
                is_stage[nid.0 as usize] = true;
                is_stage[input.0 as usize] = true;
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Owner {
            None,
            One(SpatialNodeId),
            Shared,
        }
        let mut owner = vec![Owner::None; self.nodes.len()];
        for &nid in order.iter().rev() {
            let idx = nid.0 as usize;
            let is_non_leaf_pointwise = matches!(
                self.nodes[idx],
                SpatialNode::Pointwise(op) if !matches!(op, Op::Band { .. } | Op::Const(_))
            );
            if !is_stage[idx] && is_non_leaf_pointwise && owner[idx] == Owner::Shared {
                is_stage[idx] = true;
            }
            if let SpatialNode::Pointwise(op) = self.nodes[idx] {
                let prop = if is_stage[idx] {
                    Owner::One(nid)
                } else {
                    owner[idx]
                };
                for &child in op.operands() {
                    let cidx = child.0 as usize;
                    if is_stage[cidx] {
                        continue;
                    }
                    owner[cidx] = match (owner[cidx], prop) {
                        (Owner::None, p) => p,
                        (Owner::One(a), Owner::One(b)) if a == b => Owner::One(a),
                        _ => Owner::Shared,
                    };
                }
            }
        }

        let mut stages: Vec<Stage> = Vec::new();
        let mut node_to_stage: BTreeMap<SpatialNodeId, StageId> = BTreeMap::new();
        let mut total_insns: usize = 0;

        for &nid in &order {
            if !is_stage[nid.0 as usize] {
                continue;
            }
            let stage_id = StageId(stages.len() as u32);
            match self.nodes[nid.0 as usize] {
                SpatialNode::Stencil { op, input } => {
                    total_insns = total_insns.saturating_add(1);
                    if total_insns > MAX_SPATIAL_INSNS {
                        return Err(CompileError::InvalidProgram(
                            "spatial program exceeds instruction budget",
                        ));
                    }
                    let input_stage = node_to_stage[&input];
                    stages.push(Stage {
                        kind: StageKind::Stencil {
                            op,
                            input: input_stage,
                        },
                        required_halo: 0,
                    });
                }
                SpatialNode::Pointwise(_) => {
                    let (program, inputs) = self.compile_pointwise_stage(nid, &node_to_stage)?;
                    total_insns = total_insns.saturating_add(program.insns().len());
                    if total_insns > MAX_SPATIAL_INSNS {
                        return Err(CompileError::InvalidProgram(
                            "spatial program exceeds instruction budget",
                        ));
                    }
                    stages.push(Stage {
                        kind: StageKind::Pointwise { program, inputs },
                        required_halo: 0,
                    });
                }
            }
            node_to_stage.insert(nid, stage_id);
        }

        let root_stage = node_to_stage[&root];

        // Backward halo propagation from root.
        let mut requires_spacing = false;
        for idx in (0..stages.len()).rev() {
            let (earlier, rest) = stages.split_at_mut(idx);
            let stage = &rest[0];
            let h = stage.required_halo;
            match &stage.kind {
                StageKind::Stencil { op, input } => {
                    if op.requires_spacing() {
                        requires_spacing = true;
                    }
                    let next_h = h
                        .checked_add(u32::from(op.radius()))
                        .ok_or(CompileError::InvalidProgram("effective halo overflow"))?;
                    if next_h > MAX_EFFECTIVE_HALO {
                        return Err(CompileError::InvalidProgram(
                            "effective halo exceeds maximum",
                        ));
                    }
                    let dep = &mut earlier[input.0 as usize];
                    dep.required_halo = dep.required_halo.max(next_h);
                }
                StageKind::Pointwise { inputs, .. } => {
                    for &inp in inputs {
                        if let StageInput::Stage(dep_id) = inp {
                            let dep = &mut earlier[dep_id.0 as usize];
                            dep.required_halo = dep.required_halo.max(h);
                        }
                    }
                }
            }
        }

        // Compute per-input physical halos.
        let mut num_inputs = 0u16;
        for stage in &stages {
            if let StageKind::Pointwise { inputs, .. } = &stage.kind {
                for &inp in inputs {
                    if let StageInput::Band(b) = inp {
                        num_inputs = num_inputs.max(u16::from(b) + 1);
                    }
                }
            }
        }
        let mut input_halos = vec![0u32; usize::from(num_inputs)];
        for stage in &stages {
            if let StageKind::Pointwise { inputs, .. } = &stage.kind {
                for &inp in inputs {
                    if let StageInput::Band(b) = inp {
                        let slot = usize::from(b);
                        input_halos[slot] = input_halos[slot].max(stage.required_halo);
                    }
                }
            }
        }

        let spatial = SpatialProgram {
            stages,
            root: root_stage,
            input_halos,
            requires_spacing,
        };
        debug_assert!(spatial.validate().is_ok(), "{spatial:?}");
        Ok(CompiledExpr::Spatial(Box::new(spatial)))
    }

    /// Lower the pointwise cone rooted at `stage_root` into a standalone [`Program`]
    /// and its external [`StageInput`] bindings, stopping at already-materialized stages.
    fn compile_pointwise_stage(
        &self,
        stage_root: SpatialNodeId,
        node_to_stage: &BTreeMap<SpatialNodeId, StageId>,
    ) -> Result<(Program, Vec<StageInput>), CompileError> {
        let mut dag = Dag::new();
        let mut inputs: Vec<StageInput> = Vec::new();
        let mut input_slots: BTreeMap<StageInput, u8> = BTreeMap::new();
        let mut memo: BTreeMap<SpatialNodeId, NodeId> = BTreeMap::new();

        // Collect the pointwise cone iteratively to avoid deep recursion on tall DAGs.
        let mut cone_nodes = Vec::new();
        let mut seen = BTreeMap::new();
        let mut stack = vec![stage_root];
        while let Some(nid) = stack.pop() {
            if seen.contains_key(&nid) {
                continue;
            }
            seen.insert(nid, ());
            cone_nodes.push(nid);
            if nid != stage_root && node_to_stage.contains_key(&nid) {
                continue;
            }
            if let SpatialNode::Pointwise(op) = self.nodes[nid.0 as usize] {
                for &child in op.operands() {
                    stack.push(child);
                }
            }
        }
        cone_nodes.sort_unstable();

        let alloc_slot = |binding: StageInput,
                          inputs: &mut Vec<StageInput>,
                          input_slots: &mut BTreeMap<StageInput, u8>|
         -> Result<u8, CompileError> {
            if let Some(&slot) = input_slots.get(&binding) {
                return Ok(slot);
            }
            let slot = u8::try_from(inputs.len())
                .map_err(|_| CompileError::InvalidProgram("pointwise stage exceeds 256 inputs"))?;
            inputs.push(binding);
            input_slots.insert(binding, slot);
            Ok(slot)
        };

        for nid in cone_nodes {
            if nid != stage_root
                && let Some(&dep_stage) = node_to_stage.get(&nid)
            {
                let slot = alloc_slot(StageInput::Stage(dep_stage), &mut inputs, &mut input_slots)?;
                let id = dag.band(slot);
                memo.insert(nid, id);
                continue;
            }
            let SpatialNode::Pointwise(op) = self.nodes[nid.0 as usize] else {
                return Err(CompileError::InvalidProgram(
                    "unexpected stencil inside pointwise stage",
                ));
            };
            let local_id = match op {
                Op::Band {
                    input_idx,
                    scale,
                    add_offset,
                } => {
                    let slot =
                        alloc_slot(StageInput::Band(input_idx), &mut inputs, &mut input_slots)?;
                    dag.push(Op::Band {
                        input_idx: slot,
                        scale,
                        add_offset,
                    })
                }
                other => {
                    let mapped = other.map(|child| memo[&child]);
                    dag.push(mapped)
                }
            };
            memo.insert(nid, local_id);
        }

        let program = dag.compile(memo[&stage_root])?;
        debug_assert_eq!(inputs.len(), usize::from(program.num_inputs()));
        Ok((program, inputs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;

    fn unhex(hex: &str) -> Vec<u8> {
        let digits: Vec<u8> = hex
            .chars()
            .filter_map(|c| c.to_digit(16))
            .map(|d| d as u8)
            .collect();
        assert_eq!(digits.len() % 2, 0, "odd number of hex digits");
        digits
            .chunks(2)
            .map(|pair| (pair[0] << 4) | pair[1])
            .collect()
    }

    #[test]
    fn all_eleven_stencil_ops_wire_golden_and_compile() {
        // Spatial envelope: 0000 (u16=0), 01 (v1), 0c00 (12 nodes: 1 band + 11 stencils).
        // Each stencil consumes node 0 (band 0, identity scale=1.0, offset=0.0).
        // Wait: only the last node is the root, so test each stencil individually via
        // hand-crafted golden bytes AND verify exact wire tags 15..=25.
        let band0 = "00 00 0000803f 00000000";
        let cases: &[(&str, &str, Stencil, u32, bool)] = &[
            (
                "focal_mean",
                "0f 0000 0200",
                Stencil::Mean { radius: 2 },
                2,
                false,
            ),
            (
                "focal_min",
                "10 0000 0300",
                Stencil::Min { radius: 3 },
                3,
                false,
            ),
            (
                "focal_max",
                "11 0000 0400",
                Stencil::Max { radius: 4 },
                4,
                false,
            ),
            (
                "focal_std",
                "12 0000 0100",
                Stencil::Std { radius: 1 },
                1,
                false,
            ),
            ("slope", "13 0000", Stencil::Slope, 1, true),
            ("aspect", "14 0000", Stencil::Aspect, 1, true),
            ("tri", "15 0000", Stencil::Tri, 1, false),
            ("tpi", "16 0000 0500", Stencil::Tpi { radius: 5 }, 5, false),
            ("roughness", "17 0000", Stencil::Roughness, 1, false),
            (
                "lee",
                "18 0000 0200 00008040", // radius=2, looks=4.0f32 (0x40800000 LE)
                Stencil::Lee {
                    radius: 2,
                    looks: F32Bits::new(4.0),
                },
                2,
                false,
            ),
            (
                "gamma_map",
                "19 0000 0300 0000c040", // radius=3, looks=6.0f32 (0x40c00000 LE)
                Stencil::GammaMap {
                    radius: 3,
                    looks: F32Bits::new(6.0),
                },
                3,
                false,
            ),
        ];

        assert_eq!(cases.len(), 11);
        for &(name, node_hex, want_op, want_halo, want_spacing) in cases {
            let wire = unhex(&format!("0000 01 0200 {band0} {node_hex}"));
            let (dag, root) = SpatialDag::decode_ir(&wire)
                .unwrap_or_else(|e| panic!("{name}: decode failed: {e}"));
            assert_eq!(
                dag.encode_ir(root).unwrap(),
                wire,
                "{name}: encode_ir round-trip mismatch"
            );

            let compiled = CompiledExpr::compile_ir(&wire)
                .unwrap_or_else(|e| panic!("{name}: compile failed: {e}"));
            let sp = compiled
                .as_spatial()
                .unwrap_or_else(|| panic!("{name}: expected SpatialProgram"));
            assert_eq!(sp.stages().len(), 2, "{name}: expected 2 stages");
            assert_eq!(sp.stages()[0].required_halo, want_halo, "{name}");
            assert_eq!(sp.stages()[1].required_halo, 0, "{name}");
            assert_eq!(
                sp.stages()[1].kind,
                StageKind::Stencil {
                    op: want_op,
                    input: StageId(0),
                },
                "{name}"
            );
            assert_eq!(sp.input_halos(), &[want_halo], "{name}");
            assert_eq!(sp.requires_spacing(), want_spacing, "{name}");
            assert!(sp.validate().is_ok(), "{name}");
        }
    }

    #[test]
    fn nested_halo_accumulation_and_post_pointwise() {
        // clamp(slope(focal_mean(dem, radius=2)), 0.0, 1.0)
        // Expected effective halo: 2 + 1 = 3.
        let wire = unhex(
            "0000 01 0400
             00 00 0000803f 00000000
             0f 0000 0200
             13 0100
             09 0200 00000000 0000803f",
        );
        let compiled = CompiledExpr::compile_ir(&wire).unwrap();
        let sp = compiled.as_spatial().unwrap();

        assert_eq!(sp.stages().len(), 4);
        // Stage 0: dem (halo = 3)
        assert_eq!(sp.stages()[0].required_halo, 3);
        // Stage 1: focal_mean(r=2) (halo = 1 for slope)
        assert_eq!(sp.stages()[1].required_halo, 1);
        assert_eq!(
            sp.stages()[1].kind,
            StageKind::Stencil {
                op: Stencil::Mean { radius: 2 },
                input: StageId(0),
            }
        );
        // Stage 2: slope (halo = 0 for clamp)
        assert_eq!(sp.stages()[2].required_halo, 0);
        assert_eq!(
            sp.stages()[2].kind,
            StageKind::Stencil {
                op: Stencil::Slope,
                input: StageId(1),
            }
        );
        // Stage 3: clamp(stage2, 0, 1) (halo = 0)
        assert_eq!(sp.stages()[3].required_halo, 0);
        assert_eq!(sp.root(), StageId(3));
        assert_eq!(sp.input_halos(), &[3]);
        assert!(sp.requires_spacing());
        assert_eq!(sp.max_input_halo(), 3);
        assert_eq!(sp.max_stage_halo(), 3);
    }

    #[test]
    fn nested_slope_scaled_plus_constant() {
        // slope(dem) * 2.0 + 1.0
        let mut dag = SpatialDag::new();
        let dem = dag.band(0);
        let s = dag.slope(dem);
        let two = dag.constant(2.0);
        let one = dag.constant(1.0);
        let prod = dag.mul(s, two);
        let root = dag.add(prod, one);

        let wire = dag.encode_ir(root).unwrap();
        let compiled = CompiledExpr::compile_ir(&wire).unwrap();
        let sp = compiled.as_spatial().unwrap();

        assert_eq!(sp.stages().len(), 3);
        assert_eq!(sp.input_halos(), &[1]);
        assert!(sp.requires_spacing());
        match &sp.stages()[2].kind {
            StageKind::Pointwise { inputs, .. } => {
                assert_eq!(inputs, &[StageInput::Stage(StageId(1))]);
            }
            other => panic!("expected pointwise root stage, got {other:?}"),
        }
    }

    #[test]
    fn independent_pointwise_branch_keeps_zero_halo() {
        // focal_mean(a, r=2) + b
        // a = band 0 -> halo 2; b = band 1 -> halo 0
        let mut dag = SpatialDag::new();
        let a = dag.band(0);
        let b = dag.band(1);
        let m = dag.focal_mean(a, 2);
        let root = dag.add(m, b);

        let compiled = dag.compile(root).unwrap();
        let sp = compiled.as_spatial().unwrap();
        assert_eq!(sp.input_halos(), &[2, 0]);
        assert_eq!(sp.input_halo(0), 2);
        assert_eq!(sp.input_halo(1), 0);
        assert_eq!(sp.input_halo(2), 0);
        assert!(!sp.requires_spacing());

        // where(quality > 0, lee(vv, r=2, looks=4), fallback)
        // quality = band 0 (halo 0), vv = band 1 (halo 2), fallback = band 2 (halo 0)
        let mut dag = SpatialDag::new();
        let quality = dag.band(0);
        let vv = dag.band(1);
        let fallback = dag.band(2);
        let zero = dag.constant(0.0);
        let cond = dag.cmp_gt(quality, zero);
        let filtered = dag.lee(vv, 2, 4.0);
        let root = dag.select(cond, filtered, fallback);

        let wire = dag.encode_ir(root).unwrap();
        let compiled = CompiledExpr::compile_ir(&wire).unwrap();
        let sp = compiled.as_spatial().unwrap();
        assert_eq!(sp.input_halos(), &[0, 2, 0]);
        assert!(!sp.requires_spacing());
    }

    #[test]
    fn shared_input_takes_max_halo_across_branches() {
        // focal_mean(a, r=1) + focal_max(a, r=3) -> a gets max(1, 3) = 3
        let mut dag = SpatialDag::new();
        let a = dag.band(0);
        let m1 = dag.focal_mean(a, 1);
        let m2 = dag.focal_max(a, 3);
        let root = dag.add(m1, m2);

        let compiled = dag.compile(root).unwrap();
        let sp = compiled.as_spatial().unwrap();
        assert_eq!(sp.input_halos(), &[3]);
        // Stage 0 (band a) is shared by both stencils and has required_halo = 3.
        assert_eq!(sp.stages()[0].required_halo, 3);
        assert_eq!(sp.stages().len(), 4);
    }

    #[test]
    fn pre_stencil_pointwise_ndvi_propagates_halo_to_both_bands() {
        // focal_mean((nir - red) / (nir + red), r=2)
        let mut dag = SpatialDag::new();
        let red = dag.band_scaled(0, 0.5, -1000.0);
        let nir = dag.band_scaled(1, 0.5, -1000.0);
        let diff = dag.sub(nir, red);
        let sum = dag.add(nir, red);
        let ndvi = dag.div(diff, sum);
        let root = dag.focal_mean(ndvi, 2);

        let compiled = dag.compile(root).unwrap();
        let sp = compiled.as_spatial().unwrap();
        assert_eq!(sp.stages().len(), 2);
        assert_eq!(sp.input_halos(), &[2, 2]);
        assert!(!sp.requires_spacing());
    }

    #[test]
    fn shared_pointwise_stage_reused_by_stencil_and_root() {
        // x = a * 2; focal_mean(x, r=2) + x
        let mut dag = SpatialDag::new();
        let a = dag.band(0);
        let two = dag.constant(2.0);
        let x = dag.mul(a, two);
        let m = dag.focal_mean(x, 2);
        let root = dag.add(m, x);

        let compiled = dag.compile(root).unwrap();
        let sp = compiled.as_spatial().unwrap();
        assert_eq!(sp.stages().len(), 3);
        assert_eq!(sp.stages()[0].required_halo, 2);
        assert_eq!(sp.stages()[1].required_halo, 0);
        assert_eq!(sp.stages()[2].required_halo, 0);
        assert_eq!(sp.input_halos(), &[2]);
        match &sp.stages()[2].kind {
            StageKind::Pointwise { inputs, .. } => {
                assert_eq!(
                    inputs,
                    &[StageInput::Stage(StageId(0)), StageInput::Stage(StageId(1))]
                );
            }
            other => panic!("expected pointwise stage, got {other:?}"),
        }
    }

    #[test]
    fn spatial_envelope_without_reachable_stencils_compiles_to_pointwise() {
        // Dead stencil node 1 is not reachable from root node 2 (band 0 + 1).
        let wire = unhex(
            "0000 01 0400
             00 00 0000803f 00000000
             13 0000
             01 0000803f
             02 0000 0200",
        );
        let compiled = CompiledExpr::compile_ir(&wire).unwrap();
        assert!(!compiled.is_spatial());
        assert_eq!(compiled.input_halo(0), 0);
        assert!(!compiled.requires_spacing());
        let expected = Program::compile(&Expr::add(Expr::band(0), Expr::constant(1.0))).unwrap();
        assert_eq!(compiled.as_pointwise(), Some(&expected));
    }

    #[test]
    fn legacy_pointwise_ir_dispatches_unchanged_through_compiled_expr() {
        // Legacy NDVI IR (no spatial envelope).
        let ndvi = unhex(
            "0600
             00 01 0000003f 00007ac4
             00 00 0000003f 00007ac4
             03 0000 0100
             02 0000 0100
             05 0200 0300
             09 0400 000080bf 0000803f",
        );
        let compiled = CompiledExpr::compile_ir(&ndvi).unwrap();
        let legacy = Program::compile_ir(&ndvi).unwrap();
        assert_eq!(compiled.as_pointwise(), Some(&legacy));
    }

    #[test]
    fn constant_only_stencil_has_zero_physical_inputs() {
        let mut dag = SpatialDag::new();
        let c = dag.constant(42.0);
        let root = dag.slope(c);
        let compiled = dag.compile(root).unwrap();
        let sp = compiled.as_spatial().unwrap();
        assert_eq!(sp.num_inputs(), 0);
        assert!(sp.input_halos().is_empty());
        assert_eq!(sp.max_input_halo(), 0);
        assert_eq!(sp.max_stage_halo(), 1);
        assert!(sp.requires_spacing());
    }

    #[test]
    fn last_u8_band_slot_requires_256_input_halos() {
        let mut dag = SpatialDag::new();
        let b = dag.band(255);
        let root = dag.roughness(b);
        let compiled = dag.compile(root).unwrap();
        let sp = compiled.as_spatial().unwrap();
        assert_eq!(sp.num_inputs(), 256);
        assert_eq!(sp.input_halo(255), 1);
        assert_eq!(sp.input_halo(0), 0);
    }

    #[test]
    fn decode_ir_rejects_malformed_spatial_inputs() {
        // Empty and truncated headers.
        assert!(matches!(
            CompiledExpr::compile_ir(&[]),
            Err(CompileError::InvalidIr(_))
        ));
        assert!(matches!(
            CompiledExpr::compile_ir(&[0, 0]),
            Err(CompileError::EmptyDag)
        ));
        assert!(matches!(
            SpatialDag::decode_ir(&[1, 0, 1, 1, 0]),
            Err(CompileError::InvalidIr(
                "expected spatial envelope discriminator 0"
            ))
        ));
        // Unsupported version.
        assert!(matches!(
            CompiledExpr::compile_ir(&[0, 0, 2, 1, 0]),
            Err(CompileError::InvalidIr("unsupported spatial IR version"))
        ));
        // Zero node count inside spatial envelope.
        assert!(matches!(
            CompiledExpr::compile_ir(&[0, 0, 1, 0, 0]),
            Err(CompileError::EmptyDag)
        ));
        // Unknown opcode tag 26.
        let unknown_tag = unhex("0000 01 0200 00 00 0000803f 00000000 1a 0000");
        assert!(matches!(
            CompiledExpr::compile_ir(&unknown_tag),
            Err(CompileError::InvalidIr("unknown opcode tag"))
        ));
        // Self-reference (node 0 referencing node 0).
        let self_ref = unhex("0000 01 0100 13 0000");
        assert!(matches!(
            CompiledExpr::compile_ir(&self_ref),
            Err(CompileError::InvalidIr("node reference out of range"))
        ));
        // Forward reference (node 1 referencing node 2).
        let fwd_ref = unhex(
            "0000 01 0300
             00 00 0000803f 00000000
             13 0200
             01 0000803f",
        );
        assert!(matches!(
            CompiledExpr::compile_ir(&fwd_ref),
            Err(CompileError::InvalidIr("node reference out of range"))
        ));
        // Zero radius.
        let zero_radius = unhex("0000 01 0200 00 00 0000803f 00000000 0f 0000 0000");
        assert!(matches!(
            CompiledExpr::compile_ir(&zero_radius),
            Err(CompileError::InvalidIr("stencil radius must be positive"))
        ));
        // Excessive radius (65 > MAX_STENCIL_RADIUS=64).
        let huge_radius = unhex("0000 01 0200 00 00 0000803f 00000000 0f 0000 4100");
        assert!(matches!(
            CompiledExpr::compile_ir(&huge_radius),
            Err(CompileError::InvalidIr("stencil radius exceeds maximum"))
        ));
        // Invalid looks: 0.0, -1.0, NaN, +Inf.
        for bad_looks in [
            0.0_f32,
            -0.0,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let mut wire = unhex("0000 01 0200 00 00 0000803f 00000000 18 0000 0200");
            wire.extend_from_slice(&bad_looks.to_le_bytes());
            assert!(
                matches!(
                    CompiledExpr::compile_ir(&wire),
                    Err(CompileError::InvalidIr(
                        "speckle filter looks must be finite and positive"
                    ))
                ),
                "expected rejection for looks={bad_looks:?}"
            );
        }
        // Trailing bytes.
        let trailing = unhex("0000 01 0200 00 00 0000803f 00000000 13 0000 ff");
        assert!(matches!(
            CompiledExpr::compile_ir(&trailing),
            Err(CompileError::InvalidIr("trailing bytes after last node"))
        ));
        // Truncated stencil operand.
        let truncated = unhex("0000 01 0200 00 00 0000803f 00000000 0f 0000 02");
        assert!(matches!(
            CompiledExpr::compile_ir(&truncated),
            Err(CompileError::InvalidIr("unexpected EOF reading u16"))
        ));
    }

    #[test]
    fn excessive_effective_halo_is_rejected() {
        // Chain 5 Mean(radius=64) stages -> effective halo = 320 > MAX_EFFECTIVE_HALO (256).
        let mut dag = SpatialDag::new();
        let mut cur = dag.band(0);
        for _ in 0..5 {
            cur = dag.focal_mean(cur, MAX_STENCIL_RADIUS);
        }
        assert!(matches!(
            dag.compile(cur),
            Err(CompileError::InvalidProgram(
                "effective halo exceeds maximum"
            ))
        ));

        // Chain 4 Mean(radius=64) stages -> effective halo = 256 == MAX_EFFECTIVE_HALO (allowed).
        let mut dag = SpatialDag::new();
        let mut cur = dag.band(0);
        for _ in 0..4 {
            cur = dag.focal_mean(cur, MAX_STENCIL_RADIUS);
        }
        let sp = dag.compile(cur).unwrap();
        assert_eq!(sp.input_halo(0), MAX_EFFECTIVE_HALO);
    }

    #[test]
    fn spatial_dag_rejects_cyclic_and_out_of_range_nodes() {
        let mut dag = SpatialDag::new();
        let self_cycle = dag.push(SpatialNode::Stencil {
            op: Stencil::Slope,
            input: SpatialNodeId(0),
        });
        assert!(matches!(
            dag.compile(self_cycle),
            Err(CompileError::InvalidProgram(
                "non-DAG or cyclic node reference"
            ))
        ));

        let mut dag = SpatialDag::new();
        let bad_ref = dag.push(SpatialNode::Stencil {
            op: Stencil::Slope,
            input: SpatialNodeId(99),
        });
        assert!(matches!(
            dag.compile(bad_ref),
            Err(CompileError::InvalidProgram("node out of range"))
        ));
    }

    #[test]
    fn spatial_program_validate_rejects_malformed_stage_graphs() {
        let band0 = Program::compile(&Expr::band(0)).unwrap();
        let make_pw = |halo| Stage {
            kind: StageKind::Pointwise {
                program: band0.clone(),
                inputs: vec![StageInput::Band(0)],
            },
            required_halo: halo,
        };

        // Empty stages.
        assert!(matches!(
            SpatialProgram::new(vec![], StageId(0), vec![], false),
            Err(CompileError::InvalidProgram("empty spatial program"))
        ));

        // Root out of range.
        assert!(matches!(
            SpatialProgram::new(vec![make_pw(0)], StageId(1), vec![0], false),
            Err(CompileError::InvalidProgram("root stage out of range"))
        ));

        // Out-of-range stencil stage ref.
        assert!(matches!(
            SpatialProgram::new(
                vec![
                    make_pw(1),
                    Stage {
                        kind: StageKind::Stencil {
                            op: Stencil::Slope,
                            input: StageId(5),
                        },
                        required_halo: 0,
                    },
                ],
                StageId(1),
                vec![1],
                true,
            ),
            Err(CompileError::InvalidProgram("stage reference out of range"))
        ));

        // Cyclic / self stage ref.
        assert!(matches!(
            SpatialProgram::new(
                vec![Stage {
                    kind: StageKind::Stencil {
                        op: Stencil::Slope,
                        input: StageId(0),
                    },
                    required_halo: 0,
                }],
                StageId(0),
                vec![],
                true,
            ),
            Err(CompileError::InvalidProgram(
                "non-DAG or cyclic stage reference"
            ))
        ));

        // Forward (non-topological) stage ref in pointwise stage.
        assert!(matches!(
            SpatialProgram::new(
                vec![
                    Stage {
                        kind: StageKind::Pointwise {
                            program: band0.clone(),
                            inputs: vec![StageInput::Stage(StageId(1))],
                        },
                        required_halo: 0,
                    },
                    make_pw(0),
                ],
                StageId(0),
                vec![0],
                false,
            ),
            Err(CompileError::InvalidProgram(
                "non-DAG or cyclic stage reference"
            ))
        ));

        // Stage halo mismatch.
        assert!(matches!(
            SpatialProgram::new(
                vec![
                    make_pw(0), // should be 1
                    Stage {
                        kind: StageKind::Stencil {
                            op: Stencil::Slope,
                            input: StageId(0),
                        },
                        required_halo: 0,
                    },
                ],
                StageId(1),
                vec![1],
                true,
            ),
            Err(CompileError::InvalidProgram("stage halo mismatch"))
        ));

        // Input halo mismatch.
        assert!(matches!(
            SpatialProgram::new(
                vec![
                    make_pw(1),
                    Stage {
                        kind: StageKind::Stencil {
                            op: Stencil::Slope,
                            input: StageId(0),
                        },
                        required_halo: 0,
                    },
                ],
                StageId(1),
                vec![0], // should be 1
                true,
            ),
            Err(CompileError::InvalidProgram("input halo mismatch"))
        ));

        // Spacing requirement mismatch.
        assert!(matches!(
            SpatialProgram::new(
                vec![
                    make_pw(1),
                    Stage {
                        kind: StageKind::Stencil {
                            op: Stencil::Slope,
                            input: StageId(0),
                        },
                        required_halo: 0,
                    },
                ],
                StageId(1),
                vec![1],
                false, // should be true
            ),
            Err(CompileError::InvalidProgram("spacing requirement mismatch"))
        ));
    }

    #[test]
    fn cache_identity_distinguishes_stencils_radii_and_parameters() {
        let compile = |f: fn(&mut SpatialDag, SpatialNodeId) -> SpatialNodeId| {
            let mut dag = SpatialDag::new();
            let b = dag.band(0);
            let root = f(&mut dag, b);
            match dag.compile(root).unwrap() {
                CompiledExpr::Spatial(sp) => sp,
                CompiledExpr::Pointwise(_) => panic!("expected spatial"),
            }
        };

        let slope = compile(|d, b| d.slope(b));
        let aspect = compile(|d, b| d.aspect(b));
        let mean1 = compile(|d, b| d.focal_mean(b, 1));
        let mean2 = compile(|d, b| d.focal_mean(b, 2));
        let lee4 = compile(|d, b| d.lee(b, 2, 4.0));
        let lee5 = compile(|d, b| d.lee(b, 2, 5.0));

        assert!(slope.same_program(&compile(|d, b| d.slope(b))));
        assert!(!slope.same_program(&aspect));
        assert!(!mean1.same_program(&mean2));
        assert!(!lee4.same_program(&lee5));
    }

    #[test]
    fn shared_pointwise_chain_feeding_multiple_stencils_compiles_linearly() {
        // Shared chain of length N = 128 feeding K = 32 distinct pre-stencil branches.
        // Without cross-stage materialization this would emit O(N * K) > 4000 insns.
        let mut dag = SpatialDag::new();
        let mut chain = dag.band(0);
        for i in 0..128 {
            let c = dag.constant(i as f32 + 1.0);
            chain = dag.add(chain, c);
        }

        let mut acc: Option<SpatialNodeId> = None;
        for k in 0..32 {
            let offset = dag.constant(1000.0 + k as f32);
            let shifted = dag.add(chain, offset);
            let s = dag.slope(shifted);
            acc = Some(match acc {
                None => s,
                Some(prev) => dag.add(prev, s),
            });
        }
        let root = acc.unwrap();

        let compiled = dag.compile(root).unwrap();
        let sp = compiled.as_spatial().unwrap();
        assert_eq!(sp.input_halos(), &[1]);
        assert!(sp.requires_spacing());

        let total_insns: usize = sp
            .stages()
            .iter()
            .map(|s| match &s.kind {
                StageKind::Pointwise { program, .. } => program.insns().len(),
                StageKind::Stencil { .. } => 1,
            })
            .sum();
        // Linear in N + K (~257 for the shared chain + ~3*32 for branches + 32 stencils + ~64 root).
        // Quadratic duplication would exceed 4,000 instructions.
        assert!(
            total_insns < 600,
            "expected linear compiled instruction count, got {total_insns}"
        );
    }

    #[test]
    fn instruction_budget_is_enforced() {
        // Build a valid pointwise stage of 1024 instructions and repeat it across stages
        // until total instructions exceed MAX_SPATIAL_INSNS.
        let mut dag = Dag::new();
        let mut cur = dag.band(0);
        for i in 0..512 {
            let c = dag.constant(i as f32 + 1.0);
            cur = dag.add(cur, c);
        }
        let big_prog = dag.compile(cur).unwrap();
        assert!(big_prog.insns().len() > 1000);

        let num_stages = (MAX_SPATIAL_INSNS / big_prog.insns().len()) + 2;
        let mut stages = Vec::with_capacity(num_stages);
        stages.push(Stage {
            kind: StageKind::Pointwise {
                program: big_prog.clone(),
                inputs: vec![StageInput::Band(0)],
            },
            required_halo: 0,
        });
        for i in 1..num_stages {
            stages.push(Stage {
                kind: StageKind::Pointwise {
                    program: big_prog.clone(),
                    inputs: vec![StageInput::Stage(StageId((i - 1) as u32))],
                },
                required_halo: 0,
            });
        }
        let root = StageId((num_stages - 1) as u32);
        assert!(matches!(
            SpatialProgram::new(stages, root, vec![0], false),
            Err(CompileError::InvalidProgram(
                "spatial program exceeds instruction budget"
            ))
        ));
    }

    #[test]
    fn validate_rejects_oversized_and_mismatched_input_halos() {
        let band0 = Program::compile(&Expr::band(0)).unwrap();
        let const_prog = Program::compile(&Expr::constant(1.0)).unwrap();

        // > 256 input_halos must be rejected (prevents silent u16 truncation or bogus slots).
        assert!(matches!(
            SpatialProgram::new(
                vec![Stage {
                    kind: StageKind::Pointwise {
                        program: band0.clone(),
                        inputs: vec![StageInput::Band(0)],
                    },
                    required_halo: 0,
                }],
                StageId(0),
                vec![0; 257],
                false,
            ),
            Err(CompileError::InvalidProgram("too many input halos"))
        ));

        // Extra trailing entries beyond highest referenced band + 1 must be rejected.
        assert!(matches!(
            SpatialProgram::new(
                vec![Stage {
                    kind: StageKind::Pointwise {
                        program: band0,
                        inputs: vec![StageInput::Band(0)],
                    },
                    required_halo: 0,
                }],
                StageId(0),
                vec![0, 0],
                false,
            ),
            Err(CompileError::InvalidProgram("input halo length mismatch"))
        ));

        // Non-empty input_halos when no physical bands are referenced must be rejected.
        assert!(matches!(
            SpatialProgram::new(
                vec![Stage {
                    kind: StageKind::Pointwise {
                        program: const_prog,
                        inputs: vec![],
                    },
                    required_halo: 0,
                }],
                StageId(0),
                vec![0],
                false,
            ),
            Err(CompileError::InvalidProgram("input halo length mismatch"))
        ));
    }

    #[test]
    fn validate_rejects_multi_output_pointwise_stage() {
        let mut dag = Dag::new();
        let b0 = dag.band(0);
        let b1 = dag.band(1);
        let b2 = dag.band(2);
        let rgb_prog = dag.compile_multi(&[b0, b1, b2]).unwrap();
        assert_eq!(rgb_prog.outputs().len(), 3);

        assert!(matches!(
            SpatialProgram::new(
                vec![Stage {
                    kind: StageKind::Pointwise {
                        program: rgb_prog,
                        inputs: vec![
                            StageInput::Band(0),
                            StageInput::Band(1),
                            StageInput::Band(2),
                        ],
                    },
                    required_halo: 0,
                }],
                StageId(0),
                vec![0, 0, 0],
                false,
            ),
            Err(CompileError::InvalidProgram(
                "pointwise stage must have single output"
            ))
        ));
    }

    #[test]
    fn slope_of_abs_of_focal_mean_stage_halos() {
        // slope(abs(focal_mean(a, radius=2))) -> stage halos [3, 1, 1, 0]
        let mut dag = SpatialDag::new();
        let a = dag.band(0);
        let m = dag.focal_mean(a, 2);
        let ab = dag.abs(m);
        let root = dag.slope(ab);

        let compiled = dag.compile(root).unwrap();
        let sp = compiled.as_spatial().unwrap();
        let stage_halos: Vec<u32> = sp.stages().iter().map(|s| s.required_halo).collect();
        assert_eq!(stage_halos, vec![3, 1, 1, 0]);
        assert_eq!(sp.input_halos(), &[3]);
        assert!(sp.requires_spacing());
    }

    #[test]
    fn arithmetic_builders_do_not_panic_on_invalid_handles() {
        let mut dag = SpatialDag::new();
        let bad = SpatialNodeId(99);
        let r1 = dag.add(bad, bad);
        let r2 = dag.sub(bad, bad);
        let r3 = dag.mul(bad, bad);
        let r4 = dag.div(bad, bad);
        for root in [r1, r2, r3, r4] {
            assert!(matches!(
                dag.compile(root),
                Err(CompileError::InvalidProgram("node out of range"))
            ));
        }
    }
}

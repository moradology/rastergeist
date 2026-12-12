//! Manifest v4: the page-pool command stream and the scenes that sample it.
//!
//! Rust's [`ResidencyLedger`](crate::residency::ResidencyLedger) owns the page
//! pool, the page table and every budget decision; the host executes the
//! commands verbatim and never searches, budgets or reports what it holds.
//! Single views and mosaics share this format. Mosaic scene records run front to back.
//!
//! # Layout (little endian)
//! ```text
//! Offset  Size             Field
//! 0       4                MAGIC  0x52474d34 ("4MGR")
//! 4       4                seq    monotonic per engine, never repeats
//! 8       4                flags  bit0 MOSAIC, bit1 RGBA, bit2 ROW_STREAMING, bit3 U32_INDICES
//! 12      4                n_cmd
//! 16      4                n_scene
//! 20      4                n_vertex   total over scenes
//! 24      4                n_index    total over scenes
//! 28      4                GPU layer length in u32 words (0 for the evaluated path)
//! 32      20 * n_cmd       commands [op, a, b, c, d]
//! L       8 bytes          opcode and q (f32 bits) when FLAG_STACK is set
//! L       4 * layer_words  GPU layer when FLAG_GPU_EXPR is set
//! S       scene records    draw order
//! V       24 * n_vertex    vertices: off_hi.xy f32, off_lo.xy f32, q.xy f32
//! I       (2|4) * n_index  scene-local indices
//! ```
//!
//! Each GPU layer begins with input and segment counts. Each input contains
//! pool ID, SourceId, band, PR 1 dtype, flags (nearest, has nodata), two
//! little-endian words of f64 nodata, f32 scale and offset bits, window count,
//! then physical (IFD, window) pairs in scene-level order. Calibration is
//! applied by the BAND instructions. Each segment carries a word count,
//! output count, the complete PR 1 UBO, and (lo, hi, flags) per output. Flags
//! carry may-NaN, finite and the validity class (all/none/mixed) in bits 2..3.
//! RGB adds three minima, three maxima, and gamma as f32 bits.
//!
//! Commands address pool `op >> 8`. Pool zero retains the original v4 ABI.
//! `op & 255 == 10` releases an entire pool/table before replacement arrays
//! are allocated. POOL's format byte is R32UI, RGBA8, R8UI, R16UI, R16I or
//! R32F (0..5). All slot and window indices are local to the addressed pool.
//!
//! # Commands, in the order the host applies them
//! `(CLEAR_LAYER | DROP_PAGES)? POOL? COMMIT* EVICT* UNMAP* WIN_FREE* WIN* MAP*`
//!
//! | op   | name          | a                                          | b       | c                             | d              |
//! |------|---------------|--------------------------------------------|---------|-------------------------------|----------------|
//! | 0x01 | `POOL`        | `page_log2 \| atlas_log2 << 8 \| format << 16` | layers  | `win_side_log2 \| cols_log2 << 16` | window rows |
//! | 0x02 | `CLEAR_LAYER` | 0                                          | 0       | 0                             | 0              |
//! | 0x03 | `DROP_PAGES`  | 0                                          | 0       | 0                             | 0              |
//! | 0x04 | `COMMIT`      | slot                                       | 0       | 0                             | 0              |
//! | 0x05 | `EVICT`       | slot                                       | 0       | 0                             | 0              |
//! | 0x06 | `UNMAP`       | win                                        | px      | py                            | 0              |
//! | 0x07 | `WIN_FREE`    | win                                        | 0       | 0                             | 0              |
//! | 0x08 | `WIN`         | `win \| ifd << 16`                          | group   | origin_x (i32)                | origin_y (i32) |
//! | 0x09 | `MAP`         | win                                        | px      | py                            | `slot \| ready << 16` |
//!
//! * `CLEAR_LAYER` — the layer identity changed (mode or sources): every
//!   resident page, every window
//!   and the scene mesh go. The pool itself stays unless `POOL` follows.
//! * `DROP_PAGES` — the expression, stretch or pixel format changed: every
//!   page and window goes; the scene mesh stays.
//! * `POOL` — delete the pool and the page table, then create them with this
//!   geometry: every slot is free, every window empty. The host deletes
//!   before it allocates, so the peak is `max(old, new)`, never their sum.
//! * `COMMIT` — the page in `slot` finished streaming.
//! * `EVICT` — the page in `slot` is released (and unmapped if it was mapped).
//! * `UNMAP` — the page leaves its window but keeps its slot and rows (parked).
//! * `WIN_FREE` — the window is released; its level holds no mapped page.
//! * `WIN` — the window addresses level `(group, ifd)` from page `origin`.
//!   Every page mapped in it lies inside the new range (`UNMAP`s precede it).
//! * `MAP` — page `(px, py)` of the window's level lives in `slot` with
//!   `ready` rows already present. The slot is free (a cold map) or already
//!   holds that page (a warm map of a parked page: no upload, and `ready > 0`
//!   resumes its strips).
//!
//! # Scene record (80 B + 56 B per level)
//! ```text
//! +0   u32   scene index (0 for a single view)
//! +4   u32   group (the ledger's binding group)
//! +8   u32   n_levels | ref_level << 16
//! +12  u32   first_vertex        +16  u32  n_vertex
//! +20  u32   first_index         +24  u32  n_index
//! +28  u32   mesh key (unchanged: the host keeps its buffers)
//! +32  f64   origin_x            +40  f64  origin_y     (EPSG:3857 m)
//! +48  f32x4 bounds (left, bottom, right, top) relative to the origin
//! +64  u32   size_x              +68  u32  size_y       (reference texels the mesh spans)
//! +72  u32   mesh cells          +76  f32  lod_bias (octaves)
//! per level, finest first:
//! +0   u32   ifd
//! +4   u32   dims_x              +8   u32  dims_y
//! +12  i32   I_x                 +16  i32  I_y          (scene anchor at this level)
//! +20  f32   phi_x               +24  f32  phi_y
//! +28  f32   s_x                 +32  f32  s_y
//! +36  f32   octave
//! +40  u32   window index (0xFFFFFFFF: none)
//! +44  u32   tile_w              +48  u32  tile_h       (strip routing)
//! +52  u32   reserved
//! ```
//!
//! # Strips
//! The strip descriptor `[qid, id, ifd, tx, ty, start, count, w, h, format]` is
//! unchanged. The host resolves `ifd` to a level of the installed scene, cuts
//! the strip at page boundaries, uploads each segment into the slot its page
//! is mapped to and advances that page's `ready` rows; the ledger computes the
//! same rows from the same strips. Segments of unmapped pages are skipped.
use crate::page_pool::{PoolGeometry, Slot};
use crate::page_table::PageTableGeometry;
use crate::residency::GroupId;
use rg_plan::SceneMesh;

pub const MAGIC: u32 = 0x5247_4d34;
pub const HEADER_BYTES: usize = 32;
pub const COMMAND_WORDS: usize = 5;
pub const SCENE_BYTES: usize = 80;
pub const LEVEL_BYTES: usize = 56;
pub const VERTEX_BYTES: usize = 24;

/// Two words after the commands identify the reduction opcode and binary32 percentile.
pub const FLAG_STACK: u32 = 64;
pub const FLAG_COMPOSITE: u32 = 32;
pub const FLAG_GPU_EXPR: u32 = 16;
/// Destroy one pool and its page table. The high 24 bits of a command opcode
/// select its pool, with zero reserved for the original evaluated pool.
pub const OP_FREE_POOL: u32 = 10;
pub const FLAG_MOSAIC: u32 = 1;
pub const FLAG_RGBA: u32 = 2;
pub const FLAG_ROW_STREAMING: u32 = 4;
pub const FLAG_U32_INDICES: u32 = 8;

pub const OP_POOL: u32 = 0x01;
pub const OP_CLEAR_LAYER: u32 = 0x02;
pub const OP_DROP_PAGES: u32 = 0x03;
pub const OP_COMMIT: u32 = 0x04;
pub const OP_EVICT: u32 = 0x05;
pub const OP_UNMAP: u32 = 0x06;
pub const OP_WIN_FREE: u32 = 0x07;
pub const OP_WIN: u32 = 0x08;
pub const OP_MAP: u32 = 0x09;

/// A level without a window: none of its pages is mapped.
pub const NO_WINDOW: u32 = u32::MAX;

/// One page-pool decision of the ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PageCmd {
    Pool(PoolGeometry, PageTableGeometry),
    ClearLayer,
    DropPages,
    Commit(Slot),
    Evict(Slot),
    Unmap {
        win: u16,
        px: u32,
        py: u32,
    },
    WinFree(u16),
    Win {
        win: u16,
        group: GroupId,
        ifd: u16,
        origin: [i32; 2],
    },
    Map {
        win: u16,
        px: u32,
        py: u32,
        slot: Slot,
        ready: u16,
    },
}

impl PageCmd {
    /// Position in `(CLEAR_LAYER | DROP_PAGES)? POOL? COMMIT* EVICT* UNMAP* WIN_FREE* WIN* MAP*`.
    pub fn rank(&self) -> u8 {
        match self {
            Self::ClearLayer | Self::DropPages => 0,
            Self::Pool(..) => 1,
            Self::Commit(_) => 2,
            Self::Evict(_) => 3,
            Self::Unmap { .. } => 4,
            Self::WinFree(_) => 5,
            Self::Win { .. } => 6,
            Self::Map { .. } => 7,
        }
    }

    pub(crate) fn words(&self) -> [u32; COMMAND_WORDS] {
        match *self {
            Self::Pool(pool, table) => [
                OP_POOL,
                u32::from(pool.page_log2)
                    | u32::from(pool.atlas_log2) << 8
                    | (pool.format as u32) << 16,
                u32::from(pool.layers),
                u32::from(table.side_log2) | u32::from(table.cols_log2) << 16,
                u32::from(table.rows),
            ],
            Self::ClearLayer => [OP_CLEAR_LAYER, 0, 0, 0, 0],
            Self::DropPages => [OP_DROP_PAGES, 0, 0, 0, 0],
            Self::Commit(slot) => [OP_COMMIT, u32::from(slot.0), 0, 0, 0],
            Self::Evict(slot) => [OP_EVICT, u32::from(slot.0), 0, 0, 0],
            Self::Unmap { win, px, py } => [OP_UNMAP, u32::from(win), px, py, 0],
            Self::WinFree(win) => [OP_WIN_FREE, u32::from(win), 0, 0, 0],
            Self::Win {
                win,
                group,
                ifd,
                origin,
            } => [
                OP_WIN,
                u32::from(win) | u32::from(ifd) << 16,
                group.raw(),
                origin[0] as u32,
                origin[1] as u32,
            ],
            Self::Map {
                win,
                px,
                py,
                slot,
                ready,
            } => [
                OP_MAP,
                u32::from(win),
                px,
                py,
                u32::from(slot.0) | u32::from(ready) << 16,
            ],
        }
    }
}

/// One scene of a manifest: its mesh and the window of each of its levels.
pub(crate) struct Scene<'a> {
    pub index: u32,
    pub group: GroupId,
    pub mesh: &'a SceneMesh,
    /// The page-table window of each level of `mesh`, where it has one.
    pub windows: Vec<Option<u16>>,
}

/// Encode a manifest. Scene indices are 16-bit (meshes hold at most 65535
/// vertices); `FLAG_U32_INDICES` is reserved for meshes beyond that.
pub(crate) fn encode(seq: u32, flags: u32, commands: &[PageCmd], scenes: &[Scene]) -> Vec<u8> {
    debug_assert!(commands.windows(2).all(|c| c[0].rank() <= c[1].rank()));
    encode_view(
        seq,
        flags,
        &commands.iter().map(PageCmd::words).collect::<Vec<_>>(),
        scenes,
        &[],
    )
}

pub(crate) fn encode_view(
    seq: u32,
    flags: u32,
    commands: &[[u32; 5]],
    scenes: &[Scene],
    layer: &[u32],
) -> Vec<u8> {
    let vertices: usize = scenes.iter().map(|s| s.mesh.vertices.len()).sum();
    let indices: usize = scenes.iter().map(|s| s.mesh.indices.len()).sum();
    let records: usize = scenes
        .iter()
        .map(|s| SCENE_BYTES + LEVEL_BYTES * s.mesh.levels.len())
        .sum();
    let mut out = Vec::with_capacity(
        HEADER_BYTES
            + 4 * COMMAND_WORDS * commands.len()
            + records
            + VERTEX_BYTES * vertices
            + 2 * indices,
    );
    let u32s = |out: &mut Vec<u8>, words: &[u32]| {
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
    };
    let f32s = |out: &mut Vec<u8>, values: &[f32]| {
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    };
    debug_assert_eq!(flags & FLAG_U32_INDICES, 0, "scene meshes index with u16");
    u32s(
        &mut out,
        &[
            MAGIC,
            seq,
            flags,
            commands.len() as u32,
            scenes.len() as u32,
            vertices as u32,
            indices as u32,
            layer.len() as u32,
        ],
    );
    for c in commands {
        u32s(&mut out, c);
    }
    u32s(&mut out, layer);
    let (mut first_vertex, mut first_index) = (0u32, 0u32);
    for s in scenes {
        let m = s.mesh;
        debug_assert_eq!(s.windows.len(), m.levels.len());
        u32s(
            &mut out,
            &[
                s.index,
                s.group.raw(),
                m.levels.len() as u32 | (u32::from(m.ref_level) << 16),
                first_vertex,
                m.vertices.len() as u32,
                first_index,
                m.indices.len() as u32,
                m.key.raw(),
            ],
        );
        for v in m.origin {
            out.extend_from_slice(&v.to_le_bytes());
        }
        f32s(&mut out, &m.bounds);
        u32s(
            &mut out,
            &[
                m.rect.width(),
                m.rect.height(),
                u32::from(m.cells),
                rg_plan::LOD_BIAS.to_bits(),
            ],
        );
        for (level, window) in m.levels.iter().zip(&s.windows) {
            u32s(
                &mut out,
                &[u32::from(level.ifd), level.dims[0], level.dims[1]],
            );
            u32s(&mut out, &level.anchor.map(|v| v as u32));
            f32s(&mut out, &level.phase);
            f32s(&mut out, &level.scale);
            f32s(&mut out, &[level.octave]);
            u32s(
                &mut out,
                &[
                    window.map_or(NO_WINDOW, u32::from),
                    level.tile[0],
                    level.tile[1],
                    0,
                ],
            );
        }
        first_vertex += m.vertices.len() as u32;
        first_index += m.indices.len() as u32;
    }
    for s in scenes {
        for v in &s.mesh.vertices {
            f32s(&mut out, &v.off_hi);
            f32s(&mut out, &v.off_lo);
            f32s(&mut out, &v.px);
        }
    }
    for s in scenes {
        for i in &s.mesh.indices {
            out.extend_from_slice(&i.to_le_bytes());
        }
    }
    out
}

/// A decoded level record (tests and tooling).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodedLevel {
    pub ifd: u16,
    pub dims: [u32; 2],
    pub anchor: [i32; 2],
    pub phase: [f32; 2],
    pub scale: [f32; 2],
    pub octave: f32,
    pub window: Option<u16>,
    pub tile: [u32; 2],
}

/// A decoded scene record (tests and tooling).
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedScene {
    pub index: u32,
    pub group: u32,
    pub ref_level: u16,
    pub vertices: std::ops::Range<u32>,
    pub indices: std::ops::Range<u32>,
    pub key: u32,
    pub origin: [f64; 2],
    pub bounds: [f32; 4],
    pub size: [u32; 2],
    pub cells: u32,
    pub lod_bias: f32,
    pub levels: Vec<DecodedLevel>,
}

/// Decoded raw binding, in expression input order.
#[derive(Clone, Debug, PartialEq)]
pub struct BandBinding {
    pub pool_id: u32,
    pub source: u32,
    pub band: u16,
    pub dtype: rg_expr::gpu::GpuDtype,
    pub nearest: bool,
    pub nodata: Option<f64>,
    pub scale: f32,
    pub add_offset: f32,
    pub windows: Vec<(u16, Option<u16>)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerSegment {
    pub words: Vec<u32>,
    pub outputs: Vec<rg_expr::gpu::Facts>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GpuLayer {
    pub bindings: Vec<BandBinding>,
    pub segments: Vec<LayerSegment>,
    pub stretch: Option<rg_kernel::RgbStretch>,
}

pub(crate) fn decode_layer(bytes: &[u8]) -> Option<GpuLayer> {
    use rg_expr::gpu::{Facts, GpuDtype, Interval, ValidityFact, decode_gpu};
    let mut words = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let inputs = words.next()?;
    let count = words.next()?;
    if !(1..=256).contains(&inputs) || !matches!(count, 1 | 3) {
        return None;
    }
    let mut bindings = Vec::new();
    for _ in 0..inputs {
        let pool_id = words.next()?;
        let source = words.next()?;
        let band = words.next()?.try_into().ok()?;
        let dtype = match words.next()? {
            0 => GpuDtype::U8,
            2 => GpuDtype::U16,
            3 => GpuDtype::I16,
            4 => GpuDtype::U32,
            6 => GpuDtype::F32,
            _ => return None,
        };
        let flags = words.next()?;
        let nd = u64::from(words.next()?) | (u64::from(words.next()?) << 32);
        let scale = f32::from_bits(words.next()?);
        let add_offset = f32::from_bits(words.next()?);
        let mut windows = Vec::new();
        for _ in 0..words.next()? {
            let ifd = words.next()?.try_into().ok()?;
            let win = words.next()?;
            windows.push((
                ifd,
                if win == NO_WINDOW {
                    None
                } else {
                    Some(win.try_into().ok()?)
                },
            ));
        }
        if pool_id == 0 || flags > 3 {
            return None;
        }
        bindings.push(BandBinding {
            pool_id,
            source,
            band,
            dtype,
            nearest: flags & 1 != 0,
            nodata: (flags & 2 != 0).then(|| f64::from_bits(nd)),
            scale,
            add_offset,
            windows,
        });
    }
    let mut segments = Vec::new();
    let mut outputs_count = 0;
    for _ in 0..count {
        let n = words.next()? as usize;
        let channels = words.next()? as usize;
        if n > words.len() {
            return None;
        }
        let code: Vec<_> = words.by_ref().take(n).collect();
        let p = decode_gpu(&code).ok()?;
        if p.outputs().len() != channels || u32::from(p.num_inputs()) > inputs {
            return None;
        }
        let mut outputs = Vec::new();
        for _ in 0..channels {
            let lo = f32::from_bits(words.next()?);
            let hi = f32::from_bits(words.next()?);
            let flags = words.next()?;
            let validity = match flags >> 2 {
                0 => ValidityFact::AllValid,
                1 => ValidityFact::NoneValid,
                2 => ValidityFact::Mixed,
                _ => return None,
            };
            outputs.push(Facts {
                interval: Interval { lo, hi },
                may_nan: flags & 1 != 0,
                finite: flags & 2 != 0,
                validity,
            });
        }
        outputs_count += channels;
        segments.push(LayerSegment {
            words: code,
            outputs,
        });
    }
    let mut float = || words.next().map(f32::from_bits);
    let stretch = match outputs_count {
        1 => None,
        3 => Some(rg_kernel::RgbStretch {
            min: [float()?, float()?, float()?],
            max: [float()?, float()?, float()?],
            gamma: float()?,
        }),
        _ => return None,
    };
    (words.len() == 0).then_some(GpuLayer {
        bindings,
        segments,
        stretch,
    })
}

/// A decoded manifest (tests and tooling).
#[derive(Clone, Debug, PartialEq)]
pub struct Decoded {
    pub seq: u32,
    pub flags: u32,
    pub commands: Vec<[u32; COMMAND_WORDS]>,
    pub scenes: Vec<DecodedScene>,
    pub gpu_layer: Option<GpuLayer>,
    pub stack: Option<rg_core::CompositeKind>,
    pub scene_layers: std::collections::BTreeMap<u32, GpuLayer>,
    pub vertex_count: u32,
    pub index_count: u32,
}

/// Decode a manifest; `None` unless `bytes` is exactly one well-formed Manifest v4.
pub fn decode(bytes: &[u8]) -> Option<Decoded> {
    let u32_at = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    };
    let f32_at = |at: usize| u32_at(at).map(f32::from_bits);
    let f64_at = |at: usize| -> Option<f64> {
        Some(f64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
    };
    if u32_at(0)? != MAGIC {
        return None;
    }
    let (seq, flags) = (u32_at(4)?, u32_at(8)?);
    let (n_cmd, n_scene) = (u32_at(12)? as usize, u32_at(16)? as usize);
    let (vertex_count, index_count) = (u32_at(20)?, u32_at(24)?);
    let mut at = HEADER_BYTES;
    if n_cmd > bytes.len() / (4 * COMMAND_WORDS) || n_scene > bytes.len() / SCENE_BYTES {
        return None;
    }
    let mut commands = Vec::with_capacity(n_cmd);
    for _ in 0..n_cmd {
        let mut c = [0; COMMAND_WORDS];
        for (i, w) in c.iter_mut().enumerate() {
            *w = u32_at(at + 4 * i)?;
        }
        commands.push(c);
        at += 4 * COMMAND_WORDS;
    }
    let stack = if flags & FLAG_STACK != 0 {
        if !(1..=16).contains(&n_scene)
            || flags & FLAG_MOSAIC == 0
            || flags & (FLAG_RGBA | FLAG_GPU_EXPR) != 0
        {
            return None;
        }
        let q = f32_at(at + 4)?;
        if !(0.0..=1.0).contains(&q) {
            return None;
        }
        let kind = match u32_at(at)? {
            1 => rg_core::CompositeKind::Min,
            2 => rg_core::CompositeKind::Max,
            4 => rg_core::CompositeKind::Count,
            6 => rg_core::CompositeKind::Median,
            7 => rg_core::CompositeKind::Percentile {
                q_bits: q.to_bits(),
            },
            _ => return None,
        };
        at += 8;
        Some(kind)
    } else {
        None
    };
    let layer_words = u32_at(28)? as usize;
    if (flags & FLAG_GPU_EXPR != 0) != (layer_words != 0) {
        return None;
    }
    let end = at.checked_add(layer_words.checked_mul(4)?)?;
    let mut scene_layers = std::collections::BTreeMap::new();
    let gpu_layer = if layer_words != 0 && flags & FLAG_MOSAIC != 0 {
        while at < end {
            let index = u32_at(at)?;
            let len = u32_at(at + 4)? as usize;
            at += 8;
            let next = at.checked_add(len.checked_mul(4)?)?;
            if next > end
                || scene_layers
                    .insert(index, decode_layer(bytes.get(at..next)?)?)
                    .is_some()
            {
                return None;
            }
            at = next;
        }
        None
    } else if layer_words != 0 {
        Some(decode_layer(bytes.get(at..end)?)?)
    } else {
        None
    };
    at = end;
    let mut scenes = Vec::with_capacity(n_scene);
    for _ in 0..n_scene {
        let levels_word = u32_at(at + 8)?;
        let n_levels = (levels_word & 0xffff) as usize;
        let (first_vertex, n_vertex) = (u32_at(at + 12)?, u32_at(at + 16)?);
        let (first_index, n_index) = (u32_at(at + 20)?, u32_at(at + 24)?);
        let mut scene = DecodedScene {
            index: u32_at(at)?,
            group: u32_at(at + 4)?,
            ref_level: (levels_word >> 16) as u16,
            vertices: first_vertex..first_vertex.checked_add(n_vertex)?,
            indices: first_index..first_index.checked_add(n_index)?,
            key: u32_at(at + 28)?,
            origin: [f64_at(at + 32)?, f64_at(at + 40)?],
            bounds: [
                f32_at(at + 48)?,
                f32_at(at + 52)?,
                f32_at(at + 56)?,
                f32_at(at + 60)?,
            ],
            size: [u32_at(at + 64)?, u32_at(at + 68)?],
            cells: u32_at(at + 72)?,
            lod_bias: f32_at(at + 76)?,
            levels: Vec::with_capacity(n_levels),
        };
        at += SCENE_BYTES;
        for _ in 0..n_levels {
            let window = u32_at(at + 40)?;
            scene.levels.push(DecodedLevel {
                ifd: u32_at(at)? as u16,
                dims: [u32_at(at + 4)?, u32_at(at + 8)?],
                anchor: [u32_at(at + 12)? as i32, u32_at(at + 16)? as i32],
                phase: [f32_at(at + 20)?, f32_at(at + 24)?],
                scale: [f32_at(at + 28)?, f32_at(at + 32)?],
                octave: f32_at(at + 36)?,
                window: (window != NO_WINDOW).then_some(window as u16),
                tile: [u32_at(at + 44)?, u32_at(at + 48)?],
            });
            at += LEVEL_BYTES;
        }
        if scene.vertices.end > vertex_count || scene.indices.end > index_count {
            return None;
        }
        scenes.push(scene);
    }
    let index_bytes: usize = if flags & FLAG_U32_INDICES != 0 { 4 } else { 2 };
    let end = at
        .checked_add(VERTEX_BYTES.checked_mul(vertex_count as usize)?)?
        .checked_add(index_bytes.checked_mul(index_count as usize)?)?;
    (end == bytes.len()).then_some(Decoded {
        seq,
        flags,
        commands,
        scenes,
        vertex_count,
        index_count,
        gpu_layer,
        stack,
        scene_layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::Rect;
    use rg_plan::{MeshVertex, SceneLevel};

    fn mesh() -> SceneMesh {
        let vertex = |x: f32, y: f32| MeshVertex {
            off_hi: [x * 10., y * -10.],
            off_lo: [0.25, -0.5],
            px: [x, y],
        };
        let level = |ifd, dims: u32, scale: f32| SceneLevel {
            ifd,
            dims: [dims, dims / 2],
            tile: [512, 256],
            anchor: [-3, 7],
            phase: [0.25, 0.5],
            scale: [scale, scale],
            octave: -scale.log2(),
        };
        SceneMesh::from_parts(
            [1e7, -2.5e6],
            Rect::new(128, 64, 192, 96),
            vec![level(0, 4096, 1.), level(2, 1024, 0.25)],
            vec![
                vertex(0., 0.),
                vertex(64., 0.),
                vertex(64., 32.),
                vertex(0., 32.),
            ],
            vec![0, 1, 2, 0, 2, 3],
        )
    }

    #[test]
    fn a_manifest_round_trips_through_the_wire() {
        let m = mesh();
        let pool = PoolGeometry {
            page_log2: 8,
            atlas_log2: 1,
            layers: 96,
            format: true.into(),
        };
        let table = PageTableGeometry::choose(8, 4096);
        let group = GroupId::ZERO;
        let commands = [
            PageCmd::ClearLayer,
            PageCmd::Pool(pool, table),
            PageCmd::Commit(Slot(3)),
            PageCmd::Evict(Slot(4)),
            PageCmd::Unmap {
                win: 1,
                px: 9,
                py: 8,
            },
            PageCmd::WinFree(5),
            PageCmd::Win {
                win: 2,
                group,
                ifd: 7,
                origin: [-1, 40],
            },
            PageCmd::Map {
                win: 2,
                px: 10,
                py: 41,
                slot: Slot(0x7fff),
                ready: 256,
            },
        ];
        let scene = Scene {
            index: 0,
            group,
            mesh: &m,
            windows: vec![Some(2), None],
        };
        let bytes = encode(9, FLAG_RGBA | FLAG_ROW_STREAMING, &commands, &[scene]);
        assert_eq!(
            bytes.len(),
            HEADER_BYTES + 20 * 8 + SCENE_BYTES + 2 * LEVEL_BYTES + 4 * VERTEX_BYTES + 6 * 2
        );
        let d = decode(&bytes).expect("well formed");
        assert_eq!((d.seq, d.flags), (9, FLAG_RGBA | FLAG_ROW_STREAMING));
        assert_eq!(
            d.commands,
            vec![
                [OP_CLEAR_LAYER, 0, 0, 0, 0],
                [OP_POOL, 8 | 1 << 8 | 1 << 16, 96, 5 | 6 << 16, 1],
                [OP_COMMIT, 3, 0, 0, 0],
                [OP_EVICT, 4, 0, 0, 0],
                [OP_UNMAP, 1, 9, 8, 0],
                [OP_WIN_FREE, 5, 0, 0, 0],
                [OP_WIN, 2 | 7 << 16, 0, -1i32 as u32, 40],
                [OP_MAP, 2, 10, 41, 0x7fff | 256 << 16],
            ]
        );
        assert_eq!((d.vertex_count, d.index_count), (4, 6));
        let s = &d.scenes[0];
        assert_eq!(
            (s.index, s.group, s.ref_level, s.key),
            (0, 0, 0, m.key.raw())
        );
        assert_eq!((s.vertices.clone(), s.indices.clone()), (0..4, 0..6));
        assert_eq!((s.origin, s.bounds), (m.origin, m.bounds));
        assert_eq!((s.size, s.cells), ([64, 32], 1));
        assert_eq!(s.lod_bias, 1.15_f64.log2() as f32);
        assert_eq!(s.levels.len(), 2);
        for (level, (decoded, window)) in m.levels.iter().zip(s.levels.iter().zip([Some(2), None]))
        {
            assert_eq!(
                *decoded,
                DecodedLevel {
                    ifd: level.ifd,
                    dims: level.dims,
                    anchor: level.anchor,
                    phase: level.phase,
                    scale: level.scale,
                    octave: level.octave,
                    window,
                    tile: level.tile,
                }
            );
        }
        // The vertex stream is the mesh's 24-byte records, then its u16 indices.
        let v = HEADER_BYTES + 20 * 8 + SCENE_BYTES + 2 * LEVEL_BYTES;
        assert_eq!(bytes[v + 24..v + 28], 640f32.to_le_bytes());
        assert_eq!(bytes[v + 40..v + 44], 64f32.to_le_bytes());
        assert_eq!(bytes[v + 44..v + 48], 0f32.to_le_bytes());
        assert_eq!(bytes[bytes.len() - 2..], 3u16.to_le_bytes());
        // Truncated or foreign bytes are not a manifest.
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&0x52474d33_u32.to_le_bytes()), None);
    }
}

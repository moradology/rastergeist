//! Manifest v3: the v2 geometry blob behind an ordered residency command stream.
//!
//! Rust's [`ResidencyLedger`](crate::residency::ResidencyLedger) owns every
//! budget decision; the host executes them verbatim instead of searching for
//! tiles to evict. Engines without a GPU host (`Engine::set_ledger_residency`
//! off: planning-only tests and benches) emit the bare v2 blob. A view the
//! ledger cannot fit under the real GPU cap fails the query instead.
//!
//! # Layout (little endian, all words `u32`)
//! ```text
//! [0]  MAGIC   0x52474d33 ("3MGR")
//! [1]  seq     monotonic per engine, first manifest is 1 (gaps allowed, never repeats)
//! [2]  n       command count
//! [3 .. 3 + 5n)  commands: [op, a, b, c, d]
//! [..]  the v2 blob (single-view or mosaic) unchanged
//! ```
//! Commands, in the order the host must apply them:
//! * `CLEAR_LAYER 0 0 0 0`    — the layer identity changed: drop every tile;
//! * `DROP_TEXTURES 0 0 0 0`  — the expression, stretch or format changed: drop
//!   every texture, keep geometry;
//! * `COMMIT group ifd tx ty` — a tile finished streaming (joins `have`);
//! * `EVICT  group ifd tx ty` — release the tile's texture and geometry;
//! * `SKIP   id 0 0 0`        — an underlay record dropped to fit the budget;
//! * `ALLOC  id group 0 0`    — manifest tile `id` gets a texture (and geometry
//!   if its topology word changed); the tile is tagged `group` so later
//!   `COMMIT`/`EVICT` can name it;
//! * `RESUME id rows 0 0`     — manifest tile `id` keeps the first `rows` rows
//!   of its incomplete texture (retained from an earlier view); its strips
//!   continue from there. Every other incomplete texture restarts at row 0.
//!
//! `group` is the ledger's binding-group id (one per scene in a mosaic, one for
//! a single view). Commands are emitted as `(CLEAR_LAYER|DROP_TEXTURES)? COMMIT* EVICT* (SKIP|ALLOC|RESUME)*`
//! (a layer command heads the stream: it is a host event older than every view command).
//!
//! The ledger commits each manifest optimistically when `poll()` delivers it,
//! keeping a rollback snapshot until strips land or a newer view supersedes it.
//! If the host cannot install a manifest, it sends `Cmd::ManifestFailed { seq }`
//! to roll back exactly that manifest's delta.
use crate::residency::Decision;

pub const MAGIC: u32 = 0x5247_4d33;
pub const OP_COMMIT: u32 = 1;
pub const OP_EVICT: u32 = 2;
pub const OP_SKIP: u32 = 3;
pub const OP_ALLOC: u32 = 4;
pub const OP_RESUME: u32 = 5;
pub const OP_CLEAR_LAYER: u32 = 6;
pub const OP_DROP_TEXTURES: u32 = 7;
/// Words in the header before the commands.
pub const HEADER_WORDS: usize = 3;
pub const COMMAND_WORDS: usize = 5;

/// Wrap `blob` (a v2 manifest) in a v3 header. `id_of` maps an allocated tile
/// to its manifest tile id.
pub(crate) fn wrap(
    seq: u32,
    decisions: &[Decision],
    id_of: impl Fn(&crate::residency::TileKey) -> u32,
    blob: &[u8],
) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(4 * (HEADER_WORDS + COMMAND_WORDS * decisions.len()) + blob.len());
    let mut word = |w: u32| out.extend_from_slice(&w.to_le_bytes());
    word(MAGIC);
    word(seq);
    word(decisions.len() as u32);
    for d in decisions {
        let cmd = match d {
            Decision::Commit(k) => [OP_COMMIT, k.0.raw(), u32::from(k.1.ifd), k.1.tx, k.1.ty],
            Decision::Evict(k) => [OP_EVICT, k.0.raw(), u32::from(k.1.ifd), k.1.tx, k.1.ty],
            Decision::Skip(id) => [OP_SKIP, *id, 0, 0, 0],
            Decision::Alloc(k) => [OP_ALLOC, id_of(k), k.0.raw(), 0, 0],
            Decision::Resume(id, rows) => [OP_RESUME, *id, *rows, 0, 0],
            Decision::ClearLayer => [OP_CLEAR_LAYER, 0, 0, 0, 0],
            Decision::DropTextures => [OP_DROP_TEXTURES, 0, 0, 0, 0],
        };
        cmd.into_iter().for_each(&mut word);
    }
    out.extend_from_slice(blob);
    out
}

/// A decoded v3 header and its commands (tests and tooling).
#[derive(Debug, PartialEq, Eq)]
pub struct Decoded<'a> {
    pub seq: u32,
    pub commands: Vec<[u32; COMMAND_WORDS]>,
    pub geometry: &'a [u8],
}

pub fn decode(bytes: &[u8]) -> Option<Decoded<'_>> {
    let word = |i: usize| -> Option<u32> {
        Some(u32::from_le_bytes(
            bytes.get(4 * i..4 * i + 4)?.try_into().ok()?,
        ))
    };
    if word(0)? != MAGIC {
        return None;
    }
    let n = word(2)? as usize;
    let commands = (0..n)
        .map(|i| {
            let at = HEADER_WORDS + COMMAND_WORDS * i;
            Some([
                word(at)?,
                word(at + 1)?,
                word(at + 2)?,
                word(at + 3)?,
                word(at + 4)?,
            ])
        })
        .collect::<Option<Vec<_>>>()?;
    let geometry = bytes.get(4 * (HEADER_WORDS + COMMAND_WORDS * n)..)?;
    Some(Decoded {
        seq: word(1)?,
        commands,
        geometry,
    })
}

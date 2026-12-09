//! Public configuration, query specification, action and telemetry types.
use std::collections::BTreeMap;

use super::{DrainPolicy, NativeStats, StripData};
use rg_core::{FetchId, FragToken, ObjectId, ObjectRef, PixelFormat, QueryId, Rect, SourceId};
use rg_expr::Program;
use rg_format::FormatError;
use rg_geo::ReprojTarget;
use rg_kernel::{ColorRamp, DdSketch, Histogram, ResampleMode};
use rg_plan::{InputBinding, MinSimReport, PlanError};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExecError {
    #[error("expression input count does not match the supplied bindings")]
    InvalidInputs,
    #[error("output format {0:?} is not supported by this query path")]
    UnsupportedFormat(PixelFormat),
    #[error("source {0:?} was replaced during the query")]
    SourceReplaced(SourceId),
    #[error("format error: {0}")]
    Format(#[from] FormatError),
    #[error("plan error: {0}")]
    Plan(#[from] PlanError),
    #[error("fetch {0:?} failed: {1}")]
    FetchFailed(FetchId, String),
    #[error("HTTP range contract violation on {0:?}: {1}")]
    RangeContract(FetchId, String),
}

impl ExecError {
    /// Stable failure codes returned by the WASM poll ABI.
    pub fn poll_code(&self) -> i32 {
        match self {
            Self::Plan(PlanError::GridMismatch { .. }) => -2,
            _ => -1,
        }
    }
}

/// Engine-wide static configuration.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// Hard memory ceiling for decoded block storage + active fragments (bytes).
    pub arena_bytes: usize,
    /// Maximum concurrent fetches in flight.
    pub max_inflight_fetches: usize,
    /// Vertical subdivision of each tile into streaming row bands (e.g. 16 or 32 rows).
    pub streaming_band_rows: u32,
    /// Initial metadata header probe size (bytes).
    pub header_probe_bytes: u64,
    /// Maximum byte gap between two admitted blocks to merge into one coalesced HTTP GET.
    pub coalesce_max_gap_bytes: u64,
    /// Maximum span of a merged block GET. An indivisible larger block may also serve contained ranges.
    pub coalesce_max_span_bytes: u64,
    /// Retain completed blocks in the engine-wide warm LRU cache across queries (default: true).
    pub retain_warm: bool,
    /// Default tail budget for a GET until its transport policy is known.
    pub drain_policy: DrainPolicy,
    /// Stop decoding each block at its exact row horizon (`PlannedBlock::needed_rows`) and
    /// cancel HTTP ranges whose blocks all reached theirs (default: true). `false` decodes
    /// whole blocks, the full-tile baseline.
    pub early_stop: bool,
    /// Cancel mosaic tiles once streamed upper data provably hides them (default: true).
    pub dynamic_coverage: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            arena_bytes: 16 * 1024 * 1024, // 16 MiB default cap
            max_inflight_fetches: 6,
            streaming_band_rows: 16,
            header_probe_bytes: 64 * 1024,
            coalesce_max_gap_bytes: 64 * 1024,
            coalesce_max_span_bytes: 2 * 1024 * 1024,
            retain_warm: true,
            drain_policy: DrainPolicy::default(),
            early_stop: true,
            dynamic_coverage: true,
        }
    }
}

/// Output specification for a query (supports simultaneous display + streaming histogram ports).
#[derive(Debug, Clone)]
pub struct OutputSpec {
    pub format: PixelFormat,
    pub ramp: Option<ColorRamp>,
    /// Optional dual-port histogram accumulator `(min, max, num_bins)` evaluated in the same SIMD pass.
    pub histogram: Option<(f32, f32, usize)>,
}

/// Declarative query submitted to `Engine`.
#[derive(Debug, Clone)]
pub struct QuerySpec {
    pub inputs: Vec<InputBinding>,
    pub window: Rect,
    /// If `Some`, reprojects inputs into the target CRS & grid using `cogzilla-proj`.
    pub reproj: Option<ReprojTarget>,
    pub resample: ResampleMode,
    pub program: Program,
    pub output: OutputSpec,
}

/// Telemetry counters proving overlap, coalescing efficiency, and bounded memory.
#[derive(Debug, Clone, Default)]
pub struct QueryStats {
    pub native: NativeStats,
    pub bytes_ingested_metadata: u64,
    pub bytes_ingested_blocks: u64,
    pub total_planned_block_bytes: u64,
    /// Block bytes ingested when the *first* output fragment was emitted.
    pub first_emit_at_block_bytes: Option<u64>,
    pub units_emitted: u32,
    pub blocks_fetched: u32,
    pub http_block_fetches: u32,
    pub blocks_evicted: u32,
    pub peak_arena_bytes: usize,
    pub resolved_ifd: u16,
    pub min_sim: Option<MinSimReport>,
    /// Final histogram reduced in unit order for windows or physical tile/row order for cameras.
    pub histogram: Option<Histogram>,
    pub sketch: Option<DdSketch>,
    /// Row-horizon early stop and HTTP early-cancel counters for this query's blocks.
    pub early_stop: EarlyStopStats,
    /// Milliseconds from submission, on the host clock set by [`Engine::set_clock_ms`](crate::Engine::set_clock_ms).
    /// `None` when the host never set a clock or the milestone does not apply.
    pub timeline: Timeline,
}

/// Decode work and network bytes saved by stopping blocks at their row horizon.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EarlyStopStats {
    /// Blocks settled short of their full height because no unit reads further rows.
    pub early_stop_blocks: u32,
    /// Rows never inflated or predictor-reversed (`height - stop_row` per stopped block).
    pub rows_saved: u64,
    /// Rows inflated and predictor-reversed across every block this query settled.
    pub rows_decoded: u64,
    /// HTTP ranges cancelled because every block they carried reached its horizon.
    pub fetches_cancelled: u32,
    /// Bytes of those ranges never delivered (requested end minus delivered cursor).
    pub bytes_cancelled: u64,
    /// Cached partial blocks re-fetched because this query needs rows past their horizon.
    pub partial_refetches: u32,
}

/// Host-clock milestones of a query, relative to its submission.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Timeline {
    /// First display output (screen fragment or native strip).
    pub first_emit_ms: Option<f64>,
    /// Every coarse underlay unit resolved: the whole view has coarse coverage.
    /// Only plans with a coarse prefix (native camera, mosaic, adaptive native) set it.
    pub coarse_coverage_ms: Option<f64>,
    /// The query reported `Done`.
    pub complete_ms: Option<f64>,
}

/// Bidirectional interning table mapping logical [`ObjectRef`]s (`SourceId` + relative path)
/// to compact [`ObjectId`] handles used by coalescing and fetch scheduling.
#[derive(Debug, Clone)]
pub struct ObjectTable {
    by_ref: BTreeMap<ObjectRef, ObjectId>,
    by_id: BTreeMap<ObjectId, ObjectRef>,
    next_dynamic_id: Option<u32>,
}

const DYNAMIC_OBJECT_BASE: u32 = 0x8000_0000;

impl Default for ObjectTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectTable {
    pub fn new() -> Self {
        Self {
            by_ref: BTreeMap::new(),
            by_id: BTreeMap::new(),
            // Reserve low IDs (< 0x8000_0000) for single-file root objects (`ObjectId(source.0)`).
            next_dynamic_id: Some(DYNAMIC_OBJECT_BASE),
        }
    }

    /// Ensure the single-file root object for `source` is interned.
    /// Sources with `source.0 < 0x8000_0000` receive `ObjectId(source.0)`; higher IDs
    /// allocate from the disjoint dynamic pool so root and child handles never collide.
    pub fn intern_root(&mut self, source: SourceId) -> ObjectId {
        let obj = ObjectRef::root(source);
        if let Some(&id) = self.by_ref.get(&obj) {
            return id;
        }
        let id = if source.0 < DYNAMIC_OBJECT_BASE {
            ObjectId(source.0)
        } else {
            self.alloc_dynamic()
                .expect("ObjectTable dynamic ObjectId space exhausted")
        };
        self.by_ref.insert(obj.clone(), id);
        self.by_id.insert(id, obj);
        id
    }

    /// Intern a child object (e.g. a Zarr v2 chunk key or Zarr v3 shard key).
    /// Returns `None` only if the 2^31 dynamic ID space is exhausted.
    pub fn intern(&mut self, obj: ObjectRef) -> Option<ObjectId> {
        if let Some(&id) = self.by_ref.get(&obj) {
            return Some(id);
        }
        if obj.path.is_empty() && obj.root.0 < DYNAMIC_OBJECT_BASE {
            let id = ObjectId(obj.root.0);
            self.by_ref.insert(obj.clone(), id);
            self.by_id.insert(id, obj);
            return Some(id);
        }
        let id = self.alloc_dynamic()?;
        self.by_ref.insert(obj.clone(), id);
        self.by_id.insert(id, obj);
        Some(id)
    }

    fn alloc_dynamic(&mut self) -> Option<ObjectId> {
        let raw = self.next_dynamic_id?;
        self.next_dynamic_id = raw.checked_add(1);
        Some(ObjectId(raw))
    }

    #[inline]
    pub fn resolve(&self, id: ObjectId) -> Option<&ObjectRef> {
        self.by_id.get(&id)
    }
}

/// Action returned by `Engine::poll(budget)` to the host driver (JS Worker or native SimNet).
#[derive(Debug)]
pub enum Action {
    Fetch {
        id: FetchId,
        source: SourceId,
        offset: u64,
        len: u64,
    },
    Cancel {
        id: FetchId,
    },
    Emit {
        query: QueryId,
        rect: Rect,
        format: PixelFormat,
        data: Vec<u8>,
        token: FragToken,
    },
    NativeView(Vec<u8>),
    NativeStrip {
        query: QueryId,
        tile_id: u32,
        ifd: u16,
        tx: u32,
        ty: u32,
        row_start: u32,
        row_count: u32,
        tile_w: u32,
        tile_h: u32,
        format: PixelFormat,
        data: StripData,
        token: FragToken,
    },
    Done {
        query: QueryId,
        stats: QueryStats,
    },
    Failed {
        query: QueryId,
        err: ExecError,
    },
    Yield,
    Idle,
}

/// HTTP response header metadata checked by `Engine::response_begin` (sans-IO range contract).
#[derive(Debug, Clone)]
pub struct ResponseMeta {
    pub status: u16,
    pub content_range_start: Option<u64>,
    pub content_range_end_inclusive: Option<u64>,
    pub content_length: Option<u64>,
    pub validator: Option<String>,
}

#[cfg(test)]
mod object_table_tests {
    use super::*;

    #[test]
    fn object_table_interns_root_and_distinct_children() {
        let mut table = ObjectTable::default();
        let root = table.intern_root(SourceId(3));
        assert_eq!(root, ObjectId(3));
        assert_eq!(
            table.intern(ObjectRef::root(SourceId(3))),
            Some(ObjectId(3))
        );
        let c0 = table
            .intern(ObjectRef::child(SourceId(3), "0/0/0"))
            .unwrap();
        let c1 = table
            .intern(ObjectRef::child(SourceId(3), "0/0/1"))
            .unwrap();
        let high_root = table.intern_root(SourceId(0x8000_0000));
        assert_ne!(c0, root);
        assert_ne!(c0, c1);
        assert_ne!(high_root, c0);
        assert_ne!(high_root, c1);
        assert_eq!(
            table.intern(ObjectRef::child(SourceId(3), "0/0/0")),
            Some(c0)
        );
        assert_eq!(table.resolve(c1).unwrap().path, "0/0/1");
        assert_eq!(
            table.resolve(high_root).unwrap().root,
            SourceId(0x8000_0000)
        );
    }
}

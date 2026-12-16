//! Compact binary encoding of [`Cmd`] (host -> session) and of [`Event`]s (session -> host)
//! for the `rg_command` ABI.
//!
//! Everything is little-endian with no padding or alignment (hosts use `DataView`).
//!
//! # Command
//!
//! `op:u32` followed by the op's fields. `str`/`bytes` are `len:u32` + data; lists are
//! `count:u32` + items; `bool` is a `u32`. [`Cmd::RegisterSource`] (a parsed index) and
//! bulk commands [`Cmd::IngestBytes`] and [`Cmd::IngestRows`] have no wire form.
//!
//! `Submit` (op 16): `hist_bins:u32 hist_min:f32 hist_max:f32 | palette:bytes | flags:u32 |
//! [drawable projection] | kind:u32 | variant fields`, where the first three are the per-query [`SubmitOptions`]
//! histogram, `palette` the custom palette (empty for none) and `flags` bit 0
//! `nearest_filter`, bit 1 `resident_analytics`. Bit 2 includes the drawing buffer width
//! and height (u32 each) and 16 column-major f64 Mercator-to-clip coefficients before
//! the submit kind. Bit 4 appends the two lists of per-scene value and key program bytes
//! to the options before the submit kind. Bit 5 appends overview scratch bytes (u64)
//! and maximum batch scenes (u32). Bit 6 instead requests automatic strategy selection.
//! Command 76 acknowledges a query and sequence (two u32).
//! See [`encode_cmd`] for variant layouts;
//! it is the executable specification.
//!
//! # Events
//!
//! A concatenation of `tag:u32 | len:u32 | body[len]` records, one per [`Event`]; the
//! tag numbers are the `EV_*` constants. `EV_INSPECTED_SERIES` starts with `n:u32,
//! flags:u32` (flags currently zero) and follows with eight little-endian f64 values per
//! scene: index, valid, expression value, raw sample, IFD, pixel column, pixel row, status.

use rg_core::{BlockKey, FetchId, FragToken, QueryId, SourceId};

use crate::kinematics::{Motion, Sample};
use rg_exec::{BlockEnd, ResponseMeta};

use crate::cmd::{Cmd, Event, Outcome, Reply, RunKind, Submit, SubmitOptions};

pub const EV_SUBMITTED: u32 = 1;
pub const EV_TERMINAL: u32 = 2;
pub const EV_INSPECTED_SERIES: u32 = 4;
pub const EV_INSPECTED: u32 = 3;
pub const EV_SOURCE: u32 = 16;
pub const EV_ORIGIN: u32 = 17;
pub const EV_URL: u32 = 18;
pub const EV_LIMITS: u32 = 19;
pub const EV_SOURCE_BOUNDS: u32 = 20;
pub const EV_NATIVE_STATS: u32 = 21;
pub const EV_ARENA: u32 = 22;
pub const EV_COMPLETED_TILES: u32 = 23;
pub const EV_SKETCH_SUMMARY: u32 = 24;
pub const EV_SKETCH_REBIN: u32 = 25;
pub const EV_RAMP_LUT: u32 = 26;
pub const EV_FOREGROUND_BYTES: u32 = 27;
pub const EV_EARLY_STOP: u32 = 28;
pub const EV_TIMELINE: u32 = 29;
pub const EV_RESIDENT_STATS: u32 = 30;
pub const EV_MANIFEST_ACK: u32 = 33;
pub const EV_PAGE_POOL_STATS: u32 = 34;
pub const EV_READ_CREDIT: u32 = 35;

/// A malformed or unsupported command encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireCmdError(pub String);

impl std::fmt::Display for WireCmdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

type R<T> = Result<T, WireCmdError>;

fn err<T>(msg: &str) -> R<T> {
    Err(WireCmdError(msg.to_owned()))
}

struct Rd<'a>(&'a [u8]);

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        if self.0.len() < n {
            return err("truncated command");
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }
    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn worker(&mut self) -> R<u8> {
        self.u32()?
            .try_into()
            .map_err(|_| WireCmdError("worker id out of range".into()))
    }
    fn short(&mut self) -> R<u16> {
        self.u32()?
            .try_into()
            .map_err(|_| WireCmdError("integer exceeds u16".into()))
    }
    fn key(&mut self) -> R<BlockKey> {
        Ok(BlockKey {
            source: SourceId(self.u32()?),
            ifd: self.short()?,
            block_idx: self.u32()?,
        })
    }
    fn opt_u64(&mut self) -> R<Option<u64>> {
        if self.bool()? {
            Ok(Some(self.u64()?))
        } else {
            Ok(None)
        }
    }
    fn f32(&mut self) -> R<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> R<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn bool(&mut self) -> R<bool> {
        Ok(self.u32()? != 0)
    }
    fn bytes(&mut self) -> R<Vec<u8>> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn str(&mut self) -> R<String> {
        String::from_utf8(self.bytes()?).or_else(|_| err("invalid UTF-8 string"))
    }
    /// `count` items of `stride` bytes; the whole range is validated before allocating.
    fn items<T>(&mut self, stride: usize, f: impl Fn(&mut Rd) -> R<T>) -> R<Vec<T>> {
        let n = self.u32()? as usize;
        let need = n
            .checked_mul(stride)
            .ok_or(WireCmdError("list too long".into()))?;
        if self.0.len() < need {
            return err("truncated command");
        }
        (0..n).map(|_| f(self)).collect()
    }
    fn words(&mut self) -> R<Vec<u32>> {
        self.items(4, |r| r.u32())
    }
    fn opt_words(&mut self) -> R<Option<Vec<u32>>> {
        Ok(if self.bool()? {
            Some(self.words()?)
        } else {
            None
        })
    }
    fn pairs(&mut self) -> R<Vec<(u32, u32)>> {
        self.items(8, |r| Ok((r.u32()?, r.u32()?)))
    }
    fn window(&mut self) -> R<[u32; 4]> {
        Ok([self.u32()?, self.u32()?, self.u32()?, self.u32()?])
    }
    fn bounds(&mut self) -> R<[f64; 4]> {
        Ok([self.f64()?, self.f64()?, self.f64()?, self.f64()?])
    }
    fn rgb_ir(&mut self) -> R<[Vec<u8>; 3]> {
        Ok([self.bytes()?, self.bytes()?, self.bytes()?])
    }
}

/// Decode one command. Trailing bytes are an error.
pub fn decode_cmd(bytes: &[u8]) -> Result<Cmd, WireCmdError> {
    let mut r = Rd(bytes);
    let cmd = decode(&mut r)?;
    if !r.0.is_empty() {
        return err("trailing bytes after command");
    }
    Ok(cmd)
}

fn decode(r: &mut Rd) -> R<Cmd> {
    Ok(match r.u32()? {
        1 => Cmd::SetBudget {
            arena_bytes: usize::try_from(r.u64()?).unwrap_or(usize::MAX),
            streaming_band_rows: r.u32()?,
        },
        2 => Cmd::SetNativeGpuBudget(r.u64()?),
        3 => Cmd::SetTransport {
            source: SourceId(r.u32()?),
            origin: r.u32()?,
            connections: r.u32()?,
        },
        4 => Cmd::ObserveFetch {
            fetch: FetchId(r.u64()?),
            rtt_ms: r.u32()?,
            start_ms: r.u64()?,
            end_ms: r.u64()?,
        },
        5 => Cmd::UseAdaptiveCoalescing,
        6 => Cmd::SetCoalescing {
            max_gap_bytes: r.u64()?,
            max_span_bytes: r.u64()?,
            max_inflight: r.u32()?,
            header_probe_bytes: r.u64()?,
        },
        7 => Cmd::SetFetchTransport {
            fetch: FetchId(r.u64()?),
            multiplexed: r.bool()?,
        },
        8 => Cmd::SetDrainingEnabled(r.bool()?),
        70 => Cmd::CameraSample(Sample {
            t_ms: r.f64()?,
            bounds: r.bounds()?,
            width: r.u32()?,
            height: r.u32()?,
            motion: match r.u32()? {
                0 => Motion::Unknown,
                1 => Motion::Drag,
                2 => Motion::WheelNotch,
                3 => Motion::WheelContinuous,
                4 => Motion::Program {
                    target: r.bounds()?,
                    eta_ms: r.f64()?,
                },
                _ => return err("invalid camera motion"),
            },
        }),
        71 => Cmd::SetPrefetch(rg_exec::PrefetchPolicy {
            enabled: r.bool()?,
            throttled_ceiling: r.bool()?,
            source_opt_out: r.words()?.into_iter().map(SourceId).collect(),
            min_hit_rate: r.f64()?,
        }),
        72 => Cmd::ForecastTick(r.f64()?),
        73 => Cmd::PrefetchStats,
        74 => Cmd::SetForecastScale(r.f64()?),
        #[cfg(feature = "format-virtual-zarr")]
        77 => Cmd::ResolveKerchunk {
            url: r.str()?,
            revision: r.str()?,
            path: r.str()?,
        },
        #[cfg(feature = "format-virtual-zarr")]
        78 => Cmd::ResolveIcechunk {
            url: r.str()?,
            revision: r.str()?,
            path: r.str()?,
            ref_kind: r.u32()?,
            ref_value: r.str()?,
        },
        #[cfg(feature = "format-virtual-zarr")]
        79 => {
            let fetch = FetchId(r.u64()?);
            let meta = ResponseMeta {
                status: r.short()?,
                content_range_start: r.opt_u64()?,
                content_range_end_inclusive: r.opt_u64()?,
                content_length: r.opt_u64()?,
                validator: if r.bool()? { Some(r.str()?) } else { None },
                complete_length: r.opt_u64()?,
            };
            let etag = if r.bool()? { Some(r.str()?) } else { None };
            let last_modified_secs = r.opt_u64()?;
            Cmd::VirtualResponseHeaders {
                fetch,
                meta,
                etag,
                last_modified_secs,
            }
        }
        9 => Cmd::ResolveSource {
            url: r.str()?,
            revision: r.str()?,
        },
        10 => Cmd::ResolveOrigin(r.str()?),
        11 => Cmd::SourceUrl(SourceId(r.u32()?)),
        12 => Cmd::Limits,
        13 => Cmd::SetClockMs(r.f64()?),
        16 => {
            let (bins, min, max) = (r.u32()?, r.f32()?, r.f32()?);
            let palette = r.bytes()?;
            let flags = r.u32()?;
            if flags & !127 != 0 || flags & 96 == 96 {
                return err("unknown submit flags");
            }
            let projection = if flags & 4 != 0 {
                let viewport = [r.u32()?, r.u32()?];
                let mut matrix = [0.; 16];
                for entry in &mut matrix {
                    *entry = r.f64()?;
                }
                if viewport.contains(&0) || !matrix.iter().all(|v| v.is_finite()) {
                    return err("invalid drawable projection");
                }
                Some(rg_plan::GroundProjection { matrix, viewport })
            } else {
                None
            };
            let (scene_values, scene_keys) = if flags & 16 != 0 {
                (r.items(4, |r| r.bytes())?, r.items(4, |r| r.bytes())?)
            } else {
                (vec![], vec![])
            };
            let options = SubmitOptions {
                mosaic_strategy: if flags & 64 != 0 {
                    rg_exec::MosaicStrategy::Auto
                } else if flags & 32 != 0 {
                    rg_exec::MosaicStrategy::Overview {
                        scratch_cap: r.u64()?,
                        max_batch_scenes: r.u32()? as usize,
                    }
                } else {
                    Default::default()
                },
                scene_values,
                scene_keys,
                projection,
                native_histogram: (bins > 0).then_some((min, max, bins)),
                custom_palette: (!palette.is_empty()).then_some(palette),
                nearest_filter: flags & 1 != 0,
                resident_analytics: flags & 2 != 0,
                lut_opaque: flags & 8 == 0,
            };
            Cmd::SubmitWith(decode_submit(r)?, options)
        }
        17 => Cmd::CancelActive,
        18 => Cmd::Cancel(QueryId(r.u32()?)),
        19 => Cmd::SupersedeActive,
        20 => Cmd::Inspect {
            x: r.f64()?,
            y: r.f64()?,
        },
        #[cfg(feature = "pixel-grid")]
        80 => Cmd::InspectPixel {
            u: r.f64()?,
            v: r.f64()?,
        },
        61 => Cmd::InspectSeries {
            x: r.f64()?,
            y: r.f64()?,
            level: r.u32()?,
        },
        62 => Cmd::InspectStack {
            stack: decode_submit(r)?,
            scene_values: r.items(4, |r| r.bytes())?,
        },
        21 => Cmd::SourceBounds(SourceId(r.u32()?)),
        22 => Cmd::NativeStats(QueryId(r.u32()?)),
        23 => Cmd::ArenaStats,
        24 => Cmd::CompletedNativeTiles {
            query: QueryId(r.u32()?),
            cap: r.u32()?,
        },
        25 => Cmd::SketchSummary(QueryId(r.u32()?)),
        29 => Cmd::EarlyStop(QueryId(r.u32()?)),
        30 => Cmd::Timeline(QueryId(r.u32()?)),
        26 => Cmd::SketchRebin {
            query: QueryId(r.u32()?),
            vmin: r.f32()?,
            vmax: r.f32()?,
            bins: r.u32()?,
        },
        27 => Cmd::RampLut(r.u32()?),
        75 => Cmd::RampLutByName(r.str()?),
        69 => Cmd::ReadCredit {
            fetch: FetchId(r.u64()?),
            limit: r.u32()?,
        },
        28 => Cmd::ForegroundBytes {
            fetch: FetchId(r.u64()?),
            len: r.u64()?,
        },
        34 => Cmd::FetchEnd {
            fetch: FetchId(r.u64()?),
            ok: r.bool()?,
        },
        35 => Cmd::FetchFail {
            fetch: FetchId(r.u64()?),
            reason: r.str()?,
        },
        36 => Cmd::ReleaseFrag(FragToken(r.u64()?)),
        37 => Cmd::SetNativeFixedGpuBytes(r.u64()?),
        38 => Cmd::SetNativeResidencyCap(r.u64()?),
        39 => Cmd::ClearNativeResidency,
        76 => Cmd::OverviewAck(QueryId(r.u32()?), r.u32()?),
        40 => Cmd::SupplyResidentAnalytics {
            query: QueryId(r.u32()?),
            tile: r.u32()?,
            y: r.u32()?,
            words: r.words()?,
        },
        41 => Cmd::ResidentStats(QueryId(r.u32()?)),
        44 => Cmd::SetNativeMaxTextureSize(r.u32()?),
        46 => Cmd::ManifestFailed { seq: r.u32()? },
        47 => Cmd::SetGpuLimits {
            max_texture_size: r.u32()?,
            max_array_layers: r.u32()?,
        },
        48 => Cmd::SetPagedNative {
            on: r.bool()?,
            page_size: r.u32()?,
        },
        49 => Cmd::PagePoolStats,
        63 => Cmd::SetStackLimit(r.u32()?),
        50 => Cmd::SetGpuExpr(r.bool()?),
        51 => Cmd::SetDecodePool {
            workers: r.worker()?,
            per_worker_bytes: r
                .u64()?
                .try_into()
                .map_err(|_| WireCmdError("worker budget exceeds address space".into()))?,
            slab_bytes: r.u32()?,
            slabs: r.short()?,
            window_rows: r.short()?,
        },
        52 => Cmd::DecoderLost {
            worker: r.worker()?,
        },
        op @ (53 | 58) => {
            let fetch = FetchId(r.u64()?);
            let meta = ResponseMeta {
                status: r.short()?,
                content_range_start: r.opt_u64()?,
                content_range_end_inclusive: r.opt_u64()?,
                content_length: r.opt_u64()?,
                validator: if r.bool()? { Some(r.str()?) } else { None },
                complete_length: if r.0.is_empty() { None } else { Some(r.u64()?) },
            };
            if op == 53 {
                Cmd::RemoteResponse { fetch, meta }
            } else {
                Cmd::ResponseHeaders { fetch, meta }
            }
        }
        54 => Cmd::RemoteProgress {
            fetch: FetchId(r.u64()?),
            cursor: r.u64()?,
        },
        55 => Cmd::RemoteBlock {
            worker: r.worker()?,
            epoch: r.u32()?,
            key: r.key()?,
            generation: r.u32()?,
            end: match r.u32()? {
                0 => BlockEnd::Settled { rows: r.u32()? },
                1 => BlockEnd::Stopped { rows: r.u32()? },
                2 => BlockEnd::Failed,
                3 => BlockEnd::NeedsLocal,
                _ => return err("unknown block end"),
            },
        },
        56 => Cmd::RemoteCancelled {
            worker: r.worker()?,
            epoch: r.u32()?,
            fetch: FetchId(r.u64()?),
            freed: r.u64()?,
        },
        59 => Cmd::InstallHeaderPack {
            trust: if r.bool()? {
                rg_exec::PackTrust::Unverified
            } else {
                rg_exec::PackTrust::Verified
            },
            bytes: r.bytes()?,
        },
        60 => Cmd::AttachBlockStats {
            source: SourceId(r.u32()?),
            bytes: r.bytes()?,
        },
        57 => Cmd::ExternalFailed {
            key: r.key()?,
            generation: r.u32()?,
        },
        op => return Err(WireCmdError(format!("unknown command op {op}"))),
    })
}

#[cfg(any(feature = "zonal-stats", feature = "contours"))]
mod analysis;
fn decode_submit(r: &mut Rd) -> R<Submit> {
    Ok(match r.u32()? {
        0 => Submit::SingleBand {
            source: r.u32()?,
            ifd: r.u32()?,
            band: r.u32()?,
            window: r.window()?,
            vmin: r.f32()?,
            vmax: r.f32()?,
            ramp: r.u32()?,
        },
        1 => Submit::Ir {
            sources: r.opt_words()?,
            num_inputs: r.u32()?,
            ifd: r.u32()?,
            window: r.window()?,
            vmin: r.f32()?,
            vmax: r.f32()?,
            ramp: r.u32()?,
            ir: r.bytes()?,
        },
        2 => Submit::Ndvi {
            src_a: r.u32()?,
            src_b: r.u32()?,
            ifd: r.u32()?,
            window: r.window()?,
            vmin: r.f32()?,
            vmax: r.f32()?,
            ramp: r.u32()?,
        },
        3 => Submit::Viewport {
            sources: r.words()?,
            bands: r.opt_words()?,
            bounds: r.bounds()?,
            width: r.u32()?,
            height: r.u32()?,
            resample: r.u32()?,
            vmin: r.f32()?,
            vmax: r.f32()?,
            ramp: r.u32()?,
            ir: r.bytes()?,
        },
        4 => Submit::XyzTile {
            sources: r.words()?,
            z: r.u32()?,
            x: r.u32()?,
            y: r.u32()?,
            tms_flip: r.bool()?,
            tile_size: r.u32()?,
            resample: r.u32()?,
            vmin: r.f32()?,
            vmax: r.f32()?,
            ramp: r.u32()?,
            ir: r.bytes()?,
        },
        5 => Submit::ViewportRgb {
            bindings: r.pairs()?,
            bounds: r.bounds()?,
            width: r.u32()?,
            height: r.u32()?,
            resample: r.u32()?,
            ir: r.rgb_ir()?,
            vmin: r.f32()?,
            vmax: r.f32()?,
            gamma: r.f32()?,
        },
        #[cfg(not(feature = "pixel-grid"))]
        6 => Submit::NativeCamera {
            bindings: r.pairs()?,
            bounds: r.bounds()?,
            width: r.u32()?,
            height: r.u32()?,
            ir: r.bytes()?,
        },
        7 => Submit::NativeCameraRgb {
            bindings: r.pairs()?,
            bounds: r.bounds()?,
            width: r.u32()?,
            height: r.u32()?,
            ir: r.rgb_ir()?,
            vmin: r.f32()?,
            vmax: r.f32()?,
            gamma: r.f32()?,
        },
        #[cfg(feature = "pixel-grid")]
        k @ (6 | 14) => {
            let (bindings, bounds, width, height, ir) =
                (r.pairs()?, r.bounds()?, r.u32()?, r.u32()?, r.bytes()?);
            if k == 6 {
                Submit::NativeCamera {
                    bindings,
                    bounds,
                    width,
                    height,
                    ir,
                }
            } else {
                Submit::PixelCamera {
                    bindings,
                    bounds,
                    width,
                    height,
                    ir,
                }
            }
        }
        11 => Submit::PointSeries {
            bindings: r.pairs()?,
            counts: r.opt_words()?,
            n_scenes: r.u32()?,
            x: r.f64()?,
            y: r.f64()?,
            level: r.u32()?,
            ir: r.bytes()?,
        },
        k @ (8 | 10 | 12) => {
            let bindings = r.pairs()?;
            let counts = r.opt_words()?;
            let n_scenes = r.u32()?;
            let envelopes = if r.bool()? {
                Some(r.items(32, |r| r.bounds())?)
            } else {
                None
            };
            let bounds = r.bounds()?;
            let width = r.u32()?;
            let height = r.u32()?;
            if k == 12 {
                let ir = r.bytes()?;
                let op = r.u32()?;
                let q = if op == 7 { r.f32()? } else { 0. };
                Submit::Composite {
                    bindings,
                    counts,
                    n_scenes,
                    envelopes,
                    bounds,
                    width,
                    height,
                    ir,
                    op,
                    q,
                    key_ir: if r.bool()? { Some(r.bytes()?) } else { None },
                    maximize: r.bool()?,
                    grid: r.u32()?,
                }
            } else if k == 8 {
                Submit::NativeMosaic {
                    bindings,
                    counts,
                    n_scenes,
                    envelopes,
                    bounds,
                    width,
                    height,
                    ir: r.bytes()?,
                }
            } else {
                Submit::NativeMosaicRgb {
                    bindings,
                    counts,
                    n_scenes,
                    envelopes,
                    bounds,
                    width,
                    height,
                    ir: r.rgb_ir()?,
                    vmin: r.f32()?,
                    vmax: r.f32()?,
                    gamma: r.f32()?,
                }
            }
        }
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        13 => analysis::decode(r)?,
        9 => Submit::Probe {
            sources: r.words()?,
        },
        k => return Err(WireCmdError(format!("unknown submit kind {k}"))),
    })
}

// ---- encoder (hosts in Rust: tests, native drivers; also the layout spec) ----------------

#[derive(Default)]
struct Wr(Vec<u8>);

impl Wr {
    fn programs(&mut self, v: &[Vec<u8>]) {
        self.u32(v.len() as u32);
        for ir in v {
            self.bytes(ir);
        }
    }
    fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn key(&mut self, key: BlockKey) -> &mut Self {
        self.u32(key.source.0)
            .u32(key.ifd.into())
            .u32(key.block_idx)
    }
    fn opt_u64(&mut self, value: Option<u64>) -> &mut Self {
        self.u32(u32::from(value.is_some()));
        if let Some(value) = value {
            self.u64(value);
        }
        self
    }
    fn f32(&mut self, v: f32) -> &mut Self {
        self.u32(v.to_bits())
    }
    fn f64(&mut self, v: f64) -> &mut Self {
        self.u64(v.to_bits())
    }
    fn bytes(&mut self, v: &[u8]) -> &mut Self {
        self.u32(v.len() as u32);
        self.0.extend_from_slice(v);
        self
    }
    fn words(&mut self, v: &[u32]) -> &mut Self {
        self.u32(v.len() as u32);
        v.iter().for_each(|&w| {
            self.u32(w);
        });
        self
    }
    fn opt_words(&mut self, v: &Option<Vec<u32>>) -> &mut Self {
        match v {
            Some(w) => self.u32(1).words(w),
            None => self.u32(0),
        }
    }
    fn pairs(&mut self, v: &[(u32, u32)]) -> &mut Self {
        self.u32(v.len() as u32);
        v.iter().for_each(|&(a, b)| {
            self.u32(a).u32(b);
        });
        self
    }
    fn window(&mut self, v: [u32; 4]) -> &mut Self {
        v.iter().for_each(|&w| {
            self.u32(w);
        });
        self
    }
    fn bounds(&mut self, v: [f64; 4]) -> &mut Self {
        v.iter().for_each(|&w| {
            self.f64(w);
        });
        self
    }
    fn rgb_ir(&mut self, v: &[Vec<u8>; 3]) -> &mut Self {
        v.iter().for_each(|b| {
            self.bytes(b);
        });
        self
    }
}

/// Encode `cmd`. Panics for [`Cmd::RegisterSource`], [`Cmd::IngestBytes`] and [`Cmd::IngestRows`], which have no
/// wire form.
pub fn encode_cmd(cmd: &Cmd) -> Vec<u8> {
    let mut w = Wr::default();
    match cmd {
        Cmd::SetBudget {
            arena_bytes,
            streaming_band_rows,
        } => {
            w.u32(1).u64(*arena_bytes as u64).u32(*streaming_band_rows);
        }
        Cmd::SetNativeGpuBudget(b) => {
            w.u32(2).u64(*b);
        }
        Cmd::SetNativeFixedGpuBytes(b) => {
            w.u32(37).u64(*b);
        }
        Cmd::SetNativeResidencyCap(b) => {
            w.u32(38).u64(*b);
        }
        Cmd::OverviewAck(q, s) => {
            w.u32(76).u32(q.0).u32(*s);
        }
        Cmd::ClearNativeResidency => {
            w.u32(39);
        }
        Cmd::SetTransport {
            source,
            origin,
            connections,
        } => {
            w.u32(3).u32(source.0).u32(*origin).u32(*connections);
        }
        Cmd::ObserveFetch {
            fetch,
            rtt_ms,
            start_ms,
            end_ms,
        } => {
            w.u32(4)
                .u64(fetch.0)
                .u32(*rtt_ms)
                .u64(*start_ms)
                .u64(*end_ms);
        }
        Cmd::UseAdaptiveCoalescing => {
            w.u32(5);
        }
        Cmd::SetCoalescing {
            max_gap_bytes,
            max_span_bytes,
            max_inflight,
            header_probe_bytes,
        } => {
            w.u32(6)
                .u64(*max_gap_bytes)
                .u64(*max_span_bytes)
                .u32(*max_inflight)
                .u64(*header_probe_bytes);
        }
        Cmd::SetFetchTransport { fetch, multiplexed } => {
            w.u32(7).u64(fetch.0).u32(u32::from(*multiplexed));
        }
        Cmd::CameraSample(sample) => {
            w.u32(70)
                .f64(sample.t_ms)
                .bounds(sample.bounds)
                .u32(sample.width)
                .u32(sample.height);
            match sample.motion {
                Motion::Unknown => {
                    w.u32(0);
                }
                Motion::Drag => {
                    w.u32(1);
                }
                Motion::WheelNotch => {
                    w.u32(2);
                }
                Motion::WheelContinuous => {
                    w.u32(3);
                }
                Motion::Program { target, eta_ms } => {
                    w.u32(4).bounds(target).f64(eta_ms);
                }
            }
        }
        Cmd::SetPrefetch(policy) => {
            w.u32(71)
                .u32(policy.enabled.into())
                .u32(policy.throttled_ceiling.into())
                .u32(policy.source_opt_out.len() as u32);
            for source in &policy.source_opt_out {
                w.u32(source.0);
            }
            w.f64(policy.min_hit_rate);
        }
        Cmd::ForecastTick(now) => {
            w.u32(72).f64(*now);
        }
        Cmd::SetForecastScale(scale) => {
            w.u32(74).f64(*scale);
        }
        Cmd::PrefetchStats => {
            w.u32(73);
        }
        Cmd::SetDrainingEnabled(on) => {
            w.u32(8).u32(u32::from(*on));
        }
        Cmd::SetClockMs(ms) => {
            w.u32(13).f64(*ms);
        }
        #[cfg(feature = "format-virtual-zarr")]
        Cmd::ResolveKerchunk {
            url,
            revision,
            path,
        } => {
            w.u32(77)
                .bytes(url.as_bytes())
                .bytes(revision.as_bytes())
                .bytes(path.as_bytes());
        }
        #[cfg(feature = "format-virtual-zarr")]
        Cmd::ResolveIcechunk {
            url,
            revision,
            path,
            ref_kind,
            ref_value,
        } => {
            w.u32(78)
                .bytes(url.as_bytes())
                .bytes(revision.as_bytes())
                .bytes(path.as_bytes())
                .u32(*ref_kind)
                .bytes(ref_value.as_bytes());
        }
        #[cfg(feature = "format-virtual-zarr")]
        Cmd::VirtualResponseHeaders {
            fetch,
            meta,
            etag,
            last_modified_secs,
        } => {
            w.u32(79)
                .u64(fetch.0)
                .u32(meta.status.into())
                .opt_u64(meta.content_range_start)
                .opt_u64(meta.content_range_end_inclusive)
                .opt_u64(meta.content_length)
                .u32(u32::from(meta.validator.is_some()));
            if let Some(v) = &meta.validator {
                w.bytes(v.as_bytes());
            }
            w.opt_u64(meta.complete_length)
                .u32(u32::from(etag.is_some()));
            if let Some(e) = etag {
                w.bytes(e.as_bytes());
            }
            w.opt_u64(*last_modified_secs);
        }
        Cmd::ResolveSource { url, revision } => {
            w.u32(9).bytes(url.as_bytes()).bytes(revision.as_bytes());
        }
        Cmd::ResolveOrigin(o) => {
            w.u32(10).bytes(o.as_bytes());
        }
        Cmd::SourceUrl(s) => {
            w.u32(11).u32(s.0);
        }
        Cmd::Limits => {
            w.u32(12);
        }
        Cmd::Submit(s) => return encode_submit(s, &SubmitOptions::default()),
        Cmd::SubmitWith(s, o) => return encode_submit(s, o),
        Cmd::CancelActive => {
            w.u32(17);
        }
        Cmd::Cancel(q) => {
            w.u32(18).u32(q.0);
        }
        Cmd::SupersedeActive => {
            w.u32(19);
        }
        Cmd::InspectSeries { x, y, level } => {
            w.u32(61).f64(*x).f64(*y).u32(*level);
        }
        Cmd::InspectStack {
            stack,
            scene_values,
        } => {
            w.u32(62);
            encode_submit_body(&mut w, stack);
            w.programs(scene_values);
        }
        Cmd::Inspect { x, y } => {
            w.u32(20).f64(*x).f64(*y);
        }
        #[cfg(feature = "pixel-grid")]
        Cmd::InspectPixel { u, v } => {
            w.u32(80).f64(*u).f64(*v);
        }
        Cmd::SourceBounds(s) => {
            w.u32(21).u32(s.0);
        }
        Cmd::NativeStats(q) => {
            w.u32(22).u32(q.0);
        }
        Cmd::ArenaStats => {
            w.u32(23);
        }
        Cmd::CompletedNativeTiles { query, cap } => {
            w.u32(24).u32(query.0).u32(*cap);
        }
        Cmd::SketchSummary(q) => {
            w.u32(25).u32(q.0);
        }
        Cmd::EarlyStop(q) => {
            w.u32(29).u32(q.0);
        }
        Cmd::Timeline(q) => {
            w.u32(30).u32(q.0);
        }
        Cmd::SketchRebin {
            query,
            vmin,
            vmax,
            bins,
        } => {
            w.u32(26).u32(query.0).f32(*vmin).f32(*vmax).u32(*bins);
        }
        Cmd::RampLut(k) => {
            w.u32(27).u32(*k);
        }
        Cmd::RampLutByName(name) => {
            w.u32(75).bytes(name.as_bytes());
        }
        Cmd::ReadCredit { fetch, limit } => {
            w.u32(69).u64(fetch.0).u32(*limit);
        }
        Cmd::ForegroundBytes { fetch, len } => {
            w.u32(28).u64(fetch.0).u64(*len);
        }
        Cmd::FetchEnd { fetch, ok } => {
            w.u32(34).u64(fetch.0).u32(u32::from(*ok));
        }
        Cmd::FetchFail { fetch, reason } => {
            w.u32(35).u64(fetch.0).bytes(reason.as_bytes());
        }
        Cmd::ReleaseFrag(t) => {
            w.u32(36).u64(t.0);
        }
        Cmd::SupplyResidentAnalytics {
            query,
            tile,
            y,
            words,
        } => {
            w.u32(40).u32(query.0).u32(*tile).u32(*y).words(words);
        }
        Cmd::ResidentStats(q) => {
            w.u32(41).u32(q.0);
        }
        Cmd::SetNativeMaxTextureSize(n) => {
            w.u32(44).u32(*n);
        }
        Cmd::ManifestFailed { seq } => {
            w.u32(46).u32(*seq);
        }
        Cmd::PagePoolStats => {
            w.u32(49);
        }
        Cmd::SetGpuLimits {
            max_texture_size,
            max_array_layers,
        } => {
            w.u32(47).u32(*max_texture_size).u32(*max_array_layers);
        }
        Cmd::SetStackLimit(k) => {
            w.u32(63).u32(*k);
        }
        Cmd::SetGpuExpr(on) => {
            w.u32(50).u32(u32::from(*on));
        }
        Cmd::SetPagedNative { on, page_size } => {
            w.u32(48).u32(u32::from(*on)).u32(*page_size);
        }
        Cmd::SetDecodePool {
            workers,
            per_worker_bytes,
            slab_bytes,
            slabs,
            window_rows,
        } => {
            w.u32(51)
                .u32((*workers).into())
                .u64(*per_worker_bytes as u64)
                .u32(*slab_bytes)
                .u32((*slabs).into())
                .u32((*window_rows).into());
        }
        Cmd::DecoderLost { worker } => {
            w.u32(52).u32((*worker).into());
        }
        Cmd::RemoteResponse { fetch, meta } | Cmd::ResponseHeaders { fetch, meta } => {
            w.u32(if matches!(cmd, Cmd::RemoteResponse { .. }) {
                53
            } else {
                58
            })
            .u64(fetch.0)
            .u32(meta.status.into())
            .opt_u64(meta.content_range_start)
            .opt_u64(meta.content_range_end_inclusive)
            .opt_u64(meta.content_length)
            .u32(u32::from(meta.validator.is_some()));
            if let Some(v) = &meta.validator {
                w.bytes(v.as_bytes());
            }
            if let Some(n) = meta.complete_length {
                w.u64(n);
            }
        }
        Cmd::RemoteProgress { fetch, cursor } => {
            w.u32(54).u64(fetch.0).u64(*cursor);
        }
        Cmd::RemoteBlock {
            worker,
            epoch,
            key,
            generation,
            end,
        } => {
            w.u32(55)
                .u32((*worker).into())
                .u32(*epoch)
                .key(*key)
                .u32(*generation);
            match end {
                BlockEnd::Settled { rows } => w.u32(0).u32(*rows),
                BlockEnd::Stopped { rows } => w.u32(1).u32(*rows),
                BlockEnd::Failed => w.u32(2),
                BlockEnd::NeedsLocal => w.u32(3),
            };
        }
        Cmd::RemoteCancelled {
            worker,
            epoch,
            fetch,
            freed,
        } => {
            w.u32(56)
                .u32((*worker).into())
                .u32(*epoch)
                .u64(fetch.0)
                .u64(*freed);
        }
        Cmd::InstallHeaderPack { bytes, trust } => {
            w.u32(59)
                .u32(u32::from(*trust == rg_exec::PackTrust::Unverified))
                .bytes(bytes);
        }
        Cmd::AttachBlockStats { source, bytes } => {
            w.u32(60).u32(source.0).bytes(bytes);
        }
        Cmd::ExternalFailed { key, generation } => {
            w.u32(57).key(*key).u32(*generation);
        }
        Cmd::RegisterIndex { .. }
        | Cmd::RegisterSource { .. }
        | Cmd::IngestBytes { .. }
        | Cmd::IngestRows { .. } => {
            panic!("command has no wire encoding")
        }
    }
    w.0
}

fn encode_submit(s: &Submit, o: &SubmitOptions) -> Vec<u8> {
    let mut w = Wr::default();
    let (min, max, bins) = o.native_histogram.unwrap_or((0.0, 0.0, 0));
    w.u32(16).u32(bins).f32(min).f32(max);
    w.bytes(o.custom_palette.as_deref().unwrap_or(&[]));
    w.u32(
        u32::from(o.nearest_filter)
            | u32::from(o.resident_analytics) << 1
            | u32::from(o.projection.is_some()) << 2
            | u32::from(!o.lut_opaque) << 3
            | u32::from(!o.scene_values.is_empty() || !o.scene_keys.is_empty()) << 4
            | u32::from(matches!(
                o.mosaic_strategy,
                rg_exec::MosaicStrategy::Overview { .. }
            )) << 5
            | u32::from(o.mosaic_strategy == rg_exec::MosaicStrategy::Auto) << 6,
    );
    if let Some(p) = o.projection {
        w.u32(p.viewport[0]).u32(p.viewport[1]);
        for x in p.matrix {
            w.f64(x);
        }
    }
    if !o.scene_values.is_empty() || !o.scene_keys.is_empty() {
        w.programs(&o.scene_values);
        w.programs(&o.scene_keys);
    }
    if let rg_exec::MosaicStrategy::Overview {
        scratch_cap,
        max_batch_scenes,
    } = o.mosaic_strategy
    {
        w.u64(scratch_cap).u32(max_batch_scenes as u32);
    }
    encode_submit_body(&mut w, s);
    w.0
}

fn encode_submit_body(w: &mut Wr, s: &Submit) {
    match s {
        Submit::SingleBand {
            source,
            ifd,
            band,
            window,
            vmin,
            vmax,
            ramp,
        } => {
            w.u32(0).u32(*source).u32(*ifd).u32(*band).window(*window);
            w.f32(*vmin).f32(*vmax).u32(*ramp);
        }
        Submit::Ir {
            sources,
            num_inputs,
            ifd,
            window,
            vmin,
            vmax,
            ramp,
            ir,
        } => {
            w.u32(1)
                .opt_words(sources)
                .u32(*num_inputs)
                .u32(*ifd)
                .window(*window);
            w.f32(*vmin).f32(*vmax).u32(*ramp).bytes(ir);
        }
        Submit::Ndvi {
            src_a,
            src_b,
            ifd,
            window,
            vmin,
            vmax,
            ramp,
        } => {
            w.u32(2).u32(*src_a).u32(*src_b).u32(*ifd).window(*window);
            w.f32(*vmin).f32(*vmax).u32(*ramp);
        }
        Submit::Viewport {
            sources,
            bands,
            bounds,
            width,
            height,
            resample,
            vmin,
            vmax,
            ramp,
            ir,
        } => {
            w.u32(3).words(sources).opt_words(bands).bounds(*bounds);
            w.u32(*width).u32(*height).u32(*resample);
            w.f32(*vmin).f32(*vmax).u32(*ramp).bytes(ir);
        }
        Submit::XyzTile {
            sources,
            z,
            x,
            y,
            tms_flip,
            tile_size,
            resample,
            vmin,
            vmax,
            ramp,
            ir,
        } => {
            w.u32(4).words(sources).u32(*z).u32(*x).u32(*y);
            w.u32(u32::from(*tms_flip)).u32(*tile_size).u32(*resample);
            w.f32(*vmin).f32(*vmax).u32(*ramp).bytes(ir);
        }
        Submit::ViewportRgb {
            bindings,
            bounds,
            width,
            height,
            resample,
            ir,
            vmin,
            vmax,
            gamma,
        } => {
            w.u32(5).pairs(bindings).bounds(*bounds);
            w.u32(*width).u32(*height).u32(*resample).rgb_ir(ir);
            w.f32(*vmin).f32(*vmax).f32(*gamma);
        }
        Submit::NativeCamera {
            bindings,
            bounds,
            width,
            height,
            ir,
        } => {
            w.u32(6)
                .pairs(bindings)
                .bounds(*bounds)
                .u32(*width)
                .u32(*height);
            w.bytes(ir);
        }
        Submit::NativeCameraRgb {
            bindings,
            bounds,
            width,
            height,
            ir,
            vmin,
            vmax,
            gamma,
        } => {
            w.u32(7)
                .pairs(bindings)
                .bounds(*bounds)
                .u32(*width)
                .u32(*height);
            w.rgb_ir(ir).f32(*vmin).f32(*vmax).f32(*gamma);
        }
        #[cfg(feature = "pixel-grid")]
        Submit::PixelCamera {
            bindings,
            bounds,
            width,
            height,
            ir,
        } => {
            w.u32(14)
                .pairs(bindings)
                .bounds(*bounds)
                .u32(*width)
                .u32(*height);
            w.bytes(ir);
        }
        Submit::NativeMosaic {
            bindings,
            counts,
            n_scenes,
            envelopes,
            bounds,
            width,
            height,
            ..
        }
        | Submit::Composite {
            bindings,
            counts,
            n_scenes,
            envelopes,
            bounds,
            width,
            height,
            ..
        }
        | Submit::NativeMosaicRgb {
            bindings,
            counts,
            n_scenes,
            envelopes,
            bounds,
            width,
            height,
            ..
        } => {
            w.u32(if matches!(s, Submit::NativeMosaicRgb { .. }) {
                10
            } else if matches!(s, Submit::Composite { .. }) {
                12
            } else {
                8
            })
            .pairs(bindings)
            .opt_words(counts)
            .u32(*n_scenes);
            match envelopes {
                Some(e) => {
                    w.u32(1).u32(e.len() as u32);
                    e.iter().for_each(|b| {
                        w.bounds(*b);
                    });
                }
                None => {
                    w.u32(0);
                }
            }
            w.bounds(*bounds).u32(*width).u32(*height);
            match s {
                Submit::Composite {
                    ir,
                    op,
                    q,
                    key_ir,
                    maximize,
                    grid,
                    ..
                } => {
                    w.bytes(ir).u32(*op);
                    if *op == 7 {
                        w.f32(*q);
                    }
                    w.u32(u32::from(key_ir.is_some()));
                    if let Some(key) = key_ir {
                        w.bytes(key);
                    }
                    w.u32(u32::from(*maximize)).u32(*grid);
                }
                Submit::NativeMosaic { ir, .. } => {
                    w.bytes(ir);
                }
                Submit::NativeMosaicRgb {
                    ir,
                    vmin,
                    vmax,
                    gamma,
                    ..
                } => {
                    w.rgb_ir(ir).f32(*vmin).f32(*vmax).f32(*gamma);
                }
                _ => unreachable!(),
            }
        }
        Submit::PointSeries {
            bindings,
            counts,
            n_scenes,
            x,
            y,
            level,
            ir,
        } => {
            w.u32(11)
                .pairs(bindings)
                .opt_words(counts)
                .u32(*n_scenes)
                .f64(*x)
                .f64(*y)
                .u32(*level)
                .bytes(ir);
        }
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        Submit::Analysis {
            bindings,
            ir,
            grid,
            operation,
        } => {
            w.u32(13).pairs(bindings).bytes(ir);
            analysis::encode(w, *grid, operation);
        }
        Submit::Probe { sources } => {
            w.u32(9).words(sources);
        }
    }
}

// ---- events -------------------------------------------------------------------------------

fn record(out: &mut Vec<u8>, tag: u32, body: &[u8]) {
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
}

fn f64s(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Encode `events` as event records. `Err(message)` if any event is `Rejected` (nothing
/// useful was applied, so the message replaces the whole reply).
pub fn encode_events(events: &[Event]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    for event in events {
        match event {
            Event::PackInstalled { entries } => {
                let statuses: Vec<u8> = entries
                    .iter()
                    .map(|e| match e {
                        rg_exec::InstallStatus::Installed => 1,
                        rg_exec::InstallStatus::Partial => 2,
                        rg_exec::InstallStatus::Rejected => 0,
                    })
                    .collect();
                record(&mut out, 35, &statuses);
            }
            Event::ProvisionalStretch {
                query, p02, p98, ..
            } => {
                record(
                    &mut out,
                    36,
                    &u32s(&[query.0, p02.to_bits(), p98.to_bits()]),
                );
            }
            Event::Rejected { error } => return Err(error.clone()),
            Event::Submitted { query, kind } => {
                record(&mut out, EV_SUBMITTED, &u32s(&[query.0, kind_code(*kind)]));
            }
            Event::Terminal(t) => {
                let (code, by, err) = match &t.outcome {
                    Outcome::Done => (0, 0, 0),
                    Outcome::Failed { code, .. } => (1, 0, *code as u32),
                    Outcome::Superseded { by } => (2, by.map_or(0, |q| q.0), 0),
                    Outcome::Cancelled => (3, 0, 0),
                };
                record(
                    &mut out,
                    EV_TERMINAL,
                    &u32s(&[t.query.0, kind_code(t.kind), code, by, err]),
                );
            }
            Event::InspectedSeries(samples) => {
                let mut body = u32s(&[samples.len() as u32, 0]);
                for s in samples {
                    body.extend(f64s(&s.to_array()));
                }
                record(&mut out, EV_INSPECTED_SERIES, &body);
            }
            Event::Inspected(None) => record(&mut out, EV_INSPECTED, &[]),
            Event::Inspected(Some(hit)) => {
                let mut body = u32s(&[hit.scene, u32::from(hit.rgb)]);
                body.extend(f64s(&hit.values));
                record(&mut out, EV_INSPECTED, &body);
            }
            Event::Reply(reply) => encode_reply(&mut out, reply),
        }
    }
    Ok(out)
}

fn kind_code(kind: RunKind) -> u32 {
    match kind {
        RunKind::Render => 0,
        RunKind::Probe => 1,
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        RunKind::Analysis => 2,
    }
}

fn encode_reply(out: &mut Vec<u8>, reply: &Reply) {
    match reply {
        Reply::Source(id) => record(out, EV_SOURCE, &u32s(&[id.0])),
        Reply::Origin(id) => record(out, EV_ORIGIN, &u32s(&[*id])),
        Reply::Url(None) => record(out, EV_URL, &[]),
        Reply::Url(Some(url)) => {
            let mut body = vec![1, 0, 0, 0];
            body.extend_from_slice(url.as_bytes());
            record(out, EV_URL, &body);
        }
        Reply::Limits(l) => record(out, EV_LIMITS, &u32s(&l.words())),
        Reply::SourceBounds(b) => record(out, EV_SOURCE_BOUNDS, &b.map_or(vec![], |b| f64s(&b))),
        Reply::PrefetchStats(words) => record(out, 37, &f64s(words)),
        Reply::NativeStats(s) => record(
            out,
            EV_NATIVE_STATS,
            &s.map_or(vec![], |s| {
                let n = if s[12] == 0 { 12 } else { 13 };
                s[..n].iter().flat_map(|x| x.to_le_bytes()).collect()
            }),
        ),
        Reply::EarlyStop(s) => record(
            out,
            EV_EARLY_STOP,
            &s.map_or(vec![], |s| s.iter().flat_map(|x| x.to_le_bytes()).collect()),
        ),
        Reply::Timeline(t) => record(out, EV_TIMELINE, &t.map_or(vec![], |t| f64s(&t))),
        Reply::Arena { used, peak } => {
            let mut body = used.to_le_bytes().to_vec();
            body.extend_from_slice(&peak.to_le_bytes());
            record(out, EV_ARENA, &body);
        }
        Reply::CompletedNativeTiles(ids) => record(out, EV_COMPLETED_TILES, &u32s(ids)),
        Reply::ManifestAck(ok) => record(out, EV_MANIFEST_ACK, &u32s(&[u32::from(*ok)])),
        Reply::PagePoolStats(s) => record(
            out,
            EV_PAGE_POOL_STATS,
            &s.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        ),
        Reply::ResidentStats(s) => record(
            out,
            EV_RESIDENT_STATS,
            &s.map_or(vec![], |s| s.iter().flat_map(|x| x.to_le_bytes()).collect()),
        ),
        Reply::SketchSummary(s) => record(out, EV_SKETCH_SUMMARY, &s.map_or(vec![], |s| f64s(&s))),
        Reply::SketchRebin(bins) => {
            record(out, EV_SKETCH_REBIN, &bins.as_deref().map_or(vec![], u32s))
        }
        Reply::RampLut(lut) => record(out, EV_RAMP_LUT, lut.as_deref().map_or(&[][..], |l| &l[..])),
        Reply::ReadCredit(n) => record(out, EV_READ_CREDIT, &n.to_le_bytes()),
        Reply::ForegroundBytes(n) => record(out, EV_FOREGROUND_BYTES, &n.to_le_bytes()),
    }
}

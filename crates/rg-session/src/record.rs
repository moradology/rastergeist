//! `PollRecord`: the tagged result of one `Session::poll`, with a compact binary encoding
//! for `rg_poll(out_ptr, cap)`.
//!
//! Bulk bytes (fragments, strips, native views) are *not* copied into the wire record. The
//! record carries a descriptor and a length; the bytes stay in the session
//! (`Session::fragment`, `Session::view`) until released.
//!
//! # Wire layout (little-endian, every record is a multiple of 8 bytes)
//!
//! ```text
//! header (16): tag:i32 | query:u32 | payload_len:u32 | 0:u32
//! payload (payload_len bytes, already padded to 8):
//!   Idle, Yield, OverviewBegin : empty
//!   Fetch       : id:u64 offset:u64 len:u64 source:u32 class:u32
//!   ReadCredit  : id:u64 bytes:u32 0:u32
//!   CancelFetch : id:u64
//!   Emit        : x,y,w,h,format:u32 0:u32 | token:u64 | len:u64
//!   NativeStrip : tile_id,ifd,tx,ty,row_start,row_count,tile_w,tile_h,format:u32 0:u32
//!                 | token:u64 | len:u64
//!   NativeView  : len:u64
//!   OverviewBatchReady : seq:u32 last:u32 gpu_bytes:u64
//!   ResidentAnalytics : tile,first_row,rows,width:u32
//!   SeriesSample: 1:u32 flags:u32 fields:[f64;8]
//!   AnalysisDone: counters:[u64;8] operation:u32 byte_len:u32 data:[u8;byte_len]
//!   Done        : counters:[u64;8] resolved_ifd:u32 n_bins:u32 bins:[u32;n]
//!                 | decode_paths:[u32;3] | optional series | optional key_first:[u64;2] | pad
//!   series      : count:u32 flags:u32 records:[[f64;8];count]
//!   Failed / GridMismatch / GpuBudget : msg_len:u32 msg:[u8] (+pad)
//! ```
//!
//! `Done.counters` = `[bytes_meta, bytes_blocks, planned_bytes, first_emit_bytes,
//! units_emitted, blocks_fetched, http_fetches, peak_arena_bytes]` (the `rg_last_stats`
//! order). Tags use the legacy `rg_poll` codes.

use crate::cmd::{Outcome, RunKind, Terminal};
use rg_core::{BlockKey, QueryId, SourceId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PollTag {
    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    AnalysisDone,
    OverviewBegin,
    OverviewBatchReady,
    ReadCredit,
    SeriesSample,
    ProvisionalStretch,
    Idle,
    Fetch,
    FetchWhole,
    Emit,
    Done,
    Yield,
    CancelFetch,
    DecodeFetch,
    ExternalDecode,
    ExtendDecode,
    NativeView,
    NativeStrip,
    NativeBandStrip,
    GpuLayer,
    /// Supply rows of a committed texture for viewport analytics
    /// ([`crate::Cmd::SupplyResidentAnalytics`]).
    ResidentAnalytics,
    Failed,
    GridMismatch,
    /// The view cannot fit the host's GPU budget; the host may fall back.
    GpuBudget,
}

impl PollTag {
    /// Legacy `rg_poll` return code.
    pub fn code(self) -> i32 {
        match self {
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            Self::AnalysisDone => 24,
            Self::OverviewBegin => 23,
            Self::OverviewBatchReady => 22,
            Self::ReadCredit => 21,
            Self::SeriesSample => 20,
            Self::ProvisionalStretch => 19,
            Self::Idle => 0,
            Self::Fetch => 1,
            Self::FetchWhole => 25,
            Self::Emit => 2,
            Self::Done => 3,
            Self::Yield => 4,
            Self::CancelFetch => 5,
            Self::NativeView => 6,
            Self::NativeStrip => 7,
            Self::GpuLayer => 9,
            Self::NativeBandStrip => 10,
            Self::ResidentAnalytics => 8,
            Self::DecodeFetch => 16,
            Self::ExternalDecode => 17,
            Self::ExtendDecode => 18,
            Self::Failed => -1,
            Self::GridMismatch => -2,
            Self::GpuBudget => -5,
        }
    }

    pub fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            24 => Self::AnalysisDone,
            23 => Self::OverviewBegin,
            22 => Self::OverviewBatchReady,
            21 => Self::ReadCredit,
            20 => Self::SeriesSample,
            19 => Self::ProvisionalStretch,
            0 => Self::Idle,
            1 => Self::Fetch,
            25 => Self::FetchWhole,
            2 => Self::Emit,
            3 => Self::Done,
            4 => Self::Yield,
            5 => Self::CancelFetch,
            6 => Self::NativeView,
            7 => Self::NativeStrip,
            9 => Self::GpuLayer,
            10 => Self::NativeBandStrip,
            8 => Self::ResidentAnalytics,
            16 => Self::DecodeFetch,
            17 => Self::ExternalDecode,
            18 => Self::ExtendDecode,
            -1 => Self::Failed,
            -2 => Self::GridMismatch,
            -5 => Self::GpuBudget,
            _ => return None,
        })
    }
}

/// Completion counters in compact form (full stats stay in the run's `RunRecord`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DoneSummary {
    /// IEEE 754 words of each eight-field sample, in submitted scene order.
    pub series: Option<Vec<[u64; 8]>>,
    pub counters: [u64; 8],
    /// Skipped value blocks and their compressed bytes. A nonzero extension
    /// follows the series payload (an empty series header for composites).
    pub key_first: [u64; 2],
    pub decode_paths: [u32; 3],
    pub resolved_ifd: u32,
    /// Histogram bins saturated to `u32`; empty when the query had no histogram.
    pub histogram: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Payload {
    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    AnalysisDone {
        counters: [u64; 8],
        kind: u32,
        data: Vec<u8>,
    },
    ReadCredit {
        id: u64,
        bytes: u32,
    },
    SeriesSample([u64; 8]),
    ProvisionalStretch {
        p02: f32,
        p98: f32,
    },
    None,
    Fetch {
        class: rg_exec::FetchClass,
        id: u64,
        source: u32,
        offset: u64,
        len: u64,
    },
    /// A descriptor and optional TIFF tables are available in the session's decode attachment.
    DecodeFetch {
        worker: u8,
        epoch: u32,
        id: u64,
        len: u64,
    },
    /// A spliced image and its spec are available in the session's decode attachment.
    ExternalDecode {
        epoch: u32,
        key: BlockKey,
        generation: u32,
        len: u64,
    },
    ExtendDecode {
        worker: u8,
        epoch: u32,
        key: BlockKey,
        generation: u32,
        stop_row: u32,
    },
    CancelFetch {
        id: u64,
    },
    Emit {
        /// `[x, y, w, h]`
        rect: [u32; 4],
        format: u32,
        token: u64,
        len: u64,
    },
    NativeStrip {
        group: u32,
        tile_id: u32,
        ifd: u32,
        tx: u32,
        ty: u32,
        row_start: u32,
        row_count: u32,
        tile_w: u32,
        tile_h: u32,
        format: u32,
        token: u64,
        len: u64,
    },
    NativeView {
        len: u64,
    },
    /// `[tile, first row, rows, width]` of the requested texture rows.
    ResidentAnalytics([u32; 4]),
    OverviewBatchReady {
        seq: u32,
        last: bool,
        bytes: u64,
    },
    PageAnalytics {
        request: [u32; 4],
        address: [u32; 4],
    },
    Done(DoneSummary),
    Failed {
        message: String,
    },
}

/// One poll result. `query` is the query the record belongs to (the active query for
/// `Fetch`/`CancelFetch`/`Idle`/`Yield`, `0` when none).
#[derive(Debug, Clone, PartialEq)]
pub struct PollRecord {
    pub tag: PollTag,
    pub query: u32,
    pub payload: Payload,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireError {
    Truncated,
    BadTag(i32),
    BadPayload,
}

const HEADER: usize = 16;

fn pad8(n: usize) -> usize {
    (n + 7) & !7
}

struct Writer<'a> {
    out: &'a mut [u8],
    at: usize,
}

impl Writer<'_> {
    fn bytes(&mut self, b: &[u8]) {
        self.out[self.at..self.at + b.len()].copy_from_slice(b);
        self.at += b.len();
    }
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    fn key(&mut self, key: BlockKey) {
        self.u32(key.source.0);
        self.u32(key.ifd.into());
        self.u32(key.block_idx);
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], WireError> {
        let end = self.at.checked_add(n).ok_or(WireError::Truncated)?;
        let s = self.buf.get(self.at..end).ok_or(WireError::BadPayload)?;
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, WireError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn worker(&mut self) -> Result<u8, WireError> {
        self.u32()?.try_into().map_err(|_| WireError::BadPayload)
    }
    fn key(&mut self) -> Result<BlockKey, WireError> {
        Ok(BlockKey {
            source: SourceId(self.u32()?),
            ifd: self.u32()?.try_into().map_err(|_| WireError::BadPayload)?,
            block_idx: self.u32()?,
        })
    }
    fn u64(&mut self) -> Result<u64, WireError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

impl PollRecord {
    pub fn idle() -> Self {
        Self {
            tag: PollTag::Idle,
            query: 0,
            payload: Payload::None,
        }
    }

    /// Planning events use the poll stream so that their position relative to
    /// fetch dispatch is preserved for a native host as well as the WASM ABI.
    pub fn event(&self) -> Option<crate::Event> {
        match self.payload {
            Payload::ProvisionalStretch { p02, p98 } => Some(crate::Event::ProvisionalStretch {
                query: QueryId(self.query),
                p02,
                p98,
                approx: "block-footprint",
            }),
            _ => None,
        }
    }

    /// If this record terminates a run, the terminal it represents.
    pub fn terminal(&self, kind: RunKind) -> Option<Terminal> {
        let outcome = match (&self.tag, &self.payload) {
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            (PollTag::AnalysisDone, _) => Outcome::Done,
            (PollTag::Done, _) => Outcome::Done,
            (
                PollTag::Failed | PollTag::GridMismatch | PollTag::GpuBudget,
                Payload::Failed { message },
            ) => Outcome::Failed {
                error: message.clone(),
                code: self.tag.code(),
            },
            _ => return None,
        };
        Some(Terminal {
            query: QueryId(self.query),
            kind,
            outcome,
        })
    }

    fn payload_len(&self) -> usize {
        pad8(match &self.payload {
            Payload::ProvisionalStretch { .. } => 8,
            Payload::SeriesSample(_) => 72,
            Payload::None => 0,
            Payload::DecodeFetch { .. } => 24,
            Payload::ExternalDecode { .. } | Payload::ExtendDecode { .. } => 32,
            Payload::ReadCredit { .. } => 16,
            Payload::Fetch { .. } => 32,
            Payload::CancelFetch { .. } | Payload::NativeView { .. } => 8,
            Payload::OverviewBatchReady { .. } | Payload::ResidentAnalytics(_) => 16,
            Payload::PageAnalytics { .. } => 32,
            Payload::Emit { .. } => 40,
            Payload::NativeStrip { .. } => 56,
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            Payload::AnalysisDone { data, .. } => 72 + data.len(),
            Payload::Done(d) => {
                let extension = d.key_first != [0; 2];
                let series = d
                    .series
                    .as_ref()
                    .map_or(if extension { 8 } else { 0 }, |v| 8 + 64 * v.len());
                84 + 4 * d.histogram.len() + series + if extension { 16 } else { 0 }
            }
            Payload::Failed { message } => 4 + message.len(),
        })
    }

    /// Total encoded size in bytes.
    pub fn encoded_len(&self) -> usize {
        HEADER + self.payload_len()
    }

    /// Encode into `out`. `Err(needed)` (nothing written) if `out` is too small.
    pub fn encode_into(&self, out: &mut [u8]) -> Result<usize, usize> {
        let plen = self.payload_len();
        let total = HEADER + plen;
        if out.len() < total {
            return Err(total);
        }
        out[..total].fill(0);
        let mut w = Writer { out, at: 0 };
        w.u32(self.tag.code() as u32);
        w.u32(self.query);
        w.u32(plen as u32);
        w.u32(0);
        match &self.payload {
            Payload::ProvisionalStretch { p02, p98 } => {
                w.u32(p02.to_bits());
                w.u32(p98.to_bits());
            }
            Payload::SeriesSample(sample) => {
                w.u32(1);
                w.u32(0);
                for word in sample {
                    w.u64(*word);
                }
            }
            Payload::ReadCredit { id, bytes } => {
                w.u64(*id);
                w.u32(*bytes);
            }
            Payload::None => {}
            Payload::Fetch {
                class,
                id,
                source,
                offset,
                len,
            } => {
                w.u64(*id);
                w.u64(*offset);
                w.u64(*len);
                w.u32(*source);
                w.u32(u32::from(*class == rg_exec::FetchClass::Speculative));
            }
            Payload::DecodeFetch {
                worker,
                epoch,
                id,
                len,
            } => {
                w.u32((*worker).into());
                w.u32(*epoch);
                w.u64(*id);
                w.u64(*len);
            }
            Payload::ExternalDecode {
                epoch,
                key,
                generation,
                len,
            } => {
                w.u32(*epoch);
                w.key(*key);
                w.u32(*generation);
                w.u32(0);
                w.u64(*len);
            }
            Payload::ExtendDecode {
                worker,
                epoch,
                key,
                generation,
                stop_row,
            } => {
                w.u32((*worker).into());
                w.u32(*epoch);
                w.key(*key);
                w.u32(*generation);
                w.u32(*stop_row);
            }
            Payload::CancelFetch { id } => w.u64(*id),
            Payload::NativeView { len } => w.u64(*len),
            Payload::PageAnalytics { request, address } => {
                for v in request.iter().chain(address) {
                    w.u32(*v);
                }
            }
            Payload::OverviewBatchReady { seq, last, bytes } => {
                w.u32(*seq);
                w.u32(u32::from(*last));
                w.u64(*bytes);
            }
            Payload::ResidentAnalytics(request) => {
                for v in request {
                    w.u32(*v);
                }
            }
            Payload::Emit {
                rect,
                format,
                token,
                len,
            } => {
                for v in rect {
                    w.u32(*v);
                }
                w.u32(*format);
                w.at += 4;
                w.u64(*token);
                w.u64(*len);
            }
            Payload::NativeStrip {
                group,
                tile_id,
                ifd,
                tx,
                ty,
                row_start,
                row_count,
                tile_w,
                tile_h,
                format,
                token,
                len,
            } => {
                for v in [
                    tile_id, ifd, tx, ty, row_start, row_count, tile_w, tile_h, format,
                ] {
                    w.u32(*v);
                }
                w.u32(*group);
                w.u64(*token);
                w.u64(*len);
            }
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            Payload::AnalysisDone {
                counters,
                kind,
                data,
            } => {
                for c in counters {
                    w.u64(*c);
                }
                w.u32(*kind);
                w.u32(data.len() as u32);
                w.bytes(data);
            }
            Payload::Done(d) => {
                for c in d.counters {
                    w.u64(c);
                }
                w.u32(d.resolved_ifd);
                w.u32(d.histogram.len() as u32);
                for b in &d.histogram {
                    w.u32(*b);
                }
                for count in d.decode_paths {
                    w.u32(count);
                }
                if d.series.is_some() || d.key_first != [0; 2] {
                    let samples = d.series.as_deref().unwrap_or_default();
                    w.u32(samples.len() as u32);
                    w.u32(0);
                    for sample in samples {
                        for word in sample {
                            w.u64(*word);
                        }
                    }
                }
                if d.key_first != [0; 2] {
                    for counter in d.key_first {
                        w.u64(counter);
                    }
                }
            }
            Payload::Failed { message } => {
                w.u32(message.len() as u32);
                w.bytes(message.as_bytes());
            }
        }
        Ok(total)
    }

    /// Encode into a fresh buffer.
    pub fn encode(&self) -> Vec<u8> {
        let mut v = vec![0; self.encoded_len()];
        self.encode_into(&mut v).expect("sized exactly");
        v
    }

    /// Decode one record from the front of `bytes`, returning it and the bytes consumed.
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize), WireError> {
        let mut h = Reader { buf: bytes, at: 0 };
        let code = h.u32().map_err(|_| WireError::Truncated)? as i32;
        let query = h.u32().map_err(|_| WireError::Truncated)?;
        let plen = h.u32().map_err(|_| WireError::Truncated)? as usize;
        h.u32().map_err(|_| WireError::Truncated)?;
        let tag = PollTag::from_code(code).ok_or(WireError::BadTag(code))?;
        let end = HEADER.checked_add(plen).ok_or(WireError::Truncated)?;
        let body = bytes.get(HEADER..end).ok_or(WireError::Truncated)?;
        let mut r = Reader { buf: body, at: 0 };
        let payload = match tag {
            PollTag::ProvisionalStretch => Payload::ProvisionalStretch {
                p02: f32::from_bits(r.u32()?),
                p98: f32::from_bits(r.u32()?),
            },
            PollTag::SeriesSample => {
                if r.u32()? != 1 || r.u32()? != 0 {
                    return Err(WireError::BadPayload);
                }
                let mut sample = [0; 8];
                for v in &mut sample {
                    *v = r.u64()?;
                }
                Payload::SeriesSample(sample)
            }
            PollTag::Idle | PollTag::Yield | PollTag::OverviewBegin => Payload::None,
            PollTag::ReadCredit => Payload::ReadCredit {
                id: r.u64()?,
                bytes: r.u32()?,
            },
            PollTag::Fetch | PollTag::FetchWhole => {
                let (id, offset, len) = (r.u64()?, r.u64()?, r.u64()?);
                Payload::Fetch {
                    id,
                    source: r.u32()?,
                    class: match r.u32()? {
                        0 => rg_exec::FetchClass::Foreground,
                        1 => rg_exec::FetchClass::Speculative,
                        _ => return Err(WireError::BadPayload),
                    },
                    offset,
                    len,
                }
            }
            PollTag::DecodeFetch => Payload::DecodeFetch {
                worker: r.worker()?,
                epoch: r.u32()?,
                id: r.u64()?,
                len: r.u64()?,
            },
            PollTag::ExternalDecode => {
                let (epoch, key, generation) = (r.u32()?, r.key()?, r.u32()?);
                r.u32()?;
                Payload::ExternalDecode {
                    epoch,
                    key,
                    generation,
                    len: r.u64()?,
                }
            }
            PollTag::ExtendDecode => Payload::ExtendDecode {
                worker: r.worker()?,
                epoch: r.u32()?,
                key: r.key()?,
                generation: r.u32()?,
                stop_row: r.u32()?,
            },
            PollTag::CancelFetch => Payload::CancelFetch { id: r.u64()? },
            PollTag::NativeView | PollTag::GpuLayer => Payload::NativeView { len: r.u64()? },
            PollTag::OverviewBatchReady => Payload::OverviewBatchReady {
                seq: r.u32()?,
                last: r.u32()? != 0,
                bytes: r.u64()?,
            },
            PollTag::ResidentAnalytics => {
                let request = [r.u32()?, r.u32()?, r.u32()?, r.u32()?];
                if body.len() == 32 {
                    Payload::PageAnalytics {
                        request,
                        address: [r.u32()?, r.u32()?, r.u32()?, r.u32()?],
                    }
                } else {
                    Payload::ResidentAnalytics(request)
                }
            }
            PollTag::Emit => {
                let rect = [r.u32()?, r.u32()?, r.u32()?, r.u32()?];
                let format = r.u32()?;
                r.u32()?;
                Payload::Emit {
                    rect,
                    format,
                    token: r.u64()?,
                    len: r.u64()?,
                }
            }
            PollTag::NativeStrip | PollTag::NativeBandStrip => {
                let f: [u32; 9] = std::array::from_fn(|_| r.u32().unwrap_or(0));
                let group = r.u32()?;
                Payload::NativeStrip {
                    group,
                    tile_id: f[0],
                    ifd: f[1],
                    tx: f[2],
                    ty: f[3],
                    row_start: f[4],
                    row_count: f[5],
                    tile_w: f[6],
                    tile_h: f[7],
                    format: f[8],
                    token: r.u64()?,
                    len: r.u64()?,
                }
            }
            PollTag::Done => {
                let mut counters = [0u64; 8];
                for c in &mut counters {
                    *c = r.u64()?;
                }
                let resolved_ifd = r.u32()?;
                let n = r.u32()? as usize;
                let mut histogram = Vec::with_capacity(n.min(body.len() / 4));
                for _ in 0..n {
                    histogram.push(r.u32()?);
                }
                let decode_paths = [r.u32()?, r.u32()?, r.u32()?];
                let series = if body.len() - r.at >= 8 {
                    let n = r.u32()?;
                    if n > crate::MAX_SERIES_SCENES || r.u32()? != 0 {
                        return Err(WireError::BadPayload);
                    }
                    let mut samples = Vec::with_capacity(n as usize);
                    for _ in 0..n {
                        let mut sample = [0; 8];
                        for word in &mut sample {
                            *word = r.u64()?;
                        }
                        samples.push(sample);
                    }
                    Some(samples)
                } else {
                    None
                };
                let key_first = if body.len() - r.at >= 16 {
                    [r.u64()?, r.u64()?]
                } else {
                    [0; 2]
                };
                let series = series.filter(|s| !s.is_empty() || key_first == [0; 2]);
                Payload::Done(DoneSummary {
                    key_first,
                    series,
                    counters,
                    resolved_ifd,
                    histogram,
                    decode_paths,
                })
            }
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            PollTag::AnalysisDone => {
                let mut counters = [0; 8];
                for c in &mut counters {
                    *c = r.u64()?;
                }
                let kind = r.u32()?;
                let n = r.u32()? as usize;
                let valid = match kind {
                    #[cfg(feature = "zonal-stats")]
                    0 => {
                        (80..=80 + 8 * rg_exec::analysis::MAX_QUANTILES).contains(&n)
                            && n.is_multiple_of(8)
                    }
                    #[cfg(feature = "contours")]
                    1 => (20..=rg_exec::analysis::MAX_VECTOR_BYTES).contains(&n),
                    #[cfg(feature = "contours")]
                    2 => (1..=rg_exec::analysis::MAX_VECTOR_BYTES).contains(&n),
                    _ => false,
                };
                if !valid {
                    return Err(WireError::BadPayload);
                }
                let data = r.take(n)?.to_vec();
                if pad8(r.at) != body.len() || body[r.at..].iter().any(|&b| b != 0) {
                    return Err(WireError::BadPayload);
                }
                Payload::AnalysisDone {
                    counters,
                    kind,
                    data,
                }
            }
            PollTag::Failed | PollTag::GridMismatch | PollTag::GpuBudget => {
                let n = r.u32()? as usize;
                let message =
                    String::from_utf8(r.take(n)?.to_vec()).map_err(|_| WireError::BadPayload)?;
                Payload::Failed { message }
            }
        };
        Ok((
            Self {
                tag,
                query,
                payload,
            },
            end,
        ))
    }
}

#[cfg(any(feature = "zonal-stats", feature = "contours"))]
impl PollRecord {
    pub(crate) fn analysis(
        query: QueryId,
        counters: [u64; 8],
        result: rg_exec::analysis::AnalysisResult,
    ) -> Self {
        use rg_exec::analysis::AnalysisResult;
        let (kind, data) = match result {
            #[cfg(feature = "contours")]
            AnalysisResult::Vector(v) => vector_record(v),
            #[cfg(feature = "zonal-stats")]
            AnalysisResult::Zonal(s) => {
                let mut data = Vec::with_capacity(80 + s.quantiles.len() * 8);
                for value in [
                    s.min,
                    s.max,
                    s.mean,
                    s.std,
                    Some(s.sum),
                    Some(s.count),
                    s.area_m2,
                    Some(s.valid_pixels),
                    Some(s.masked_pixels),
                    Some(s.valid_percent),
                ]
                .into_iter()
                .chain(s.quantiles)
                {
                    data.extend_from_slice(&value.unwrap_or(f64::NAN).to_le_bytes());
                }
                (0, data)
            }
        };
        Self {
            query: query.0,
            tag: PollTag::AnalysisDone,
            payload: Payload::AnalysisDone {
                counters,
                kind,
                data,
            },
        }
    }
}

/// Geometry payload: operation, counts, typed properties, three cumulative
/// offsets and XY pairs. A line is one part with one path. MVT bypasses this.
#[cfg(feature = "contours")]
fn vector_record(v: rg_exec::analysis::VectorResult) -> (u32, Vec<u8>) {
    use rg_exec::analysis::VectorResult;
    use rg_kernel::contour::Features;
    let features = match v {
        VectorResult::Mvt(bytes) => return (2, bytes),
        VectorResult::Geometry(g) => g,
    };
    let mut data = vec![0; 20];
    let mut ends = Vec::new();
    let mut parts = Vec::new();
    let mut rings = Vec::new();
    let mut xy = Vec::new();
    let mut path = |line: Vec<[f64; 2]>| {
        xy.extend(line);
        rings.push(xy.len() as u32);
        rings.len() as u32
    };
    let tag = match features {
        Features::Contours(lines) => {
            for line in lines {
                data.extend(line.level.to_le_bytes());
                for l in line.lines {
                    parts.push(path(l));
                }
                ends.push(parts.len() as u32);
            }
            1u32
        }
        polygons => {
            let mut add = |polys: Vec<rg_kernel::contour::Polygon>| {
                for polygon in polys {
                    let mut end = path(polygon.exterior);
                    for hole in polygon.holes {
                        end = path(hole);
                    }
                    parts.push(end);
                }
                ends.push(parts.len() as u32);
            };
            match polygons {
                Features::Isobands(v) => {
                    for f in v {
                        data.extend(f.lower.to_le_bytes());
                        data.extend(f.upper.to_le_bytes());
                        add(f.polygons);
                    }
                    2
                }
                Features::Classes(v) => {
                    for f in v {
                        data.extend(f.class.to_le_bytes());
                        add(f.polygons);
                    }
                    3
                }
                _ => unreachable!(),
            }
        }
    };
    for (dst, n) in data[..20].chunks_exact_mut(4).zip([
        tag,
        ends.len() as u32,
        parts.len() as u32,
        rings.len() as u32,
        xy.len() as u32,
    ]) {
        dst.copy_from_slice(&n.to_le_bytes());
    }
    for end in ends.into_iter().chain(parts).chain(rings) {
        data.extend(end.to_le_bytes());
    }
    for n in xy.into_iter().flatten() {
        data.extend(n.to_le_bytes());
    }
    (1, data)
}

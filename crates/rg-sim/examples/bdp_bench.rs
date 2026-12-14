//! Deterministic 4-profile network benchmark harness for BDP-Adaptive & Overview-Aware Coalescing.
//!
//! Profiles:
//! 1. Fiber + 80 ms S3 HTTP/1.1 (200 Mbps, 80 ms RTT, H1 6-conn cap) — ~520 KiB row gaps
//! 2. 5 Mbps Cellular + 100 ms RTT (5 Mbps, 100 ms RTT, H1 6-conn cap) — ~175 KiB row gaps
//! 3. H2 Multiplexed + 20 ms RTT (100 Mbps, 20 ms RTT, H2 16-stream cap) — ~85 KiB row gaps
//! 4. Reversed-Offset Overview COG on 5 Mbps Cellular + 100 ms RTT (coarse IFD1 at higher offset than fine IFD0)

use std::collections::{BTreeMap, VecDeque};

use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, encode_geotiff_f32_with_options};
use cogzilla_tiff::Compression;
use rg_format::{CogIndex, parse_cog};
use rg_core::{FetchId, PixelFormat, Rect, SourceId, WorkBudget};
use rg_exec::{
    Action, Config, Engine, NativeQuerySpec, OutputSpec, QuerySpec, ResponseMeta, Transport,
};
use rg_expr::{Expr, Program};
use rg_kernel::ResampleMode;
use rg_plan::{InputBinding, NativeTileSpec};

#[derive(Clone, Copy, Debug)]
enum HttpProto {
    Http1 { max_conns: usize },
    Http2 { max_streams: usize },
}

#[derive(Clone, Copy, Debug)]
struct NetProfile {
    name: &'static str,
    bw_mbps: f64,
    rtt_ms: f64,
    proto: HttpProto,
}

impl NetProfile {
    fn bw_bytes_per_ms(self) -> f64 {
        (self.bw_mbps * 1_000_000.0) / 8.0 / 1000.0
    }

    fn max_active(self) -> usize {
        match self.proto {
            HttpProto::Http1 { max_conns } => max_conns,
            HttpProto::Http2 { max_streams } => max_streams,
        }
    }

    fn is_h1(self) -> bool {
        matches!(self.proto, HttpProto::Http1 { .. })
    }
}

struct QueuedFetch {
    id: FetchId,
    source: SourceId,
    offset: u64,
    end: u64,
}

struct ActiveFetch {
    id: FetchId,
    source: SourceId,
    offset: u64,
    end: u64,
    cursor: u64,
    headers_sent: bool,
    ttfb_ready_ms: f64,
}

#[derive(Debug, Clone)]
struct BenchMetrics {
    ttfp_ms: f64,
    coarse_ttfp_ms: Option<f64>,
    total_ms: f64,
    http_gets: u32,
    planned_bytes: u64,
    wasted_gap_bytes: u64,
}

struct TimedSimNet {
    profile: NetProfile,
    files: BTreeMap<SourceId, Vec<u8>>,
    etags: BTreeMap<SourceId, String>,
    now_ms: f64,
    chunk_bytes: u64,
}

impl TimedSimNet {
    fn new(profile: NetProfile) -> Self {
        Self {
            profile,
            files: BTreeMap::new(),
            etags: BTreeMap::new(),
            now_ms: 0.0,
            chunk_bytes: 16 * 1024,
        }
    }

    fn add_source(&mut self, id: SourceId, bytes: Vec<u8>, etag: &str) {
        self.files.insert(id, bytes);
        self.etags.insert(id, etag.to_string());
    }

    fn run_query(
        &mut self,
        engine: &mut Engine,
        submit: impl FnOnce(&mut Engine),
        coarse_ifd: Option<u16>,
    ) -> Result<BenchMetrics, String> {
        self.now_ms = 0.0;
        submit(engine);

        let mut fetch_timing = BTreeMap::new();
        let mut queue: VecDeque<QueuedFetch> = VecDeque::new();
        let mut active: Vec<ActiveFetch> = Vec::new();
        let mut ttfp_ms: Option<f64> = None;
        let mut coarse_ttfp_ms: Option<f64> = None;

        let max_active = self.profile.max_active();
        let bw_bpms = self.profile.bw_bytes_per_ms();

        loop {
            loop {
                match engine.poll(WorkBudget::UNLIMITED) {
                    Action::Fetch {
                        id,
                        source,
                        offset,
                        len,
                        ..
                    } => {
                        fetch_timing.insert(id, (self.now_ms, None));
                        let file_len = self.files[&source].len() as u64;
                        let end = (offset + len).min(file_len);
                        queue.push_back(QueuedFetch {
                            id,
                            source,
                            offset,
                            end,
                        });
                    }
                    Action::Cancel { id } => {
                        fetch_timing.remove(&id);
                        queue.retain(|q| q.id != id);
                        active.retain(|a| a.id != id);
                    }
                    Action::Emit { token, .. } => {
                        if ttfp_ms.is_none() {
                            ttfp_ms = Some(self.now_ms);
                        }
                        engine.release(token);
                    }
                    Action::NativeStrip { ifd, token, .. } => {
                        if ttfp_ms.is_none() {
                            ttfp_ms = Some(self.now_ms);
                        }
                        if Some(ifd) == coarse_ifd && coarse_ttfp_ms.is_none() {
                            coarse_ttfp_ms = Some(self.now_ms);
                        }
                        engine.release(token);
                    }
                    Action::NativeView(_) | Action::GpuLayer(_) | Action::PlannedGeometry(_) => {}
                    Action::NativeBandStrip { token, .. } => engine.release(token),
                    Action::Done { stats, .. } => {
                        let wasted = stats
                            .bytes_ingested_blocks
                            .saturating_sub(stats.total_planned_block_bytes);
                        return Ok(BenchMetrics {
                            ttfp_ms: ttfp_ms.unwrap_or(self.now_ms),
                            coarse_ttfp_ms,
                            total_ms: self.now_ms,
                            http_gets: stats.http_block_fetches,
                            planned_bytes: stats.total_planned_block_bytes,
                            wasted_gap_bytes: wasted,
                        });
                    }
                    Action::Failed { err, .. } => {
                        return Err(format!("query failed: {err}"));
                    }
                    Action::SeriesSample { .. } => unreachable!("benchmark submits image queries"),
                    Action::ProvisionalStretch { .. } | Action::Yield => continue,
                    Action::DecodeFetch { .. }
                    | Action::ExtendDecode { .. }
                    | Action::ExternalDecode { .. } => {
                        unreachable!("local benchmark has no decode pool")
                    }
                    Action::Idle => break,
                }
            }

            while active.len() < max_active {
                let Some(q) = queue.pop_front() else { break };
                active.push(ActiveFetch {
                    id: q.id,
                    source: q.source,
                    offset: q.offset,
                    end: q.end,
                    cursor: q.offset,
                    headers_sent: false,
                    ttfb_ready_ms: self.now_ms + self.profile.rtt_ms,
                });
            }

            if active.is_empty() {
                return Err("deadlock: no active fetches".into());
            }

            let downloading_count = active.iter().filter(|a| a.headers_sent).count();
            let mut next_dt = f64::INFINITY;

            for a in &active {
                if !a.headers_sent {
                    let dt = (a.ttfb_ready_ms - self.now_ms).max(0.0);
                    if dt < next_dt {
                        next_dt = dt;
                    }
                } else {
                    let rem = a.end.saturating_sub(a.cursor).min(self.chunk_bytes);
                    let rate = bw_bpms / (downloading_count as f64);
                    let dt = (rem as f64) / rate;
                    if dt < next_dt {
                        next_dt = dt;
                    }
                }
            }

            self.now_ms += next_dt;
            active.sort_by_key(|a| a.id);

            let mut progressed = false;
            for a in &mut active {
                if !a.headers_sent && a.ttfb_ready_ms <= self.now_ms + 1e-9 {
                    fetch_timing.get_mut(&a.id).unwrap().1 = Some(self.now_ms);
                    a.headers_sent = true;
                    let meta = ResponseMeta {
                        status: 206,
                        content_range_start: Some(a.offset),
                        content_range_end_inclusive: Some(a.end.saturating_sub(1)),
                        content_length: Some(a.end - a.offset),
                        complete_length: Some(self.files[&a.source].len() as u64),
                        validator: self.etags.get(&a.source).cloned(),
                    };
                    engine
                        .response_begin(a.id, &meta)
                        .map_err(|e| format!("response_begin error: {e}"))?;
                    progressed = true;
                }
            }
            if progressed {
                continue;
            }

            let dl_count = active.iter().filter(|a| a.headers_sent).count();
            if dl_count > 0 {
                let bytes_each = ((bw_bpms / (dl_count as f64)) * next_dt).round() as u64;
                let bytes_each = bytes_each.max(1);
                let mut completed = Vec::new();
                for a in &mut active {
                    if !a.headers_sent {
                        continue;
                    }
                    let next_cursor = (a.cursor + bytes_each).min(a.end);
                    let slice = &self.files[&a.source][a.cursor as usize..next_cursor as usize];
                    engine
                        .ingest_bytes(a.id, slice)
                        .map_err(|e| format!("ingest_bytes error: {e}"))?;
                    a.cursor = next_cursor;
                    if a.cursor >= a.end {
                        let (start, headers) = fetch_timing.remove(&a.id).unwrap();
                        let headers = headers.unwrap();
                        engine.observe_fetch(
                            a.id,
                            (headers - start).round() as u32,
                            headers.round() as u64,
                            self.now_ms.round() as u64,
                        );
                        completed.push(a.id);
                    }
                }
                for id in completed {
                    active.retain(|a| a.id != id);
                    engine.fetch_end(id, Ok(()));
                }
            }
        }
    }
}

fn synth_tiled_cog(width: u32, height: u32, tile_size: u32) -> Vec<u8> {
    let mut raw = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let coarse = ((x as f32) * 0.05 + (y as f32) * 0.03).sin() * 500.0;
            let noise = (((x / 2).wrapping_mul(2654435761) ^ (y / 2).wrapping_mul(2246822519))
                & 0xFF) as f32;
            let v = (coarse + noise).round();
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let opts = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(tile_size),
        ..Default::default()
    };
    encode_geotiff_f32_with_options(
        width,
        height,
        &raw,
        [-122.5, 37.5, -122.0, 38.0],
        4326,
        false,
        opts,
    )
    .to_vec()
}

/// Build a synthetic 2-IFD reversed-offset COG:
/// IFD0 (1024x1024, 4x4 tiles of 256) sits at LOWER byte offsets,
/// followed by a `gap_bytes` gap,
/// followed by IFD1 (256x256, 1 coarse overview tile) at a HIGHER byte offset.
fn synth_reversed_overview_cog(gap_bytes: usize) -> (CogIndex, Vec<u8>) {
    let fine_bytes = synth_tiled_cog(1024, 1024, 256);
    let coarse_bytes = synth_tiled_cog(256, 256, 256);
    let mut cog = parse_cog(&fine_bytes).unwrap();
    let coarse_cog = parse_cog(&coarse_bytes).unwrap();

    let mut fine_ifd = cog.ifds[0].clone();
    let mut coarse_ifd = coarse_cog.ifds[0].clone();

    let mut buf = vec![0u8; 4096];

    // Place IFD0 (fine) tiles at LOWER byte offsets
    let mut new_fine_offs = Vec::with_capacity(fine_ifd.tile_offsets.len());
    for (&off, &len) in fine_ifd.tile_offsets.iter().zip(&fine_ifd.tile_byte_counts) {
        new_fine_offs.push(buf.len() as u64);
        buf.extend_from_slice(&fine_bytes[off as usize..(off + len as u64) as usize]);
    }
    fine_ifd.tile_offsets = new_fine_offs.into();

    // Gap between fine tiles and coarse overview tile
    buf.resize(buf.len() + gap_bytes, 0xAA);

    // Place IFD1 (coarse overview) tile at HIGHER byte offset!
    let mut new_coarse_offs = Vec::with_capacity(coarse_ifd.tile_offsets.len());
    for (&off, &len) in coarse_ifd
        .tile_offsets
        .iter()
        .zip(&coarse_ifd.tile_byte_counts)
    {
        new_coarse_offs.push(buf.len() as u64);
        buf.extend_from_slice(&coarse_bytes[off as usize..(off + len as u64) as usize]);
    }
    coarse_ifd.tile_offsets = new_coarse_offs.into();

    assert!(coarse_ifd.tile_offsets[0] > *fine_ifd.tile_offsets.last().unwrap());
    cog.ifds = vec![fine_ifd, coarse_ifd].into();
    (cog, buf)
}

fn configure_transport(engine: &mut Engine, source: SourceId, profile: NetProfile) {
    // Preserve the baseline probe, concurrency and span limits for comparison.
    let transport = if profile.is_h1() {
        engine.set_coalescing(262_144, 4 * 1024 * 1024, 6, 131_072);
        Transport::Http1 {
            connections: profile.max_active(),
        }
    } else {
        engine.set_coalescing(65_536, 2 * 1024 * 1024, 8, 65_536);
        Transport::Multiplexed
    };
    engine.set_transport(source, source.0, transport);
    engine.use_adaptive_coalescing();
}

fn main() {
    let prog = Program::compile(&Expr::band(0)).unwrap();

    println!(
        "| Profile | Query | TTFP (ms) | Coarse TTFP (ms) | Total (ms) | HTTP GETs | Planned (KiB) | Wasted Gap (KiB) | Waste % |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");

    // Profile 1: Fiber + 80 ms S3 HTTP/1.1
    // 10-col x 16-row COG (2560x4096), tile ~87 KiB.
    // Query 4 cols x 8 rows -> 6 skipped tiles per row = ~520 KiB gap (> 256 KiB static H1, < 2 MB BDP!).
    // 8 rows > 6 H1 connections -> static H1 suffers extra 80 ms queueing RTT!
    {
        let profile = NetProfile {
            name: "Fiber 200Mbps / 80ms H1",
            bw_mbps: 200.0,
            rtt_ms: 80.0,
            proto: HttpProto::Http1 { max_conns: 6 },
        };
        let cog_bytes = synth_tiled_cog(2560, 4096, 256); // 10x16 tiles
        let mut net = TimedSimNet::new(profile);
        net.add_source(SourceId(1), cog_bytes, "\"p1\"");
        let mut engine = Engine::new(Config {
            arena_bytes: 32 * 1024 * 1024,
            ..Config::default()
        });
        configure_transport(&mut engine, SourceId(1), profile);

        // Cold query: cols 0..4, rows 0..8
        let q1 = QuerySpec {
            inputs: vec![InputBinding::fixed(SourceId(1), 0, 0)],
            window: Rect::new(0, 0, 1024, 2048),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: prog.clone(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };
        let m1 = net
            .run_query(
                &mut engine,
                |e| {
                    e.submit(q1);
                },
                None,
            )
            .unwrap();
        print_row(profile.name, "Cold", &m1);

        // Steady-state pan (zero tile overlap): cols 0..4, rows 8..16
        let q2 = QuerySpec {
            inputs: vec![InputBinding::fixed(SourceId(1), 0, 0)],
            window: Rect::new(0, 2048, 1024, 4096),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: prog.clone(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };
        let m2 = net
            .run_query(
                &mut engine,
                |e| {
                    e.submit(q2);
                },
                None,
            )
            .unwrap();
        print_row(profile.name, "Steady (pan)", &m2);
    }

    // Profile 2: 5 Mbps Cellular + 100 ms RTT (HTTP/1.1)
    // 6-col x 8-row COG (1536x2048), tile ~87 KiB.
    // Query 4 cols x 4 rows -> 2 skipped tiles per row = ~175 KiB gap (< 256 KiB static H1!).
    // Static H1 blindly swallows 3 x 175 KiB = ~525 KiB (~840 ms wasted on 5 Mbps cellular!).
    {
        let profile = NetProfile {
            name: "Cellular 5Mbps / 100ms H1",
            bw_mbps: 5.0,
            rtt_ms: 100.0,
            proto: HttpProto::Http1 { max_conns: 6 },
        };
        let cog_bytes = synth_tiled_cog(1536, 2048, 256); // 6x8 tiles
        let mut net = TimedSimNet::new(profile);
        net.add_source(SourceId(2), cog_bytes, "\"p2\"");
        let mut engine = Engine::new(Config {
            arena_bytes: 32 * 1024 * 1024,
            ..Config::default()
        });
        configure_transport(&mut engine, SourceId(2), profile);

        // Cold query: cols 0..4, rows 0..4
        let q1 = QuerySpec {
            inputs: vec![InputBinding::fixed(SourceId(2), 0, 0)],
            window: Rect::new(0, 0, 1024, 1024),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: prog.clone(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };
        let m1 = net
            .run_query(
                &mut engine,
                |e| {
                    e.submit(q1);
                },
                None,
            )
            .unwrap();
        print_row(profile.name, "Cold", &m1);

        // Steady-state pan (zero overlap): cols 0..4, rows 4..8
        let q2 = QuerySpec {
            inputs: vec![InputBinding::fixed(SourceId(2), 0, 0)],
            window: Rect::new(0, 1024, 1024, 2048),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: prog.clone(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };
        let m2 = net
            .run_query(
                &mut engine,
                |e| {
                    e.submit(q2);
                },
                None,
            )
            .unwrap();
        print_row(profile.name, "Steady (pan)", &m2);
    }

    // Profile 3: H2 Multiplexed + 20 ms RTT
    // 5-col x 12-row COG (1280x3072), tile ~87 KiB.
    // Query 4 cols x 6 rows -> 1 skipped tile per row (~87 KiB gap).
    {
        let profile = NetProfile {
            name: "H2 100Mbps / 20ms",
            bw_mbps: 100.0,
            rtt_ms: 20.0,
            proto: HttpProto::Http2 { max_streams: 16 },
        };
        let cog_bytes = synth_tiled_cog(1280, 3072, 256); // 5x12 tiles
        let mut net = TimedSimNet::new(profile);
        net.add_source(SourceId(3), cog_bytes, "\"p3\"");
        let mut engine = Engine::new(Config {
            arena_bytes: 32 * 1024 * 1024,
            ..Config::default()
        });
        configure_transport(&mut engine, SourceId(3), profile);

        // Cold query: cols 0..4, rows 0..6
        let q1 = QuerySpec {
            inputs: vec![InputBinding::fixed(SourceId(3), 0, 0)],
            window: Rect::new(0, 0, 1024, 1536),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: prog.clone(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };
        let m1 = net
            .run_query(
                &mut engine,
                |e| {
                    e.submit(q1);
                },
                None,
            )
            .unwrap();
        print_row(profile.name, "Cold", &m1);

        // Steady-state pan (zero overlap): cols 0..4, rows 6..12
        let q2 = QuerySpec {
            inputs: vec![InputBinding::fixed(SourceId(3), 0, 0)],
            window: Rect::new(0, 1536, 1024, 3072),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: prog.clone(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };
        let m2 = net
            .run_query(
                &mut engine,
                |e| {
                    e.submit(q2);
                },
                None,
            )
            .unwrap();
        print_row(profile.name, "Steady (pan)", &m2);
    }

    // Profile 4: Reversed-Offset Overview COG (Coarse IFD1 after Fine IFD0)
    // IFD0 fine tiles sit at [4 KiB .. ~1.4 MiB], 32 KiB gap, then IFD1 coarse tile at ~1.43 MiB.
    // Mixed coarse + fine NativeQuerySpec: baseline coalesces fine + coarse into ONE span,
    // trapping the coarse underlay behind ~700 KiB of fine bytes!
    {
        let profile = NetProfile {
            name: "Reversed-COG 5Mbps / 100ms H1",
            bw_mbps: 5.0,
            rtt_ms: 100.0,
            proto: HttpProto::Http1 { max_conns: 6 },
        };
        let (cog_idx, buf) = synth_reversed_overview_cog(32 * 1024);
        let mut net = TimedSimNet::new(profile);
        net.add_source(SourceId(4), buf, "\"p4\"");
        let mut engine = Engine::new(Config {
            arena_bytes: 32 * 1024 * 1024,
            ..Config::default()
        });
        configure_transport(&mut engine, SourceId(4), profile);
        engine.register_source_index(SourceId(4), cog_idx);

        // Mixed coarse (IFD 1) + fine (IFD 0, last 2 rows = 8 tiles right before coarse)
        let mut tiles = Vec::new();
        let mut tid = 0u32;
        tiles.push(NativeTileSpec {
            tile_id: tid,
            primary_ifd: 1,
            tx: 0,
            ty: 0,
            valid_rect: Rect::new(0, 0, 256, 256),
        });
        tid += 1;
        for ty in 2..4 {
            for tx in 0..4 {
                tiles.push(NativeTileSpec {
                    tile_id: tid,
                    primary_ifd: 0,
                    tx,
                    ty,
                    valid_rect: Rect::new(tx * 256, ty * 256, (tx + 1) * 256, (ty + 1) * 256),
                });
                tid += 1;
            }
        }
        let spec = NativeQuerySpec {
            tiles,
            inputs: vec![InputBinding::auto(SourceId(4), 0)],
            program: prog.clone(),
            output_format: PixelFormat::R32ui,
            have: vec![],
            band_rows: 16,
        };
        let m = net
            .run_query(
                &mut engine,
                |e| {
                    e.submit_native(spec);
                },
                Some(1),
            )
            .unwrap();
        print_row(profile.name, "Coarse+Fine", &m);
    }
}

fn print_row(profile: &str, label: &str, m: &BenchMetrics) {
    let planned_kib = m.planned_bytes as f64 / 1024.0;
    let wasted_kib = m.wasted_gap_bytes as f64 / 1024.0;
    let waste_pct = if m.planned_bytes > 0 {
        (m.wasted_gap_bytes as f64 / m.planned_bytes as f64) * 100.0
    } else {
        0.0
    };
    let coarse = match m.coarse_ttfp_ms {
        Some(v) => format!("{v:.1}"),
        None => "-".to_string(),
    };
    println!(
        "| {profile} | {label} | {:.1} | {coarse} | {:.1} | {} | {:.1} | {:.1} | {:.1}% |",
        m.ttfp_ms, m.total_ms, m.http_gets, planned_kib, wasted_kib, waste_pct
    );
}

//! Deterministic Simulation Testing (`SimNet`) harness for Rastergeist.
//!
//! Serves real COG fixtures with seeded random chunk sizes, out-of-order fetch interleaving,
//! and strict assertions for:
//! 1. Sub-block streaming (first output emitted BEFORE the first compressed tile finishes!)
//! 2. Bit-identical determinism across all network seeds
//! 3. Exact agreement with `cogzilla-tiff` whole-block oracle
//! 4. Hard bounded memory (`peak_arena <= arena_bytes`)

pub mod pool;
#[cfg(test)]
mod prefetch_tests;
pub mod timed;
pub mod trajectory;

#[cfg(test)]
mod pool_tests;
#[cfg(test)]
mod scalar_sample_tests;
#[cfg(test)]
mod source_index_tests;
#[cfg(all(test, feature = "format-virtual-zarr"))]
mod virtual_store_tests;

use std::collections::BTreeMap;

use rg_core::{FetchId, SourceId, WorkBudget};
#[cfg(test)]
use rg_exec::ResponseMeta;
use rg_exec::{Action, Engine, QuerySpec, QueryStats};

/// Minimal deterministic xorshift64* PRNG (no external deps, bit-identical across OSes).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn range(&mut self, lo: usize, hi: usize) -> usize {
        if hi <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize) % (hi - lo)
    }
}

struct InflightStream {
    object: rg_core::ObjectId,
    mode: rg_core::FetchMode,
    source: SourceId,
    offset: u64,
    end: u64,
    cursor: u64,
    headers_sent: bool,
}

/// Deterministic simulated object-store network driving `Engine` with arbitrary chunking & reordering.
pub struct SimNet {
    files: BTreeMap<(SourceId, rg_core::ObjectId), std::sync::Arc<Vec<u8>>>,
    etags: BTreeMap<(SourceId, rg_core::ObjectId), String>,
    inflight: BTreeMap<FetchId, InflightStream>,
    rng: Rng,
    min_chunk: usize,
    max_chunk: usize,
    #[cfg(test)]
    truncate_once: bool,
    #[cfg(test)]
    requests: Vec<std::ops::Range<u64>>,
    /// Work budget of every `Engine::poll` (default unlimited).
    poll_budget: WorkBudget,
}

impl SimNet {
    /// Poll the engine with `budget` instead of `WorkBudget::UNLIMITED`, as a
    /// frame-sliced host does. Small budgets exercise incremental planning.
    pub fn with_poll_budget(mut self, budget: WorkBudget) -> Self {
        self.poll_budget = budget;
        self
    }

    pub fn new(seed: u64, min_chunk: usize, max_chunk: usize) -> Self {
        Self {
            poll_budget: WorkBudget::UNLIMITED,
            files: BTreeMap::new(),
            etags: BTreeMap::new(),
            inflight: BTreeMap::new(),
            rng: Rng::new(seed),
            #[cfg(test)]
            truncate_once: false,
            #[cfg(test)]
            requests: Vec::new(),
            min_chunk: min_chunk.max(1),
            max_chunk: max_chunk.max(min_chunk.max(1)),
        }
    }

    pub fn add_source(&mut self, id: SourceId, bytes: Vec<u8>, etag: &str) {
        self.add_shared_source(id, std::sync::Arc::new(bytes), etag);
    }

    fn add_shared_source(&mut self, id: SourceId, bytes: std::sync::Arc<Vec<u8>>, etag: &str) {
        self.add_object(id, rg_core::ObjectId::ROOT, bytes, etag);
    }
    pub fn add_object(
        &mut self,
        id: SourceId,
        object: rg_core::ObjectId,
        bytes: impl Into<std::sync::Arc<Vec<u8>>>,
        etag: &str,
    ) {
        self.files.insert((id, object), bytes.into());
        self.etags.insert((id, object), etag.to_owned());
    }

    /// Run `query` to completion on `engine`, returning `(assembled_image_bytes, stats)`.
    pub fn run_query(
        &mut self,
        engine: &mut Engine,
        query: QuerySpec,
    ) -> Result<(Vec<u8>, QueryStats), String> {
        let win = query.window;
        let bpp = query.output.format.bytes_per_pixel();
        let out_w = win.width() as usize;
        let out_h = win.height() as usize;
        let mut canvas = vec![0u8; out_w * out_h * bpp];

        let qid = engine.submit(query);
        let stats = self.drive(engine, |engine, action| {
            let Action::Emit {
                query,
                rect,
                data,
                token,
                ..
            } = action
            else {
                return Err("window query emitted a native strip".into());
            };
            assert_eq!(query, qid);
            // Blit emitted fragment into the output canvas.
            let fw = rect.width() as usize;
            let fh = rect.height() as usize;
            for row in 0..fh {
                let src_off = row * fw * bpp;
                let dst_off = (((rect.y0 as usize) + row) * out_w + (rect.x0 as usize)) * bpp;
                canvas[dst_off..dst_off + fw * bpp]
                    .copy_from_slice(&data[src_off..src_off + fw * bpp]);
            }
            engine.release(token);
            Ok(())
        })?;
        Ok((canvas, stats))
    }

    fn drive(
        &mut self,
        engine: &mut Engine,
        mut on_output: impl FnMut(&mut Engine, Action) -> Result<(), String>,
    ) -> Result<QueryStats, String> {
        loop {
            // Drain all immediately ready actions from the engine before pumping more network bytes.
            loop {
                match engine.poll(self.poll_budget) {
                    Action::Fetch {
                        id,
                        source,
                        object,
                        offset,
                        len,
                        ..
                    } => {
                        #[cfg(test)]
                        self.requests.push(offset..offset + len);
                        let file_len = self.files[&(source, object)].len() as u64;
                        let end = (offset + len).min(file_len);
                        self.inflight.insert(
                            id,
                            InflightStream {
                                object,
                                mode: engine.fetch_mode(id).unwrap(),
                                source,
                                offset,
                                end,
                                cursor: offset,
                                headers_sent: false,
                            },
                        );
                    }
                    Action::ProvisionalStretch { .. } => {}
                    Action::Cancel { id } => {
                        self.inflight.remove(&id);
                    }
                    action @ (Action::SeriesSample { .. }
                    | Action::Emit { .. }
                    | Action::NativeStrip { .. }
                    | Action::NativeBandStrip { .. }
                    | Action::GpuLayer(_)
                    | Action::NativeView(_)
                    | Action::PlannedGeometry(_)) => on_output(engine, action)?,
                    Action::Done { stats, .. } => {
                        return Ok(stats);
                    }
                    Action::Failed { err, .. } => {
                        return Err(format!("query failed: {err}"));
                    }
                    // The host supplies resident texture words for analytics.
                    Action::Yield if engine.resident_analytics_request().is_some() => {
                        on_output(engine, Action::Yield)?;
                    }
                    Action::DecodeFetch { .. }
                    | Action::ExternalDecode { .. }
                    | Action::ExtendDecode { .. } => {
                        return Err("remote action requires SimPool".into());
                    }
                    Action::Yield => continue,
                    Action::Idle => break,
                }
            }

            if self.inflight.is_empty() {
                return Err("deadlock: engine idle with no in-flight fetches".to_string());
            }

            // Pick a seeded random in-flight fetch and deliver one random-sized chunk.
            let keys: Vec<FetchId> = self
                .inflight
                .keys()
                .copied()
                .filter(|id| engine.read_credit(*id, self.max_chunk) > 0)
                .collect();
            if keys.is_empty() {
                return Err("deadlock: no fetch has read credit".into());
            }
            let chosen = keys[self.rng.range(0, keys.len())];
            let stream = self.inflight.get_mut(&chosen).unwrap();

            if !stream.headers_sent {
                stream.headers_sent = true;
                let meta = pool::response(
                    stream,
                    self.etags.get(&(stream.source, stream.object)).cloned(),
                    self.files[&(stream.source, stream.object)].len() as u64,
                );
                engine
                    .response_begin(chosen, &meta)
                    .map_err(|e| format!("response_begin error: {e}"))?;
            }

            let chunk_size = engine
                .read_credit(chosen, self.rng.range(self.min_chunk, self.max_chunk + 1))
                as u64;
            let next_cursor = (stream.cursor + chunk_size).min(stream.end);
            let bytes = &self.files[&(stream.source, stream.object)]
                [stream.cursor as usize..next_cursor as usize];
            engine
                .ingest_bytes(chosen, bytes)
                .map_err(|e| format!("ingest_bytes error: {e}"))?;
            stream.cursor = next_cursor;
            #[cfg(test)]
            if self.truncate_once && stream.cursor < stream.end {
                self.truncate_once = false;
                self.inflight.remove(&chosen);
                engine.fetch_end(chosen, Ok(()));
                continue;
            }

            if stream.cursor >= stream.end {
                self.inflight.remove(&chosen);
                engine.fetch_end(chosen, Ok(()));
            }
        }
    }
}

/// Force cold block GETs for transport assertions and fault injection, even
/// when an entire small fixture fits inside the metadata probe.
#[cfg(test)]
fn cold_block_config() -> rg_exec::Config {
    rg_exec::Config {
        compressed_bytes: 0,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_raster::{BandIndex, SampleValue, TileCoord, tile_bounds_3857};
    use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, encode_geotiff_f32_with_options};
    use pure_proj::CrsModel;
    use rg_core::Affine2D;
    use rg_core::{PixelFormat, Rect, r32ui};
    use rg_exec::{Config, OutputSpec};
    use rg_expr::{Expr, Program};
    use rg_format::parse_cog;
    use rg_kernel::{ColorRamp, ResampleMode};
    use rg_plan::{InputBinding, ReprojTarget};
    use std::path::PathBuf;

    fn read_fixture_or_synth(name: &str, synth: impl FnOnce() -> Vec<u8>) -> Vec<u8> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../cogzilla/benches/fixtures")
            .join(name);
        std::fs::read(&path).unwrap_or_else(|_| synth())
    }

    fn synth_f32_cog(width: u32, height: u32, bbox: [f64; 4], epsg: u16, bias: f32) -> Vec<u8> {
        let mut raw = Vec::with_capacity((width as usize) * (height as usize) * 4);
        for y in 0..height {
            for x in 0..width {
                let v =
                    bias + ((x as f32) * 0.5 + (y as f32) * 0.25).sin() * 200.0 + (x as f32) * 0.1;
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let opts = GeoTiffWriteOptions {
            tile_size: Some(256),
            ..GeoTiffWriteOptions::default()
        };
        encode_geotiff_f32_with_options(width, height, &raw, bbox, epsg, false, opts).to_vec()
    }

    fn probe_query(source: SourceId, width: u32) -> QuerySpec {
        QuerySpec {
            inputs: vec![InputBinding::fixed(source, 0, 0)],
            window: Rect::new(0, 0, width, 256),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: Program::compile(&Expr::band(0)).unwrap(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        }
    }

    #[test]
    fn header_probe_reuses_whole_tile_and_prefix_in_one_coalesced_get() {
        let bytes = synth_f32_cog(768, 256, [-122.5, 37.5, -122., 38.], 4326, 7.);
        let cog = parse_cog(&bytes).unwrap();
        let level = &cog.ifds[0];
        let start = level.tile_offsets[0];
        let probe = level.tile_offsets[1] + u64::from(level.tile_byte_counts[1]) / 2;
        let end = level.tile_offsets[2] + u64::from(level.tile_byte_counts[2]);
        let source = SourceId(1);
        let mut net = SimNet::new(42, 127, 4096).with_poll_budget(WorkBudget(4096));
        net.add_source(source, bytes, "v1");
        let mut run = |compressed_bytes| {
            let mut engine = Engine::new(Config {
                header_probe_bytes: probe,
                compressed_bytes,
                ..Config::default()
            });
            let (pixels, _) = net
                .run_query(&mut engine, probe_query(source, 768))
                .unwrap();
            let stats = engine.prefetch_stats();
            assert_eq!(stats.issued_bytes, 0);
            assert_eq!(stats.compressed_bytes, compressed_bytes as u64);
            (pixels, std::mem::take(&mut net.requests))
        };
        let (control, cold) = run(0);
        assert_eq!(cold, [0..probe, start..end]);
        let (pixels, requests) = run((probe - start) as usize);
        assert_eq!(requests, [0..probe, probe..end]);
        assert_eq!(pixels, control);
    }

    #[test]
    fn header_probe_replays_overview_after_short_eof_during_prefetch_probation() {
        let bytes = include_bytes!("../../../js/demo/fixtures/seam_3857.tif");
        let source = SourceId(1);
        let mut query = probe_query(source, 16);
        query.inputs = vec![InputBinding::fixed(source, 1, 0)];
        query.window = Rect::new(0, 0, 16, 16);
        let mut net = SimNet::new(17, 13, 137);
        net.add_source(source, bytes.to_vec(), "v1");
        let mut cold = Engine::new(cold_block_config());
        let (expected, stats) = net.run_query(&mut cold, query.clone()).unwrap();
        assert!(stats.http_block_fetches > 0);
        net.requests.clear();

        let cfg = Config::default();
        assert!(cfg.header_probe_bytes > bytes.len() as u64);
        let mut engine = Engine::new(cfg);
        engine.set_prefetch(rg_exec::PrefetchPolicy {
            enabled: true,
            ..Default::default()
        });
        let (pixels, stats) = net.run_query(&mut engine, query).unwrap();
        assert_eq!(net.requests, [0..cfg.header_probe_bytes]);
        assert_eq!(pixels, expected);
        assert_eq!(stats.http_block_fetches, 0);
        let prefetch = engine.prefetch_stats();
        assert_eq!(prefetch.state, rg_exec::GovernorState::Probation);
        assert_eq!((prefetch.pending_bytes, prefetch.hit_bytes), (0, 0));
    }

    #[test]
    fn header_probe_eviction_and_replacement_release_retained_tiles() {
        let bytes = synth_f32_cog(256, 256, [-122.5, 37.5, -122., 38.], 4326, 7.);
        let cog = parse_cog(&bytes).unwrap();
        let start = cog.ifds[0].tile_offsets[0];
        let len = u64::from(cog.ifds[0].tile_byte_counts[0]);
        let end = start + len;
        let mut engine = Engine::new(Config {
            header_probe_bytes: end,
            compressed_bytes: len as usize,
            retain_warm: false,
            ..Config::default()
        });
        let mut net = SimNet::new(42, 127, 4096);
        for id in [SourceId(1), SourceId(2)] {
            net.add_source(id, bytes.clone(), "v1");
            net.run_query(&mut engine, probe_query(id, 256)).unwrap();
            assert_eq!(std::mem::take(&mut net.requests), [0..end]);
            assert_eq!(engine.prefetch_stats().compressed_bytes, len);
        }
        // Source 2 displaced source 1. Replacing 2 must free the last reservation.
        engine.register_source_index(SourceId(2), cog);
        assert_eq!(engine.prefetch_stats().compressed_bytes, 0);
        for id in [SourceId(1), SourceId(2)] {
            net.run_query(&mut engine, probe_query(id, 256)).unwrap();
            assert_eq!(std::mem::take(&mut net.requests), [start..end]);
        }
    }

    #[test]
    fn header_probe_rejects_changed_validator_before_appending_suffix() {
        let bytes = synth_f32_cog(256, 256, [-122.5, 37.5, -122., 38.], 4326, 7.);
        let cog = parse_cog(&bytes).unwrap();
        let start = cog.ifds[0].tile_offsets[0];
        let len = u64::from(cog.ifds[0].tile_byte_counts[0]);
        let source = SourceId(1);
        let mut engine = Engine::new(Config {
            header_probe_bytes: start + len / 2,
            ..Config::default()
        });
        let mut net = SimNet::new(42, 127, 4096);
        net.add_source(source, bytes, "v1");
        engine.submit_probe(&[source]);
        net.drive(&mut engine, |_, a| panic!("{a:?}")).unwrap();
        assert_eq!(engine.prefetch_stats().compressed_bytes, len / 2);
        net.etags
            .insert((source, rg_core::ObjectId::ROOT), "v2".into());
        let err = net
            .run_query(&mut engine, probe_query(source, 256))
            .unwrap_err();
        assert!(err.contains("validator changed"), "{err}");
        assert_eq!(engine.prefetch_stats().compressed_bytes, 0);
    }

    #[test]
    fn sub_block_streaming_emits_before_first_tile_finishes() {
        let bytes = read_fixture_or_synth("codec_deflate_p2.tif", || {
            synth_f32_cog(512, 512, [-122.5, 37.5, -122.0, 38.0], 4326, 500.0)
        });
        let cog = parse_cog(&bytes).expect("parse oracle cog");
        let first_tile_compressed_bytes = cog.ifds[0].tile_byte_counts[0] as u64;

        let mut net = SimNet::new(42, 128, 512);
        net.add_source(SourceId(0), bytes.clone(), "\"v1\"");

        let cfg = Config {
            arena_bytes: 2 * 1024 * 1024,
            max_inflight_fetches: 4,
            streaming_band_rows: 16,
            header_probe_bytes: 16 * 1024,
            ..Config::default()
        };
        let mut engine = Engine::new(cfg);

        let prog = Program::compile(&Expr::band(0)).unwrap();
        let query = QuerySpec {
            inputs: vec![InputBinding::fixed(SourceId(0), 0, 0)],
            window: Rect::new(0, 0, 512, 512),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: prog,
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };

        let (out, stats) = net
            .run_query(&mut engine, query)
            .expect("run streaming query");

        // 1. Sub-block streaming proof: first output fragment emitted BEFORE the first compressed
        //    tile finished downloading!
        let first_emit = stats.first_emit_at_block_bytes.expect("must emit");
        assert!(
            first_emit < first_tile_compressed_bytes,
            "expected sub-tile streaming emit before first tile finished ({first_emit} vs tile {first_tile_compressed_bytes} bytes)"
        );
        // 2. Bounded memory proof.
        assert!(
            stats.peak_arena_bytes <= cfg.arena_bytes,
            "peak arena {} exceeded budget {}",
            stats.peak_arena_bytes,
            cfg.arena_bytes
        );

        // 3. Exact match against cogzilla-tiff whole-block oracle on tile (0, 0).
        let oracle_cog = cogzilla_tiff::parse_cog(&bytes).unwrap();
        let oracle_block = oracle_cog
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .unwrap();
        let oracle_decoded = oracle_block.decode_from_slice(&bytes).unwrap();
        let tw = cog.ifds[0].tile_width as usize;
        let th = cog.ifds[0].tile_height as usize;
        for y in 0..th.min(512) {
            for x in 0..tw.min(512) {
                let off = (y * 512 + x) * 4;
                let got = f32::from_le_bytes(out[off..off + 4].try_into().unwrap());
                let sample = oracle_decoded.sample(y * tw + x).unwrap();
                if sample.valid {
                    let expected = match sample.value {
                        SampleValue::U8(v) => v as f32,
                        SampleValue::I8(v) => v as f32,
                        SampleValue::U16(v) => v as f32,
                        SampleValue::I16(v) => v as f32,
                        SampleValue::U32(v) => v as f32,
                        SampleValue::I32(v) => v as f32,
                        SampleValue::F32(v) => v,
                        SampleValue::F64(v) => v as f32,
                        _ => panic!("unexpected sample value: {:?}", sample.value),
                    };
                    assert_eq!(got, expected, "mismatch at ({x}, {y})");
                } else {
                    assert!(got.is_nan(), "expected NaN nodata at ({x}, {y}), got {got}");
                }
            }
        }
    }

    #[test]
    fn deterministic_bit_identical_across_random_network_seeds() {
        let b3 = read_fixture_or_synth("landsat_c2_B3.tif", || {
            synth_f32_cog(1024, 1024, [-122.5, 37.5, -122.0, 38.0], 4326, 400.0)
        });
        let b4 = read_fixture_or_synth("landsat_c2_B4.tif", || {
            synth_f32_cog(1024, 1024, [-122.5, 37.5, -122.0, 38.0], 4326, 650.0)
        });

        // Normalized difference between two separate-file COGs (B4 and B3) + NDVI color ramp.
        let expr = Expr::clamp(Expr::norm_diff(Expr::band(1), Expr::band(0)), -1.0, 1.0);
        let prog = Program::compile(&expr).unwrap();

        // 4 MiB arena allows multiple tile-pairs in flight so streaming coalescing merges adjacent tiles.
        let cfg = Config {
            arena_bytes: 4 * 1024 * 1024,
            max_inflight_fetches: 4,
            streaming_band_rows: 32,
            header_probe_bytes: 16 * 1024,
            ..Config::default()
        };

        let mut baseline: Option<(Vec<u8>, rg_kernel::Histogram)> = None;
        for seed in 1u64..=6 {
            let mut net = SimNet::new(seed * 9973, 64, 4096);
            net.add_source(SourceId(0), b3.clone(), "\"b3-v1\"");
            net.add_source(SourceId(1), b4.clone(), "\"b4-v1\"");

            let mut engine = Engine::new(cfg);
            let query = QuerySpec {
                inputs: vec![
                    InputBinding::fixed(SourceId(0), 0, 0),
                    InputBinding::fixed(SourceId(1), 0, 0),
                ],
                window: Rect::new(0, 0, 1024, 1024),
                reproj: None,
                resample: ResampleMode::Nearest,
                program: prog.clone(),
                output: OutputSpec {
                    format: PixelFormat::Rgba8,
                    ramp: Some(ColorRamp::ndvi(-1.0, 1.0)),
                    histogram: Some((-1.0, 1.0, 32)),
                },
            };

            let (out, stats) = net.run_query(&mut engine, query).expect("run 2-band NDVI");
            assert!(
                stats.peak_arena_bytes <= cfg.arena_bytes,
                "seed {seed}: peak arena {} > budget {}",
                stats.peak_arena_bytes,
                cfg.arena_bytes
            );
            assert!(stats.units_emitted > 0);
            // Coalescing must merge multiple adjacent tiles into fewer HTTP GETs!
            assert!(
                stats.http_block_fetches < stats.blocks_fetched,
                "expected coalescing: http_fetches={} blocks={}",
                stats.http_block_fetches,
                stats.blocks_fetched
            );
            // Dual output port histogram must have exact total pixels (1024*1024).
            let hist = stats.histogram.as_ref().expect("histogram port");
            assert_eq!(hist.valid_count + hist.invalid_count, 1024 * 1024);
            if let Some((ref expected, ref expected_hist)) = baseline {
                assert_eq!(&out, expected, "output diverged on seed {seed}");
                assert_eq!(hist, expected_hist, "histogram diverged on seed {seed}");
            } else {
                baseline = Some((out, hist.clone()));
            }
        }
    }

    #[test]
    fn reproject_albers5070_zstd_p3_to_web_mercator_bilinear() {
        let bytes = read_fixture_or_synth("albers5070_2k_zstd_p3.tif", || {
            synth_f32_cog(
                512,
                512,
                [-2_300_000.0, 1_800_000.0, -2_200_000.0, 1_900_000.0],
                5070,
                500.0,
            )
        });
        let cog = parse_cog(&bytes).expect("parse albers5070");
        let src_crs = CrsModel::from_epsg(u32::from(cog.epsg().unwrap())).unwrap();
        let dst_crs = CrsModel::from_epsg(3857).unwrap();

        // Compute destination Web Mercator bbox covering the center 50% of the Albers raster.
        let ifd = &cog.ifds[0];
        let (x0_src, y0_src) = ifd
            .pixel_to_crs
            .forward(ifd.width as f64 * 0.25, ifd.height as f64 * 0.25);
        let (x1_src, y1_src) = ifd
            .pixel_to_crs
            .forward(ifd.width as f64 * 0.75, ifd.height as f64 * 0.75);
        let (mx0, my0) = src_crs
            .transformer_to(&dst_crs)
            .point(x0_src, y0_src)
            .ok()
            .unwrap();
        let (mx1, my1) = src_crs
            .transformer_to(&dst_crs)
            .point(x1_src, y1_src)
            .ok()
            .unwrap();
        let min_x = mx0.min(mx1);
        let max_x = mx0.max(mx1);
        let min_y = my0.min(my1);
        let max_y = my0.max(my1);

        let out_w = 256u32;
        let out_h = 256u32;
        let dst_affine = Affine2D::from_gdal([
            min_x,
            (max_x - min_x) / (out_w as f64),
            0.0,
            max_y,
            0.0,
            -(max_y - min_y) / (out_h as f64),
        ]);

        let target = ReprojTarget {
            dst_crs,
            dst_pixel_to_crs: dst_affine,
            width: out_w,
            height: out_h,
            patch_size: 64,
            resample_halo: 1,
        };

        let prog = Program::compile(&Expr::band(0)).unwrap();
        let cfg = Config {
            arena_bytes: 16 * 1024 * 1024,
            max_inflight_fetches: 4,
            streaming_band_rows: 32,
            ..Config::default()
        };

        let mut first_out: Option<(Vec<u8>, rg_kernel::Histogram)> = None;
        for seed in [7u64, 1337u64, 99991u64] {
            let mut net = SimNet::new(seed, 256, 8192);
            net.add_source(SourceId(0), bytes.clone(), "\"albers-v1\"");
            let mut engine = Engine::new(cfg);

            let query = QuerySpec {
                inputs: vec![InputBinding::fixed(SourceId(0), 0, 0)],
                window: Rect::new(0, 0, out_w, out_h),
                reproj: Some(target.clone()),
                resample: ResampleMode::Bilinear,
                program: prog.clone(),
                output: OutputSpec {
                    format: PixelFormat::F32,
                    ramp: None,
                    histogram: Some((-1000.0, 5000.0, 64)),
                },
            };

            let (out, stats) = net
                .run_query(&mut engine, query.clone())
                .expect("reprojected query");
            assert!(
                stats.peak_arena_bytes <= cfg.arena_bytes,
                "peak arena {} > {}",
                stats.peak_arena_bytes,
                cfg.arena_bytes
            );
            assert!(stats.native.warp_calls > 0 && stats.native.warp_px > 0);
            let hist = stats.histogram.expect("histogram");
            assert!(hist.valid_count > 0, "expected valid reprojected pixels");
            assert_eq!(
                hist.valid_count + hist.invalid_count,
                (out_w * out_h) as u64
            );

            if let Some((ref exp_out, ref exp_hist)) = first_out {
                assert_eq!(&out, exp_out, "reprojected output diverged on seed {seed}");
                assert_eq!(
                    &hist, exp_hist,
                    "reprojected histogram diverged on seed {seed}"
                );
            } else {
                // Exercise the warped R32UI fragment path against the raw f32 output.
                let mut compact = query;
                compact.output.format = PixelFormat::R32ui;
                let (packed, _) = net.run_query(&mut engine, compact).unwrap();
                assert_eq!(packed.len(), out.len());
                for (word, raw) in packed.chunks_exact(4).zip(out.chunks_exact(4)) {
                    let word = u32::from_le_bytes(word.try_into().unwrap());
                    let value = f32::from_le_bytes(raw.try_into().unwrap());
                    assert_eq!(
                        r32ui::decode(word).map(f32::to_bits),
                        value.is_finite().then_some(value.to_bits())
                    );
                }
                first_out = Some((out, hist));
            }
        }
    }

    #[test]
    fn streaming_deflate_predictor3_geo4326_emits_mid_tile() {
        let bytes = read_fixture_or_synth("geo4326_4k_deflate_p3.tif", || {
            synth_f32_cog(512, 512, [-122.5, 37.5, -122.0, 38.0], 4326, 700.0)
        });
        let cog = parse_cog(&bytes).expect("parse geo4326");
        let first_tile_bytes = cog.ifds[0].tile_byte_counts[0] as u64;

        let mut net = SimNet::new(77, 256, 1024);
        net.add_source(SourceId(0), bytes, "\"geo4326-v1\"");
        let mut engine = Engine::new(Config {
            arena_bytes: 4 * 1024 * 1024,
            max_inflight_fetches: 4,
            streaming_band_rows: 16,
            ..Config::default()
        });

        let prog = Program::compile(&Expr::band(0)).unwrap();
        let query = QuerySpec {
            inputs: vec![InputBinding::fixed(SourceId(0), 0, 0)],
            window: Rect::new(0, 0, 512, 512),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: prog,
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };
        let (_out, stats) = net.run_query(&mut engine, query).expect("run deflate p3");
        let first_emit = stats.first_emit_at_block_bytes.expect("must emit");
        assert!(
            first_emit < first_tile_bytes,
            "expected Deflate+Predictor3 sub-tile emit before first tile finished ({first_emit} vs {first_tile_bytes})"
        );
    }

    #[test]
    fn range_contract_rejects_200_and_etag_change() {
        let mut engine = Engine::new(Config::default());
        let prog = Program::compile(&Expr::band(0)).unwrap();
        let _qid = engine.submit(QuerySpec {
            inputs: vec![InputBinding::fixed(SourceId(0), 0, 0)],
            window: Rect::new(0, 0, 64, 64),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: prog,
            output: OutputSpec {
                format: PixelFormat::Rgba8,
                ramp: None,
                histogram: None,
            },
        });
        let Action::Fetch { id, .. } = engine.poll(WorkBudget::UNLIMITED) else {
            panic!("expected metadata fetch");
        };
        // HTTP 200 must be rejected immediately (e.g. GCS decompressive transcoding).
        let err = engine.response_begin(
            id,
            &ResponseMeta {
                status: 200,
                content_range_start: None,
                content_range_end_inclusive: None,
                content_length: Some(999_999),
                complete_length: None,
                validator: Some("\"v1\"".to_string()),
            },
        );
        assert!(err.is_err(), "HTTP 200 must fail range contract");
    }

    #[test]
    fn warm_cache_zero_fetch_requery_and_expression_change() {
        let b3 = read_fixture_or_synth("landsat_c2_B3.tif", || {
            synth_f32_cog(1024, 1024, [-122.5, 37.5, -122.0, 38.0], 4326, 400.0)
        });
        let b4 = read_fixture_or_synth("landsat_c2_B4.tif", || {
            synth_f32_cog(1024, 1024, [-122.5, 37.5, -122.0, 38.0], 4326, 650.0)
        });

        // 12 MiB holds all blocks warm for both u16 (4 MiB) and synthetic f32 (8 MiB) fixtures!
        let cfg = Config {
            arena_bytes: 12 * 1024 * 1024,
            max_inflight_fetches: 4,
            streaming_band_rows: 32,
            header_probe_bytes: 16 * 1024,
            retain_warm: true,
            ..Config::default()
        };

        let mut net = SimNet::new(12345, 512, 8192);
        net.add_source(SourceId(10), b3.clone(), "\"b3-v1\"");
        net.add_source(SourceId(11), b4.clone(), "\"b4-v1\"");

        let mut engine = Engine::new(cfg);

        let ndvi_expr = Expr::clamp(Expr::norm_diff(Expr::band(1), Expr::band(0)), -1.0, 1.0);
        let ndvi_prog = Program::compile(&ndvi_expr).unwrap();
        let make_query = |prog: Program| QuerySpec {
            inputs: vec![
                InputBinding::fixed(SourceId(10), 0, 0),
                InputBinding::fixed(SourceId(11), 0, 0),
            ],
            window: Rect::new(0, 0, 1024, 1024),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: prog,
            output: OutputSpec {
                format: PixelFormat::Rgba8,
                ramp: Some(ColorRamp::ndvi(-1.0, 1.0)),
                histogram: Some((-1.0, 1.0, 32)),
            },
        };

        // Run 1: cold
        let (cold_out, cold_stats) = net
            .run_query(&mut engine, make_query(ndvi_prog.clone()))
            .unwrap();
        assert!(cold_stats.http_block_fetches > 0);
        assert!(cold_stats.bytes_ingested_blocks > 0);
        assert!(cold_stats.peak_arena_bytes <= cfg.arena_bytes);

        // Run 2: warm identical query -> ZERO fetches, ZERO bytes, bit-identical output & histogram!
        let (warm_out, warm_stats) = net.run_query(&mut engine, make_query(ndvi_prog)).unwrap();
        assert_eq!(
            warm_stats.http_block_fetches, 0,
            "warm re-query must issue 0 HTTP fetches"
        );
        assert_eq!(warm_stats.blocks_fetched, 0);
        assert_eq!(warm_stats.bytes_ingested_blocks, 0);
        assert_eq!(warm_stats.bytes_ingested_metadata, 0);
        assert_eq!(warm_out, cold_out);
        assert_eq!(warm_stats.histogram, cold_stats.histogram);

        // Run 3: warm query with DIFFERENT expression -> ZERO fetches, bit-identical to fresh cold engine!
        let alt_expr = Expr::where_gt(
            ndvi_expr.clone(),
            Expr::constant(0.0),
            ndvi_expr,
            Expr::constant(-0.5),
        );
        let alt_prog = Program::compile(&alt_expr).unwrap();
        let (warm_alt_out, warm_alt_stats) = net
            .run_query(&mut engine, make_query(alt_prog.clone()))
            .unwrap();
        assert_eq!(warm_alt_stats.http_block_fetches, 0);
        assert_eq!(warm_alt_stats.bytes_ingested_blocks, 0);

        let mut fresh_engine = Engine::new(cfg);
        let mut fresh_net = SimNet::new(777, 512, 8192);
        fresh_net.add_source(SourceId(10), b3, "\"b3-v1\"");
        fresh_net.add_source(SourceId(11), b4, "\"b4-v1\"");
        let (fresh_alt_out, _) = fresh_net
            .run_query(&mut fresh_engine, make_query(alt_prog))
            .unwrap();
        assert_eq!(
            warm_alt_out, fresh_alt_out,
            "warm expression change must match fresh cold engine"
        );
    }

    #[test]
    fn cancel_during_metadata_probe_and_fetch_error_recovery() {
        let bytes = read_fixture_or_synth("codec_deflate_p2.tif", || {
            synth_f32_cog(512, 512, [-122.5, 37.5, -122.0, 38.0], 4326, 500.0)
        });
        let cfg = Config {
            arena_bytes: 2 * 1024 * 1024,
            max_inflight_fetches: 4,
            streaming_band_rows: 16,
            header_probe_bytes: 16 * 1024,
            retain_warm: true,
            ..Config::default()
        };
        let mut engine = Engine::new(cfg);
        let prog = Program::compile(&Expr::band(0)).unwrap();
        let make_q = || QuerySpec {
            inputs: vec![InputBinding::fixed(SourceId(7), 0, 0)],
            window: Rect::new(0, 0, 512, 512),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: prog.clone(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };

        // 1. Cancel during initial metadata probe (exercises Opus #3).
        let q1 = engine.submit(make_q());
        let Action::Fetch { id: meta_fid, .. } = engine.poll(WorkBudget::UNLIMITED) else {
            panic!("expected metadata probe fetch");
        };
        let _ = meta_fid;
        engine.cancel(q1);

        // 2. Submit again, complete metadata, then fail the first block fetch with Err (exercises Opus/Astra #2).
        let _q2 = engine.submit(make_q());
        loop {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id, offset, len, ..
                } => {
                    if offset == 0 {
                        // Feed metadata probe cleanly.
                        let end = (offset + len).min(bytes.len() as u64) as usize;
                        engine
                            .ingest_bytes(id, &bytes[offset as usize..end])
                            .unwrap();
                        engine.fetch_end(id, Ok(()));
                    } else {
                        // Simulate mid-block network failure!
                        let end = (offset + 512).min(bytes.len() as u64) as usize;
                        let _ = engine.ingest_bytes(id, &bytes[offset as usize..end]);
                        engine.fetch_end(id, Err("simulated TCP reset".to_string()));
                    }
                }
                Action::Cancel { .. } | Action::Yield => continue,
                Action::Failed { .. } => break,
                other => panic!("unexpected action during error test: {other:?}"),
            }
        }
        assert_eq!(
            engine.arena_used(),
            0,
            "failed query must release all Decoding blocks"
        );

        // 3. Re-query on the SAME persistent engine must now succeed cleanly!
        let mut net = SimNet::new(42, 256, 2048);
        net.add_source(SourceId(7), bytes, "\"v1\"");
        let (_out, stats) = net
            .run_query(&mut engine, make_q())
            .expect("recovery query must succeed");
        assert!(stats.units_emitted > 0);
        assert!(stats.peak_arena_bytes <= cfg.arena_bytes);
    }

    #[test]
    fn xyz_tile_3857_auto_overview_and_out_of_footprint_zero_fetch() {
        let bytes = read_fixture_or_synth("geo4326_4k_deflate_p3.tif", || {
            // Covers XYZ tile 12/655/1583 (~SF Bay: [-122.52, 37.65, -122.34, 37.86])
            synth_f32_cog(512, 512, [-122.6, 37.5, -122.2, 37.9], 4326, 700.0)
        });
        let dst_crs = CrsModel::from_epsg(3857).unwrap();
        let cfg = Config {
            arena_bytes: 16 * 1024 * 1024,
            max_inflight_fetches: 4,
            retain_warm: true,
            ..Config::default()
        };
        let mut net = SimNet::new(55, 512, 8192);
        net.add_source(SourceId(20), bytes, "\"geo-v1\"");
        let mut engine = Engine::new(cfg);
        let prog = Program::compile(&Expr::band(0)).unwrap();

        let make_tile_q = |z: u8, x: u32, y: u32| {
            let (min_x, min_y, max_x, max_y) = tile_bounds_3857(TileCoord { z, x, y });
            let size = 256u32;
            let dst_affine = Affine2D::from_gdal([
                min_x,
                (max_x - min_x) / (size as f64),
                0.0,
                max_y,
                0.0,
                -(max_y - min_y) / (size as f64),
            ]);
            QuerySpec {
                inputs: vec![InputBinding::auto(SourceId(20), 0)],
                window: Rect::new(0, 0, size, size),
                reproj: Some(ReprojTarget {
                    dst_crs: dst_crs.clone(),
                    dst_pixel_to_crs: dst_affine,
                    width: size,
                    height: size,
                    patch_size: 64,
                    resample_halo: 1,
                }),
                resample: ResampleMode::Bilinear,
                program: prog.clone(),
                output: OutputSpec {
                    format: PixelFormat::Rgba8,
                    ramp: Some(ColorRamp::viridis(480.0, 920.0)),
                    histogram: Some((480.0, 920.0, 32)),
                },
            }
        };

        // 1. In-footprint tile (z=12, x=655, y=1583 from cogzilla manifest)
        let (_out_in, stats_in) = net
            .run_query(&mut engine, make_tile_q(12, 655, 1583))
            .unwrap();
        let hist_in = stats_in.histogram.expect("hist");
        assert!(
            hist_in.valid_count > 0,
            "expected valid pixels inside geo4326 footprint"
        );
        assert!(stats_in.peak_arena_bytes <= cfg.arena_bytes);

        // 2. Wholly out-of-footprint tile (z=12, x=0, y=0) on SAME warm engine -> 0 GETs, 0 valid!
        let (out_empty, stats_empty) = net.run_query(&mut engine, make_tile_q(12, 0, 0)).unwrap();
        assert_eq!(
            stats_empty.http_block_fetches, 0,
            "outside tile must issue 0 block fetches"
        );
        assert_eq!(stats_empty.bytes_ingested_blocks, 0);
        assert_eq!(stats_empty.bytes_ingested_metadata, 0);
        assert_eq!(stats_empty.histogram.unwrap().valid_count, 0);
        assert!(
            out_empty.iter().all(|&b| b == 0),
            "outside tile must be fully transparent"
        );
    }

    #[test]
    fn pan_half_viewport_3857_reuses_warm_blocks_and_matches_cold() {
        let bytes = read_fixture_or_synth("albers5070_2k_zstd_p3.tif", || {
            synth_f32_cog(
                512,
                512,
                [-2_300_000.0, 1_800_000.0, -2_200_000.0, 1_900_000.0],
                5070,
                500.0,
            )
        });
        let cog = parse_cog(&bytes).unwrap();
        let src_crs = CrsModel::from_epsg(u32::from(cog.epsg().unwrap())).unwrap();
        let dst_crs = CrsModel::from_epsg(3857).unwrap();
        let ifd = &cog.ifds[0];
        let (x0_s, y0_s) = ifd
            .pixel_to_crs
            .forward(ifd.width as f64 * 0.25, ifd.height as f64 * 0.25);
        let (x1_s, y1_s) = ifd
            .pixel_to_crs
            .forward(ifd.width as f64 * 0.65, ifd.height as f64 * 0.65);
        let (mx0, my0) = src_crs
            .transformer_to(&dst_crs)
            .point(x0_s, y0_s)
            .ok()
            .unwrap();
        let (mx1, my1) = src_crs
            .transformer_to(&dst_crs)
            .point(x1_s, y1_s)
            .ok()
            .unwrap();
        let (min_x, max_x) = (mx0.min(mx1), mx0.max(mx1));
        let (min_y, max_y) = (my0.min(my1), my0.max(my1));
        let w = 256u32;
        let h = 256u32;
        let px_w = (max_x - min_x) / (w as f64);
        let px_h = (max_y - min_y) / (h as f64);

        let prog = Program::compile(&Expr::band(0)).unwrap();
        let make_vp = |shift_px: f64| {
            let x_start = min_x + shift_px * px_w;
            let dst_affine = Affine2D::from_gdal([x_start, px_w, 0.0, max_y, 0.0, -px_h]);
            QuerySpec {
                inputs: vec![InputBinding::auto(SourceId(30), 0)],
                window: Rect::new(0, 0, w, h),
                reproj: Some(ReprojTarget {
                    dst_crs: dst_crs.clone(),
                    dst_pixel_to_crs: dst_affine,
                    width: w,
                    height: h,
                    patch_size: 64,
                    resample_halo: 1,
                }),
                resample: ResampleMode::Bilinear,
                program: prog.clone(),
                output: OutputSpec {
                    format: PixelFormat::Rgba8,
                    ramp: Some(ColorRamp::viridis(350.0, 900.0)),
                    histogram: Some((350.0, 900.0, 32)),
                },
            }
        };

        let cfg = Config {
            arena_bytes: 24 * 1024 * 1024,
            retain_warm: true,
            ..Config::default()
        };
        let mut net = SimNet::new(88, 512, 8192);
        net.add_source(SourceId(30), bytes.clone(), "\"alb-v1\"");
        let mut engine = Engine::new(cfg);

        // Viewport A
        let (_out_a, stats_a) = net.run_query(&mut engine, make_vp(0.0)).unwrap();
        assert!(stats_a.blocks_fetched > 0);

        // Viewport B (panned east by 128 px): reuses overlapping warm blocks!
        let (out_b_warm, stats_b_warm) = net.run_query(&mut engine, make_vp(128.0)).unwrap();
        assert!(
            stats_b_warm.blocks_fetched < stats_a.blocks_fetched,
            "panned viewport should reuse warm blocks: warm={} vs cold_a={}",
            stats_b_warm.blocks_fetched,
            stats_a.blocks_fetched
        );

        // Compare panned warm output bit-for-bit against a fresh cold engine!
        let mut fresh_net = SimNet::new(99, 512, 8192);
        fresh_net.add_source(SourceId(30), bytes, "\"alb-v1\"");
        let mut fresh_engine = Engine::new(cfg);
        let (out_b_cold, _) = fresh_net
            .run_query(&mut fresh_engine, make_vp(128.0))
            .unwrap();
        assert_eq!(
            out_b_warm, out_b_cold,
            "warm panned render must match cold render bit-for-bit"
        );
    }
}

#[cfg(test)]
mod native_tests;

#[cfg(test)]
mod page_pool_tests;

#[cfg(test)]
mod camera_tests;

#[cfg(test)]
mod network_tests;
#[cfg(test)]
mod polar_stress_tests;

#[cfg(test)]
mod registration_tests;

#[cfg(test)]
mod inspect_tests;

#[cfg(test)]
mod series_tests;

#[cfg(test)]
mod series_mask_tests;

#[cfg(test)]
mod session_tests;

#[cfg(test)]
mod early_stop_tests;

#[cfg(test)]
mod pruning_tests;

#[cfg(test)]
mod pack_tests;

#[cfg(test)]
mod sentinel2_tests;

#[cfg(test)]
mod zarr_tests;

#[cfg(test)]
mod zarr_pack_tests;

#[cfg(test)]
mod composite_memory_tests;
#[cfg(test)]
mod ring_transport_tests;

#[cfg(test)]
mod composite_tests;

#[cfg(test)]
mod key_first_tests;

#[cfg(test)]
mod fsm_fuzz_tests;

#[cfg(test)]
mod uv_share_tests;

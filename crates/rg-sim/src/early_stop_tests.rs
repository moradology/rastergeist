//! Row-horizon early stop: every output is compared with the source pixels themselves
//! (the values written into the TIFF), so a clipped tap, a poisoned cache entry or a
//! missing row shows up as a wrong pixel, never as a matching but wrong oracle.
use super::*;
use rg_core::{PixelFormat, Rect, TileCoord, r32ui};
use rg_exec::{Config, NativeQuerySpec, NativeTileSpec, OutputSpec};
use rg_expr::{Expr, Program};
use rg_format::{CogIndex, parse_cog};
use rg_kernel::ResampleMode;
use rg_plan::{Camera3857, InputBinding, NativeTileMode, Plan, ReprojTarget, UnitKind};
use rg_testkit::geotiff::*;
use rg_testkit::{Compression, Predictor};
use std::sync::Arc;

const SRC: SourceId = SourceId(0);

/// Sentinel-2-like uint16 reflectance: smooth field plus fine texture.
pub(super) fn pixel(x: u32, y: u32) -> u16 {
    let smooth = 1800.0 + 600.0 * ((x as f32) * 0.021).sin() * ((y as f32) * 0.017).cos();
    let h = x.wrapping_mul(0x9e37_79b1) ^ y.wrapping_mul(0x85eb_ca6b);
    smooth as u16 + ((h >> 27) as u16) + ((x + 3 * y) % 7) as u16
}

pub(super) fn cog_file(
    width: u32,
    height: u32,
    tile: u32,
    codec: Compression,
    predictor: Predictor,
) -> Vec<u8> {
    let spec = GeoTiffSpec {
        width,
        height,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: None,
        bbox: [0., 0., f64::from(width), f64::from(height)],
        epsg: 3857,
    };
    let options = GeoTiffWriteOptions {
        compression: codec,
        predictor: (codec != Compression::None).then_some(predictor),
        tile_size: Some(tile),
        ..Default::default()
    };
    write_geotiff_with_options(&spec, options, |buf| {
        for y in 0..height {
            for x in 0..width {
                buf.extend_from_slice(&pixel(x, y).to_le_bytes());
            }
        }
    })
    .to_vec()
}

/// Valid TIFF LZW (9-bit literals, CLEAR every 200 codes) of `bytes`.
fn lzw_literals(bytes: &[u8]) -> Vec<u8> {
    let mut codes = Vec::new();
    for chunk in bytes.chunks(200) {
        codes.push(256u16);
        codes.extend(chunk.iter().map(|&b| u16::from(b)));
    }
    codes.push(257);
    let mut out = vec![0; (codes.len() * 9).div_ceil(8)];
    for (i, code) in codes.into_iter().enumerate() {
        for bit in 0..9 {
            let pos = i * 9 + bit;
            out[pos / 8] |= (((code >> (8 - bit)) & 1) as u8) << (7 - pos % 8);
        }
    }
    out
}

/// Re-encode every tile of an uncompressed COG as LZW, optionally with horizontal
/// differencing, and return the patched file and index.
pub(super) fn lzw_cog(width: u32, height: u32, tile: u32, predictor: bool) -> (Vec<u8>, CogIndex) {
    let mut file = cog_file(width, height, tile, Compression::None, Predictor::None);
    let mut cog = parse_cog(&file).unwrap();
    let ifd = &mut Arc::make_mut(&mut cog.ifds)[0];
    let mut offsets = Vec::new();
    let mut counts = Vec::new();
    for (&off, &len) in ifd.tile_offsets.iter().zip(ifd.tile_byte_counts.iter()) {
        let mut raw = file[off as usize..off as usize + len as usize].to_vec();
        if predictor {
            for row in raw.chunks_exact_mut(tile as usize * 2) {
                for i in (1..tile as usize).rev() {
                    let cur = u16::from_le_bytes([row[2 * i], row[2 * i + 1]]);
                    let prev = u16::from_le_bytes([row[2 * i - 2], row[2 * i - 1]]);
                    row[2 * i..2 * i + 2].copy_from_slice(&cur.wrapping_sub(prev).to_le_bytes());
                }
            }
        }
        let lzw = lzw_literals(&raw);
        offsets.push(file.len() as u64);
        counts.push(lzw.len() as u32);
        file.extend(lzw);
    }
    ifd.tile_offsets = offsets.into();
    ifd.tile_byte_counts = counts.into();
    ifd.compression = rg_format::TiffCompression::Lzw;
    ifd.predictor = if predictor {
        rg_format::TiffPredictor::HorizontalInt
    } else {
        rg_format::TiffPredictor::None
    };
    (file, cog)
}

fn window_query(window: Rect) -> QuerySpec {
    QuerySpec {
        inputs: vec![InputBinding::fixed(SRC, 0, 0)],
        window,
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

/// The exact F32 canvas a window query must produce: the source pixels themselves.
fn expected(window: Rect) -> Vec<u8> {
    let mut out = Vec::new();
    for y in window.y0..window.y1 {
        for x in window.x0..window.x1 {
            out.extend_from_slice(&f32::from(pixel(x, y)).to_le_bytes());
        }
    }
    out
}

fn mismatched_rows(window: Rect, canvas: &[u8]) -> Vec<u32> {
    let want = expected(window);
    let row = window.width() as usize * 4;
    (0..window.height())
        .filter(|&y| canvas[y as usize * row..][..row] != want[y as usize * row..][..row])
        .map(|y| window.y0 + y)
        .collect()
}

fn engine_for(file: &[u8], cog: Option<CogIndex>, cfg: Config) -> (Engine, SimNet) {
    let mut engine = Engine::new(cfg);
    engine.register_source_index(SRC, cog.unwrap_or_else(|| parse_cog(file).unwrap()));
    let mut net = SimNet::new(7, 61, 1499);
    net.add_source(SRC, file.to_vec(), "\"v1\"");
    (engine, net)
}

fn run_window(engine: &mut Engine, net: &mut SimNet, window: Rect) -> QueryStats {
    let (canvas, stats) = net.run_query(engine, window_query(window)).unwrap();
    assert_eq!(
        mismatched_rows(window, &canvas),
        Vec::<u32>::new(),
        "{window:?}"
    );
    stats
}

struct Codec {
    name: &'static str,
    file: Vec<u8>,
    cog: Option<CogIndex>,
}

fn codecs(width: u32, height: u32, tile: u32) -> Vec<Codec> {
    let mut all = vec![Codec {
        name: "none",
        file: cog_file(width, height, tile, Compression::None, Predictor::None),
        cog: None,
    }];
    for (codec, predictor, name) in [
        (Compression::Deflate, Predictor::None, "deflate"),
        (Compression::Deflate, Predictor::HorizontalInt, "deflate+p2"),
        (Compression::Zstd, Predictor::None, "zstd"),
        (Compression::Zstd, Predictor::HorizontalInt, "zstd+p2"),
    ] {
        all.push(Codec {
            name,
            file: cog_file(width, height, tile, codec, predictor),
            cog: None,
        });
    }
    for (predictor, name) in [(false, "lzw"), (true, "lzw+p2")] {
        let (file, cog) = lzw_cog(width, height, tile, predictor);
        all.push(Codec {
            name,
            file,
            cog: Some(cog),
        });
    }
    all
}

#[test]
fn window_early_stop_is_bit_exact_for_every_codec_and_predictor() {
    // 2x2 tiles of 256: top, middle and bottom windows inside the first tile row.
    for codec in codecs(512, 512, 256) {
        for (window, saved_per_block) in [
            (Rect::new(0, 0, 300, 32), 224),
            (Rect::new(100, 100, 400, 164), 92),
            (Rect::new(0, 192, 512, 256), 0),
        ] {
            for early_stop in [true, false] {
                let cfg = Config {
                    early_stop,
                    ..Config::default()
                };
                let (mut engine, mut net) = engine_for(&codec.file, codec.cog.clone(), cfg);
                let stats = run_window(&mut engine, &mut net, window);
                let es = stats.early_stop;
                let saved = if early_stop { saved_per_block } else { 0 };
                assert_eq!(es.rows_saved, 2 * saved, "{} {window:?}", codec.name);
                assert_eq!(es.early_stop_blocks, if saved > 0 { 2 } else { 0 });
                assert_eq!(es.rows_decoded, 2 * (256 - saved), "{}", codec.name);
                assert_eq!(es.partial_refetches, 0);
            }
        }
    }
}

#[test]
fn bilinear_halo_and_nearest_reprojection_match_whole_block_decoding() {
    // A reprojected viewport reads a halo row below its footprint for bilinear taps.
    // Early stop must reproduce the whole-block result bit for bit.
    let file = cog_file(
        512,
        512,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let cog = parse_cog(&file).unwrap();
    for (resample, halo) in [(ResampleMode::Bilinear, 1), (ResampleMode::Nearest, 0)] {
        let target = ReprojTarget {
            dst_crs: pure_proj::CrsModel::from_epsg(3857).unwrap(),
            // 3857 metres = source pixels: rows 40.3..201.1 of the first tile row.
            dst_pixel_to_crs: rg_core::Affine2D::from_gdal([30.25, 1.37, 0.11, 471.7, 0.07, -1.33]),
            width: 180,
            height: 121,
            patch_size: 64,
            resample_halo: halo,
        };
        let plan = Plan::build_reprojected(
            &BTreeMap::from([(SRC, cog.clone().into())]),
            &[InputBinding::fixed(SRC, 0, 0)],
            &target,
            64 << 20,
        )
        .unwrap();
        for unit in &plan.units {
            let UnitKind::Warped(warps) = &unit.kind else {
                panic!("a reprojected plan has warped units")
            };
            for (dep, warp) in unit.deps.iter().zip(std::iter::repeat(&warps[0])) {
                let block = &plan.blocks[&dep.block];
                assert!(block.needed_rows >= dep.row_end);
                // Every source row a tap can read (src_rect includes the halo) is decoded.
                let last_row = warp.src_rect.y1.saturating_sub(dep.block_origin_y).min(256);
                assert!(block.needed_rows >= last_row);
            }
        }
        assert!(
            plan.blocks.values().all(|b| b.needed_rows < 256),
            "test must early-stop"
        );

        let mut outputs = Vec::new();
        for early_stop in [true, false] {
            let cfg = Config {
                early_stop,
                ..Config::default()
            };
            let (mut engine, mut net) = engine_for(&file, None, cfg);
            let query = QuerySpec {
                window: Rect::new(0, 0, target.width, target.height),
                reproj: Some(target.clone()),
                resample,
                ..window_query(Rect::new(0, 0, 1, 1))
            };
            let (canvas, stats) = net.run_query(&mut engine, query).unwrap();
            assert_eq!(stats.early_stop.early_stop_blocks > 0, early_stop);
            outputs.push(canvas);
        }
        assert!(
            outputs[0] == outputs[1],
            "{resample:?} early stop changed pixels"
        );
    }
}

#[test]
fn native_display_blocks_keep_the_whole_horizon_and_histogram_only_reads_valid_rows() {
    // Displayed native tiles are GPU-resident only when physically complete (gutters
    // sample those textures), so even a bottom-edge tile whose valid rect ends inside the
    // block keeps the full horizon. HistogramOnly units of resident tiles count valid
    // pixels only and stop above the TIFF padding.
    let file = cog_file(
        300,
        300,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let cog = parse_cog(&file).unwrap();
    let sources = BTreeMap::from([(SRC, cog.into())]);
    let tiles: Vec<_> = [(0, 0), (1, 0), (0, 1), (1, 1)]
        .into_iter()
        .enumerate()
        .map(|(i, (tx, ty))| NativeTileSpec {
            tile_id: i as u32,
            primary_ifd: 0,
            tx,
            ty,
            valid_rect: Rect::new(
                tx * 256,
                ty * 256,
                (tx * 256 + 256).min(300),
                (ty * 256 + 256).min(300),
            ),
        })
        .collect();
    for mode in [NativeTileMode::Display, NativeTileMode::HistogramOnly] {
        let plan = Plan::build_selected_native_rows(
            &sources,
            &[InputBinding::fixed(SRC, 0, 0)],
            &tiles,
            16,
            PixelFormat::R32ui,
            64 << 20,
            |_| mode,
        )
        .unwrap();
        assert_eq!(plan.blocks.len(), 4);
        for block in plan.blocks.values() {
            // Bottom-edge tiles hold 300 - 256 = 44 valid rows above the padding.
            let valid = if block.key.block_idx >= 2 { 44 } else { 256 };
            let want = match mode {
                NativeTileMode::Display => block.spec.height,
                _ => valid,
            };
            assert_eq!(block.needed_rows, want, "{mode:?} {block:?}");
        }
    }
}

#[test]
fn histogram_only_analytics_after_a_shallow_window_reads_every_row() {
    // A 16-row window early-stops the only block. A native analytics query that treats
    // the tile as GPU-resident runs HistogramOnly units over all 256 rows: the partial
    // cache entry must be re-fetched, never read past its horizon.
    let file = cog_file(
        256,
        256,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let camera = Camera3857 {
        bounds: [0., 0., 256., 256.],
        width: 256,
        height: 256,
    };
    let bins = (1000., 3000., 50);
    let program = Program::compile(&Expr::band(0)).unwrap();
    let inputs = vec![InputBinding::fixed(SRC, 0, 0)];
    let analytics = |engine: &mut Engine, net: &mut SimNet, have: Vec<TileCoord>| {
        engine.submit_native_camera_with_histogram(
            inputs.clone(),
            camera,
            program.clone(),
            have,
            Some(bins),
        );
        net.drive(engine, |e, act| {
            match act {
                Action::NativeStrip { token, .. } => e.release(token),
                Action::ProvisionalStretch { .. }
                | Action::PlannedGeometry(_)
                | Action::NativeView(_) => {}
                Action::GpuLayer(_) | Action::NativeBandStrip { .. } => {
                    panic!("unexpected raw band port")
                }
                a => panic!("{a:?}"),
            }
            Ok(())
        })
        .unwrap()
    };
    // Reference: a cold engine streaming the tile for display.
    let (mut engine, mut net) = engine_for(&file, None, Config::default());
    let reference = analytics(&mut engine, &mut net, Vec::new());
    let reference = reference.histogram.unwrap();
    // Every source pixel lies inside the bins, so all 65,536 are counted.
    assert_eq!(reference.valid_count, 256 * 256);
    assert_eq!(reference.bins.iter().sum::<u64>(), 256 * 256);

    let (mut engine, mut net) = engine_for(&file, None, Config::default());
    let shallow = run_window(&mut engine, &mut net, Rect::new(0, 0, 256, 16));
    assert_eq!(shallow.early_stop.rows_saved, 240);
    let stats = analytics(
        &mut engine,
        &mut net,
        vec![TileCoord {
            ifd: 0,
            tx: 0,
            ty: 0,
        }],
    );
    assert_eq!(stats.units_emitted, 0, "a resident tile emits no strips");
    assert_eq!(stats.early_stop.partial_refetches, 1);
    assert_eq!(stats.early_stop.rows_saved, 0);
    let hist = stats.histogram.unwrap();
    assert_eq!(hist.bins, reference.bins);
    assert_eq!(hist.valid_count, reference.valid_count);
    assert_eq!(hist.sum.to_bits(), reference.sum.to_bits());
}

#[test]
fn pan_down_after_early_stop_is_bit_exact_with_zero_missing_rows() {
    // 1024x1024 single tile, warm cache kept across the pans.
    for codec in codecs(1024, 1024, 1024) {
        let (mut engine, mut net) = engine_for(&codec.file, codec.cog.clone(), Config::default());
        let steps = [
            (Rect::new(0, 0, 64, 64), 960, 0),
            (Rect::new(0, 0, 256, 256), 768, 1),
            (Rect::new(0, 0, 1024, 1024), 0, 1),
            // Fully decoded now: shallower views are served from the warm cache.
            (Rect::new(0, 512, 64, 576), 0, 0),
        ];
        for (window, saved, refetches) in steps {
            let stats = run_window(&mut engine, &mut net, window);
            let es = stats.early_stop;
            assert_eq!(es.rows_saved, saved, "{} {window:?}", codec.name);
            assert_eq!(es.partial_refetches, refetches, "{} {window:?}", codec.name);
            if refetches == 0 && saved == 0 {
                assert_eq!(stats.http_block_fetches, 0, "{} warm hit", codec.name);
            }
        }
        // Mid-tile then deeper: the second view needs rows the first never decoded.
        let (mut engine, mut net) = engine_for(&codec.file, codec.cog.clone(), Config::default());
        let mid = run_window(&mut engine, &mut net, Rect::new(512, 64, 576, 512));
        assert_eq!(mid.early_stop.rows_saved, 512);
        let full = run_window(&mut engine, &mut net, Rect::new(0, 0, 1024, 1024));
        assert_eq!(full.early_stop.partial_refetches, 1);
    }
}

/// Manual host: deliver exact byte counts, observe every Cancel.
struct Host {
    file: Vec<u8>,
    live: BTreeMap<FetchId, (u64, u64, bool)>,
    cancels: Vec<(FetchId, u64)>,
    window: Rect,
    canvas: Vec<u8>,
    strips: Vec<(u32, u32, Vec<u8>)>,
    done: Option<QueryStats>,
    /// Keep emitted fragments instead of releasing them (arena backpressure).
    hold: bool,
    held: Vec<rg_core::FragToken>,
}

impl Host {
    fn new(file: Vec<u8>) -> Self {
        Self {
            file,
            live: BTreeMap::new(),
            cancels: Vec::new(),
            window: Rect::new(0, 0, 0, 0),
            canvas: Vec::new(),
            strips: Vec::new(),
            done: None,
            hold: false,
            held: Vec::new(),
        }
    }

    fn submit(&mut self, engine: &mut Engine, window: Rect) {
        self.window = window;
        self.canvas = vec![0; window.area() as usize * 4];
        self.done = None;
        engine.submit(window_query(window));
        self.poll(engine);
    }

    fn poll(&mut self, engine: &mut Engine) {
        loop {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::SeriesSample { .. } => unreachable!("window query has no series samples"),
                Action::Fetch {
                    id, offset, len, ..
                } => {
                    self.live.insert(id, (offset, offset + len, false));
                }
                Action::Cancel { id } => {
                    let (cursor, _, _) = self.live.remove(&id).expect("cancel of a live GET");
                    self.cancels.push((id, cursor));
                }
                Action::Emit {
                    rect, data, token, ..
                } => {
                    let w = self.window.width() as usize * 4;
                    let fw = rect.width() as usize * 4;
                    for (i, row) in data.chunks_exact(fw).enumerate() {
                        let at = (rect.y0 as usize + i) * w + rect.x0 as usize * 4;
                        self.canvas[at..at + fw].copy_from_slice(row);
                    }
                    if self.hold {
                        self.held.push(token);
                    } else {
                        engine.release(token);
                    }
                }
                Action::NativeStrip {
                    row_start,
                    row_count,
                    data,
                    token,
                    ..
                } => {
                    self.strips.push((row_start, row_count, data.to_vec()));
                    engine.release(token);
                }
                Action::ProvisionalStretch { .. }
                | Action::PlannedGeometry(_)
                | Action::NativeView(_) => {}
                Action::GpuLayer(_) | Action::NativeBandStrip { .. } => {
                    panic!("unexpected raw band port")
                }
                Action::Done { stats, .. } => self.done = Some(stats),
                Action::Failed { err, .. } => panic!("query failed: {err}"),
                Action::Yield => {}
                Action::Idle => break,
                Action::DecodeFetch { .. }
                | Action::ExtendDecode { .. }
                | Action::ExternalDecode { .. } => {
                    panic!("unexpected remote action on local engine")
                }
            }
        }
    }

    /// Deliver up to `n` bytes of `id`, ending the response at its last byte.
    fn feed(&mut self, engine: &mut Engine, id: FetchId, n: u64) {
        let Some((cursor, end, headers)) = self.live.get_mut(&id) else {
            return;
        };
        if !*headers {
            *headers = true;
            let meta = ResponseMeta {
                status: 206,
                content_range_start: Some(*cursor),
                content_range_end_inclusive: Some(*end - 1),
                content_length: Some(*end - *cursor),
                complete_length: Some(self.file.len() as u64),
                validator: Some("\"v1\"".into()),
            };
            engine.response_begin(id, &meta).unwrap();
        }
        let next = (*cursor + n).min(*end);
        let bytes = self.file[*cursor as usize..next as usize].to_vec();
        *cursor = next;
        let finished = next == *end;
        engine.ingest_bytes(id, &bytes).unwrap();
        if finished {
            self.live.remove(&id);
            engine.fetch_end(id, Ok(()));
        }
        self.poll(engine);
    }

    fn run(&mut self, engine: &mut Engine, chunk: u64) -> QueryStats {
        while self.done.is_none() {
            let id = *self.live.keys().next().expect("idle without a live GET");
            self.feed(engine, id, chunk);
        }
        assert_eq!(
            mismatched_rows(self.window, &self.canvas),
            Vec::<u32>::new()
        );
        self.done.take().unwrap()
    }
}

#[test]
fn single_block_range_is_cancelled_once_its_horizon_is_decoded() {
    let file = cog_file(
        1024,
        1024,
        1024,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let cog = parse_cog(&file).unwrap();
    let block_len = u64::from(cog.full_res().tile_byte_counts[0]);
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(SRC, cog);
    let mut host = Host::new(file);
    host.submit(&mut engine, Rect::new(0, 0, 64, 64));
    let id = *host.live.keys().next().unwrap();
    let stats = host.run(&mut engine, 4096);
    assert_eq!(host.cancels.len(), 1);
    let (cancelled, delivered) = host.cancels[0];
    assert_eq!(cancelled, id);
    let start = parse_cog(&host.file).unwrap().full_res().tile_offsets[0];
    let delivered = delivered - start;
    assert!(
        delivered * 8 < block_len,
        "{delivered}/{block_len} bytes before cancel"
    );
    let es = stats.early_stop;
    assert_eq!(
        (es.early_stop_blocks, es.rows_saved, es.rows_decoded),
        (1, 960, 64)
    );
    assert_eq!(es.fetches_cancelled, 1);
    assert_eq!(es.bytes_cancelled, block_len - delivered);
    assert_eq!(stats.bytes_ingested_blocks, delivered);
}

/// Move tile `b`'s bytes in front of tile `a`'s (a two-tile column, one GET).
fn reorder_tiles(file: &[u8], first: usize) -> (Vec<u8>, CogIndex) {
    let mut cog = parse_cog(file).unwrap();
    let ifd = &mut Arc::make_mut(&mut cog.ifds)[0];
    let mut out = file.to_vec();
    let mut offsets: Vec<u64> = ifd.tile_offsets.to_vec();
    for idx in [first, 1 - first] {
        let (off, len) = (
            ifd.tile_offsets[idx] as usize,
            ifd.tile_byte_counts[idx] as usize,
        );
        offsets[idx] = out.len() as u64;
        let bytes = file[off..off + len].to_vec();
        out.extend(bytes);
    }
    ifd.tile_offsets = offsets.into();
    (out, cog)
}

#[test]
fn coalesced_range_is_never_cancelled_while_any_block_needs_rows() {
    // One column, two 256-row tiles in one GET. The window needs all of tile 0 and the
    // first 16 rows of tile 1.
    let base = cog_file(
        256,
        512,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let window = Rect::new(0, 0, 256, 272);
    for first in [0usize, 1] {
        let (file, cog) = reorder_tiles(&base, first);
        let tile_end = |idx: usize| {
            cog.full_res().tile_offsets[idx] + u64::from(cog.full_res().tile_byte_counts[idx])
        };
        let range_end = tile_end(0).max(tile_end(1));
        let mut engine = Engine::new(Config::default());
        engine.register_source_index(SRC, cog.clone());
        let mut host = Host::new(file);
        host.submit(&mut engine, window);
        assert_eq!(host.live.len(), 1, "both blocks share one coalesced GET");
        let stats = host.run(&mut engine, 777);
        assert_eq!(stats.early_stop.rows_saved, 240);
        assert_eq!(stats.early_stop.early_stop_blocks, 1);
        if first == 1 {
            // The shallow block comes first: it stops, its remaining slices are skipped,
            // and the GET streams on for the full block behind it. Nothing is cancelled.
            assert!(host.cancels.is_empty(), "{:?}", host.cancels);
            assert_eq!(stats.early_stop.fetches_cancelled, 0);
        } else {
            // The full block arrives first. Only once the trailing block reaches its
            // horizon is the tail cancelled, never before tile 0's last byte.
            assert_eq!(host.cancels.len(), 1);
            let (_, cursor) = host.cancels[0];
            assert!(cursor >= tile_end(0) && cursor < range_end, "{cursor}");
            assert_eq!(stats.early_stop.bytes_cancelled, range_end - cursor);
        }
    }
}

#[test]
fn in_flight_horizon_grows_for_a_deeper_query_without_a_refetch() {
    let file = cog_file(
        256,
        256,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let cog = parse_cog(&file).unwrap();
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(SRC, cog);
    let mut host = Host::new(file);
    host.submit(&mut engine, Rect::new(0, 0, 256, 16));
    let id = *host.live.keys().next().unwrap();
    host.feed(&mut engine, id, 96); // well short of 16 rows
    // The deeper query adopts the in-flight GET and raises its horizon to max(16, 256).
    host.submit(&mut engine, Rect::new(0, 0, 256, 256));
    assert_eq!(host.live.keys().copied().collect::<Vec<_>>(), [id]);
    let stats = host.run(&mut engine, 333);
    assert!(host.cancels.is_empty());
    assert_eq!(stats.http_block_fetches, 0);
    assert_eq!(stats.early_stop.partial_refetches, 0);
    assert_eq!(stats.early_stop.rows_saved, 0);
    assert_eq!(stats.early_stop.rows_decoded, 256);
}

#[test]
fn a_block_stopped_below_a_new_horizon_is_decoded_again_from_its_first_byte() {
    let file = cog_file(
        256,
        256,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let cog = parse_cog(&file).unwrap();
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(SRC, cog);
    let mut host = Host::new(file);
    host.submit(&mut engine, Rect::new(0, 0, 256, 16));
    let first = host.run(&mut engine, 200);
    assert_eq!(
        (
            first.early_stop.early_stop_blocks,
            first.early_stop.fetches_cancelled
        ),
        (1, 1)
    );
    // Same view again: the partial block suffices, no GET.
    host.submit(&mut engine, Rect::new(0, 4, 256, 16));
    let warm = host.run(&mut engine, 200);
    assert_eq!(warm.http_block_fetches, 0);
    // A deeper view: re-fetch, bit-exact rows 0..256.
    host.submit(&mut engine, Rect::new(0, 0, 256, 256));
    let deeper = host.run(&mut engine, 200);
    assert_eq!(deeper.http_block_fetches, 1);
    assert_eq!(deeper.early_stop.partial_refetches, 1);
    assert_eq!(deeper.early_stop.rows_decoded, 256);
}

#[test]
fn a_query_arriving_mid_stop_keeps_the_stopped_block_out_of_the_new_decoder() {
    // The shallow block stops while its GET still streams the next tile; a deeper query
    // then needs the stopped block. Its fresh decoder must start at the block's first
    // byte, never from the old GET's remaining bytes.
    let base = cog_file(
        256,
        512,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let (file, cog) = reorder_tiles(&base, 1);
    let tile1 = cog.full_res().tile_offsets[1];
    let tile1_len = u64::from(cog.full_res().tile_byte_counts[1]);
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(SRC, cog);
    let mut host = Host::new(file);
    host.submit(&mut engine, Rect::new(0, 0, 256, 272));
    let id = *host.live.keys().next().unwrap();
    // Deliver past tile 1's 16-row horizon but not its end.
    host.feed(&mut engine, id, tile1_len / 2);
    let (cursor, ..) = host.live[&id];
    assert!(cursor < tile1 + tile1_len);
    host.submit(&mut engine, Rect::new(0, 256, 256, 512));
    let stats = host.run(&mut engine, 501);
    assert_eq!(stats.early_stop.partial_refetches, 1);
    assert_eq!(stats.early_stop.rows_decoded, 256);
}

#[test]
fn native_tile_never_inherits_a_partial_window_block() {
    let file = cog_file(
        256,
        256,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let cog = parse_cog(&file).unwrap();
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(SRC, cog);
    let mut host = Host::new(file);
    host.submit(&mut engine, Rect::new(0, 0, 256, 32));
    let shallow = host.run(&mut engine, 300);
    assert_eq!(shallow.early_stop.rows_saved, 224);
    assert_eq!(
        host.cancels.len(),
        1,
        "the shallow window cancelled its tail"
    );
    host.cancels.clear();

    engine.submit_native(NativeQuerySpec {
        tiles: vec![NativeTileSpec {
            tile_id: 5,
            primary_ifd: 0,
            tx: 0,
            ty: 0,
            valid_rect: Rect::new(0, 0, 256, 256),
        }],
        inputs: vec![InputBinding::fixed(SRC, 0, 0)],
        program: Program::compile(&Expr::band(0)).unwrap(),
        output_format: PixelFormat::R32ui,
        have: Vec::new(),
        band_rows: 16,
    });
    host.poll(&mut engine);
    assert_eq!(host.live.len(), 1, "the partial block is re-fetched");
    let id = *host.live.keys().next().unwrap();
    let (start, end, _) = host.live[&id];
    // Until the re-fetch is physically complete the tile is not resident.
    host.feed(&mut engine, id, (end - start) / 2);
    assert_eq!(engine.completed_native_tiles().count(), 0);
    while host.done.is_none() {
        assert_eq!(engine.completed_native_tiles().count(), 0);
        host.feed(&mut engine, id, 1000);
    }
    let stats = host.done.take().unwrap();
    assert_eq!(stats.early_stop.partial_refetches, 1);
    assert_eq!(stats.early_stop.rows_saved, 0);
    assert!(host.cancels.is_empty());
    // Every strip, bit-exact R32UI (f32 bits of the u16 sample).
    let mut rows = 0;
    for (row_start, count, data) in &host.strips {
        for (i, row) in data.chunks_exact(256 * 4).enumerate() {
            let y = row_start + i as u32;
            for (x, px) in row.chunks_exact(4).enumerate() {
                let want = r32ui::encode(f32::from(pixel(x as u32, y)));
                assert_eq!(
                    u32::from_le_bytes(px.try_into().unwrap()),
                    want,
                    "({x}, {y})"
                );
            }
        }
        rows += count;
    }
    assert_eq!(rows, 256);
}

#[test]
fn timeline_follows_the_host_clock() {
    let file = cog_file(
        256,
        256,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(SRC, parse_cog(&file).unwrap());
    let mut host = Host::new(file);
    engine.set_clock_ms(100.0);
    host.submit(&mut engine, Rect::new(0, 0, 256, 64));
    let id = *host.live.keys().next().unwrap();
    let mut now = 100.0;
    while host.done.is_none() {
        now += 5.0;
        engine.set_clock_ms(now);
        host.feed(&mut engine, id, 512);
    }
    let t = host.done.take().unwrap().timeline;
    let first = t.first_emit_ms.unwrap();
    assert!(first > 0.0 && first <= t.complete_ms.unwrap());
    assert_eq!(t.complete_ms, Some(now - 100.0));
    assert_eq!(
        t.coarse_coverage_ms, None,
        "a window query has no coarse prefix"
    );
}

#[test]
fn camera_timeline_stamps_coarse_coverage_before_fine_completion() {
    // One underlay tile (IFD 1) then four fine tiles, center-out.
    let tiff: &[u8] = include_bytes!("../../../js/demo/fixtures/seam_3857.tif");
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(SRC, parse_cog(tiff).unwrap());
    let mut net = SimNet::new(3, 37, 127);
    net.add_source(SRC, tiff.to_vec(), "seam");
    engine.set_clock_ms(0.0);
    engine.submit_native_camera(
        vec![InputBinding::auto(SRC, 0)],
        Camera3857 {
            bounds: [992., 1907., 1092., 2007.],
            width: 100,
            height: 100,
        },
        Program::compile(&Expr::band(0)).unwrap(),
        Vec::new(),
    );
    // Advance the host clock one millisecond per output.
    let mut now = 0.0;
    let mut fine_started = None;
    let stats = net
        .drive(&mut engine, |e, action| {
            if let Action::NativeStrip { ifd, token, .. } = action {
                now += 1.0;
                if ifd == 0 {
                    fine_started.get_or_insert(now);
                }
                e.release(token);
            }
            e.set_clock_ms(now);
            Ok(())
        })
        .unwrap();
    let t = stats.timeline;
    let coarse = t
        .coarse_coverage_ms
        .expect("camera plans have a coarse prefix");
    assert_eq!(t.first_emit_ms, Some(0.0));
    assert!(
        coarse < fine_started.unwrap(),
        "coarse coverage at {coarse}"
    );
    assert!(coarse < t.complete_ms.unwrap());
}

#[test]
fn a_shared_range_stops_counting_as_foreground_once_its_new_blocks_stop() {
    // Two side-by-side tiles in one GET for a 16-row strip. A narrower replacement view
    // adopts the GET for tile 0 only. Once tile 0 reaches its horizon, the remaining bytes
    // serve only the old view, so the new view completes without waiting for them.
    let file = cog_file(
        512,
        256,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let cog = parse_cog(&file).unwrap();
    let tile0_end = cog.full_res().tile_offsets[0] + u64::from(cog.full_res().tile_byte_counts[0]);
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(SRC, cog);
    let mut host = Host::new(file);
    host.submit(&mut engine, Rect::new(0, 0, 512, 16));
    assert_eq!(host.live.len(), 1);
    let id = *host.live.keys().next().unwrap();
    host.feed(&mut engine, id, 64);
    host.submit(&mut engine, Rect::new(0, 0, 256, 16));
    let mut fed = 0;
    while host.done.is_none() {
        assert!(host.live.contains_key(&id), "adopted GET ended before Done");
        host.feed(&mut engine, id, 256);
        fed += 256;
    }
    let stats = host.done.take().unwrap();
    assert_eq!(
        mismatched_rows(host.window, &host.canvas),
        Vec::<u32>::new()
    );
    assert_eq!(stats.early_stop.early_stop_blocks, 1);
    // Done arrived long before tile 0's last byte.
    let start = parse_cog(&host.file).unwrap().full_res().tile_offsets[0];
    assert!(
        start + 64 + fed < tile0_end / 2,
        "waited for {fed} skipped bytes"
    );
}

#[test]
fn a_stopped_tile_keeps_the_wanted_tiles_of_the_same_read() {
    // Three tiles in one GET for a 16-row strip. A two-tile replacement view adopts the GET.
    // Tile 0 stops at its horizon inside a read that also carries all of tile 1, the last
    // tile the new view wants: tile 1 must be decoded before the GET is given up.
    let file = cog_file(
        768,
        256,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let cog = parse_cog(&file).unwrap();
    let ifd = cog.full_res();
    let head = 64;
    let rest = ifd.tile_offsets[1] + u64::from(ifd.tile_byte_counts[1]) - ifd.tile_offsets[0] - head;
    for chunk in [256, rest, rest + 256] {
        let mut engine = Engine::new(Config::default());
        engine.register_source_index(SRC, cog.clone());
        let mut host = Host::new(file.clone());
        host.submit(&mut engine, Rect::new(0, 0, 768, 16));
        assert_eq!(host.live.len(), 1);
        let id = *host.live.keys().next().unwrap();
        host.feed(&mut engine, id, head);
        host.submit(&mut engine, Rect::new(0, 0, 512, 16));
        let stats = host.run(&mut engine, chunk);
        assert_eq!(stats.early_stop.partial_refetches, 0, "{chunk}-byte reads");
        // The unwanted tail is given up at once, and nothing stays charged for it.
        assert_eq!(host.cancels.len(), 1, "{chunk}-byte reads");
        assert!(host.live.is_empty(), "{chunk}-byte reads");
        engine.try_set_budget(0, 1).unwrap();
        assert_eq!(engine.arena_used(), 0, "{chunk}-byte reads");
    }
}

#[test]
fn a_late_joined_tile_survives_a_stop_in_the_same_read() {
    // File order: tiles 0, 3, 2, 1. The first view reads tiles 0 to 2 in one GET. The next
    // view wants tiles 2 and 3, and tile 3 joins the GET late, so it is decoded after tile 2.
    // One read carries all of tile 3 and tile 2's needed rows: tile 2 stops first.
    let base = cog_file(
        512,
        128,
        128,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let mut cog = parse_cog(&base).unwrap();
    let mut file = base.clone();
    let ifd = &mut Arc::make_mut(&mut cog.ifds)[0];
    let mut offsets = ifd.tile_offsets.to_vec();
    for idx in [0, 3, 2, 1] {
        let (off, len) = (offsets[idx] as usize, ifd.tile_byte_counts[idx] as usize);
        offsets[idx] = file.len() as u64;
        file.extend_from_slice(&base[off..off + len]);
    }
    ifd.tile_offsets = offsets.clone().into();
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(SRC, cog);
    let mut host = Host::new(file);
    host.submit(&mut engine, Rect::new(0, 0, 384, 16));
    assert_eq!(host.live.len(), 1, "tiles 0 to 2 share one GET");
    let id = *host.live.keys().next().unwrap();
    host.feed(&mut engine, id, 64);
    host.submit(&mut engine, Rect::new(256, 0, 512, 16));
    assert_eq!(host.live.len(), 1, "tile 3 joined the GET");
    let cursor = (offsets[2] + offsets[1]) / 2;
    host.feed(&mut engine, id, cursor - offsets[0] - 64);
    assert!(host.done.is_some(), "every wanted row was in that read");
    assert_eq!(
        mismatched_rows(host.window, &host.canvas),
        Vec::<u32>::new()
    );
    // Nobody wants the rest of tile 2 or tile 1.
    assert_eq!(host.cancels, vec![(id, cursor)]);
    assert!(host.live.is_empty());
}

#[test]
fn multiplexed_first_paint_never_splits_an_early_stop_block() {
    // Over HTTP/2 the first visible tile may get two readers: a prefix GET for its first
    // row band and a suffix GET for the rest. A block that stops at its horizon must not
    // get the suffix reader. With early stop off the same view still splits.
    let file = cog_file(
        512,
        256,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let cog = parse_cog(&file).unwrap();
    let ifd = cog.full_res();
    let tile0 = (ifd.tile_offsets[0], u64::from(ifd.tile_byte_counts[0]));
    let block_starts: Vec<u64> = ifd.tile_offsets.to_vec();
    let window = Rect::new(0, 0, 512, 16);
    for early_stop in [true, false] {
        let mut engine = Engine::new(Config {
            early_stop,
            ..Config::default()
        });
        engine.register_source_index(SRC, cog.clone());
        engine.set_transport(SRC, 0, rg_exec::Transport::Multiplexed);
        let mut host = Host::new(file.clone());
        host.submit(&mut engine, window);
        let gets: Vec<(u64, u64)> = host
            .live
            .values()
            .map(|&(start, end, _)| (start, end))
            .collect();
        let suffix = gets
            .iter()
            .any(|&(start, _)| !block_starts.contains(&start));
        assert_eq!(suffix, !early_stop, "{gets:?}");
        if early_stop {
            // The first tile has its own GET, ending at its last byte.
            assert!(gets.contains(&(tile0.0, tile0.0 + tile0.1)), "{gets:?}");
        }
        let stats = host.run(&mut engine, 1024);
        assert_eq!(
            stats.early_stop.early_stop_blocks,
            if early_stop { 2 } else { 0 }
        );
    }
}

#[test]
fn a_partial_block_survives_an_admission_that_cannot_proceed() {
    // The arena holds exactly one 128 KiB block plus one 16 KiB fragment. The host keeps
    // the shallow view's fragment, so the deeper view cannot be admitted: the cached
    // partial block must stay (uncounted) rather than be dropped for a re-fetch that
    // cannot start. A shallow view submitted next is then served without any GET.
    let file = cog_file(
        256,
        256,
        256,
        Compression::Deflate,
        Predictor::HorizontalInt,
    );
    let mut engine = Engine::new(Config {
        arena_bytes: 256 * 256 * 2 + 256 * 16 * 4,
        ..Config::default()
    });
    engine.register_source_index(SRC, parse_cog(&file).unwrap());
    let mut host = Host::new(file);
    host.hold = true;
    host.submit(&mut engine, Rect::new(0, 0, 256, 16));
    let first = host.run(&mut engine, 500);
    assert_eq!(first.early_stop.rows_saved, 240);
    assert_eq!(host.held.len(), 1);

    host.submit(&mut engine, Rect::new(0, 0, 256, 256));
    assert!(
        host.live.is_empty(),
        "admission is blocked by the held fragment"
    );
    host.hold = false;
    host.submit(&mut engine, Rect::new(0, 0, 256, 16));
    for token in std::mem::take(&mut host.held) {
        engine.release(token);
    }
    host.poll(&mut engine);
    let warm = host
        .done
        .take()
        .expect("served from the cached partial block");
    assert_eq!(
        mismatched_rows(host.window, &host.canvas),
        Vec::<u32>::new()
    );
    assert_eq!(warm.http_block_fetches, 0);
    assert_eq!(warm.early_stop.partial_refetches, 0);
    assert!(host.live.is_empty() && host.cancels.len() == 1);
}

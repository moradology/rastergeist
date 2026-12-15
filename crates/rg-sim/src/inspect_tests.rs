//! Source footprints in Web Mercator and exact `value @ cursor` inspection from the warm cache,
//! checked against a dense independent projection oracle, rendered output, and cogzilla-tiff.
use super::*;
use cogzilla_raster::{BandIndex, SampleValue};
use cogzilla_tiff::geotiff::*;
use pure_proj::CrsModel;
use rg_core::{PixelFormat, Rect};
use rg_exec::{
    Config, MERCATOR_CAP, OutputSpec, PointInspection, SourceBounds3857, footprint_3857,
};
use rg_expr::{Expr, Program};
use rg_format::TiffCompression as Compression;
use rg_format::{CogIndex, parse_cog};
use rg_kernel::ResampleMode;
use rg_plan::{Camera3857, InputBinding};

const SIZE: u32 = 512;
const WORLD: f64 = 2.0 * MERCATOR_CAP;
const NODATA: u16 = u16::MAX;

/// Synthetic sample with a sparse diagonal nodata lattice (`(0, 0)` and `(53, 0)` are nodata).
fn sample(px: u32, py: u32, bias: u32) -> u16 {
    if (px + 3 * py) % 53 == 0 {
        NODATA
    } else {
        ((px * 7 + py * 13 + bias) % 4000 + 1) as u16
    }
}

pub(super) fn cog_bytes(epsg: u16, bbox: [f64; 4], bias: u32, overviews: bool) -> Vec<u8> {
    let spec = GeoTiffSpec {
        width: SIZE,
        height: SIZE,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: Some("65535"),
        bbox,
        epsg,
    };
    let options = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(256),
        overviews,
        ..Default::default()
    };
    write_geotiff_with_options(&spec, options, |buf| {
        for py in 0..SIZE {
            for px in 0..SIZE {
                buf.extend_from_slice(&sample(px, py, bias).to_le_bytes());
            }
        }
    })
    .to_vec()
}

struct Case {
    epsg: u16,
    lon: f64,
    lat: f64,
    span: f64,
    /// An edge passes nearest the pole / straddles the UTM central meridian, so the true Web
    /// Mercator extreme lies mid-edge and a corners-only bbox under-covers it.
    bulges: bool,
}

/// Svalbard (polar north, ~60° grid rotation), Antarctic Peninsula (polar south), SF Bay (UTM 10N),
/// an Arctic square straddling the antimeridian, and three grids whose edges visibly curve.
const CASES: [Case; 7] = [
    Case {
        epsg: 3413,
        lon: 15.0,
        lat: 78.5,
        span: 200_000.,
        bulges: false,
    },
    Case {
        epsg: 3031,
        lon: -63.0,
        lat: -65.0,
        span: 200_000.,
        bulges: false,
    },
    Case {
        epsg: 32610,
        lon: -122.4,
        lat: 37.7,
        span: 100_000.,
        bulges: false,
    },
    Case {
        epsg: 3413,
        lon: 179.9,
        lat: 75.0,
        span: 150_000.,
        bulges: false,
    },
    Case {
        epsg: 3413,
        lon: -45.0,
        lat: 75.0,
        span: 200_000.,
        bulges: true,
    },
    Case {
        epsg: 3031,
        lon: 0.0,
        lat: -70.0,
        span: 200_000.,
        bulges: true,
    },
    Case {
        epsg: 32610,
        lon: -123.0,
        lat: 38.0,
        span: 100_000.,
        bulges: true,
    },
];

fn case_bbox(c: &Case) -> [f64; 4] {
    let src = CrsModel::from_epsg(u32::from(c.epsg)).unwrap();
    let (cx, cy) = CrsModel::WGS84
        .transformer_to(&src)
        .point(c.lon, c.lat)
        .ok()
        .unwrap();
    let h = c.span / 2.0;
    [cx - h, cy - h, cx + h, cy + h]
}

fn to_3857(lon: f64, lat: f64) -> (f64, f64) {
    CrsModel::WGS84
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(lon, lat)
        .ok()
        .unwrap()
}

fn unwrap_near(x: f64, reference: f64) -> f64 {
    x + ((reference - x) / WORLD).round() * WORLD
}

/// Load headers only through the sans-IO probe and return the engine plus probe stats.
fn probed(files: &[Vec<u8>]) -> (Engine, SimNet, QueryStats) {
    let mut net = SimNet::new(31, 97, 3001);
    let ids: Vec<_> = (0..files.len() as u32).map(|i| SourceId(i + 1)).collect();
    for (id, f) in ids.iter().zip(files) {
        net.add_source(*id, f.clone(), "v1");
    }
    let mut engine = Engine::new(cold_block_config());
    assert!(engine.source_bounds_3857(ids[0]).is_none());
    engine.submit_probe(&ids);
    let stats = net
        .drive(&mut engine, |_, a| panic!("probe emitted {a:?}"))
        .unwrap();
    for id in &ids {
        assert!(engine.has_source_metadata(*id));
    }
    (engine, net, stats)
}

/// Dense, independent perimeter projection through `CrsModel::transform_point`.
fn dense_oracle(cog: &CogIndex, reference_x: f64) -> [f64; 4] {
    let src = rg_georef::crs_from_geo_keys(&cog.geo_keys).unwrap();
    let d = cog.full_res();
    let (w, h) = (f64::from(d.width), f64::from(d.height));
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for i in 0..=4096 {
        let t = f64::from(i) / 4096.0;
        for (u, v) in [(t * w, 0.0), (w, t * h), (t * w, h), (0.0, t * h)] {
            let (x, y) = d.pixel_to_crs.forward(u, v);
            let (mx, my) = src
                .transformer_to(&CrsModel::WEB_MERCATOR)
                .point(x, y)
                .ok()
                .unwrap();
            let mx = unwrap_near(mx, reference_x);
            b = [b[0].min(mx), b[1].min(my), b[2].max(mx), b[3].max(my)];
        }
    }
    b
}

fn corner_bbox(cog: &CogIndex, reference_x: f64) -> [f64; 4] {
    let src = rg_georef::crs_from_geo_keys(&cog.geo_keys).unwrap();
    let d = cog.full_res();
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for (u, v) in [(0, 0), (d.width, 0), (d.width, d.height), (0, d.height)] {
        let (x, y) = d.pixel_to_crs.forward(f64::from(u), f64::from(v));
        let (mx, my) = src
            .transformer_to(&CrsModel::WEB_MERCATOR)
            .point(x, y)
            .ok()
            .unwrap();
        let mx = unwrap_near(mx, reference_x);
        b = [b[0].min(mx), b[1].min(my), b[2].max(mx), b[3].max(my)];
    }
    b
}

#[test]
fn source_bounds_3857_polar_and_utm_footprints_match_dense_perimeter() {
    for c in &CASES {
        let bytes = cog_bytes(c.epsg, case_bbox(c), 0, false);
        let (engine, _, stats) = probed(std::slice::from_ref(&bytes));
        // Header-only: metadata bytes, zero block GETs.
        assert!(stats.bytes_ingested_metadata > 0);
        assert_eq!(
            (stats.http_block_fetches, stats.bytes_ingested_blocks),
            (0, 0)
        );

        let b = engine.source_bounds_3857(SourceId(1)).expect("bounds");
        let arr = b.to_array();
        assert!(arr.iter().all(|v| v.is_finite()), "EPSG:{} {arr:?}", c.epsg);
        assert!(b.min_x < b.max_x && b.min_y < b.max_y);
        assert!(b.min_y >= -MERCATOR_CAP && b.max_y <= MERCATOR_CAP);
        assert_eq!((b.width, b.height), (SIZE, SIZE));
        assert_eq!((arr[4], arr[5]), (f64::from(SIZE), f64::from(SIZE)));
        let center_x = (b.min_x + b.max_x) * 0.5;
        assert!((-MERCATOR_CAP..MERCATOR_CAP).contains(&center_x));
        assert!(
            b.max_x - b.min_x < WORLD / 8.0,
            "EPSG:{} footprint must stay continuous",
            c.epsg
        );
        if c.lon.abs() > 179.0 {
            // Unwrapped across the antimeridian instead of spanning the whole world.
            assert!(b.min_x < -MERCATOR_CAP || b.max_x > MERCATOR_CAP, "{b:?}");
        }

        // Expected region: the requested lon/lat (the image center) lies inside, on the right hemisphere.
        let (ex, ey) = to_3857(c.lon, c.lat);
        let ex = unwrap_near(ex, center_x);
        assert!((b.min_x..=b.max_x).contains(&ex) && (b.min_y..=b.max_y).contains(&ey));
        assert_eq!(b.min_y.signum(), c.lat.signum());

        // Tight against a 16x denser independent perimeter oracle, and never smaller.
        let cog = parse_cog(&bytes).unwrap();
        let oracle = dense_oracle(&cog, center_x);
        let tol = 1e-5 * (b.max_x - b.min_x).max(b.max_y - b.min_y);
        for (got, want) in arr[..4].iter().zip(oracle) {
            assert!(
                (got - want).abs() <= tol,
                "EPSG:{} bounds {arr:?} vs oracle {oracle:?}",
                c.epsg
            );
        }
        let corners = corner_bbox(&cog, center_x);
        assert!(b.min_x <= corners[0] + tol && b.min_y <= corners[1] + tol);
        assert!(b.max_x >= corners[2] - tol && b.max_y >= corners[3] - tol);
        if c.bulges {
            // Curved edges bow outward in Web Mercator: corners alone under-cover.
            let bulge = (corners[0] - b.min_x)
                .max(corners[1] - b.min_y)
                .max(b.max_x - corners[2])
                .max(b.max_y - corners[3]);
            assert!(bulge > 100.0, "EPSG:{} edge bulge {bulge} m", c.epsg);
        }
    }
}

#[test]
fn source_bounds_3857_pole_containing_grid_spans_world_and_clamps_latitude() {
    for (epsg, north) in [(3413, true), (3031, false)] {
        let bytes = cog_bytes(epsg, [-1.5e6, -1.5e6, 1.5e6, 1.5e6], 0, false);
        let b = footprint_3857(&parse_cog(&bytes).unwrap().into()).expect("bounds");
        assert_eq!((b.min_x, b.max_x), (-MERCATOR_CAP, MERCATOR_CAP));
        let (_, y75) = to_3857(0.0, 75.0);
        if north {
            assert_eq!(b.max_y, MERCATOR_CAP);
            assert!(b.min_y > 0.0 && b.min_y < y75);
        } else {
            assert_eq!(b.min_y, -MERCATOR_CAP);
            assert!(b.max_y < 0.0 && b.max_y > -y75);
        }
    }
}

#[test]
fn source_bounds_3857_is_none_without_metadata_or_crs() {
    let engine = Engine::new(Config::default());
    assert!(engine.source_bounds_3857(SourceId(9)).is_none());
    let mut cog = parse_cog(&cog_bytes(3413, case_bbox(&CASES[0]), 0, false)).unwrap();
    cog.geo_keys = Default::default();
    assert!(footprint_3857(&cog.into()).is_none());
}

fn pixel_center_3857(cog: &CogIndex, ifd: usize, px: u32, py: u32) -> (f64, f64) {
    let src = rg_georef::crs_from_geo_keys(&cog.geo_keys).unwrap();
    let d = &cog.ifds[ifd];
    let (x, y) = d
        .pixel_to_crs
        .forward(f64::from(px) + 0.5, f64::from(py) + 0.5);
    src.transformer_to(&CrsModel::WEB_MERCATOR)
        .point(x, y)
        .ok()
        .unwrap()
}

#[test]
fn inspect_point_3857_evaluates_ndvi_exactly_with_nodata_and_bounds() {
    // NDVI-like normalized difference between two single-band COGs on the same grid.
    let expr = Expr::norm_diff(Expr::band(1), Expr::band(0));
    for c in &CASES[..3] {
        let bbox = case_bbox(c);
        let files = [
            cog_bytes(c.epsg, bbox, 0, false),
            cog_bytes(c.epsg, bbox, 1000, false),
        ];
        let cog = parse_cog(&files[0]).unwrap();
        let (mut engine, mut net, _) = probed(&files);
        let (cx, cy) = pixel_center_3857(&cog, 0, 300, 77);
        // Metadata alone: inside the footprint but no block is resident yet.
        assert_eq!(engine.inspect_point_3857(cx, cy), None);

        let query = QuerySpec {
            inputs: vec![
                InputBinding::fixed(SourceId(1), 0, 0),
                InputBinding::fixed(SourceId(2), 0, 0),
            ],
            window: Rect::new(0, 0, SIZE, SIZE),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: Program::compile(&expr).unwrap(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };
        let (rendered, stats) = net.run_query(&mut engine, query).unwrap();
        assert!(stats.blocks_fetched > 0);

        let mut nodata_seen = 0;
        for (px, py) in [
            (0, 0),
            (53, 0),
            (300, 77),
            (17, 400),
            (255, 256),
            (256, 255),
            (511, 511),
            (1, 511),
        ] {
            let (x, y) = pixel_center_3857(&cog, 0, px, py);
            let hit = engine
                .inspect_point_3857(x, y)
                .unwrap_or_else(|| panic!("EPSG:{} ({px},{py}) not resident", c.epsg));
            let (a, b) = (sample(px, py, 0), sample(px, py, 1000));
            assert_eq!((hit.src_x, hit.src_y, hit.ifd), (px, py, 0));
            assert_eq!(
                hit.raw,
                f64::from(a),
                "raw sample is exact (nodata sentinel included)"
            );
            let off = ((py * SIZE + px) * 4) as usize;
            let shown = f32::from_le_bytes(rendered[off..off + 4].try_into().unwrap());
            if a == NODATA || b == NODATA {
                nodata_seen += 1;
                assert!(!hit.valid && hit.value.is_nan() && shown.is_nan());
                assert_eq!(hit.to_array()[0], 0.0);
            } else {
                // Bit-identical to the rendered SIMD output, and the expected normalized difference.
                assert!(hit.valid);
                assert_eq!(hit.value, f64::from(shown));
                let want = (f64::from(b) - f64::from(a)) / (f64::from(b) + f64::from(a));
                assert!((hit.value - want).abs() < 1e-6, "{} vs {want}", hit.value);
                // Periodic world copies inspect the same pixel.
                assert_eq!(engine.inspect_point_3857(x + WORLD, y), Some(hit));
            }
            let arr = hit.to_array();
            assert_eq!(arr[2..5], [f64::from(px), f64::from(py), 0.0]);
        }
        assert!(nodata_seen >= 2);

        // Outside the footprint, beyond the Mercator cap, and non-finite input.
        let b = engine.source_bounds_3857(SourceId(1)).unwrap();
        assert_eq!(
            engine.inspect_point_3857(b.max_x + 50_000.0, b.max_y + 50_000.0),
            None
        );
        assert_eq!(engine.inspect_point_3857(0.0, 0.0), None);
        assert_eq!(engine.inspect_point_3857(cx, MERCATOR_CAP + 1.0), None);
        assert_eq!(engine.inspect_point_3857(f64::NAN, cy), None);
    }
}

#[test]
fn fitted_native_camera_streams_whole_footprint_and_inspects_finest_resident_ifd() {
    for c in &CASES[..3] {
        let bytes = cog_bytes(c.epsg, case_bbox(c), 0, true);
        let cog = parse_cog(&bytes).unwrap();
        assert!(cog.ifds.len() >= 2, "fixture needs an overview");
        let (mut engine, mut net, _) = probed(std::slice::from_ref(&bytes));
        let b = engine.source_bounds_3857(SourceId(1)).unwrap();

        // Auto-fit: a camera framing exactly the footprint at half resolution sees every pixel.
        let camera = Camera3857 {
            bounds: [b.min_x, b.min_y, b.max_x, b.max_y],
            width: 256,
            height: 256,
        };
        engine.submit_native_camera(
            vec![InputBinding::auto(SourceId(1), 0)],
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            vec![],
        );
        let mut view_ifd = None;
        let mut fine_tiles = 0;
        net.drive(&mut engine, |e, action| {
            match action {
                Action::PlannedGeometry(blob) => {
                    let fine: Vec<_> = blob
                        .iter()
                        .filter(|(_, m)| m.level == rg_plan::MeshLevel::Fine)
                        .collect();
                    view_ifd = fine.first().map(|(_, m)| m.tile.primary_ifd as usize);
                    fine_tiles = fine.len() as u32;
                }
                Action::NativeStrip { token, .. } => e.release(token),
                a => panic!("{a:?}"),
            }
            Ok(())
        })
        .unwrap();
        let ifd = view_ifd.unwrap();
        let level = &cog.ifds[ifd];
        assert!(
            ifd >= 1,
            "EPSG:{} coarse camera should select an overview",
            c.epsg
        );
        assert_eq!(fine_tiles, level.tiles_across * level.tiles_down);

        // Readouts come from the streamed overview and match cogzilla-tiff's decoder exactly.
        let (tw, th) = (level.tile_width, level.tile_height);
        let mut valid = 0;
        for (px, py) in [
            (3, 5),
            (level.width / 2, level.height / 3),
            (level.width - 1, level.height - 1),
        ] {
            let (x, y) = pixel_center_3857(&cog, ifd, px, py);
            let hit: PointInspection = engine.inspect_point_3857(x, y).expect("resident overview");
            assert_eq!((hit.ifd as usize, hit.src_x, hit.src_y), (ifd, px, py));
            let block = cogzilla_tiff::parse_cog(&bytes)
                .unwrap()
                .block(ifd, (px / tw, py / th), BandIndex::new(1).unwrap())
                .unwrap()
                .unwrap()
                .decode_from_slice(&bytes)
                .unwrap();
            let s = block.sample(((py % th) * tw + px % tw) as usize).unwrap();
            let SampleValue::U16(v) = s.value else {
                panic!("u16 fixture")
            };
            assert_eq!(hit.raw, f64::from(v));
            assert_eq!(hit.valid, s.valid);
            if s.valid {
                valid += 1;
                assert_eq!(hit.value, f64::from(v));
            }
        }
        assert!(valid > 0);
    }
}

/// Run `cmd` through `rg_command`; the event records as `(tag, body)`.
pub(super) fn wasm_run(
    h: *mut rg_wasm::EngineHandle,
    cmd: &rg_session::Cmd,
) -> Result<Vec<(u32, Vec<u8>)>, i32> {
    let bytes = rg_session::encode_cmd(cmd);
    let mut out = vec![0u8; 4096];
    let n = rg_wasm::rg_command(h, bytes.as_ptr(), bytes.len(), out.as_mut_ptr(), out.len());
    if n < 0 {
        return Err(n);
    }
    let mut rest = &out[..n as usize];
    let mut records = Vec::new();
    while !rest.is_empty() {
        let tag = u32::from_le_bytes(rest[0..4].try_into().unwrap());
        let len = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
        records.push((tag, rest[8..8 + len].to_vec()));
        rest = &rest[8 + len..];
    }
    Ok(records)
}

#[test]
fn wasm_abi_probe_bounds_and_inspect_round_trip() {
    use rg_core::SourceId;
    use rg_session::{Cmd, Payload, PollRecord, PollTag, Submit};
    use rg_wasm::*;

    use wasm_run as run;
    fn f64s(body: &[u8]) -> Vec<f64> {
        body.chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
    const EV_INSPECTED: u32 = 3;
    const EV_SOURCE_BOUNDS: u32 = 20;
    let bounds_of = |h, id| {
        let records = run(h, &Cmd::SourceBounds(SourceId(id))).unwrap();
        assert_eq!(records[0].0, EV_SOURCE_BOUNDS);
        f64s(&records[0].1)
    };
    let inspect = |h, x, y| {
        let records = run(h, &Cmd::Inspect { x, y }).unwrap();
        assert_eq!(records[0].0, EV_INSPECTED);
        records[0].1.clone()
    };

    let c = &CASES[0];
    let bytes = cog_bytes(c.epsg, case_bbox(c), 0, false);
    let expected: SourceBounds3857 = footprint_3857(&parse_cog(&bytes).unwrap().into()).unwrap();

    let h = rg_engine_new(16 << 20, 16);
    assert!(bounds_of(h, 7).is_empty(), "metadata not loaded yet");
    assert!(inspect(h, 0.0, 0.0).is_empty());
    assert_eq!(
        run(h, &Cmd::Submit(Submit::Probe { sources: vec![] })).unwrap_err(),
        ERR_REJECTED
    );
    assert!(run(h, &Cmd::Submit(Submit::Probe { sources: vec![7] })).is_ok());

    let mut done = false;
    for _ in 0..64 {
        let mut out = [0u8; 4096];
        let n = rg_poll(h, 0, u64::MAX, out.as_mut_ptr(), out.len());
        assert!(n > 0);
        let (record, _) = PollRecord::decode(&out[..n as usize]).unwrap();
        match (record.tag, record.payload) {
            (
                PollTag::Fetch,
                Payload::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                },
            ) => {
                assert_eq!(source, 7);
                let end = (offset + len).min(bytes.len() as u64) as usize;
                let fetch = rg_core::FetchId(id);
                run(
                    h,
                    &Cmd::ResponseHeaders {
                        fetch,
                        meta: rg_exec::ResponseMeta::partial(
                            offset..end as u64,
                            bytes.len() as u64,
                        ),
                    },
                )
                .unwrap();
                let chunk = &bytes[offset as usize..end];
                assert_eq!(rg_ingest_bytes(h, id, chunk.as_ptr(), chunk.len()), 0);
                run(h, &Cmd::FetchEnd { fetch, ok: true }).unwrap();
            }
            (PollTag::Done, _) => {
                done = true;
                break;
            }
            (PollTag::Idle | PollTag::Yield | PollTag::CancelFetch, _) => {}
            (tag, _) => panic!("unexpected poll tag {tag:?}"),
        }
    }
    assert!(done, "probe must complete");
    let out = bounds_of(h, 7);
    assert_eq!(out, expected.to_array());
    let (cx, cy) = ((out[0] + out[2]) * 0.5, (out[1] + out[3]) * 0.5);
    assert!(
        inspect(h, cx, cy).is_empty(),
        "no pixel blocks were fetched"
    );
    assert_eq!(
        rg_command(
            std::ptr::null_mut(),
            [].as_ptr(),
            0,
            std::ptr::null_mut(),
            0
        ),
        ERR_BAD_ARGS
    );
    rg_engine_free(h);
}

#[test]
fn inspect_point_3857_reports_rgb_channels_and_displayed_texel() {
    // Three same-grid single-band COGs streamed as a native True-Color camera query.
    let c = &CASES[2];
    let bbox = case_bbox(c);
    let biases = [0, 700, 1900];
    let files: Vec<_> = biases
        .iter()
        .map(|&bias| cog_bytes(c.epsg, bbox, bias, false))
        .collect();
    let cog = parse_cog(&files[0]).unwrap();
    let (mut engine, mut net, _) = probed(&files);
    let b = engine.source_bounds_3857(SourceId(1)).unwrap();
    let stretch = rg_kernel::RgbStretch::uniform(0.0, 4000.0, 2.0);
    engine.submit_native_camera_rgb(
        (1..=3)
            .map(|s| InputBinding::auto(SourceId(s), 0))
            .collect(),
        Camera3857 {
            bounds: [b.min_x, b.min_y, b.max_x, b.max_y],
            width: 512,
            height: 512,
        },
        [0u8, 1, 2].map(|i| Program::compile(&Expr::band(i)).unwrap()),
        stretch,
        vec![],
    );
    net.drive(&mut engine, |e, action| {
        match action {
            Action::PlannedGeometry(_) => {}
            Action::NativeStrip { token, format, .. } => {
                assert_eq!(format, PixelFormat::Rgba8);
                e.release(token);
            }
            a => panic!("{a:?}"),
        }
        Ok(())
    })
    .unwrap();

    let enc = |v: u16| {
        let t = (f32::from(v) / 4000.0).clamp(0.0, 1.0).powf(0.5);
        (t * 255.0 + 0.5) as u8
    };
    let (mut valid, mut nodata) = (0, 0);
    for (px, py) in [(0, 0), (53, 0), (300, 77), (17, 400), (511, 511)] {
        let (x, y) = pixel_center_3857(&cog, 0, px, py);
        let hit = engine.inspect_point_3857(x, y).expect("resident RGB tile");
        assert_eq!((hit.src_x, hit.src_y, hit.ifd), (px, py, 0));
        assert!(hit.value.is_nan(), "RGB has no scalar value");
        let s = biases.map(|bias| sample(px, py, bias));
        let rgb = hit.rgb.expect("RGB channels");
        let arr = hit.to_array_ex();
        if s.contains(&NODATA) {
            nodata += 1;
            assert!(!hit.valid);
            assert_eq!(hit.rgba, Some([0, 0, 0, 0]));
            assert_eq!(arr[9], 0.0);
        } else {
            valid += 1;
            assert!(hit.valid);
            assert_eq!(rgb, s.map(f64::from));
            let px = [enc(s[0]), enc(s[1]), enc(s[2]), 255];
            assert_eq!(hit.rgba, Some(px));
            assert_eq!(arr[6..9], rgb);
            assert_eq!(arr[9], f64::from(u32::from_le_bytes(px)));
        }
    }
    assert!(valid >= 3 && nodata >= 1);
}

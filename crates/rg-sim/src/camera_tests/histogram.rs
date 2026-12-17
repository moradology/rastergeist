use super::*;
use rg_kernel::Histogram;
use rg_plan::{ClipMask, MeshLevel};
use rg_testkit::geotiff::*;
use rg_testkit::oracle::{BandIndex, SampleValue};
use std::collections::BTreeSet;

type Bins = (f32, f32, usize);

struct Scene {
    sources: Vec<(CogIndex, Vec<u8>)>,
    program: Program,
    scalar: fn(&[f32]) -> f32,
    bins: Bins,
}

impl Scene {
    fn single(cog: CogIndex, file: &[u8]) -> Self {
        Self {
            sources: vec![(cog, file.to_vec())],
            program: Program::compile(&Expr::band(0)).unwrap(),
            scalar: |b| b[0],
            bins: (0., 925., 61),
        }
    }

    fn inputs(&self) -> Vec<InputBinding> {
        (0..self.sources.len())
            .map(|i| InputBinding::auto(SourceId(i as u32), 0))
            .collect()
    }

    fn engine(&self, seed: u64, cfg: Config) -> (Engine, SimNet) {
        let mut engine = Engine::new(cfg);
        let mut net = SimNet::new(seed, 100, 4500);
        for (i, (cog, file)) in self.sources.iter().enumerate() {
            let id = SourceId(i as u32);
            engine.register_source_index(id, cog.clone());
            net.add_source(id, file.clone(), "frozen");
        }
        (engine, net)
    }

    fn run(
        &self,
        engine: &mut Engine,
        net: &mut SimNet,
        cam: Camera3857,
        have: &[TileCoord],
    ) -> QueryStats {
        engine.submit_native_camera_with_histogram(
            self.inputs(),
            cam,
            self.program.clone(),
            have.to_vec(),
            Some(self.bins),
        );
        net.drive(engine, |e, act| {
            match act {
                Action::NativeStrip {
                    ifd, tx, ty, token, ..
                } => {
                    assert!(!have.contains(&TileCoord { ifd, tx, ty }), "resident strip");
                    e.release(token);
                }
                Action::PlannedGeometry(_) => (),
                a => panic!("{a:?}"),
            }
            Ok(())
        })
        .unwrap()
    }

    // Enumerate the whole resolved IFD including tiles absent from the manifest.
    // Decode values with the TIFF whole-block decoder and evaluate scalar math.
    fn oracle(&self, camera: Camera3857, band_rows: u32) -> (Histogram, Vec<TileCoord>) {
        self.oracle_samples(camera, band_rows, |_| {})
    }

    fn oracle_samples(
        &self,
        camera: Camera3857,
        band_rows: u32,
        mut sample: impl FnMut(f32),
    ) -> (Histogram, Vec<TileCoord>) {
        let sources = self
            .sources
            .iter()
            .enumerate()
            .map(|(i, (cog, _))| (SourceId(i as u32), cog.clone().into()))
            .collect();
        let mut view = plan_native_view(&sources, &self.inputs(), camera).unwrap();
        let cog = &self.sources[0].0;
        let baseline = view.proj_points;
        let masks = view.clip_masks(camera, &sources[&SourceId(0)]).unwrap();
        // Bound extra forward projections by tile perimeter on these fixtures.
        // A pixel-by-pixel planning fallback would fail even on the 512-wide tiles.
        let perimeter: u64 = view
            .tiles
            .iter()
            .filter(|m| m.level == MeshLevel::Fine)
            .map(|m| {
                let r = m.tile.valid_rect;
                2 * (u64::from(r.width()) + u64::from(r.height()))
            })
            .sum();
        assert!(view.proj_points - baseline <= 3 * perimeter);
        let ids: BTreeMap<_, _> = view
            .tiles
            .iter()
            .filter(|m| m.level == MeshLevel::Fine)
            .map(|m| ((m.tile.tx, m.tile.ty), m.tile.tile_id as usize))
            .collect();
        let keys = view.tiles.iter().map(|m| m.tile.coord()).collect();
        let level = view.resolved_ifd as usize;
        let d = &cog.ifds[level];
        let crs = rg_georef::crs_from_geo_keys(&cog.geo_keys).unwrap();
        let (lo, hi, n) = self.bins;
        let [x0, y0, x1, y1] = camera.bounds;
        let mut total = Histogram::new(lo, hi, n);
        let mut bands = vec![0.; self.sources.len()];
        for ty in 0..d.tiles_down {
            for tx in 0..d.tiles_across {
                let mut tile = Histogram::new(lo, hi, n);
                let decoded: Vec<_> = self
                    .sources
                    .iter()
                    .map(|(_, file)| {
                        rg_testkit::oracle::parse_cog(file)
                            .unwrap()
                            .block(level, (tx, ty), BandIndex::new(1).unwrap())
                            .unwrap()
                            .unwrap()
                            .decode_from_slice(file)
                            .unwrap()
                    })
                    .collect();
                let mask = ids.get(&(tx, ty)).map(|&id| &masks[id]);
                let h = d.tile_height.min(d.height - ty * d.tile_height);
                for y_start in (0..h).step_by(band_rows as usize) {
                    let mut strip = Histogram::new(lo, hi, n);
                    for y in y_start..h.min(y_start + band_rows) {
                        for x in 0..d.tile_width.min(d.width - tx * d.tile_width) {
                            let (a, b) = d.pixel_to_crs.forward(
                                f64::from(tx * d.tile_width + x) + 0.5,
                                f64::from(ty * d.tile_height + y) + 0.5,
                            );
                            let inside = crs
                                .transformer_to(&CrsModel::WEB_MERCATOR)
                                .point(a, b)
                                .ok()
                                .is_some_and(|(wx, wy)| {
                                    let wx = unwrap(wx, (x0 + x1) * 0.5);
                                    (x1 - x0 >= WORLD || (x0..=x1).contains(&wx))
                                        && (y0..=y1).contains(&wy)
                                        && wy.abs() <= CAP
                                });
                            let masked = match mask {
                                Some(ClipMask::Full) => true,
                                Some(ClipMask::Rows(rows)) => {
                                    rows.row(y as usize).iter().any(|r| r.contains(&x))
                                }
                                _ => false,
                            };
                            assert_eq!(
                                masked, inside,
                                "camera {camera:?} tile ({tx},{ty}) pixel ({x},{y})"
                            );
                            if !inside {
                                continue;
                            }
                            for (v, block) in bands.iter_mut().zip(&decoded) {
                                let s = block.sample((y * d.tile_width + x) as usize).unwrap();
                                *v = if s.valid {
                                    match s.value {
                                        SampleValue::U16(v) => f32::from(v),
                                        SampleValue::I16(v) => f32::from(v),
                                        SampleValue::F32(v) => v,
                                        t => panic!("{t:?}"),
                                    }
                                } else {
                                    f32::NAN
                                };
                            }
                            let value = (self.scalar)(&bands);
                            if !value.is_finite() {
                                strip.invalid_count += 1;
                            } else {
                                sample(value);
                                strip.valid_count += 1;
                                strip.sum += f64::from(value);
                                let bin = ((value - lo) * (n as f32 / (hi - lo))) as usize;
                                strip.bins[bin.min(n - 1)] += 1;
                            }
                        }
                    }
                    tile.merge(&strip);
                }
                total.merge(&tile);
            }
        }
        (total, keys)
    }
}

fn assert_hist(stats: &QueryStats, oracle: &Histogram) {
    let actual = stats.histogram.as_ref().unwrap();
    assert_eq!(actual.sum.to_bits(), oracle.sum.to_bits());
    assert_eq!(actual, oracle);
}

#[test]
fn projected_curves_and_antimeridian_match_every_native_center() {
    let geo = CrsModel::from_epsg(4326).unwrap();
    for (code, lon, lat) in [(3413, 13.224009, 78.622254), (3031, 179.98, -75.)] {
        let src = CrsModel::from_epsg(u32::from(code)).unwrap();
        let (a, b) = geo.transformer_to(&src).point(lon, lat).ok().unwrap();
        let (x, y) = geo
            .transformer_to(&CrsModel::WEB_MERCATOR)
            .point(lon, lat)
            .ok()
            .unwrap();
        let cog = if code == 3413 {
            parse_cog(TIFF).unwrap()
        } else {
            grid(code, [a, b], 24000.)
        };
        let scene = Scene::single(cog, TIFF);
        let cam = view(x + 2. * WORLD, y, 350, 271, 95.);
        let cfg = Config::default();
        let (oracle, _) = scene.oracle(cam, cfg.streaming_band_rows);
        assert!((1..1024 * 1024).contains(&(oracle.valid_count + oracle.invalid_count)));
        for seed in [17, 3721] {
            let (mut engine, mut net) = scene.engine(seed, cfg);
            assert_hist(&scene.run(&mut engine, &mut net, cam, &[]), &oracle);
        }
    }
}

#[test]
fn rotated_viewport_sketch_matches_sorted_pixels_across_seeds_and_resident_pans() {
    let geo = CrsModel::from_epsg(4326).unwrap();
    let raw: Vec<u8> = (0..96 * 96)
        .flat_map(|i| {
            let v = if i % 53 == 0 {
                f32::NAN
            } else {
                (i % 311) as f32 * 0.375 - 62.75
            };
            v.to_le_bytes()
        })
        .collect();
    for (code, lon, lat) in [(3413, 15., 78.), (3031, 112., -72.), (32610, -122.4, 37.7)] {
        let crs = CrsModel::from_epsg(u32::from(code)).unwrap();
        let (x, y) = geo.transformer_to(&crs).point(lon, lat).ok().unwrap();
        let bytes = encode_geotiff_f32_with_options(
            96,
            96,
            &raw,
            [x - 480., y - 480., x + 480., y + 480.],
            code,
            false,
            GeoTiffWriteOptions {
                tile_size: Some(32),
                ..Default::default()
            },
        )
        .to_vec();
        let mut cog = parse_cog(&bytes).unwrap();
        let d = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
        d.pixel_to_crs = Affine2D::from_gdal([x - 48. * 14., 8., 6., y + 48. * 2., 6., -8.]);
        d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
        let scene = Scene::single(cog, &bytes);
        let (wx, wy) = geo
            .transformer_to(&CrsModel::WEB_MERCATOR)
            .point(lon, lat)
            .ok()
            .unwrap();
        let res = 6. / lat.to_radians().cos();
        let start = view(wx, wy, 240, 240, res);
        let pan = view(wx + 3. * res, wy, 151, 123, res);
        let cfg = Config::default();
        let (_, have) = scene.oracle(start, cfg.streaming_band_rows);
        let mut samples = Vec::new();
        let (hist, _) = scene.oracle_samples(pan, cfg.streaming_band_rows, |v| samples.push(v));
        samples.sort_by(f32::total_cmp);
        assert!(hist.valid_count > 100 && hist.invalid_count > 0);
        let mut baseline = None;
        for seed in [13, 5281, 73147] {
            let (mut cold, mut net) = scene.engine(seed, cfg);
            let stats = scene.run(&mut cold, &mut net, pan, &[]);
            assert_hist(&stats, &hist);
            let sketch = stats.sketch.unwrap();
            assert_eq!(
                (sketch.valid_count(), sketch.invalid_count()),
                (hist.valid_count, hist.invalid_count)
            );
            assert_eq!(
                (sketch.min_val, sketch.max_val),
                (f64::from(samples[0]), f64::from(*samples.last().unwrap()))
            );
            for q in [0.02, 0.50, 0.98] {
                let truth = samples[(q * (samples.len() - 1) as f64).floor() as usize];
                let estimate = sketch.quantile(q).unwrap();
                assert!(
                    (estimate - truth).abs() <= 0.005 * truth.abs(),
                    "EPSG:{code} p={q}: {estimate} vs {truth}"
                );
            }
            if let Some(ref expected) = baseline {
                assert_eq!(&sketch, expected);
            }
            let (mut warm, mut net) = scene.engine(seed + 1, cfg);
            scene.run(&mut warm, &mut net, start, &[]);
            let resident = scene.run(&mut warm, &mut net, pan, &have);
            assert_eq!(
                (resident.http_block_fetches, resident.native.strips),
                (0, 0)
            );
            assert_hist(&resident, &hist);
            assert_eq!(resident.sketch.as_ref(), Some(&sketch));
            baseline = Some(sketch);
        }
    }
}

#[test]
fn world_copies_and_coarse_underlay_never_duplicate_fine_samples() {
    let scene = Scene::single(parse_cog(GRADIENT).unwrap(), GRADIENT);
    let cfg = Config::default();
    for (bounds, width, expected) in [
        ([1004.5, 1950.5, 1052.5, 1983.5], 100, 49 * 34),
        (
            [1004.5 + 2. * WORLD, 1950.5, 1052.5 + 2. * WORLD, 1983.5],
            100,
            49 * 34,
        ),
        ([-WORLD, 1950.5, WORLD, 1983.5], 512, 64 * 34),
        ([1000., 2300., 1064., 2310.], 100, 0),
    ] {
        let cam = Camera3857 {
            bounds,
            width,
            height: 100,
        };
        let (oracle, keys) = scene.oracle(cam, cfg.streaming_band_rows);
        assert_eq!(oracle.valid_count + oracle.invalid_count, expected);
        if expected > 0 {
            assert_eq!(
                keys.iter().map(|k| k.ifd).collect::<BTreeSet<_>>(),
                BTreeSet::from([0, 1])
            );
        }
        let (mut engine, mut net) = scene.engine(923, cfg);
        assert_hist(&scene.run(&mut engine, &mut net, cam, &[]), &oracle);
    }
}

fn sentinel_band(nir: bool) -> Vec<u8> {
    let spec = GeoTiffSpec {
        width: 570,
        height: 410,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: Some("0"),
        bbox: [550000., 4175900., 555700., 4180000.],
        epsg: 32610,
    };
    let options = GeoTiffWriteOptions {
        tile_size: Some(512),
        compression: rg_testkit::Compression::Deflate,
        ..Default::default()
    };
    write_geotiff_with_options(&spec, options, |out| {
        for i in 0..spec.width * spec.height {
            let value: u16 = if (i + u32::from(nir)) % 23 == 0 {
                0
            } else if i % 17 == 0 {
                1000
            } else if nir {
                (1230 + i % 4007) as u16
            } else {
                (880 + i % 811) as u16
            };
            out.extend(value.to_le_bytes());
        }
    })
    .to_vec()
}

fn sentinel_scene() -> Scene {
    Scene {
        sources: [false, true]
            .map(sentinel_band)
            .into_iter()
            .map(|b| (parse_cog(&b).unwrap(), b))
            .collect(),
        program: Program::compile(&Expr::norm_diff(
            Expr::band_scaled(1, 1., -1000.),
            Expr::band_scaled(0, 1., -1000.),
        ))
        .unwrap(),
        scalar: |bands| {
            let (r, n) = (bands[0] - 1000., bands[1] - 1000.);
            if r + n == 0. {
                f32::NAN
            } else {
                (n - r) / (n + r)
            }
        },
        bins: (-1., 1., 73),
    }
}

#[test]
fn sentinel_ndvi_resident_pan_matches_cold_with_invalids_and_partial_chunks() {
    let scene = sentinel_scene();
    let (x, y) = CrsModel::from_epsg(32610)
        .unwrap()
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(553300., 4178000.)
        .ok()
        .unwrap();
    let before = view(x, y, 520, 450, 14.);
    let pan = view(x + 540., y - 120., 520, 450, 14.);
    let cfg = Config::default();
    let (first, have) = scene.oracle(before, cfg.streaming_band_rows);
    let (oracle, _) = scene.oracle(pan, cfg.streaming_band_rows);
    assert!(oracle.invalid_count > 0 && oracle.valid_count > 0);
    assert_ne!(first, oracle);
    for seed in [1, 9743, 75331] {
        let (mut engine, mut net) = scene.engine(seed, cfg);
        assert_hist(&scene.run(&mut engine, &mut net, before, &[]), &first);
        let resident = scene.run(&mut engine, &mut net, pan, &have);
        assert_eq!(
            (resident.http_block_fetches, resident.native.strips),
            (0, 0)
        );
        assert_hist(&resident, &oracle);
        let (mut engine, mut net) = scene.engine(seed + 1, cfg);
        assert_hist(&scene.run(&mut engine, &mut net, pan, &[]), &oracle);
    }
}

#[test]
fn evicted_blocks_use_full_tile_cache_and_refetch_partial_tiles_without_strips() {
    let mut scene = Scene::single(parse_cog(GRADIENT).unwrap(), GRADIENT);
    let cfg = Config {
        retain_warm: false,
        ..Default::default()
    };
    let full = view(1032., 1968., 100, 100, 1.);
    let pan = view(1032., 1968., 81, 63, 1.);
    let (first, have) = scene.oracle(full, cfg.streaming_band_rows);
    let (oracle, _) = scene.oracle(pan, cfg.streaming_band_rows);
    let (mut e, mut net) = scene.engine(9124, cfg);
    assert_hist(&scene.run(&mut e, &mut net, full, &[]), &first);
    let hit = scene.run(&mut e, &mut net, full, &have);
    assert_eq!((hit.native.tiles_scheduled, hit.http_block_fetches), (0, 0));
    assert_hist(&hit, &first);
    assert_eq!(
        hit.sketch.as_ref().unwrap().valid_count(),
        first.valid_count
    );
    // Move both horizontal edges strictly past the first and last row centers.
    let pan = Camera3857 {
        bounds: [
            pan.bounds[0],
            pan.bounds[1] + 0.1,
            pan.bounds[2],
            pan.bounds[3] - 0.1,
        ],
        ..pan
    };
    let (clipped, _) = scene.oracle(pan, cfg.streaming_band_rows);
    assert_ne!(clipped, oracle);
    let miss = scene.run(&mut e, &mut net, pan, &have);
    assert!(miss.http_block_fetches > 0);
    assert_eq!(miss.native.strips, 0);
    assert_hist(&miss, &clipped);
    scene.program = Program::compile(&Expr::add(Expr::constant(11.), Expr::band(0))).unwrap();
    scene.scalar = |v| v[0] + 11.;
    scene.bins = (5., 180., 39);
    let (changed, _) = scene.oracle(full, cfg.streaming_band_rows);
    assert_hist(&scene.run(&mut e, &mut net, full, &have), &changed);
}

#[test]
fn cached_sketch_only_matches_dual_port_with_evicted_blocks() {
    let scene = Scene::single(parse_cog(GRADIENT).unwrap(), GRADIENT);
    let cam = view(1032., 1968., 100, 100, 1.);
    let cfg = Config {
        retain_warm: false,
        ..Default::default()
    };
    let (_, have) = scene.oracle(cam, cfg.streaming_band_rows);
    let (mut dual, mut net) = scene.engine(15, cfg);
    let expected = scene.run(&mut dual, &mut net, cam, &[]).sketch.unwrap();
    let (mut engine, mut net) = scene.engine(26, cfg);
    for keys in [vec![], have] {
        let resident = !keys.is_empty();
        engine.submit_native_camera_with_sketch(
            scene.inputs(),
            cam,
            scene.program.clone(),
            keys,
            None,
        );
        let stats = net
            .drive(&mut engine, |e, action| {
                if let Action::NativeStrip { token, .. } = action {
                    e.release(token);
                }
                Ok(())
            })
            .unwrap();
        assert!(stats.histogram.is_none());
        assert_eq!(stats.sketch.as_ref(), Some(&expected));
        if resident {
            assert_eq!(
                (
                    stats.http_block_fetches,
                    stats.native.strips,
                    stats.native.tiles_scheduled
                ),
                (0, 0, 0)
            );
        }
    }
}

#[test]
fn cancellation_sensitive_sum_uses_physical_tile_order_with_mixed_residency() {
    let mut raw = Vec::new();
    for y in 0..64 {
        for x in 0..64 {
            let value: f32 = match (x, y) {
                (0, 0) => 1e25,
                (32, 0) => -1e25,
                _ => 1.,
            };
            raw.extend(value.to_le_bytes());
        }
    }
    let bytes = encode_geotiff_f32_with_options(
        64,
        64,
        &raw,
        [1000., 1000., 1064., 1064.],
        3857,
        false,
        GeoTiffWriteOptions {
            tile_size: Some(32),
            ..Default::default()
        },
    )
    .to_vec();
    let scene = Scene::single(parse_cog(&bytes).unwrap(), &bytes);
    let cfg = Config::default();
    let cam = view(1050., 1010., 128, 128, 1.);
    let pan = view(1027., 1010., 64, 128, 1.);
    let (first, have) = scene.oracle(cam, cfg.streaming_band_rows);
    let (expected, _) = scene.oracle(pan, cfg.streaming_band_rows);
    // Top tiles cancel. Both bottom tiles must be added afterwards, even when
    // the closer bottom tiles finish first and only one top tile is cached.
    assert_eq!(first.sum, 2048.);
    assert_eq!(expected.sum, 1888.);
    for seed in [71, 892, 12345] {
        let (mut e, mut net) = scene.engine(seed, cfg);
        assert_hist(&scene.run(&mut e, &mut net, pan, &have[..1]), &expected);
        let (mut e, mut net) = scene.engine(seed, cfg);
        assert_hist(&scene.run(&mut e, &mut net, cam, &[]), &first);
        assert_hist(&scene.run(&mut e, &mut net, pan, &have), &expected);
    }
}

#[test]
fn cap_cutting_a_pole_containing_tile_matches_the_pixel_oracle() {
    let cfg = Config::default();
    let scene = Scene::single(grid(3413, [320000., -320000.], 1_800_000.), TIFF);
    let cam = view(0., CAP, 512, 128, 85000.);
    let (oracle, _) = scene.oracle(cam, cfg.streaming_band_rows);
    assert!((1..1024 * 1024).contains(&(oracle.valid_count + oracle.invalid_count)));
    let (mut e, mut net) = scene.engine(373, cfg);
    assert_hist(&scene.run(&mut e, &mut net, cam, &[]), &oracle);
}

#[test]
fn camera_edges_include_ties_and_distinguish_adjacent_floats() {
    let scene = Scene::single(parse_cog(GRADIENT).unwrap(), GRADIENT);
    let cfg = Config::default();
    for shift in [0., 2. * WORLD] {
        let tie = 1040.5 + shift;
        for (right, cols) in [(tie.next_down(), 10), (tie, 11), (tie.next_up(), 11)] {
            let cam = Camera3857 {
                bounds: [1030.5 + shift, 1960.5, right, 1969.5],
                width: 64,
                height: 64,
            };
            let (oracle, _) = scene.oracle(cam, cfg.streaming_band_rows);
            assert_eq!(oracle.valid_count + oracle.invalid_count, 10 * cols);
            let (mut e, mut net) = scene.engine(19, cfg);
            assert_hist(&scene.run(&mut e, &mut net, cam, &[]), &oracle);
        }
    }
}

#[test]
fn geographic_grid_spanning_antimeridian_counts_both_sides_once() {
    let values: Vec<_> = (0..64 * 32)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let bytes = encode_geotiff_f32_with_options(
        64,
        32,
        &values,
        [179., 10., 181., 11.],
        4326,
        false,
        GeoTiffWriteOptions {
            tile_size: Some(32),
            ..Default::default()
        },
    )
    .to_vec();
    let scene = Scene::single(parse_cog(&bytes).unwrap(), &bytes);
    let crs = CrsModel::from_epsg(4326).unwrap();
    let (_, y) = crs
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(180., 10.5)
        .ok()
        .unwrap();
    let cfg = Config::default();
    let mut previous = None;
    for x in [CAP, -CAP] {
        let cam = view(x, y, 90, 60, 1200.);
        let (oracle, _) = scene.oracle(cam, cfg.streaming_band_rows);
        assert!((1..2048).contains(&oracle.valid_count));
        if let Some(other) = &previous {
            assert_eq!(other, &oracle);
        }
        let (mut e, mut net) = scene.engine(7, cfg);
        assert_hist(&scene.run(&mut e, &mut net, cam, &[]), &oracle);
        previous = Some(oracle);
    }
}

#[test]
fn nonfinite_and_division_by_zero_match_native_display_and_histogram() {
    let values = [
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.,
        0.5,
        -2.,
        1.,
        4.,
    ];
    let raw: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    let bytes = encode_geotiff_f32_with_options(
        8,
        1,
        &raw,
        [10., 1., 18., 2.],
        3857,
        false,
        GeoTiffWriteOptions::default(),
    )
    .to_vec();
    let mut scene = Scene::single(parse_cog(&bytes).unwrap(), &bytes);
    // The division gives masked zero denominators; multiplication preserves
    // non-finite expression results on otherwise valid input lanes.
    for divide in [false, true] {
        let expr = if divide {
            Expr::div(Expr::band(0), Expr::abs(Expr::band(0)))
        } else {
            Expr::band(0)
        };
        scene.program = Program::compile(&expr).unwrap();
        let expected = values.map(|v| if divide { v / v.abs() } else { v });
        let (mut e, mut net) = scene.engine(2, Config::default());
        let cam = view(14., 1.5, 16, 8, 1.);
        e.submit_native_camera_with_histogram(
            scene.inputs(),
            cam,
            scene.program.clone(),
            vec![],
            Some(scene.bins),
        );
        let mut pixels = 0;
        let stats = net
            .drive(&mut e, |e, act| {
                if let Action::NativeStrip { data, token, .. } = act {
                    for (texel, v) in data.chunks_exact(4).zip(expected) {
                        let word = u32::from_le_bytes(texel.try_into().unwrap());
                        let shown = rg_core::r32ui::decode(word).map(f32::to_bits);
                        assert_eq!(shown, v.is_finite().then_some(v.to_bits()));
                        pixels += 1;
                    }
                    e.release(token);
                }
                Ok(())
            })
            .unwrap();
        let hist = stats.histogram.unwrap();
        let valid: Vec<_> = expected.into_iter().filter(|v| v.is_finite()).collect();
        assert_eq!(pixels, 8);
        assert_eq!(hist.valid_count, valid.len() as u64);
        assert_eq!(hist.invalid_count, 8 - hist.valid_count);
        assert_eq!(
            hist.sum.to_bits(),
            valid.into_iter().map(f64::from).sum::<f64>().to_bits()
        );
    }
}

#[test]
fn histogram_only_runs_at_exact_block_budget_and_finishes_on_last_unit() {
    let scene = Scene::single(parse_cog(GRADIENT).unwrap(), GRADIENT);
    // Each fine block is 32x32 16-bit samples. A display strip would exceed this budget.
    let cfg = Config {
        arena_bytes: 32 * 32 * 2,
        streaming_band_rows: 32,
        ..Default::default()
    };
    let cam = view(1016., 1984., 20, 20, 1.);
    let (oracle, have) = scene.oracle(cam, cfg.streaming_band_rows);
    let (mut e, mut net) = scene.engine(51, cfg);
    let first = scene.run(&mut e, &mut net, cam, &have);
    assert_hist(&first, &oracle);
    assert_eq!(first.peak_arena_bytes, cfg.arena_bytes);
    assert_eq!((first.units_emitted, first.native.strips), (0, 0));
    e.submit_native_camera_with_histogram(
        scene.inputs(),
        cam,
        scene.program.clone(),
        have,
        Some(scene.bins),
    );
    assert!(matches!(e.poll(WorkBudget(1)), Action::PlannedGeometry(_)));
    let Action::Done { stats, .. } = e.poll(WorkBudget(1)) else {
        panic!("last warm histogram unit did not finish")
    };
    assert_hist(&stats, &oracle);
}

#[test]
fn projected_edges_resolve_one_ulp_at_a_native_center() {
    let raw: Vec<_> = (0..64 * 64)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let geo = CrsModel::from_epsg(4326).unwrap();
    for (code, lon, lat) in [
        (3413, 15., 78.),
        (3031, 179.98, -75.),
        (32610, -122.4, 37.7),
        (5070, -105., 40.),
    ] {
        let crs = CrsModel::from_epsg(u32::from(code)).unwrap();
        let (x, y) = geo.transformer_to(&crs).point(lon, lat).ok().unwrap();
        let bytes = encode_geotiff_f32_with_options(
            64,
            64,
            &raw,
            [x - 320., y - 320., x + 320., y + 320.],
            code,
            false,
            GeoTiffWriteOptions {
                tile_size: Some(32),
                ..Default::default()
            },
        )
        .to_vec();
        let cog = parse_cog(&bytes).unwrap();
        let (a, b) = cog.ifds[0].pixel_to_crs.forward(24.5, 27.5);
        let (wx, wy) = crs
            .transformer_to(&CrsModel::WEB_MERCATOR)
            .point(a, b)
            .ok()
            .unwrap();
        let scene = Scene::single(cog, &bytes);
        for right in [wx.next_down(), wx, wx.next_up()] {
            let cam = Camera3857 {
                bounds: [wx - 600., wy - 300., right, wy + 300.],
                width: 80,
                height: 80,
            };
            let (oracle, _) = scene.oracle(cam, 16);
            let (mut e, mut net) = scene.engine(5, Config::default());
            assert_hist(&scene.run(&mut e, &mut net, cam, &[]), &oracle);
        }
    }
}

#[test]
fn source_replacement_recomputes_histograms_from_new_block_bytes() {
    let make = |value: f32| {
        let raw = value.to_le_bytes().repeat(32 * 32);
        let bytes = encode_geotiff_f32_with_options(
            32,
            32,
            &raw,
            [0., 0., 32., 32.],
            3857,
            false,
            GeoTiffWriteOptions {
                tile_size: Some(32),
                ..Default::default()
            },
        )
        .to_vec();
        Scene::single(parse_cog(&bytes).unwrap(), &bytes)
    };
    let a = make(1.);
    let cam = view(16., 16., 64, 64, 1.);
    let cfg = Config::default();
    let (mut engine, mut net) = a.engine(9, cfg);
    let (expected, have) = a.oracle(cam, cfg.streaming_band_rows);
    assert_hist(&a.run(&mut engine, &mut net, cam, &[]), &expected);
    assert_eq!(
        a.run(&mut engine, &mut net, cam, &have).http_block_fetches,
        0
    );
    let b = make(3.);
    engine.register_source_index(SourceId(0), b.sources[0].0.clone());
    net.add_source(SourceId(0), b.sources[0].1.clone(), "new-revision");
    let (expected, _) = b.oracle(cam, cfg.streaming_band_rows);
    let fresh = b.run(&mut engine, &mut net, cam, &have);
    assert!(fresh.http_block_fetches > 0);
    assert_hist(&fresh, &expected);
}

// Drive fetches by hand so a GET can outlive the query that issued it.
fn drive_manually(
    engine: &mut Engine,
    file: &[u8],
    inflight: &mut Vec<(FetchId, usize, usize)>,
    chunk: usize,
) -> QueryStats {
    loop {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id, offset, len, ..
            } => {
                inflight.push((id, offset as usize, (offset + len) as usize));
            }
            Action::Cancel { id } => inflight.retain(|f| f.0 != id),
            Action::NativeStrip { token, .. } => engine.release(token),
            Action::PlannedGeometry(_) | Action::Yield => {}
            Action::Done { stats, .. } => return stats,
            Action::Idle => {
                // Feed the newest GET first so arrival order differs from issue order.
                let (id, at, end) = inflight.pop().expect("idle with no network work");
                let next = (at + chunk).min(end);
                engine.ingest_bytes(id, &file[at..next]).unwrap();
                if next == end {
                    engine.fetch_end(id, Ok(()));
                } else {
                    inflight.insert(0, (id, next, end));
                }
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn first_paint_splits_and_reattached_ranges_keep_histograms_bit_exact() {
    // A four-tile uncompressed level lets HTTP/2 isolate and split the first
    // visible tile. GRADIENT adds a coarse underlay whose units must not count.
    let raw: Vec<_> = (0..64 * 64)
        .flat_map(|i| (((i * 37) % 900) as f32 + 0.25).to_le_bytes())
        .collect();
    let flat = encode_geotiff_f32_with_options(
        64,
        64,
        &raw,
        [1000., 1000., 1640., 1640.],
        3857,
        false,
        GeoTiffWriteOptions {
            tile_size: Some(32),
            ..Default::default()
        },
    )
    .to_vec();
    let cases = [
        (
            GRADIENT.to_vec(),
            [1004.5, 1950.5, 1052.5, 1983.5],
            BTreeSet::from([0, 1]),
        ),
        (flat, [1001., 1003., 1637., 1631.], BTreeSet::from([0])),
    ];
    let cfg = Config::default();
    for (file, bounds, levels) in cases {
        let scene = Scene::single(parse_cog(&file).unwrap(), &file);
        let cam = Camera3857 {
            bounds,
            width: 100,
            height: 100,
        };
        let (oracle, keys) = scene.oracle(cam, cfg.streaming_band_rows);
        assert_eq!(keys.iter().map(|k| k.ifd).collect::<BTreeSet<_>>(), levels);
        assert!(oracle.valid_count > 0);
        // DDSketch buckets and moment groups are integers, so every arrival order
        // must reproduce the first run's sketch exactly, including f64 moments.
        let mut reference: Option<String> = None;
        let mut same_sketch = |stats: &QueryStats| {
            let sketch = stats.sketch.as_ref().expect("camera sketch");
            assert_eq!(sketch.valid_count(), oracle.valid_count);
            let key = format!("{sketch:?}");
            assert_eq!(reference.get_or_insert_with(|| key.clone()), &key);
        };
        let transports = [
            None,
            Some(rg_exec::Transport::Http1 { connections: 6 }),
            Some(rg_exec::Transport::Multiplexed),
        ];
        for transport in transports {
            let engine = || {
                let mut e = Engine::new(cfg);
                e.register_source_index(SourceId(0), scene.sources[0].0.clone());
                if let Some(t) = transport {
                    e.set_transport(SourceId(0), 1, t);
                }
                e
            };
            let submit = |e: &mut Engine| {
                e.submit_native_camera_with_histogram(
                    scene.inputs(),
                    cam,
                    scene.program.clone(),
                    vec![],
                    Some(scene.bins),
                )
            };
            for chunk in [7, 333, 1 << 20] {
                // Cold. On HTTP/2 the first tile arrives over two split GETs.
                let mut e = engine();
                submit(&mut e);
                let cold = drive_manually(&mut e, &file, &mut Vec::new(), chunk);
                assert_hist(&cold, &oracle);
                same_sketch(&cold);
                if levels.len() == 1 && transport == Some(rg_exec::Transport::Multiplexed) {
                    assert!(cold.http_block_fetches >= 3, "first paint split expected");
                }

                // Supersede mid-body. The replacement reattaches the retained GETs.
                let mut e = engine();
                submit(&mut e);
                let mut inflight = Vec::new();
                loop {
                    match e.poll(WorkBudget::UNLIMITED) {
                        Action::Fetch {
                            id, offset, len, ..
                        } => inflight.push((id, offset as usize, (offset + len) as usize)),
                        Action::PlannedGeometry(_) => {}
                        Action::Idle => break,
                        other => panic!("{other:?}"),
                    }
                }
                for f in &mut inflight {
                    let half = f.1 + (f.2 - f.1) / 2;
                    e.ingest_bytes(f.0, &file[f.1..half]).unwrap();
                    f.1 = half;
                }
                let issued = inflight.len() as u32;
                submit(&mut e);
                let retained = drive_manually(&mut e, &file, &mut inflight, chunk);
                assert_hist(&retained, &oracle);
                same_sketch(&retained);
                assert!(retained.http_block_fetches + issued <= cold.http_block_fetches + 1);
                assert!(retained.bytes_ingested_blocks < cold.bytes_ingested_blocks);
            }
        }
    }
}

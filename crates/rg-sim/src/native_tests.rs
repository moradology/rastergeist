//! Native output is compared with rg-testkit's whole-block oracle and scalar expressions.
use super::*;
use rg_core::Affine2D;
use rg_core::{PixelFormat, Rect, TileCoord, r32ui};
use rg_exec::{Config, ExecError, NativeQuerySpec, NativeRgbQuerySpec, NativeTileSpec};
use rg_expr::{Expr, Program};
use rg_format::{CogIndex, parse_cog};
use rg_plan::NativeTileMode;
use rg_plan::{InputBinding, PlanError, resolve_common_grid};
use rg_testkit::Compression;
use rg_testkit::geotiff::*;
use rg_testkit::oracle::{BandIndex, SampleValue};

fn fixture(
    size: u32,
    tile: u32,
    bands: u16,
    layout: GeoTiffLayout,
    bias: u16,
    codec: Compression,
) -> Vec<u8> {
    let spec = GeoTiffSpec {
        width: size,
        height: size,
        sample: GeoTiffSample::U16,
        bands,
        layout,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &vec![0; bands as usize - 1],
        sample_format_tag: true,
        nodata: Some("65535"),
        bbox: [0., 0., size as f64, size as f64],
        epsg: 3857,
    };
    let options = GeoTiffWriteOptions {
        compression: codec,
        tile_size: Some(tile),
        ..Default::default()
    };
    let pixels = size * size;
    write_geotiff_with_options(&spec, options, |buf| {
        for i in 0..pixels * u32::from(bands) {
            let (px, band) = match layout {
                GeoTiffLayout::Chunky => (i / u32::from(bands), i % u32::from(bands)),
                GeoTiffLayout::Planar => (i % pixels, i / pixels),
            };
            let n = px + 37 * band + u32::from(bias);
            let value = if n % 31 == 0 {
                u16::MAX
            } else {
                (n.wrapping_mul(n + 1) % 31001) as u16
            };
            buf.extend_from_slice(&value.to_le_bytes());
        }
    })
    .to_vec()
}

fn single(size: u32, tile: u32, bias: u16, codec: Compression) -> Vec<u8> {
    fixture(size, tile, 1, GeoTiffLayout::Chunky, bias, codec)
}

// Modify a scalar SHORT/LONG tag in the generated little-endian Classic TIFF's first IFD.
fn set_tag(file: &mut [u8], tag: u16, value: u32) {
    let ifd = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(file[ifd..ifd + 2].try_into().unwrap()) as usize;
    let entry = file[ifd + 2..][..count * 12]
        .chunks_exact_mut(12)
        .find(|e| e[..2] == tag.to_le_bytes())
        .unwrap();
    assert_eq!(entry[4..8], 1u32.to_le_bytes());
    entry[8..12].copy_from_slice(&value.to_le_bytes());
}

fn binding(source: u32, band: u16) -> InputBinding {
    InputBinding::auto(SourceId(source), band)
}

fn query(
    cog: &CogIndex,
    coords: &[(u32, u32)],
    inputs: Vec<InputBinding>,
    expr: Expr,
) -> NativeQuerySpec {
    let ifd = cog.full_res();
    let tiles = coords
        .iter()
        .enumerate()
        .map(|(i, &(tx, ty))| {
            let x = tx * ifd.tile_width;
            let y = ty * ifd.tile_height;
            NativeTileSpec {
                tile_id: 10 + i as u32,
                primary_ifd: 0,
                tx,
                ty,
                valid_rect: Rect::new(
                    x,
                    y,
                    (x + ifd.tile_width).min(ifd.width),
                    (y + ifd.tile_height).min(ifd.height),
                ),
            }
        })
        .collect();
    NativeQuerySpec {
        tiles,
        inputs,
        program: Program::compile(&expr).unwrap(),
        output_format: PixelFormat::R32ui,
        have: Vec::new(),
        band_rows: 16,
    }
}

// Validate the strip ABI and row sequence before assembling each tile's valid interior.
fn native_strips(
    files: &[Vec<u8>],
    spec: &NativeQuerySpec,
    seed: u64,
) -> (BTreeMap<u32, Vec<u8>>, QueryStats) {
    let mut net = SimNet::new(seed, 37, 2003);
    for (i, file) in files.iter().enumerate() {
        net.add_source(SourceId(i as u32), file.clone(), "v1");
    }
    let mut engine = Engine::new(cold_block_config());
    let qid = engine.submit_native(spec.clone());
    let mut results: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    let stats = net
        .drive(&mut engine, |engine, action| {
            let Action::NativeStrip {
                query,
                tile_id,
                ifd,
                tx,
                ty,
                row_start,
                row_count,
                tile_w,
                tile_h,
                format,
                data,
                token,
            } = action
            else {
                panic!("{action:?}")
            };
            let tile = spec.tiles.iter().find(|t| t.tile_id == tile_id).unwrap();
            assert_eq!(query, qid);
            assert_eq!(TileCoord { ifd, tx, ty }, tile.coord());
            assert_eq!(
                (tile_w, tile_h),
                (tile.valid_rect.width(), tile.valid_rect.height())
            );
            assert_eq!(row_count, spec.band_rows.min(tile_h - row_start));
            assert_eq!(format, PixelFormat::R32ui);
            assert_eq!(data.as_ptr().align_offset(4), 0);
            let out = results.entry(tile_id).or_default();
            assert_eq!(out.len(), (row_start * tile_w * 4) as usize);
            assert_eq!(data.len(), (row_count * tile_w * 4) as usize);
            out.extend_from_slice(&data);
            engine.release(token);
            Ok(())
        })
        .unwrap();
    assert_eq!(stats.native.warp_calls, 0);
    assert_eq!(stats.native.warp_px, 0);
    (results, stats)
}

fn compare(
    files: &[Vec<u8>],
    spec: &NativeQuerySpec,
    seed: u64,
    scalar: impl Fn(&[Option<f32>]) -> Option<f32>,
) -> QueryStats {
    let oracle_indices: Vec<_> = files
        .iter()
        .map(|file| rg_testkit::oracle::parse_cog(file).unwrap())
        .collect();
    let indices: Vec<_> = files.iter().map(|file| parse_cog(file).unwrap()).collect();
    let (results, stats) = native_strips(files, spec, seed);
    for tile in &spec.tiles {
        let decoded: Vec<_> = spec
            .inputs
            .iter()
            .map(|b| {
                let src = b.source.0 as usize;
                oracle_indices[src]
                    .block(0, (tile.tx, tile.ty), BandIndex::new(b.band + 1).unwrap())
                    .unwrap()
                    .map(|block| block.decode_from_slice(&files[src]).unwrap())
            })
            .collect();
        let out = &results[&tile.tile_id];
        assert_eq!(out.len(), tile.valid_rect.area() as usize * 4);
        let physical_width = indices[0].full_res().tile_width;
        let width = tile.valid_rect.width();
        let mut samples = vec![None; decoded.len()];
        for (i, bytes) in out.chunks_exact(4).enumerate() {
            let x = i as u32 % width;
            let y = i as u32 / width;
            for (sample, band) in samples.iter_mut().zip(&decoded) {
                *sample = band.as_ref().and_then(|d| {
                    let s = d.sample((y * physical_width + x) as usize).unwrap();
                    let SampleValue::U16(v) = s.value else {
                        panic!("invalid fixture type")
                    };
                    s.valid.then_some(f32::from(v))
                });
            }
            let expected = scalar(&samples).filter(|v| v.is_finite());
            let word = u32::from_le_bytes(bytes.try_into().unwrap());
            let actual = r32ui::decode(word).map(f32::to_bits);
            assert_eq!(
                actual,
                expected.map(f32::to_bits),
                "tile {} ({x},{y})",
                tile.tile_id
            );
        }
    }
    stats
}

#[test]
fn identity_geotiff_preserves_bits_in_odd_corner_strips_and_warped_patches() {
    use pure_proj::CrsModel;
    use rg_exec::OutputSpec;
    use rg_kernel::ResampleMode;
    use rg_plan::ReprojTarget;

    // The bottom-right tile stores 32x32 samples but only 21x19 belong to the image.
    const W: u32 = 53;
    const H: u32 = 51;
    const TILE: u32 = 32;
    let values = [
        -0.0,
        0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
        f32::MAX,
        125.25,
        2345.75,
        4000.0,
        -1.0,
        -0.375,
        0.625,
        1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let sample = |x, y| values[((y * W + x) as usize) % values.len()];
    let corner = Rect::new(TILE, TILE, W, H);
    let check_corner = |bytes: &[u8]| {
        assert_eq!(bytes.len(), corner.area() as usize * 4);
        for (i, texel) in bytes.chunks_exact(4).enumerate() {
            let x = corner.x0 + i as u32 % corner.width();
            let y = corner.y0 + i as u32 / corner.width();
            let v = sample(x, y);
            let word = u32::from_le_bytes(texel.try_into().unwrap());
            assert_eq!(
                r32ui::decode(word).map(f32::to_bits),
                v.is_finite().then_some(v.to_bits()),
                "pixel ({x},{y})"
            );
        }
    };

    for dtype in [GeoTiffSample::F32, GeoTiffSample::F64] {
        let spec = GeoTiffSpec {
            width: W,
            height: H,
            sample: dtype,
            bands: 1,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata: None,
            bbox: [0., 0., f64::from(W), f64::from(H)],
            epsg: 3857,
        };
        let options = GeoTiffWriteOptions {
            tile_size: Some(TILE),
            ..Default::default()
        };
        let file = write_geotiff_with_options(&spec, options, |buf| {
            for y in 0..H {
                for x in 0..W {
                    let v = sample(x, y);
                    match dtype {
                        GeoTiffSample::F32 => buf.extend_from_slice(&v.to_le_bytes()),
                        GeoTiffSample::F64 => buf.extend_from_slice(&f64::from(v).to_le_bytes()),
                        _ => unreachable!(),
                    }
                }
            }
        });
        let cog = parse_cog(&file).unwrap();
        let native = query(&cog, &[(1, 1)], vec![binding(0, 0)], Expr::band(0));
        assert_eq!(native.tiles[0].valid_rect, corner);
        let file = file.to_vec();
        let (tiles, direct) = native_strips(std::slice::from_ref(&file), &native, 17);
        assert_eq!((direct.native.rows, direct.native.strips), (19, 2));
        check_corner(&tiles[&native.tiles[0].tile_id]);

        // Nearest on the same pixel grid exercises warp assembly without mixing adjacent samples.
        let target = ReprojTarget {
            dst_crs: CrsModel::from_epsg(3857).unwrap(),
            dst_pixel_to_crs: Affine2D::from_gdal([32., 1., 0., 19., 0., -1.]),
            width: corner.width(),
            height: corner.height(),
            patch_size: 16,
            resample_halo: 1,
        };
        let warped = QuerySpec {
            inputs: vec![InputBinding::fixed(SourceId(0), 0, 0)],
            window: Rect::new(0, 0, target.width, target.height),
            reproj: Some(target),
            resample: ResampleMode::Nearest,
            program: Program::compile(&Expr::band(0)).unwrap(),
            output: OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram: None,
            },
        };
        let mut net = SimNet::new(17, 31, 257);
        net.add_source(SourceId(0), file, "v1");
        let (image, stats) = net
            .run_query(&mut Engine::new(Config::default()), warped)
            .unwrap();
        assert!(stats.native.warp_calls > 0);
        assert_eq!(stats.native.warp_px, corner.area());
        check_corner(&image);
    }
}

#[test]
fn separate_deflate_cogs_match_whole_block_ndvi_on_padded_corner() {
    let files = [
        single(804, 512, 1, Compression::Deflate),
        single(804, 512, 9, Compression::Deflate),
    ];
    let spec = query(
        &parse_cog(&files[0]).unwrap(),
        &[(1, 1), (1, 0)],
        vec![binding(0, 0), binding(1, 0)],
        Expr::norm_diff(Expr::band(1), Expr::band(0)),
    );
    assert_eq!(spec.tiles[0].valid_rect, Rect::new(512, 512, 804, 804));
    for seed in [17, 7919] {
        let stats = compare(&files, &spec, seed, |s| {
            Some((s[1]? - s[0]?) / (s[1]? + s[0]?))
        });
        assert_eq!(stats.native.rows, 292 + 512);
        assert_eq!(stats.native.strips, 19 + 32);
        assert!(stats.native.first_strip_bytes_seen < stats.native.first_strip_block_len);
    }
}

#[test]
fn mosaic_ndvi_binds_each_scenes_red_and_nir_and_reuses_reordered_sources() {
    use rg_mosaic::{MosaicResidency, MosaicScene};
    use rg_plan::Camera3857;

    // Each physical source has a different signal and nodata pattern.
    let biases = [1, 11, 21, 31, 41, 51];
    let mut net = SimNet::new(71, 17, 121);
    for (id, bias) in biases.into_iter().enumerate() {
        net.add_source(
            SourceId(id as u32),
            single(32, 16, bias, Compression::Deflate),
            "v1",
        );
    }
    let scene = |id| MosaicScene {
        inputs: vec![binding(id, 0), binding(id + 1, 0)],
        bounds: None,
    };
    let program = Program::compile(&Expr::norm_diff(Expr::band(1), Expr::band(0))).unwrap();
    let mut engine = Engine::new(Config::default());
    let mut have = MosaicResidency::new();
    for (offset, scenes) in [
        (0., vec![scene(0), scene(2)]),
        (0.25, vec![scene(4), scene(0), scene(2)]),
    ] {
        let camera = Camera3857 {
            bounds: [offset, 0., 32. + offset, 32.],
            width: 32,
            height: 32,
        };
        engine.submit_native_mosaic(scenes.clone(), camera, program.clone(), have.clone());
        let mut tile_scenes = Vec::new();
        let mut samples = vec![0; scenes.len()];
        net.drive(&mut engine, |engine, action| {
            match action {
                Action::PlannedGeometry(meshes) => {
                    assert_eq!(meshes.len(), 4 * scenes.len());
                    for (i, (scene, m)) in meshes.iter().enumerate() {
                        assert_eq!(m.tile.tile_id as usize, i);
                        assert_eq!(m.level, rg_plan::MeshLevel::Fine);
                        tile_scenes.push(*scene);
                    }
                }
                Action::NativeStrip {
                    tile_id,
                    ifd,
                    tx,
                    ty,
                    tile_w,
                    row_start,
                    data,
                    token,
                    ..
                } => {
                    let scene_id = tile_scenes[tile_id as usize];
                    let bindings = &scenes[scene_id].inputs;
                    for (i, word) in data.chunks_exact(4).enumerate() {
                        let x = tx * 16 + i as u32 % tile_w;
                        let y = ty * 16 + row_start + i as u32 / tile_w;
                        let sample = |slot: usize| {
                            let bias = biases[bindings[slot].source.0 as usize];
                            let n = y * 32 + x + u32::from(bias);
                            (n % 31 != 0).then_some((n * (n + 1) % 31001) as f32)
                        };
                        let expected = sample(0).zip(sample(1)).map(|(r, n)| (n - r) / (n + r));
                        // R32UI: finite f32 bits ^ 0x7f800000, 0 = nodata.
                        assert_eq!(
                            u32::from_le_bytes(word.try_into().unwrap()),
                            expected.map_or(0, rg_core::r32ui::encode)
                        );
                        samples[scene_id] += 1;
                    }
                    have.entry(bindings.clone())
                        .or_default()
                        .insert(TileCoord { ifd, tx, ty });
                    engine.release(token);
                }
                _ => unreachable!(),
            }
            Ok(())
        })
        .unwrap();
        if offset == 0. {
            assert_eq!(samples, [1024, 1024]);
        } else {
            assert_eq!(samples, [1024, 0, 0]);
        }
    }
}

#[test]
fn mosaic_analytics_count_each_location_once_and_inspection_matches_the_painter() {
    use rg_mosaic::MosaicScene;
    use rg_plan::Camera3857;
    // Two 32x32 one-metre grids. The upper one is shifted 16 m east, so the
    // lower owns x < 16, the upper x in [16, 48), and they overlap in [16, 32).
    let biases = [1u16, 11];
    let mut net = SimNet::new(73, 17, 121);
    let mut engine = Engine::new(Config::default());
    for (id, bias) in biases.into_iter().enumerate() {
        let bytes = single(32, 16, bias, Compression::Deflate);
        let mut cog = parse_cog(&bytes).unwrap();
        if id == 1 {
            let ifds = std::sync::Arc::make_mut(&mut cog.ifds);
            for d in ifds.iter_mut() {
                d.pixel_to_crs.c += 16.;
                d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
            }
        }
        engine.register_source_index(SourceId(id as u32), cog);
        net.add_source(SourceId(id as u32), bytes, "v1");
    }
    let scenes = vec![0, 1].into_iter().map(|id| MosaicScene {
        inputs: vec![binding(id, 0)],
        bounds: None,
    });
    let camera = Camera3857 {
        bounds: [0., 0., 48., 32.],
        width: 48,
        height: 32,
    };
    let valid = |bias: u16, x: u32, y: u32| (y * 32 + x + u32::from(bias)) % 31 != 0;
    let mut expected = 0u64;
    for y in 0..32 {
        for x in 0..48 {
            // Footprint precedence: the upper scene owns every center in its raster.
            expected += u64::from(if x >= 16 {
                valid(biases[1], x - 16, y)
            } else {
                valid(biases[0], x, y)
            });
        }
    }
    let program = Program::compile(&Expr::band(0)).unwrap();
    for _ in 0..2 {
        engine.submit_native_mosaic_with_sketch(
            scenes.clone().collect(),
            camera,
            program.clone(),
            Default::default(),
            true,
            None,
        );
        let stats = net
            .drive(&mut engine, |engine, action| {
                if let Action::NativeStrip { token, .. } = action {
                    engine.release(token);
                }
                Ok(())
            })
            .unwrap();
        // Deterministic and cache-stable across a warm resubmission.
        assert_eq!(stats.sketch.unwrap().valid_count(), expected);
    }
    // Inspection draws the topmost valid scene: the upper wherever it is valid,
    // the lower through the upper's nodata, and the lower alone west of x=16.
    for (x, y) in [(20u32, 3u32), (5, 7), (24, 9)] {
        let hit = engine
            .inspect_point_3857(f64::from(x) + 0.5, 32. - f64::from(y) - 0.5)
            .unwrap();
        let upper = x >= 16 && valid(biases[1], x - 16, y);
        assert_eq!(hit.scene, u32::from(upper), "at ({x},{y})");
        assert!(hit.valid || !(valid(biases[0], x, y) || upper));
    }
    let hole = (0..32)
        .flat_map(|y| (16..32).map(move |x| (x, y)))
        .find(|&(x, y)| !valid(biases[1], x - 16, y) && valid(biases[0], x, y))
        .unwrap();
    let hit = engine
        .inspect_point_3857(f64::from(hole.0) + 0.5, 32. - f64::from(hole.1) - 0.5)
        .unwrap();
    assert_eq!(
        (hit.scene, hit.valid),
        (0, true),
        "lower through upper nodata"
    );
}

#[test]
fn cold_mosaic_caches_the_histogram_of_every_scene() {
    use rg_mosaic::{MosaicResidency, MosaicScene};
    use rg_plan::Camera3857;
    // Three abutting 32x32 one-metre grids, so every tile counts in full.
    let mut net = SimNet::new(79, 17, 121);
    let mut engine = Engine::new(Config::default());
    let mut scenes = Vec::new();
    for id in 0..3u32 {
        let bytes = single(32, 16, 1 + id as u16 * 7, Compression::Deflate);
        let mut cog = parse_cog(&bytes).unwrap();
        for d in std::sync::Arc::make_mut(&mut cog.ifds).iter_mut() {
            d.pixel_to_crs.c += f64::from(id) * 32.;
            d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
        }
        engine.register_source_index(SourceId(id), cog);
        net.add_source(SourceId(id), bytes, "v1");
        scenes.push(MosaicScene {
            inputs: vec![binding(id, 0)],
            bounds: None,
        });
    }
    let camera = Camera3857 {
        bounds: [0., 0., 96., 32.],
        width: 96,
        height: 32,
    };
    let program = Program::compile(&Expr::band(0)).unwrap();
    let mut have = MosaicResidency::new();
    let mut run = |have: &mut MosaicResidency| {
        engine.submit_native_mosaic_with_sketch(
            scenes.clone(),
            camera,
            program.clone(),
            have.clone(),
            true,
            None,
        );
        let mut tile_scenes = Vec::new();
        net.drive(&mut engine, |engine, action| {
            match action {
                Action::PlannedGeometry(meshes) => {
                    tile_scenes = meshes.iter().map(|(scene, _)| *scene).collect();
                }
                Action::NativeStrip {
                    tile_id,
                    ifd,
                    tx,
                    ty,
                    token,
                    ..
                } => {
                    have.entry(scenes[tile_scenes[tile_id as usize]].inputs.clone())
                        .or_default()
                        .insert(TileCoord { ifd, tx, ty });
                    engine.release(token);
                }
                _ => unreachable!(),
            }
            Ok(())
        })
        .unwrap()
    };
    let cold = run(&mut have);
    assert_eq!(cold.native.tiles_scheduled, 12);
    // Resident textures need work only for histograms missing from the cache.
    let warm = run(&mut have);
    assert_eq!(
        (warm.native.tiles_scheduled, warm.http_block_fetches),
        (0, 0)
    );
    assert_eq!(
        warm.sketch.unwrap().valid_count(),
        cold.sketch.unwrap().valid_count()
    );
}

/// Four shifted 32x32 one-metre scenes registered up front (no metadata I/O).
fn staged_mosaic(
    engine: &mut Engine,
    net: &mut SimNet,
) -> (Vec<rg_mosaic::MosaicScene>, rg_plan::Camera3857) {
    let mut scenes = Vec::new();
    for id in 0..4u32 {
        let bytes = single(32, 16, 1 + id as u16 * 7, Compression::Deflate);
        let mut cog = parse_cog(&bytes).unwrap();
        let ifds = std::sync::Arc::make_mut(&mut cog.ifds);
        for d in ifds.iter_mut() {
            d.pixel_to_crs.c += f64::from(id) * 5.;
            d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
        }
        engine.register_source_index(SourceId(id), cog);
        net.add_source(SourceId(id), bytes, "v1");
        scenes.push(rg_mosaic::MosaicScene {
            inputs: vec![binding(id, 0)],
            bounds: None,
        });
    }
    let camera = rg_plan::Camera3857 {
        bounds: [0., 0., 48., 32.],
        width: 48,
        height: 32,
    };
    (scenes, camera)
}

#[test]
fn zero_budget_poll_dispatches_without_planning_and_staged_planning_is_incremental() {
    let program = Program::compile(&Expr::band(0)).unwrap();
    let mut net = SimNet::new(11, 64, 512);
    let mut engine = Engine::new(Config::default());
    let (scenes, camera) = staged_mosaic(&mut engine, &mut net);
    engine.submit_native_mosaic_with_sketch(
        scenes.clone(),
        camera,
        program.clone(),
        Default::default(),
        true,
        None,
    );
    // A spent host slice: no scene is fitted, no manifest is built.
    for _ in 0..3 {
        assert!(matches!(engine.poll(WorkBudget(0)), Action::Yield));
    }
    assert_eq!(engine.native_stats().tiles_visible, 0);
    // A one-unit budget performs one bounded planning step per poll: one
    // scene fit each (four scenes), then the fit's final check.
    let mut yields = 0;
    let view = loop {
        match engine.poll(WorkBudget(1)) {
            Action::Yield => yields += 1,
            Action::PlannedGeometry(blob) => break blob,
            other => panic!("unexpected {other:?}"),
        }
    };
    assert!(yields >= 4, "{yields} planning steps");
    assert!(engine.native_stats().tiles_visible > 0);
    // Masks and the schedule are still pending: a zero budget does not build them.
    for _ in 0..3 {
        assert!(matches!(engine.poll(WorkBudget(0)), Action::Yield));
    }
    assert_eq!(engine.native_stats().tiles_scheduled, 0);
    let sliced = net.drive(&mut engine, |engine, action| {
        if let Action::NativeStrip { token, .. } = action {
            engine.release(token);
        }
        Ok(())
    });
    // The same query planned in one poll publishes the same manifest and analytics.
    let mut once_net = SimNet::new(11, 64, 512);
    let mut once = Engine::new(Config::default());
    let (scenes, camera) = staged_mosaic(&mut once, &mut once_net);
    once.submit_native_mosaic_with_sketch(scenes, camera, program, Default::default(), true, None);
    let Action::PlannedGeometry(reference) = once.poll(WorkBudget::UNLIMITED) else {
        panic!("an unlimited poll plans in one step");
    };
    assert_eq!(view, reference);
    let whole = once_net
        .drive(&mut once, |engine, action| {
            if let Action::NativeStrip { token, .. } = action {
                engine.release(token);
            }
            Ok(())
        })
        .unwrap();
    let sliced = sliced.unwrap();
    assert_eq!(
        sliced.sketch.as_ref().unwrap().valid_count(),
        whole.sketch.as_ref().unwrap().valid_count()
    );
    assert!(whole.sketch.unwrap().valid_count() > 0);
}

#[test]
fn small_poll_budgets_reach_identical_mosaic_analytics() {
    let program = Program::compile(&Expr::band(0)).unwrap();
    let mut counts = Vec::new();
    for budget in [WorkBudget(1), WorkBudget(700), WorkBudget::UNLIMITED] {
        let mut net = SimNet::new(29, 17, 300).with_poll_budget(budget);
        let mut engine = Engine::new(Config::default());
        let (scenes, camera) = staged_mosaic(&mut engine, &mut net);
        engine.submit_native_mosaic_with_sketch(
            scenes,
            camera,
            program.clone(),
            Default::default(),
            true,
            None,
        );
        let stats = net
            .drive(&mut engine, |engine, action| {
                if let Action::NativeStrip { token, .. } = action {
                    engine.release(token);
                }
                Ok(())
            })
            .unwrap();
        counts.push(stats.sketch.unwrap().valid_count());
    }
    assert!(
        counts.iter().all(|&c| c == counts[0] && c > 0),
        "{counts:?}"
    );
}

#[test]
fn repeated_painter_uses_one_physical_gpu_allocation_and_one_stream() {
    use rg_mosaic::{MosaicPlan, MosaicScene};
    use rg_plan::Camera3857;
    let file = single(32, 32, 11, Compression::Deflate);
    let source = SourceId(0);
    let sources = BTreeMap::from([(source, parse_cog(&file).unwrap().into())]);
    let a = MosaicScene {
        inputs: vec![binding(0, 0)],
        bounds: None,
    };
    let camera = Camera3857 {
        bounds: [0., 0., 32., 32.],
        width: 32,
        height: 32,
    };
    let build = |scenes: &[MosaicScene], budget| {
        MosaicPlan::build(
            &sources,
            scenes,
            camera,
            budget,
            1 << 20,
            16,
            true,
            &Default::default(),
        )
        .unwrap()
    };
    let single = build(std::slice::from_ref(&a), 1 << 20);
    assert_eq!(single.view.tiles.len(), 1);
    let repeated = build(&[a.clone(), a], single.view.tiles[0].gpu_bytes());
    assert_eq!(repeated.scene_ids, [1]);
    assert_eq!(repeated.plan.units.len(), single.plan.units.len());
}

#[test]
fn chunky_and_planar_share_only_physical_dependencies() {
    for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
        let files = [fixture(96, 64, 3, layout, 43, Compression::Deflate)];
        let spec = query(
            &parse_cog(&files[0]).unwrap(),
            &[(0, 0), (1, 1)],
            vec![binding(0, 2), binding(0, 0)],
            Expr::sub(Expr::band(0), Expr::band(1)),
        );
        for seed in [19, 673] {
            let stats = compare(&files, &spec, seed, |s| Some(s[0]? - s[1]?));
            assert_eq!(
                stats.blocks_fetched,
                if layout == GeoTiffLayout::Chunky {
                    2
                } else {
                    4
                }
            );
        }
    }
}

#[test]
fn sparse_first_slot_in_where_and_coalesce() {
    let mut sparse = single(64, 64, 7, Compression::None);
    set_tag(&mut sparse, 325, 0); // TileByteCounts
    let files = [sparse, single(64, 64, 3, Compression::Deflate)];
    let a = Expr::band(0);
    let b = Expr::band(1);
    let expr = Expr::where_gt(
        b.clone(),
        Expr::constant(5000.),
        Expr::coalesce(a.clone(), b),
        a,
    );
    let spec = query(
        &parse_cog(&files[0]).unwrap(),
        &[(0, 0)],
        vec![binding(0, 0), binding(1, 0)],
        expr,
    );
    let stats = compare(&files, &spec, 415, |s| {
        if s[1]? > 5000. { s[0].or(s[1]) } else { s[0] }
    });
    assert_eq!(stats.blocks_fetched, 1);

    let spec = query(
        &parse_cog(&files[0]).unwrap(),
        &[(0, 0)],
        vec![binding(0, 0)],
        Expr::coalesce(Expr::band(0), Expr::constant(42.)),
    );
    let stats = compare(&files[..1], &spec, 2, |_| Some(42.));
    assert_eq!(stats.blocks_fetched, 0);
}

fn register(files: &[Vec<u8>], cfg: Config) -> Engine {
    let mut engine = Engine::new(cfg);
    for (i, file) in files.iter().enumerate() {
        engine.register_source_index(SourceId(i as u32), parse_cog(file).unwrap());
    }
    engine
}

fn fetch(engine: &mut Engine) -> (FetchId, SourceId, std::ops::Range<usize>) {
    let action = engine.poll(WorkBudget::UNLIMITED);
    let Action::Fetch {
        id,
        source,
        offset,
        len,
        ..
    } = action
    else {
        panic!("expected GET: {action:?}")
    };
    (id, source, offset as usize..(offset + len) as usize)
}

#[test]
fn deflate_first_strip_counts_its_own_block_including_delayed_second_input() {
    let files = [
        single(128, 128, 9, Compression::Deflate),
        single(128, 128, 17, Compression::Deflate),
    ];
    for n in 1..=2 {
        let mut engine = register(&files[..n], Config::default());
        let inputs = (0..n).map(|i| binding(i as u32, 0)).collect();
        let spec = query(
            &parse_cog(&files[0]).unwrap(),
            &[(0, 0)],
            inputs,
            if n == 2 {
                Expr::norm_diff(Expr::band(1), Expr::band(0))
            } else {
                Expr::band(0)
            },
        );
        engine.submit_native(spec);
        if n == 2 {
            let (id, source, range) = fetch(&mut engine);
            assert_eq!(source, SourceId(0));
            engine.ingest_bytes(id, &files[0][range]).unwrap();
            engine.fetch_end(id, Ok(()));
        }
        let (id, source, range) = fetch(&mut engine);
        assert_eq!(source.0 as usize, n - 1);
        assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
        let mut seen = 0;
        for chunk in files[n - 1][range.clone()].chunks(79) {
            engine.ingest_bytes(id, chunk).unwrap();
            seen += chunk.len();
            if let Action::NativeStrip {
                row_start, token, ..
            } = engine.poll(WorkBudget::UNLIMITED)
            {
                assert_eq!(row_start, 0);
                assert_eq!(engine.native_stats().first_strip_bytes_seen, seen as u64);
                assert_eq!(
                    engine.native_stats().first_strip_block_len,
                    range.len() as u64
                );
                engine.release(token);
                break;
            }
        }
        assert_eq!(engine.native_stats().strips, 1);
        assert!(seen < range.len());
    }
}

// A TIFF LZW stream of literal codes. CLEAR every 200 bytes keeps codes nine bits wide.
fn lzw_fixture() -> Vec<u8> {
    let mut file = single(64, 64, 8, Compression::None);
    let cog = parse_cog(&file).unwrap();
    let offset = cog.full_res().tile_offsets[0] as usize;
    let len = cog.full_res().tile_byte_counts[0] as usize;
    let mut codes = Vec::new();
    for chunk in file[offset..offset + len].chunks(200) {
        codes.push(256u16);
        codes.extend(chunk.iter().map(|&b| u16::from(b)));
    }
    codes.push(257);
    let mut compressed = vec![0; (codes.len() * 9).div_ceil(8)];
    for (i, code) in codes.into_iter().enumerate() {
        for bit in 0..9 {
            let pos = i * 9 + bit;
            compressed[pos / 8] |= (((code >> (8 - bit)) & 1) as u8) << (7 - pos % 8);
        }
    }
    let start = file.len() as u32;
    set_tag(&mut file, 259, 5); // Compression=LZW
    set_tag(&mut file, 324, start);
    set_tag(&mut file, 325, compressed.len() as u32);
    file.extend(compressed);
    file
}

#[test]
fn lzw_streams_first_strip_then_matches_whole_block() {
    let files = [lzw_fixture()];
    let cog = parse_cog(&files[0]).unwrap();
    let spec = query(&cog, &[(0, 0)], vec![binding(0, 0)], Expr::band(0));
    let level = resolve_common_grid(
        &BTreeMap::from([(SourceId(0), cog.into())]),
        &spec.inputs,
        0,
    )
    .unwrap();
    assert!(level.row_streaming);
    let mut engine = register(&files, Config::default());
    engine.submit_native(spec.clone());
    let (id, _, r) = fetch(&mut engine);
    let seen = r.len() * 3 / 4;
    engine
        .ingest_bytes(id, &files[0][r.start..r.start + seen])
        .unwrap();
    assert!(matches!(
        engine.poll(WorkBudget::UNLIMITED),
        Action::NativeStrip { row_start: 0, .. }
    ));
    assert_eq!(engine.native_stats().first_strip_bytes_seen, seen as u64);
    let stats = compare(&files, &spec, 559, |s| s[0]);
    assert!(stats.native.first_strip_bytes_seen < stats.native.first_strip_block_len);
    assert_eq!(stats.native.first_strip_block_len, r.len() as u64);
}

#[test]
fn native_grid_checks_every_corner_registration_crs_shape_and_band() {
    let file = single(128, 64, 9, Compression::Deflate);
    let primary = parse_cog(&file).unwrap();
    let inputs = vec![binding(0, 0), binding(1, 0)];
    let spec = query(&primary, &[(0, 0)], inputs.clone(), Expr::band(1));
    let grid = |other: rg_format::CogIndex| {
        BTreeMap::from([
            (SourceId(0), rg_format::SourceIndex::Tiff(primary.clone())),
            (SourceId(1), other.into()),
        ])
    };
    for mismatch in [
        "half pixel",
        "scale drift",
        "rotation",
        "dimensions",
        "tile shape",
        "registration",
        "unknown raster type",
        "crs",
        "band",
    ] {
        let mut other = primary.clone();
        let ifd = &mut std::sync::Arc::make_mut(&mut other.ifds)[0];
        let mut gt = ifd.pixel_to_crs.to_gdal();
        let mut q = spec.clone();
        match mismatch {
            "half pixel" => gt[0] += 0.5 * gt[1],
            "scale drift" => gt[1] *= 1. + 2e-8,
            "rotation" => gt[2] += 1e-5,
            "dimensions" => ifd.height -= 1,
            "tile shape" => ifd.tile_width /= 2,
            "registration" => {
                other.geo_keys.raster_type = Some(2);
                gt[0] -= 0.5 * (gt[1] + gt[2]);
                gt[3] -= 0.5 * (gt[4] + gt[5]);
            }
            "unknown raster type" => other.geo_keys.raster_type = Some(3),
            "crs" => other.geo_keys.projected_cs_type = Some(32610),
            "band" => q.inputs[1].band = 1,
            _ => unreachable!(),
        }
        ifd.pixel_to_crs = Affine2D::from_gdal(gt);
        ifd.crs_to_pixel = ifd.pixel_to_crs.invert().unwrap();
        let mut engine = Engine::new(Config::default());
        for (id, index) in grid(other) {
            engine.register_index(id, index);
        }
        engine.submit_native(q);
        assert!(
            matches!(
                engine.poll(WorkBudget::UNLIMITED),
                Action::Failed {
                    err: ExecError::Plan(PlanError::GridMismatch { .. }),
                    ..
                }
            ),
            "{mismatch}"
        );
    }

    let mut other = primary.clone();
    let mut wrong = other.full_res().clone();
    wrong.width /= 2;
    let mut matched = other.full_res().clone();
    let mut gt = matched.pixel_to_crs.to_gdal();
    gt[0] += 0.5e-6 * gt[1];
    matched.pixel_to_crs = Affine2D::from_gdal(gt);
    matched.crs_to_pixel = matched.pixel_to_crs.invert().unwrap();
    other.ifds = vec![wrong, matched].into();
    let sources = grid(other);
    let level = resolve_common_grid(&sources, &inputs, 0).unwrap();
    assert_eq!(
        level.bindings.iter().map(|b| b.ifd).collect::<Vec<_>>(),
        [0, 1]
    );
    assert!(level.row_streaming);
    let plan = rg_plan::Plan::build_native_rows(
        &sources,
        &inputs,
        &spec.tiles,
        &[],
        16,
        PixelFormat::R32ui,
        1 << 20,
    )
    .unwrap();
    assert_eq!(plan.units[0].deps[1].block.ifd, 1);
    let fixed = [inputs[0], InputBinding::fixed(SourceId(1), 0, 0)];
    assert!(matches!(
        resolve_common_grid(&sources, &fixed, 0),
        Err(PlanError::GridMismatch { .. })
    ));
}

#[test]
fn failed_native_row_push_leaves_finish_uncorrupted() {
    let file = single(128, 64, 9, Compression::None);
    let primary = parse_cog(&file).unwrap();
    let inputs = vec![binding(0, 0)];
    let spec = query(&primary, &[(0, 0), (1, 0)], inputs.clone(), Expr::band(1));
    let sources = BTreeMap::from([(SourceId(0), primary.into())]);
    // A budget no strip can fit in: every push must fail atomically.
    let mut planner = rg_plan::NativeRowPlanner::new(&sources, 16, PixelFormat::R32ui, 1);
    for &tile in &spec.tiles {
        assert!(
            planner
                .push(&inputs, tile, NativeTileMode::Display)
                .is_err()
        );
        assert_eq!(planner.unit_count(), 0);
    }
    let plan = planner.finish();
    assert!(plan.units.is_empty());
    assert!(plan.blocks.is_empty(), "failed push left blocks behind");
    assert!(plan.block_to_units.is_empty());

    // A failure after earlier successes keeps exactly the successful units.
    let ok = rg_plan::NativeRowPlanner::new(&sources, 16, PixelFormat::R32ui, 1 << 20);
    let mut planner = ok;
    planner
        .push(&inputs, spec.tiles[0], NativeTileMode::Display)
        .unwrap();
    let before = planner.unit_count();
    let mut bad = spec.tiles[1];
    bad.valid_rect = Rect::new(0, 0, 1, 1);
    assert!(planner.push(&inputs, bad, NativeTileMode::Display).is_err());
    assert_eq!(planner.unit_count(), before);
    let plan = planner.finish();
    for (key, block) in &plan.blocks {
        assert_eq!(block.total_uses as usize, block.use_positions.len());
        assert!(
            block.use_positions.iter().all(|&p| p < plan.units.len()),
            "{key:?}"
        );
        assert!(
            plan.block_to_units[key]
                .iter()
                .all(|u| (u.0 as usize) < plan.units.len())
        );
    }
}

#[test]
fn resident_tiles_skip_fetch_eval_and_output() {
    let files = [single(128, 64, 13, Compression::None)];
    let mut spec = query(
        &parse_cog(&files[0]).unwrap(),
        &[(0, 0), (1, 0)],
        vec![binding(0, 0)],
        Expr::band(0),
    );
    spec.have = vec![
        TileCoord {
            ifd: 0,
            tx: 1,
            ty: 0,
        },
        TileCoord {
            ifd: 0,
            tx: 0,
            ty: 0,
        },
    ];
    let mut engine = Engine::new(Config::default());
    engine.submit_native(spec.clone());
    let Action::Done { stats, .. } = engine.poll(WorkBudget::UNLIMITED) else {
        panic!("expected no work")
    };
    assert_eq!(
        (stats.native.tiles_visible, stats.native.tiles_scheduled),
        (2, 0)
    );
    assert_eq!(
        (stats.units_emitted, stats.native.rows, stats.native.strips),
        (0, 0, 0)
    );
    assert_eq!(
        (
            stats.blocks_fetched,
            stats.http_block_fetches,
            stats.bytes_ingested_blocks
        ),
        (0, 0, 0)
    );
    engine.register_source_index(SourceId(0), parse_cog(&files[0]).unwrap());
    spec.have.pop();
    engine.submit_native(spec);
    let (_, _, range) = fetch(&mut engine);
    assert_eq!(range.len(), 64 * 64 * 2);
    assert_eq!(engine.native_stats().tiles_scheduled, 1);
}

#[test]
fn held_tokens_backpressure_cancel_and_restart_at_exact_budget() {
    const BLOCK: usize = 64 * 64 * 2;
    const STRIP: usize = 64 * 16 * 4;
    let files = [single(64, 64, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let spec = query(&cog, &[(0, 0)], vec![binding(0, 0)], Expr::band(0));
    let budget = BLOCK + 2 * STRIP;
    let mut engine = register(
        &files,
        Config {
            arena_bytes: budget,
            ..Config::default()
        },
    );
    let first = engine.submit_native(spec.clone());
    let (id, _, r) = fetch(&mut engine);
    engine
        .ingest_bytes(id, &files[0][r.start..r.start + BLOCK * 3 / 4])
        .unwrap();
    let mut held = Vec::new();
    for start in [0, 16] {
        let Action::NativeStrip {
            query,
            row_start,
            data,
            token,
            ..
        } = engine.poll(WorkBudget::UNLIMITED)
        else {
            panic!("expected provisional strip")
        };
        assert_eq!((query, row_start), (first, start));
        held.push((token, data));
    }
    assert_eq!(engine.arena_used(), budget);
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
    assert_eq!(engine.native_stats().strips, 2);
    engine.cancel_active();
    assert_eq!(engine.arena_used(), STRIP * 2);
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Cancel { id: old } if old == id));
    let next = engine.submit_native(spec.clone());
    engine
        .ingest_bytes(id, &files[0][r.end - 1..r.end])
        .unwrap();
    engine.fetch_end(id, Err("late failure".into()));
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
    let (tok, data) = held.pop().unwrap();
    drop(data);
    engine.release(tok);
    let (retry, _, range) = fetch(&mut engine);
    assert_ne!(id, retry);
    engine.ingest_bytes(retry, &files[0][range]).unwrap();
    engine.fetch_end(retry, Ok(()));
    for start in [0, 16, 32, 48] {
        let Action::NativeStrip {
            query,
            row_start,
            token,
            ..
        } = engine.poll(WorkBudget::UNLIMITED)
        else {
            panic!("restart stalled at {start}")
        };
        assert_eq!((query, row_start), (next, start));
        if start < 48 {
            assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
        }
        assert_eq!(engine.arena_used(), budget);
        engine.release(token);
    }
    let Action::Done { stats, .. } = engine.poll(WorkBudget::UNLIMITED) else {
        panic!("not done")
    };
    assert_eq!(stats.peak_arena_bytes, budget);
    assert_eq!(engine.arena_peak(), budget);
    engine.release(held.pop().unwrap().0);

    let mut too_small = register(
        &files,
        Config {
            arena_bytes: BLOCK + STRIP - 1,
            ..Config::default()
        },
    );
    too_small.submit_native(spec);
    assert!(
        matches!(too_small.poll(WorkBudget::UNLIMITED), Action::Failed {
        err: ExecError::Plan(PlanError::BudgetInfeasible { needed, .. }), .. } if needed == BLOCK+STRIP)
    );
}

#[test]
fn provisional_edge_rows_wait_for_physical_completion_and_retry_after_failure() {
    let files = [single(66, 64, 2, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let spec = query(&cog, &[(1, 1)], vec![binding(0, 0)], Expr::band(0));
    let mut engine = register(
        &files,
        Config {
            retain_warm: false,
            ..Config::default()
        },
    );
    engine.submit_native(spec.clone());
    let (id, _, r) = fetch(&mut engine);
    engine
        .ingest_bytes(id, &files[0][r.start..r.start + 64 * 2 * 2])
        .unwrap();
    let Action::NativeStrip {
        row_count: 2,
        tile_w: 2,
        tile_h: 2,
        token,
        ..
    } = engine.poll(WorkBudget::UNLIMITED)
    else {
        panic!("expected complete valid area")
    };
    engine.release(token);
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
    assert_eq!(engine.completed_native_tiles().count(), 0);
    engine.fetch_end(id, Ok(())); // truncated successful response
    assert!(matches!(
        engine.poll(WorkBudget::UNLIMITED),
        Action::Failed {
            err: ExecError::RangeContract(..),
            ..
        }
    ));
    assert_eq!(engine.arena_used(), 0);
    engine.submit_native(spec);
    let (id, _, r) = fetch(&mut engine);
    engine.ingest_bytes(id, &files[0][r]).unwrap();
    engine.fetch_end(id, Ok(()));
    let Action::NativeStrip {
        row_start: 0,
        token,
        ..
    } = engine.poll(WorkBudget::UNLIMITED)
    else {
        panic!("missing retry")
    };
    engine.release(token);
    assert_eq!(engine.completed_native_tiles().collect::<Vec<_>>(), [10]);
    assert!(matches!(
        engine.poll(WorkBudget::UNLIMITED),
        Action::Done { .. }
    ));
    assert_eq!(engine.arena_used(), 0);
}

#[test]
fn tiles_progress_independently_while_each_row_sequence_is_contiguous() {
    let files = [single(128, 64, 12, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let spec = query(&cog, &[(0, 0), (1, 0)], vec![binding(0, 0)], Expr::band(0));
    let mut engine = register(
        &files,
        Config {
            arena_bytes: 2 * 64 * 64 * 2 + 64 * 16 * 4,
            coalesce_max_span_bytes: 1,
            ..Config::default()
        },
    );
    engine.submit_native(spec);
    let mut requests = [fetch(&mut engine), fetch(&mut engine)];
    requests.sort_by_key(|(_, _, r)| r.start);
    for (request, expected_tx) in requests.into_iter().zip([0, 1]).rev() {
        let (id, _, r) = request;
        assert_eq!(r.start as u64, cog.full_res().tile_offsets[expected_tx]);
        engine.ingest_bytes(id, &files[0][r]).unwrap();
        engine.fetch_end(id, Ok(()));
        for start in [0, 16, 32, 48] {
            let Action::NativeStrip {
                tx,
                row_start,
                token,
                ..
            } = engine.poll(WorkBudget::UNLIMITED)
            else {
                panic!("unrelated tile blocked ready rows")
            };
            assert_eq!((tx as usize, row_start), (expected_tx, start));
            engine.release(token);
        }
    }
    assert!(matches!(
        engine.poll(WorkBudget::UNLIMITED),
        Action::Done { .. }
    ));
}

#[test]
fn warm_tile_behind_cold_admission_frontier_emits_while_ranges_are_queued() {
    let files = [single(128, 16, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let mut engine = register(
        &files,
        Config {
            max_inflight_fetches: 1,
            coalesce_max_span_bytes: 512,
            ..Config::default()
        },
    );
    let spec = |tiles: &[(u32, u32)]| query(&cog, tiles, vec![binding(0, 0)], Expr::band(0));
    engine.submit_native(spec(&[(7, 7)]));
    let (id, _, range) = fetch(&mut engine);
    engine.ingest_bytes(id, &files[0][range]).unwrap();
    engine.fetch_end(id, Ok(()));
    let Action::NativeStrip { token, .. } = engine.poll(WorkBudget::UNLIMITED) else {
        panic!()
    };
    engine.release(token);
    assert!(matches!(
        engine.poll(WorkBudget::UNLIMITED),
        Action::Done { .. }
    ));

    let mut tiles: Vec<_> = (0..10).map(|n| (n % 8, n / 8)).collect();
    tiles.push((7, 7));
    engine.submit_native(spec(&tiles));
    let _pending = fetch(&mut engine);
    // Eight cold blocks filled the admission wave. Tile (7,7) is ready
    // behind two more cold tiles while the only connection is occupied.
    let Action::NativeStrip { tx, ty, token, .. } = engine.poll(WorkBudget::UNLIMITED) else {
        panic!("resident unit blocked by queued ranges")
    };
    assert_eq!((tx, ty), (7, 7));
    engine.release(token);
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
}

#[test]
fn eight_global_slots_dispatch_only_six_block_ranges_to_one_h1_origin() {
    let files = [single(128, 16, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let mut engine = register(
        &files,
        Config {
            max_inflight_fetches: 8,
            coalesce_max_span_bytes: 512,
            ..Config::default()
        },
    );
    engine.set_transport(SourceId(0), 1, rg_exec::Transport::Http1 { connections: 6 });
    let tiles: Vec<_> = (0..8).map(|x| (x, 0)).collect();
    engine.submit_native(query(&cog, &tiles, vec![binding(0, 0)], Expr::band(0)));
    let active: Vec<_> = (0..6).map(|_| fetch(&mut engine)).collect();
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
    let (id, _, range) = active.into_iter().next().unwrap();
    engine.ingest_bytes(id, &files[0][range]).unwrap();
    engine.fetch_end(id, Ok(()));
    let _refill = fetch(&mut engine);
    let Action::NativeStrip { token, .. } = engine.poll(WorkBudget::UNLIMITED) else {
        panic!()
    };
    engine.release(token);
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
}

#[test]
fn manual_policy_survives_transport_updates_until_explicitly_resumed() {
    use rg_exec::Transport;
    let files = [single(128, 16, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let mut engine = register(&files, Config::default());
    let source = SourceId(0);
    let other = SourceId(9);
    engine.set_transport(source, 4, Transport::Multiplexed);
    engine.set_coalescing(0, 1024, 8, 65536);
    engine.set_transport(other, 5, Transport::Http1 { connections: 1 });
    engine.set_transport(source, 4, Transport::Multiplexed);
    let spec = query(
        &cog,
        &[(0, 0), (1, 0), (2, 0), (3, 0)],
        vec![binding(0, 0)],
        Expr::band(0),
    );
    for expected_len in [1024, 512] {
        engine.submit_native(spec.clone());
        let (id, _, range) = fetch(&mut engine);
        assert_eq!(range.len(), expected_len);
        engine.cancel_active();
        assert!(
            matches!(engine.poll(WorkBudget::UNLIMITED), Action::Cancel { id: cancelled } if cancelled == id)
        );
        assert_eq!(
            engine.network_estimate(source).unwrap().transport,
            Transport::Multiplexed
        );
        assert_eq!(
            engine.network_estimate(other).unwrap().transport,
            Transport::Http1 { connections: 1 }
        );
        engine.use_adaptive_coalescing();
    }
}

#[test]
fn multiplexed_first_tile_matches_whole_block_pixels_in_both_body_orders() {
    // The first visible tile sits between two siblings in physical order.
    for codec in [Compression::None, Compression::Deflate] {
        let files = [single(256, 64, 7, codec)];
        let cog = parse_cog(&files[0]).unwrap();
        let spec = query(
            &cog,
            &[(1, 0), (0, 0), (2, 0)],
            vec![binding(0, 0)],
            Expr::band(0),
        );
        let ifd = cog.full_res();
        let first = ifd.tile_offsets[1] as usize;
        let end = first + ifd.tile_byte_counts[1] as usize;
        for tail_first in [false, true] {
            let cfg = Config {
                max_inflight_fetches: 4,
                ..Config::default()
            };
            let mut engine = register(&files, cfg);
            engine.set_transport(SourceId(0), 0, rg_exec::Transport::Multiplexed);
            engine.submit_native(spec.clone());
            let mut gets: Vec<_> = (0..4).map(|_| fetch(&mut engine)).collect();
            assert_eq!(gets[0].2.start, first);
            assert_eq!(gets[0].2.end, gets[1].2.start);
            assert_eq!(gets[1].2.end, end);
            assert_eq!(gets[2].2.end, first);
            assert_eq!(gets[3].2.start, end);
            if tail_first {
                gets.swap(0, 1);
            }
            for (i, (id, _, range)) in gets.into_iter().enumerate() {
                for chunk in files[0][range].chunks(37) {
                    engine.ingest_bytes(id, chunk).unwrap();
                }
                engine.fetch_end(id, Ok(()));
                if i == 0 && tail_first {
                    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
                }
            }
            let mut rows = [0; 3];
            loop {
                match engine.poll(WorkBudget::UNLIMITED) {
                    Action::NativeStrip {
                        tx,
                        row_start,
                        row_count,
                        data,
                        token,
                        ..
                    } => {
                        let oracle = rg_testkit::oracle::parse_cog(&files[0])
                            .unwrap()
                            .block(0, (tx, 0), BandIndex::new(1).unwrap())
                            .unwrap()
                            .unwrap()
                            .decode_from_slice(&files[0])
                            .unwrap();
                        let row = &mut rows[tx as usize];
                        assert_eq!(*row, row_start);
                        *row += row_count;
                        assert_eq!(data.len(), row_count as usize * 64 * 4);
                        for (i, texel) in data.chunks_exact(4).enumerate() {
                            let sample = oracle.sample(row_start as usize * 64 + i).unwrap();
                            let SampleValue::U16(v) = sample.value else {
                                panic!()
                            };
                            let word = u32::from_le_bytes(texel.try_into().unwrap());
                            assert_eq!(r32ui::decode(word), sample.valid.then(|| f32::from(v)));
                        }
                        engine.release(token);
                    }
                    Action::Done { stats, .. } => {
                        assert_eq!(rows, [64; 3]);
                        assert_eq!(stats.bytes_ingested_blocks, stats.total_planned_block_bytes);
                        assert!(stats.peak_arena_bytes <= cfg.arena_bytes);
                        break;
                    }
                    other => panic!("{other:?}"),
                }
            }
        }
    }
}

#[test]
fn first_tile_split_respects_slots_and_arena_and_releases_abandoned_tail() {
    let files = [single(128, 64, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let spec = query(&cog, &[(0, 0), (1, 0)], vec![binding(0, 0)], Expr::band(0));
    let tile_bytes = 64 * 64 * 2;
    let min_arena = 2 * tile_bytes + 16 * 64 * 8;
    for (slots, arena_bytes, expected) in [
        (1, 2 * min_arena, vec![2 * tile_bytes]),
        (2, 2 * min_arena, vec![tile_bytes; 2]),
        (3, min_arena, vec![tile_bytes; 2]),
        (3, 2 * min_arena, vec![1024, tile_bytes - 1024, tile_bytes]),
    ] {
        let mut engine = register(
            &files,
            Config {
                arena_bytes,
                max_inflight_fetches: slots,
                ..Config::default()
            },
        );
        engine.set_transport(SourceId(0), 0, rg_exec::Transport::Multiplexed);
        // Both explicit cancellation and a truncated prefix must discard out-of-order bytes.
        for truncate in [false, true] {
            engine.submit_native(spec.clone());
            let gets: Vec<_> = expected
                .iter()
                .map(|&len| {
                    let get = fetch(&mut engine);
                    assert_eq!(get.2.len(), len);
                    get
                })
                .collect();
            assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
            if gets.len() == 3 {
                let (tail_id, _, tail) = &gets[1];
                engine
                    .ingest_bytes(*tail_id, &files[0][tail.clone()])
                    .unwrap();
                engine.fetch_end(*tail_id, Ok(()));
            }
            if truncate {
                engine.fetch_end(gets[0].0, Ok(()));
                assert!(matches!(
                    engine.poll(WorkBudget::UNLIMITED),
                    Action::Failed { .. }
                ));
            } else {
                engine.cancel_active();
            }
            while matches!(engine.poll(WorkBudget::UNLIMITED), Action::Cancel { .. }) {}
            assert_eq!(engine.arena_used(), 0);
            assert!(engine.arena_peak() <= arena_bytes);
        }
    }
}

#[test]
fn superseded_ranges_feed_only_the_new_strip_and_fragment_programs() {
    let files = [single(128, 64, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let cfg = Config {
        arena_bytes: 2 * 64 * 64 * 2 + 64 * 16 * 8,
        ..Default::default()
    };
    let mut engine = register(&files, cfg);
    let native = query(&cog, &[(0, 0), (1, 0)], vec![binding(0, 0)], Expr::band(0));
    engine.submit_native(native);
    let (id, source, range) = fetch(&mut engine);
    // One GET owns both tiles. Its first decoder is already producing rows.
    assert_eq!(range.len(), 2 * 64 * 64 * 2);
    let cursor = range.start + 32 * 64 * 2;
    engine
        .ingest_bytes(id, &files[0][range.start..cursor])
        .unwrap();

    let replacement = query(
        &cog,
        &[(0, 0)],
        vec![binding(0, 0)],
        Expr::add(Expr::band(0), Expr::constant(100.0)),
    );
    let second = engine.submit_native(replacement);
    let Action::NativeStrip {
        query,
        row_start,
        data,
        token,
        ..
    } = engine.poll(WorkBudget::UNLIMITED)
    else {
        panic!("the new program must run immediately on the old watermark")
    };
    assert_eq!((query, row_start), (second, 0));
    let word = u32::from_le_bytes(data[..4].try_into().unwrap());
    assert_eq!(r32ui::decode(word), Some(156.0));
    engine.release(token);

    // Switch output port while another native strip is ready. Only the as-yet
    // untouched second decoder is needed by this window.
    let window = QuerySpec {
        inputs: vec![InputBinding::fixed(SourceId(0), 0, 0)],
        program: Program::compile(&Expr::sub(Expr::band(0), Expr::constant(13.0))).unwrap(),
        window: Rect::new(64, 0, 128, 64),
        output: rg_exec::OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
        reproj: None,
        resample: rg_kernel::ResampleMode::Nearest,
    };
    let mut net = SimNet::new(41, 27, 513);
    net.add_source(source, files[0].clone(), "v1");
    net.inflight.insert(
        id,
        InflightStream {
            object: rg_core::ObjectId::ROOT,
            mode: rg_core::FetchMode::Range,
            source,
            offset: range.start as u64,
            cursor: cursor as u64,
            end: range.end as u64,
            headers_sent: true,
        },
    );
    let (pixels, stats) = net.run_query(&mut engine, window.clone()).unwrap();
    assert_eq!((stats.http_block_fetches, stats.blocks_fetched), (0, 0));
    assert_eq!(stats.bytes_ingested_blocks, (range.end - cursor) as u64);
    assert!(net.inflight.is_empty());
    assert!(engine.arena_peak() <= cfg.arena_bytes);

    let (expected, cold) = net.run_query(&mut register(&files, cfg), window).unwrap();
    assert_eq!(cold.http_block_fetches, 1);
    assert_eq!(pixels, expected);
}

#[test]
fn near_complete_range_warms_cache_after_foreground_done() {
    let files = [single(128, 64, 7, Compression::Deflate)];
    let cog = parse_cog(&files[0]).unwrap();
    let cfg = Config {
        arena_bytes: 2 * 64 * 64 * 2 + 64 * 16 * 8,
        ..Default::default()
    };
    let mut engine = register(&files, cfg);
    let spec = query(&cog, &[(0, 0)], vec![binding(0, 0)], Expr::band(0));
    engine.submit_native(spec.clone());
    let (id, _, range) = fetch(&mut engine);
    let cursor = range.start + range.len().div_ceil(2);
    engine
        .ingest_bytes(id, &files[0][range.start..cursor])
        .unwrap();

    let mut resident = spec.clone();
    resident.have = vec![TileCoord {
        ifd: 0,
        tx: 0,
        ty: 0,
    }];
    let second = engine.submit_native(resident);
    assert!(
        matches!(engine.poll(WorkBudget::UNLIMITED), Action::Done { query, .. } if query == second)
    );
    engine
        .ingest_bytes(id, &files[0][cursor..range.end])
        .unwrap();
    engine.fetch_end(id, Ok(()));
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));

    let reversal = engine.submit_native(spec);
    let mut rows = 0;
    // With no network source, an accidental GET cannot succeed.
    let stats = SimNet::new(1, 5, 20)
        .drive(&mut engine, |engine, action| {
            let Action::NativeStrip {
                query,
                row_start,
                row_count,
                token,
                ..
            } = action
            else {
                panic!("unexpected {action:?}")
            };
            assert_eq!((query, row_start), (reversal, rows));
            rows += row_count;
            engine.release(token);
            Ok(())
        })
        .unwrap();
    assert_eq!(rows, 64);
    assert_eq!(
        (stats.http_block_fetches, stats.bytes_ingested_blocks),
        (0, 0)
    );
    assert!(engine.arena_peak() <= cfg.arena_bytes);
}

#[test]
fn only_bounded_cheap_tails_survive_and_hard_cancel_aborts_them_after_done() {
    let files = [single(512, 256, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let cfg = Config {
        coalesce_max_span_bytes: 1,
        arena_bytes: 4 * 256 * 256 * 2 + 256 * 16 * 8,
        ..Default::default()
    };
    let mut engine = register(&files, cfg);
    let mut spec = query(
        &cog,
        &[(0, 0), (1, 0), (0, 1), (1, 1)],
        vec![binding(0, 0)],
        Expr::band(0),
    );
    engine.submit_native(spec.clone());
    let mut ids = Vec::new();
    for numerator in [0, 4, 7, 7] {
        let (id, _, r) = fetch(&mut engine);
        let n = (r.len() * numerator / 8).max(1);
        engine
            .ingest_bytes(id, &files[0][r.start..r.start + n])
            .unwrap();
        ids.push(id);
    }
    engine.supersede_active();
    spec.tiles.clear();
    engine.submit_native(spec);
    let mut cancelled = Vec::new();
    loop {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Cancel { id } => cancelled.push(id),
            Action::Done { .. } => break,
            action => panic!("unexpected {action:?}"),
        }
    }
    cancelled.sort();
    // Equal tails retain the lower FetchId.
    assert_eq!(cancelled, [ids[0], ids[1], ids[3]]);
    assert_eq!(engine.arena_used(), 256 * 256 * 2);

    engine.cancel_active();
    let last = ids[2];
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Cancel { id } if id == last));
    engine.ingest_bytes(last, &[0; 37]).unwrap();
    engine.fetch_end(last, Err("late reset".into()));
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
    assert_eq!(engine.arena_used(), 0);
    assert!(engine.arena_peak() <= cfg.arena_bytes);
}

#[test]
fn failed_or_over_budget_background_decoders_are_reclaimed() {
    let files = [single(128, 64, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    for shrink in [false, true] {
        let mut engine = register(&files, Config::default());
        engine.submit_native(query(&cog, &[(0, 0)], vec![binding(0, 0)], Expr::band(0)));
        let (old, _, r) = fetch(&mut engine);
        engine
            .ingest_bytes(old, &files[0][r.start..r.end - 1])
            .unwrap();
        engine.supersede_active();
        if shrink {
            engine.set_budget(1024, 16);
            assert_eq!(engine.arena_used(), 0);
            assert!(
                matches!(engine.poll(WorkBudget::UNLIMITED), Action::Cancel { id } if id == old)
            );
        }
        let budget = 2 * 64 * 64 * 2 + 64 * 16 * 8;
        engine.set_budget(budget, 16);
        let next = engine.submit_native(query(&cog, &[(1, 0)], vec![binding(0, 0)], Expr::band(0)));
        let (new, _, r) = fetch(&mut engine);
        assert_eq!(engine.foreground_bytes(old, 1), 0);
        assert_eq!(engine.foreground_bytes(new, r.len()), r.len());
        engine.fetch_end(old, Ok(())); // truncated drain, or a late completion after budget cancellation
        engine.ingest_bytes(new, &files[0][r]).unwrap();
        engine.fetch_end(new, Ok(()));
        let stats = SimNet::new(1, 5, 20)
            .drive(&mut engine, |engine, a| {
                let Action::NativeStrip { query, token, .. } = a else {
                    panic!("{a:?}")
                };
                assert_eq!(query, next);
                engine.release(token);
                Ok(())
            })
            .unwrap();
        assert_eq!(stats.native.rows, 64);
        assert_eq!(engine.arena_used(), 64 * 64 * 2);
        assert!(stats.peak_arena_bytes <= budget);
    }
}

#[test]
fn multiplexed_cold_window_and_pan_match_every_source_pixel() {
    let source = SourceId(0);
    let file = single(256, 64, 13, Compression::Deflate);
    let _cog = parse_cog(&file).unwrap();
    for seed in [4, 13, 29] {
        let mut engine = Engine::new(cold_block_config());
        engine.set_transport(source, 1, rg_exec::Transport::Multiplexed);
        let mut net = SimNet::new(seed, 1, 1536);
        net.add_source(source, file.clone(), "v1");
        for y0 in [0, 128] {
            let (pixels, stats) = net
                .run_query(
                    &mut engine,
                    QuerySpec {
                        inputs: vec![InputBinding::fixed(source, 0, 0)],
                        window: Rect::new(0, y0, 192, y0 + 128),
                        reproj: None,
                        resample: rg_kernel::ResampleMode::Nearest,
                        program: Program::compile(&Expr::band(0)).unwrap(),
                        output: rg_exec::OutputSpec {
                            format: PixelFormat::F32,
                            ramp: None,
                            histogram: None,
                        },
                    },
                )
                .unwrap();
            assert_eq!(stats.http_block_fetches, 4); // Two rows plus two spare streams for first paint.
            assert_eq!(stats.bytes_ingested_blocks, stats.total_planned_block_bytes);
            for ty in 0..2 {
                for tx in 0..3 {
                    let oracle = rg_testkit::oracle::parse_cog(&file)
                        .unwrap()
                        .block(0, (tx, ty + y0 / 64), BandIndex::new(1).unwrap())
                        .unwrap()
                        .unwrap()
                        .decode_from_slice(&file)
                        .unwrap();
                    for i in 0..64 * 64 {
                        let sample = oracle.sample(i).unwrap();
                        let SampleValue::U16(v) = sample.value else {
                            panic!()
                        };
                        let expected = if sample.valid { f32::from(v) } else { f32::NAN };
                        let x = tx as usize * 64 + i % 64;
                        let y = ty as usize * 64 + i / 64;
                        let pos = (y * 192 + x) * 4;
                        assert_eq!(&pixels[pos..pos + 4], &expected.to_le_bytes());
                    }
                }
            }
        }
    }
}

#[test]
fn reversed_overview_pipelines_fine_handshake_without_sharing_the_coarse_link() {
    // The last fine tile, a 32 KiB gap, then a single overview tile.
    let mut file = single(416, 208, 0, Compression::None);
    let mut cog = parse_cog(&file).unwrap();
    let coarse_file = single(208, 208, 1, Compression::None);
    let mut coarse = parse_cog(&coarse_file).unwrap().ifds[0].clone();
    let coarse_len = coarse.tile_byte_counts[0] as usize;
    let payload = coarse.tile_offsets[0] as usize;
    let fine = cog.full_res();
    let fine_start = *fine.tile_offsets.last().unwrap() as usize;
    let fine_end = fine_start + *fine.tile_byte_counts.last().unwrap() as usize;
    let coarse_start = fine_end + 32 * 1024;
    file.resize(coarse_start, 0);
    file.extend_from_slice(&coarse_file[payload..payload + coarse_len]);
    coarse.tile_offsets = vec![coarse_start as u64].into();
    cog.ifds = vec![fine.clone(), coarse].into();

    let mut spec = query(&cog, &[(1, 1)], vec![binding(0, 0)], Expr::band(0));
    spec.tiles.push(NativeTileSpec {
        tile_id: 11,
        primary_ifd: 1,
        tx: 0,
        ty: 0,
        valid_rect: Rect::new(0, 0, 208, 208),
    });

    // One tick transfers one byte at 5 Mbps. Use integer time for exact event ordering.
    const RTT: usize = 62_500; // 100 ms
    const CHUNK: usize = 16 * 1024;
    let run = |adaptive| {
        let mut engine = Engine::new(Config::default());
        engine.register_source_index(SourceId(0), cog.clone());
        engine.set_coalescing(256 * 1024, 4 << 20, 6, 128 * 1024);
        engine.set_transport(SourceId(0), 0, rg_exec::Transport::Http1 { connections: 6 });
        if adaptive {
            engine.use_adaptive_coalescing();
        }
        engine.submit_native(spec.clone());
        let mut now = 0;
        let mut first_strip = None;
        let mut gets = Vec::new();
        let mut requests = std::collections::VecDeque::new();
        loop {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id, offset, len, ..
                } => {
                    let range = offset as usize..(offset + len) as usize;
                    gets.push((now, range.clone()));
                    requests.push_back((id, range, Some(now + RTT)));
                }
                Action::NativeStrip { token, ifd, .. } => {
                    first_strip.get_or_insert((ifd, now));
                    engine.release(token);
                }
                Action::Idle => {
                    let (id, range, headers_at) = requests.front_mut().expect("stalled");
                    if let Some(headers_at) = headers_at.take() {
                        // A second body becoming available before the first one
                        // drained would make our full-bandwidth transfer time invalid.
                        assert!(now <= headers_at, "coarse and fine bodies overlap");
                        now = headers_at;
                        engine
                            .response_begin(
                                *id,
                                &ResponseMeta {
                                    status: 206,
                                    content_range_start: Some(range.start as u64),
                                    content_range_end_inclusive: Some(range.end as u64 - 1),
                                    content_length: Some(range.len() as u64),
                                    complete_length: Some(file.len() as u64),
                                    validator: None,
                                },
                            )
                            .unwrap();
                    } else {
                        let n = CHUNK.min(range.len());
                        engine
                            .ingest_bytes(*id, &file[range.start..range.start + n])
                            .unwrap();
                        range.start += n;
                        now += n;
                        if range.start == range.end {
                            engine.fetch_end(*id, Ok(()));
                            requests.pop_front();
                        }
                    }
                }
                Action::Done { stats, .. } => {
                    assert_eq!(gets.len() as u32, stats.http_block_fetches);
                    if adaptive {
                        assert_eq!(first_strip, Some((1, RTT + CHUNK))); // 126.2144 ms
                        assert_eq!(gets.len(), 2);
                        assert_eq!(gets[0], (0, coarse_start..file.len()));
                        assert_eq!(gets[1].1, fine_start..fine_end);
                        let coarse_end = RTT + coarse_len;
                        // Earliest chunk boundary at which the tail fits inside an RTT.
                        assert!((coarse_end..coarse_end + CHUNK).contains(&(gets[1].0 + RTT)));
                        assert!(gets[1].0 < coarse_end);
                        assert_eq!(stats.bytes_ingested_blocks, stats.total_planned_block_bytes);
                    } else {
                        assert_eq!(gets, [(0, fine_start..file.len())]);
                    }
                    return now;
                }
                unexpected => panic!("{unexpected:?}"),
            }
        }
    };
    let baseline = run(false);
    assert!(run(true) < baseline);
}

#[test]
fn reused_prefix_does_not_commit_the_rest_of_a_large_coalesced_range() {
    let files = [single(512, 256, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let mut engine = register(&files, Config::default());
    engine.submit_native(query(
        &cog,
        &[(0, 0), (1, 0), (0, 1), (1, 1)],
        vec![binding(0, 0)],
        Expr::band(0),
    ));
    let (id, _, r) = fetch(&mut engine);
    let tile_len = 256 * 256 * 2;
    assert_eq!(r.len(), 4 * tile_len);
    engine
        .ingest_bytes(id, &files[0][r.start..r.start + 37])
        .unwrap();
    let replacement =
        engine.submit_native(query(&cog, &[(0, 0)], vec![binding(0, 0)], Expr::band(0)));
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
    assert_eq!(engine.foreground_bytes(id, tile_len), tile_len - 37);
    engine
        .ingest_bytes(id, &files[0][r.start + 37..r.start + tile_len + 19])
        .unwrap();
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Cancel { id: old } if old == id));
    assert_eq!(engine.arena_used(), tile_len);
    let stats = SimNet::new(1, 5, 20)
        .drive(&mut engine, |engine, a| {
            let Action::NativeStrip { query, token, .. } = a else {
                panic!("{a:?}")
            };
            assert_eq!(query, replacement);
            engine.release(token);
            Ok(())
        })
        .unwrap();
    assert_eq!(stats.native.rows, 256);
    assert_eq!(stats.bytes_ingested_blocks, (tile_len - 37) as u64);
    assert_eq!(stats.http_block_fetches, 0);
}

#[test]
fn foreground_admission_reclaims_a_speculative_decoder_at_exact_budget() {
    let files = [single(128, 64, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let budget = 64 * 64 * 2 + 64 * 16 * 8;
    let mut engine = register(
        &files,
        Config {
            arena_bytes: budget,
            ..Default::default()
        },
    );
    engine.submit_native(query(&cog, &[(0, 0)], vec![binding(0, 0)], Expr::band(0)));
    let (old, _, r) = fetch(&mut engine);
    engine
        .ingest_bytes(old, &files[0][r.start..r.end - 1])
        .unwrap();
    engine.submit_native(query(&cog, &[(1, 0)], vec![binding(0, 0)], Expr::band(0)));
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Cancel { id } if id == old));
    let (id, _, r) = fetch(&mut engine);
    engine.ingest_bytes(id, &files[0][r]).unwrap();
    engine.fetch_end(id, Ok(()));
    let Action::NativeStrip { token, .. } = engine.poll(WorkBudget::UNLIMITED) else {
        panic!("expected new tile")
    };
    engine.supersede_active();
    engine.release(token);
    engine.set_budget(1024, 16);
    assert!(engine.arena_used() <= 1024);
    assert!(engine.arena_peak() > 1024);
}

#[test]
fn detached_tail_is_excluded_from_live_query_bytes() {
    let files = [single(128, 64, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let mut engine = register(&files, Config::default());
    let spec = |x| query(&cog, &[(x, 0)], vec![binding(0, 0)], Expr::band(0));
    engine.submit_native(spec(0));
    let (old, _, first) = fetch(&mut engine);
    engine
        .ingest_bytes(old, &files[0][first.start..first.end - 7])
        .unwrap();
    engine.submit_native(spec(1));
    let (new, _, second) = fetch(&mut engine);
    assert_eq!(engine.foreground_bytes(old, 7), 0);
    engine
        .ingest_bytes(old, &files[0][first.end - 7..first.end])
        .unwrap();
    engine.fetch_end(old, Ok(()));
    let len = second.len();
    engine.ingest_bytes(new, &files[0][second]).unwrap();
    engine.fetch_end(new, Ok(()));
    let stats = SimNet::new(1, 5, 20)
        .drive(&mut engine, |engine, action| {
            let Action::NativeStrip { token, .. } = action else {
                panic!("{action:?}")
            };
            engine.release(token);
            Ok(())
        })
        .unwrap();
    assert_eq!(stats.bytes_ingested_blocks, len as u64);
    assert_eq!(stats.native.rows, 64);
}

fn run_native_rgb(files: &[Vec<u8>], spec: NativeRgbQuerySpec) -> (Vec<u8>, QueryStats) {
    let mut net = SimNet::new(0x5247_4201, 29, 1009);
    let mut engine = Engine::new(cold_block_config());
    for (i, file) in files.iter().enumerate() {
        net.add_source(SourceId(i as u32), file.clone(), "v1");
    }
    let qid = engine.submit_native_rgb(spec.clone());
    let tile = spec.tiles[0];
    let w = tile.valid_rect.width() as usize;
    let h = tile.valid_rect.height() as usize;
    let mut out = vec![0u8; w * h * 4];
    let mut rows_seen = 0u32;
    let stats = net
        .drive(&mut engine, |engine, action| {
            let Action::NativeStrip {
                query,
                row_start,
                row_count,
                tile_w,
                tile_h,
                format,
                data,
                token,
                ..
            } = action
            else {
                panic!("unexpected action: {action:?}");
            };
            assert_eq!(query, qid);
            assert_eq!(format, PixelFormat::Rgba8);
            assert_eq!(tile_w as usize, w);
            assert_eq!(tile_h as usize, h);
            assert_eq!(row_start, rows_seen);
            assert_eq!(data.len(), w * row_count as usize * 4);
            let off = row_start as usize * w * 4;
            out[off..off + data.len()].copy_from_slice(&data);
            rows_seen += row_count;
            engine.release(token);
            Ok(())
        })
        .unwrap();
    assert_eq!(rows_seen as usize, h);
    (out, stats)
}

#[test]
fn native_rgb_three_separate_cogs_and_nodata() {
    let files = [
        single(64, 64, 1, Compression::Deflate),
        single(64, 64, 5, Compression::Deflate),
        single(64, 64, 11, Compression::Deflate),
    ];
    let stretch = rg_kernel::RgbStretch::uniform(0.0, 31000.0, 2.0);
    let spec = NativeRgbQuerySpec {
        tiles: vec![NativeTileSpec {
            tile_id: 0,
            primary_ifd: 0,
            tx: 0,
            ty: 0,
            valid_rect: Rect::new(0, 0, 64, 64),
        }],
        inputs: vec![binding(0, 0), binding(1, 0), binding(2, 0)],
        programs: [
            Program::compile(&Expr::band(0)).unwrap(),
            Program::compile(&Expr::band(1)).unwrap(),
            Program::compile(&Expr::band(2)).unwrap(),
        ],
        stretch,
        have: Vec::new(),
        band_rows: 16,
    };
    let (rgba, stats) = run_native_rgb(&files, spec);
    assert_eq!(stats.blocks_fetched, 3);

    let mut nodata_pixels = 0usize;
    let mut valid_pixels = 0usize;
    for px in 0..(64 * 64) {
        let off = px * 4;
        let sample = |bias: u32| -> Option<f32> {
            let n = px as u32 + bias;
            if n % 31 == 0 {
                None
            } else {
                Some((n.wrapping_mul(n + 1) % 31001) as f32)
            }
        };
        match (sample(1), sample(5), sample(11)) {
            (Some(r), Some(g), Some(b)) => {
                valid_pixels += 1;
                let enc = |v: f32| {
                    let t = (v / 31000.0).clamp(0.0, 1.0).powf(0.5);
                    (t * 255.0 + 0.5) as u8
                };
                assert_eq!(&rgba[off..off + 4], &[enc(r), enc(g), enc(b), 255]);
            }
            _ => {
                nodata_pixels += 1;
                assert_eq!(&rgba[off..off + 4], &[0, 0, 0, 0]);
            }
        }
    }
    assert!(valid_pixels > 3000 && nodata_pixels > 100);
}

#[test]
fn native_rgb_chunky_single_cog_three_bands() {
    let spec = GeoTiffSpec {
        width: 32,
        height: 32,
        sample: GeoTiffSample::U8,
        bands: 3,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::Rgb,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: Some("0"),
        bbox: [0., 0., 32., 32.],
        epsg: 3857,
    };
    let options = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(32),
        ..Default::default()
    };
    let file = write_geotiff_with_options(&spec, options, |buf| {
        for y in 0..32u8 {
            for x in 0..32u8 {
                if x == 0 && y == 0 {
                    buf.extend_from_slice(&[0, 100, 200]);
                } else {
                    buf.extend_from_slice(&[x * 7 + 1, y * 7 + 1, (x ^ y) * 7 + 1]);
                }
            }
        }
    })
    .to_vec();
    let query = NativeRgbQuerySpec {
        tiles: vec![NativeTileSpec {
            tile_id: 0,
            primary_ifd: 0,
            tx: 0,
            ty: 0,
            valid_rect: Rect::new(0, 0, 32, 32),
        }],
        inputs: vec![binding(0, 0), binding(0, 1), binding(0, 2)],
        programs: [
            Program::compile(&Expr::band(0)).unwrap(),
            Program::compile(&Expr::band(1)).unwrap(),
            Program::compile(&Expr::band(2)).unwrap(),
        ],
        stretch: rg_kernel::RgbStretch::uniform(0.0, 255.0, 1.0),
        have: Vec::new(),
        band_rows: 16,
    };
    let (rgba, stats) = run_native_rgb(&[file], query);
    assert_eq!(stats.blocks_fetched, 1);
    assert_eq!(&rgba[0..4], &[0, 0, 0, 0]);
    for y in 0..32u8 {
        for x in 0..32u8 {
            if x == 0 && y == 0 {
                continue;
            }
            let off = (y as usize * 32 + x as usize) * 4;
            assert_eq!(
                &rgba[off..off + 4],
                &[x * 7 + 1, y * 7 + 1, (x ^ y) * 7 + 1, 255]
            );
        }
    }
}

pub(super) fn jpeg_fixture() -> Vec<u8> {
    let mut dqt = vec![0xFF, 0xDB, 0x00, 67, 0x00];
    dqt.extend_from_slice(&[1u8; 64]);
    let mut dht_dc = vec![0xFF, 0xC4, 0x00, 31, 0x00];
    let mut dc_counts = [0u8; 16];
    dc_counts[3] = 12;
    dht_dc.extend_from_slice(&dc_counts);
    dht_dc.extend(0u8..12);
    let mut dht_ac = vec![0xFF, 0xC4, 0x00, 20, 0x10];
    let mut ac_counts = [0u8; 16];
    ac_counts[0] = 1;
    dht_ac.extend_from_slice(&ac_counts);
    dht_ac.push(0x00);

    let mut sof = vec![0xFF, 0xC0, 0x00, 17, 8, 0, 16, 0, 16, 3];
    for c in 1..=3u8 {
        sof.extend_from_slice(&[c, 0x11, 0x00]);
    }
    let mut sos = vec![0xFF, 0xDA, 0x00, 12, 3];
    for c in 1..=3u8 {
        sos.extend_from_slice(&[c, 0x00]);
    }
    sos.extend_from_slice(&[0x00, 0x3F, 0x00]);

    let comps = [128u8, 180, 128];
    let mut scan = Vec::new();
    let mut bit_buf = 0u32;
    let mut bit_cnt = 0u8;
    let mut push_bits = |val: u32, len: u8| {
        bit_buf = (bit_buf << len) | (val & ((1u32 << len) - 1));
        bit_cnt += len;
        while bit_cnt >= 8 {
            bit_cnt -= 8;
            let byte = ((bit_buf >> bit_cnt) & 0xFF) as u8;
            scan.push(byte);
            if byte == 0xFF {
                scan.push(0x00);
            }
        }
    };
    let mut prev_dc = [0i32; 3];
    for _ in 0..4 {
        for (c, &val) in comps.iter().enumerate() {
            let dc = (val as i32 - 128) * 8;
            let diff = dc - prev_dc[c];
            prev_dc[c] = dc;
            if diff == 0 {
                push_bits(0, 4);
            } else {
                let abs = diff.unsigned_abs();
                let cat = (32 - abs.leading_zeros()) as u8;
                push_bits(cat as u32, 4);
                let mag = if diff > 0 {
                    diff as u32
                } else {
                    ((1i32 << cat) - 1 + diff) as u32
                };
                push_bits(mag, cat);
            }
            push_bits(0, 1);
        }
    }
    drop(push_bits);
    if bit_cnt > 0 {
        let pad = 8 - bit_cnt;
        let byte = (((bit_buf << pad) | ((1u32 << pad) - 1)) & 0xFF) as u8;
        scan.push(byte);
        if byte == 0xFF {
            scan.push(0x00);
        }
    }

    let mut jpeg_tables = vec![0xFF, 0xD8];
    jpeg_tables.extend_from_slice(&dqt);
    jpeg_tables.extend_from_slice(&dht_dc);
    jpeg_tables.extend_from_slice(&dht_ac);
    jpeg_tables.extend_from_slice(&[0xFF, 0xD9]);

    let mut tile_bytes = vec![0xFF, 0xD8];
    tile_bytes.extend_from_slice(&sof);
    tile_bytes.extend_from_slice(&sos);
    tile_bytes.extend_from_slice(&scan);
    tile_bytes.extend_from_slice(&[0xFF, 0xD9]);

    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes());

    let n_tags = 15u16;
    let ifd_size = 2 + (n_tags as usize) * 12 + 4;
    let mut data_off = 8 + ifd_size;
    let mut extra = Vec::new();
    let mut alloc = |bytes: &[u8]| -> u32 {
        let off = data_off as u32;
        extra.extend_from_slice(bytes);
        data_off += bytes.len();
        off
    };

    let bps_off = alloc(
        &[8u16, 8, 8]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let tables_off = alloc(&jpeg_tables);
    let scale_off = alloc(
        &[1.0f64, 1.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let tie_off = alloc(
        &[0.0f64, 0.0, 0.0, 0.0, 16.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let geokeys_off = alloc(
        &[
            1u16, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>(),
    );
    let tile_off = alloc(&tile_bytes);

    let push_tag = |out: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };
    tiff.extend_from_slice(&n_tags.to_le_bytes());
    push_tag(&mut tiff, 256, 4, 1, 16);
    push_tag(&mut tiff, 257, 4, 1, 16);
    push_tag(&mut tiff, 258, 3, 3, bps_off);
    push_tag(&mut tiff, 259, 3, 1, 7);
    push_tag(&mut tiff, 262, 3, 1, 6);
    push_tag(&mut tiff, 277, 3, 1, 3);
    push_tag(&mut tiff, 284, 3, 1, 1);
    push_tag(&mut tiff, 322, 4, 1, 16);
    push_tag(&mut tiff, 323, 4, 1, 16);
    push_tag(&mut tiff, 324, 4, 1, tile_off);
    push_tag(&mut tiff, 325, 4, 1, tile_bytes.len() as u32);
    push_tag(&mut tiff, 347, 7, jpeg_tables.len() as u32, tables_off);
    push_tag(&mut tiff, 33550, 12, 3, scale_off);
    push_tag(&mut tiff, 33922, 12, 6, tie_off);
    push_tag(&mut tiff, 34735, 3, 16, geokeys_off);
    tiff.extend_from_slice(&0u32.to_le_bytes());
    tiff.extend_from_slice(&extra);

    tiff
}

#[test]
fn native_jpeg_3band_rgb_cog_with_tables_and_row_streaming_false() {
    let tiff = jpeg_fixture();
    let cog = parse_cog(&tiff).expect("parse JPEG COG with JPEGTables");
    assert_eq!(cog.full_res().compression, rg_format::TiffCompression::Jpeg);
    assert!(cog.full_res().jpeg_tables.is_some());

    let mut sources = BTreeMap::new();
    sources.insert(SourceId(0), cog.into());
    let inputs = vec![binding(0, 0), binding(0, 1), binding(0, 2)];
    let level = resolve_common_grid(&sources, &inputs, 0).unwrap();
    assert!(!level.row_streaming, "JPEG must set row_streaming = false");

    let query = NativeRgbQuerySpec {
        tiles: vec![NativeTileSpec {
            tile_id: 0,
            primary_ifd: 0,
            tx: 0,
            ty: 0,
            valid_rect: Rect::new(0, 0, 16, 16),
        }],
        inputs,
        programs: [
            Program::compile(&Expr::band(0)).unwrap(),
            Program::compile(&Expr::band(1)).unwrap(),
            Program::compile(&Expr::band(2)).unwrap(),
        ],
        stretch: rg_kernel::RgbStretch::uniform(0.0, 255.0, 1.0),
        have: Vec::new(),
        band_rows: 16,
    };
    let (rgba, stats) = run_native_rgb(&[tiff], query);
    assert_eq!(stats.blocks_fetched, 1);
    for px in rgba.chunks_exact(4) {
        assert!(px[0].abs_diff(128) <= 2, "R={}", px[0]);
        assert!(px[1].abs_diff(110) <= 2, "G={}", px[1]);
        assert!(px[2].abs_diff(220) <= 2, "B={}", px[2]);
        assert_eq!(px[3], 255);
    }
}

/// `MosaicPlanner` slices exactly like its parts: stepping with a one-unit
/// budget takes the fit steps + mask steps (+ overlap batches), any larger
/// budget reaches the same result in fewer calls, and the geometry is always
/// reported on the step that fits it.
#[test]
fn mosaic_planner_step_count_and_budget_parity() {
    use rg_mosaic::{MosaicFit, MosaicLayout, MosaicMasks, MosaicPlanner, MosaicScene, Step};
    use rg_plan::Camera3857;
    let mut sources = BTreeMap::new();
    let mut scenes = Vec::new();
    for id in 0..3u32 {
        let bytes = single(32, 16, 1 + id as u16 * 7, Compression::Deflate);
        let mut cog = parse_cog(&bytes).unwrap();
        for d in std::sync::Arc::make_mut(&mut cog.ifds).iter_mut() {
            d.pixel_to_crs.c += f64::from(id) * 24.;
            d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
        }
        sources.insert(SourceId(id), cog.into());
        scenes.push(MosaicScene {
            inputs: vec![binding(id, 0)],
            bounds: None,
        });
    }
    let camera = Camera3857 {
        bounds: [0., 0., 80., 32.],
        width: 80,
        height: 32,
    };
    let (gpu, have) = (1 << 30, Default::default());

    // Reference: drive the parts by hand.
    let mut fit = MosaicFit::new(&scenes, camera, gpu, false).unwrap();
    let mut fit_steps = 0;
    let layout = loop {
        fit_steps += 1;
        if let Step::Done(layout) = fit.advance(&sources, &scenes, &have).unwrap() {
            break layout;
        }
    };
    let mut job = MosaicMasks::new(&layout, camera, &sources, &scenes).unwrap();
    let mut mask_steps = 1;
    while !job.advance(&layout, &sources, &scenes).unwrap() {
        mask_steps += 1;
    }
    let (reference, _) = job.finish();
    assert_eq!(reference.len(), layout.view.tiles.len());

    let run = |budget: u64, overlap: bool| {
        let mut planner = MosaicPlanner::new(
            &scenes,
            camera,
            gpu,
            false,
            true,
            overlap,
            rg_core::CompositeKind::FirstValid,
        )
        .unwrap();
        let (mut calls, mut fitted_at) = (0, None);
        loop {
            calls += 1;
            let out = planner.step(&sources, &scenes, &have, budget).unwrap();
            if out.fitted {
                assert!(fitted_at.replace(calls).is_none());
            }
            if let Some(ready) = out.ready {
                return (calls, fitted_at.unwrap(), ready);
            }
        }
    };
    // One unit per step: fit steps, then each mask step, ending on the last mask step.
    let (calls, fitted_at, ready) = run(1, false);
    assert_eq!((fitted_at, calls), (fit_steps, fit_steps + mask_steps));
    assert_eq!(ready.masks.as_ref().unwrap().len(), reference.len());
    let rows = |m: &rg_plan::ClipMask, h: u32| -> Vec<Vec<std::ops::Range<u32>>> {
        (0..h as usize)
            .map(|y| match m {
                rg_plan::ClipMask::Empty => vec![],
                rg_plan::ClipMask::Full => vec![0..u32::MAX],
                rg_plan::ClipMask::Rows(r) => r.row(y).to_vec(),
            })
            .collect()
    };
    for ((a, b), mesh) in ready
        .masks
        .as_ref()
        .unwrap()
        .iter()
        .zip(&reference)
        .zip(&layout.view.tiles)
    {
        let h = mesh.tile.valid_rect.height();
        assert_eq!(rows(a, h), rows(b, h));
    }
    // An unlimited budget stops only at the published geometry, then finishes.
    let (calls, fitted_at, big) = run(u64::MAX, false);
    assert_eq!((calls, fitted_at), (2, 1));
    assert_eq!(big.layout.scene_ids, ready.layout.scene_ids);
    assert_eq!(
        big.layout.view,
        MosaicLayout::build(&sources, &scenes, camera, gpu, false, &have)
            .map(|l| l.view)
            .unwrap()
    );
    // The overlap stage only adds batches; an unlimited budget still takes two calls.
    let (tight, _, _) = run(1, true);
    assert!(tight >= fit_steps + mask_steps);
    assert_eq!(run(u64::MAX, true).0, 2);
}

#[test]
fn pan_delta_reads_only_the_uncovered_column() {
    use rg_exec::{MosaicResidency, MosaicScene, ResidentPixels};
    use rg_plan::Camera3857;

    // A 64x32 strip over a 64x32 viewport, two disjoint blocks per column.
    // Give the panned lower scene its own byte source and declare nodata: only
    // actual opaque textures can rule out having to read its covered pixels.
    let file = |left: f64, bias: u16| {
        let spec = GeoTiffSpec {
            width: 64,
            height: 32,
            bands: 1,
            sample: GeoTiffSample::U16,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata: Some("65535"),
            bbox: [left, 0., left + 64., 32.],
            epsg: 3857,
        };
        let options = GeoTiffWriteOptions {
            compression: Compression::None,
            tile_size: Some(16),
            ..Default::default()
        };
        write_geotiff_with_options(&spec, options, |buf| {
            for i in 0..2048u16 {
                buf.extend_from_slice(&(i + bias).to_le_bytes());
            }
        })
        .to_vec()
    };
    let scene = |id| MosaicScene {
        inputs: vec![binding(id, 0)],
        bounds: None,
    };
    let camera = |left| Camera3857 {
        bounds: [left, 0., left + 64., 32.],
        width: 64,
        height: 32,
    };
    let program = Program::compile(&Expr::band(0)).unwrap();
    let mut have = MosaicResidency::new();
    let mut pixels = ResidentPixels {
        bilinear: false,
        ..Default::default()
    };
    let mut engine = Engine::new(Config::default());
    let mut net = SimNet::new(71, 17, 121);
    for (i, origin) in [0., 16.].into_iter().enumerate() {
        let bytes = file(origin, i as u16 * 4096);
        let id = SourceId(i as u32);
        engine.register_source_index(id, parse_cog(&bytes).unwrap());
        net.add_source(id, bytes, "v1");
    }
    engine.submit_native_mosaic(vec![scene(0)], camera(0.), program.clone(), have.clone());
    net.drive(&mut engine, |e, action| {
        if let Action::NativeStrip {
            ifd,
            tx,
            ty,
            data,
            row_start,
            row_count,
            tile_h,
            token,
            ..
        } = action
        {
            assert!(data.as_chunks::<4>().0.iter().all(|p| p != &[0, 0, 0, 0]));
            if row_start + row_count == tile_h {
                have.entry(scene(0).inputs)
                    .or_default()
                    .insert(TileCoord { ifd, tx, ty });
                pixels
                    .opaque
                    .entry(scene(0).inputs)
                    .or_default()
                    .insert(TileCoord { ifd, tx, ty });
            }
            e.release(token);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(have[&scene(0).inputs].len(), 8);
    // A fresh engine and the same exact GPU keys, without opacity evidence,
    // must read the entire newcomer because its upper may have holes.
    let mut control = Engine::new(Config::default());
    for (i, origin) in [0., 16.].into_iter().enumerate() {
        control.register_source_index(
            SourceId(i as u32),
            parse_cog(&file(origin, i as u16 * 4096)).unwrap(),
        );
    }
    control.submit_native_mosaic(
        vec![scene(1), scene(0)],
        camera(16.),
        program.clone(),
        have.clone(),
    );
    let baseline = net
        .drive(&mut control, |e, action| {
            if let Action::NativeStrip { token, .. } = action {
                e.release(token);
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(
        (baseline.blocks_fetched, baseline.bytes_ingested_blocks),
        (8, 4096)
    );
    engine.submit_native_mosaic_with_pixels(
        vec![scene(1), scene(0)],
        camera(16.),
        program,
        have,
        pixels,
        false,
        None,
    );
    let mut emitted = Vec::new();
    let stats = net
        .drive(&mut engine, |e, action| {
            if let Action::NativeStrip {
                tx,
                ty,
                row_start,
                data,
                token,
                ..
            } = action
            {
                if row_start == 0 {
                    emitted.push((tx, ty));
                }
                // Verify the strip actually comes from the eastern part of the newcomer.
                let first = u32::from_le_bytes(data[..4].try_into().unwrap());
                assert_eq!(
                    first,
                    r32ui::encode((4096 + 48 + 64 * (ty * 16 + row_start)) as f32)
                );
                e.release(token);
            }
            Ok(())
        })
        .unwrap();
    emitted.sort();
    assert_eq!(emitted, [(3, 0), (3, 1)]);
    assert_eq!(
        (stats.blocks_fetched, stats.bytes_ingested_blocks),
        (2, 1024)
    );
    // Eight pinned keys (the western column touches the viewport edge) and
    // six wholly hidden newcomer tiles. Only its two eastern tiles stream.
    assert_eq!(stats.native.resident_tiles_skipped, 14);
    assert_eq!(stats.native.resident_hidden_tiles, 6);
    assert!(stats.native.filter_donors_omitted);
}

mod pan_differential;

#[test]
fn mosaic_scene_slots_may_alias_one_physical_binding() {
    use rg_exec::MosaicScene;
    use rg_plan::Camera3857;
    // Two expression slots of one scene bound to the same source band: the query's
    // input list holds that binding once, but every slot must still be evaluated.
    let spec = GeoTiffSpec {
        width: 32,
        height: 32,
        bands: 1,
        sample: GeoTiffSample::U16,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: None,
        bbox: [0., 0., 32., 32.],
        epsg: 3857,
    };
    let options = GeoTiffWriteOptions {
        compression: Compression::None,
        tile_size: Some(16),
        ..Default::default()
    };
    let bytes = write_geotiff_with_options(&spec, options, |buf| {
        for i in 0..1024u16 {
            buf.extend_from_slice(&i.to_le_bytes());
        }
    })
    .to_vec();
    let mut engine = Engine::new(Config::default());
    let mut net = SimNet::new(3, 11, 97);
    engine.register_source_index(SourceId(0), parse_cog(&bytes).unwrap());
    net.add_source(SourceId(0), bytes, "v1");
    let program = Program::compile(&Expr::band(1)).unwrap();
    engine.submit_native_mosaic(
        vec![MosaicScene {
            inputs: vec![binding(0, 0), binding(0, 0)],
            bounds: None,
        }],
        Camera3857 {
            bounds: [0., 0., 32., 32.],
            width: 32,
            height: 32,
        },
        program,
        Default::default(),
    );
    let mut strips = 0;
    net.drive(&mut engine, |e, action| {
        if let Action::NativeStrip { data, token, .. } = action {
            assert!(data.as_chunks::<4>().0.iter().all(|p| p != &[0; 4]));
            strips += 1;
            e.release(token);
        }
        Ok(())
    })
    .unwrap();
    assert!(strips > 0);
}

#[test]
fn late_join_unread_gap_saves_one_get() {
    let files = [single(128, 64, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let tile = 64 * 64 * 2;
    let view = |coords: &[_]| query(&cog, coords, vec![binding(0, 0)], Expr::band(0));
    let replacement = view(&[(1, 0)]);
    let (expected, _) = native_strips(&files, &replacement, 42);
    for consumed in [0, tile, tile + 1] {
        let mut engine = register(
            &files,
            Config {
                max_inflight_fetches: 1,
                ..Default::default()
            },
        );
        engine.set_coalescing(tile as u64, 65536, 1, 65536);
        engine.submit_native(view(&[(0, 0), (0, 1)]));
        let (id, _, r) = fetch(&mut engine);
        assert_eq!(r.len(), 3 * tile);
        let cursor = r.start + consumed;
        if consumed > 0 {
            engine.ingest_bytes(id, &files[0][r.start..cursor]).unwrap();
        }
        engine.submit_native(replacement.clone());
        let action = engine.poll(WorkBudget::UNLIMITED);
        if consumed > tile {
            assert!(matches!(action, Action::Cancel { id: old } if old == id));
            let (fresh, _, range) = fetch(&mut engine);
            assert_eq!(range, r.start + tile..r.start + 2 * tile);
            engine.ingest_bytes(fresh, &files[0][range]).unwrap();
            engine.fetch_end(fresh, Ok(()));
        } else {
            assert!(matches!(action, Action::Idle), "{action:?}");
            engine
                .ingest_bytes(id, &files[0][cursor..r.start + 2 * tile])
                .unwrap();
            assert!(
                matches!(engine.poll(WorkBudget::UNLIMITED), Action::Cancel { id: old } if old == id)
            );
        }
        let mut pixels = Vec::new();
        let stats = SimNet::new(1, 5, 20)
            .drive(&mut engine, |engine, a| {
                let Action::NativeStrip { token, data, .. } = a else {
                    panic!("{a:?}")
                };
                pixels.extend_from_slice(&data);
                engine.release(token);
                Ok(())
            })
            .unwrap();
        assert_eq!(stats.native.rows, 64);
        assert_eq!(pixels, expected[&replacement.tiles[0].tile_id]);
        assert_eq!(stats.http_block_fetches, u32::from(consumed > tile));
    }
}

#[test]
fn remote_gap_requires_a_new_descriptor() {
    let files = [single(128, 64, 7, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let view = |coords: &[_]| query(&cog, coords, vec![binding(0, 0)], Expr::band(0));
    let mut engine = register(&files, Config::default());
    assert!(engine.activate_decoder(0, 2 << 20, 4096, 2, 16));
    let tile = 64 * 64 * 2;
    engine.set_coalescing(tile, 65536, 1, 65536);
    engine.submit_native(view(&[(0, 0), (0, 1)]));
    let Action::DecodeFetch {
        id,
        worker,
        epoch,
        desc,
        ..
    } = engine.poll(WorkBudget::UNLIMITED)
    else {
        panic!("expected a remote range")
    };
    let original = rg_decode::FetchDescriptor::decode(&desc).unwrap();
    assert_eq!(original.blocks.len(), 2);
    assert_eq!(original.end - original.start, 3 * tile);

    engine.submit_native(view(&[(1, 0)]));
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Cancel { id: old } if old == id));
    engine.remote_cancelled(worker, epoch, id, 0);
    let Action::DecodeFetch { desc, .. } = engine.poll(WorkBudget::UNLIMITED) else {
        panic!("the planner cannot demux bytes owned by a worker")
    };
    let gap = rg_decode::FetchDescriptor::decode(&desc).unwrap();
    assert_eq!(gap.blocks.len(), 1);
    assert_eq!(gap.start, original.start + tile);
    assert_eq!(gap.end, original.start + 2 * tile);
}

#[test]
fn late_join_unread_gap_cap_rejects_oversized_dead_gaps() {
    // 16x16 grid of 64x64 uint16 tiles (8 KiB each, 2 MiB total).
    let files = [single(1024, 64, 11, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let tile = 64 * 64 * 2; // 8 KiB
    let view = |coords: &[_]| query(&cog, coords, vec![binding(0, 0)], Expr::band(0));

    // Adaptive 200 Mbps / 80 ms S3 link: raw BDP is 2 MiB, half BDP is 1 MiB,
    // clamped to MAX_LATE_JOIN_GAP_BYTES (256 KiB).
    let setup_measured = || {
        let mut engine = register(
            &files,
            Config {
                max_inflight_fetches: 1,
                coalesce_max_span_bytes: 2 * 1024 * 1024,
                ..Default::default()
            },
        );
        engine.set_transport(SourceId(0), 0, rg_exec::Transport::Http1 { connections: 6 });
        // Measure the link at ~200 Mbps / 80 ms RTT via a >=16 KiB warmup fetch.
        engine.submit_native(view(&[(1, 0), (2, 0), (3, 0)]));
        let (warm_id, _, wr) = fetch(&mut engine);
        engine
            .response_begin(
                warm_id,
                &rg_exec::ResponseMeta::partial(
                    wr.start as u64..wr.end as u64,
                    files[0].len() as u64,
                ),
            )
            .unwrap();
        engine.ingest_bytes(warm_id, &files[0][wr]).unwrap();
        engine.observe_fetch(warm_id, 80, 0, 1);
        engine.fetch_end(warm_id, Ok(()));
        SimNet::new(1, 5, 20)
            .drive(&mut engine, |e, a| {
                if let Action::NativeStrip { token, .. } = a {
                    e.release(token);
                }
                Ok(())
            })
            .unwrap();
        engine
    };

    // 1. Small/medium unread gap (192 KiB <= 256 KiB cap, > 64 KiB cold prior) still late-joins cleanly (0 fresh GETs).
    {
        let mut engine = setup_measured();
        // Coalesce (0, 0) and (15, 7) into one ~1 MiB span.
        engine.set_coalescing(1024 * 1024, 2 * 1024 * 1024, 1, 65536);
        engine.submit_native(view(&[(0, 0), (15, 7)]));
        let (id, _, r) = fetch(&mut engine);
        assert_eq!(r.len(), 128 * tile);
        // Switch back to adaptive policy (256 KiB late-join cap on 200 Mbps / 80 ms).
        engine.use_adaptive_coalescing();

        // Tile (8, 1) is tile index 24 -> 192 KiB past cursor (0): within the 256 KiB cap -> late-join!
        let replacement = view(&[(8, 1)]);
        let (expected, _) = native_strips(&files, &replacement, 42);
        engine.submit_native(replacement.clone());
        assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
        engine
            .ingest_bytes(id, &files[0][r.start..r.start + 25 * tile])
            .unwrap();
        let action = engine.poll(WorkBudget::UNLIMITED);
        assert!(
            matches!(action, Action::Cancel { id: old } if old == id),
            "expected Cancel({id:?}), got {action:?}"
        );
        let mut pixels = Vec::new();
        let stats = SimNet::new(1, 5, 20)
            .drive(&mut engine, |e, a| {
                let Action::NativeStrip { token, data, .. } = a else {
                    panic!("{a:?}")
                };
                pixels.extend_from_slice(&data);
                e.release(token);
                Ok(())
            })
            .unwrap();
        assert_eq!(pixels, expected[&replacement.tiles[0].tile_id]);
        assert_eq!(stats.http_block_fetches, 0);
    }

    // 2. Oversized unread gap (264 KiB > 256 KiB cap) cancels the old span and issues a fresh GET.
    {
        let mut engine = setup_measured();
        engine.set_coalescing(1024 * 1024, 2 * 1024 * 1024, 1, 65536);
        engine.submit_native(view(&[(0, 0), (15, 7)]));
        let (id, _, r) = fetch(&mut engine);
        assert_eq!(r.len(), 128 * tile);
        engine.use_adaptive_coalescing();

        // Tile (1, 2) is tile index 33 -> 264 KiB past cursor (0), exceeding 256 KiB cap.
        let replacement = view(&[(1, 2)]);
        let (expected, _) = native_strips(&files, &replacement, 42);
        engine.submit_native(replacement.clone());
        let action = engine.poll(WorkBudget::UNLIMITED);
        assert!(
            matches!(action, Action::Cancel { id: old } if old == id),
            "expected Cancel({id:?}), got {action:?}"
        );
        let (fresh, _, fresh_range) = fetch(&mut engine);
        assert_eq!(fresh_range.len(), tile);
        engine.ingest_bytes(fresh, &files[0][fresh_range]).unwrap();
        engine.fetch_end(fresh, Ok(()));
        let mut pixels = Vec::new();
        let stats = SimNet::new(1, 5, 20)
            .drive(&mut engine, |e, a| {
                let Action::NativeStrip { token, data, .. } = a else {
                    panic!("{a:?}")
                };
                pixels.extend_from_slice(&data);
                e.release(token);
                Ok(())
            })
            .unwrap();
        assert_eq!(pixels, expected[&replacement.tiles[0].tile_id]);
        assert_eq!(stats.http_block_fetches, 1);
    }

    // 3. When the old span is already reclaimed as Foreground through the end (0 extra gap),
    //    even a far block (640 KiB ahead) still late-joins for free without a second GET.
    {
        let mut engine = setup_measured();
        engine.set_coalescing(1024 * 1024, 2 * 1024 * 1024, 1, 65536);
        engine.submit_native(view(&[(0, 0), (15, 7)]));
        let (id, _, r) = fetch(&mut engine);
        assert_eq!(r.len(), 128 * tile);
        engine.use_adaptive_coalescing();

        // Replacement needs (15, 7) (already at range.end -> Foreground) AND (0, 5) (640 KiB ahead).
        engine.submit_native(view(&[(0, 5), (15, 7)]));
        assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
        engine.ingest_bytes(id, &files[0][r]).unwrap();
        engine.fetch_end(id, Ok(()));
        let stats = SimNet::new(1, 5, 20)
            .drive(&mut engine, |e, a| {
                if let Action::NativeStrip { token, .. } = a {
                    e.release(token);
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(stats.http_block_fetches, 0);
    }
}

#[test]
fn late_join_gap_budget_resets_across_clean_completion_on_draining_fetch() {
    // 16x16 grid of 64x64 uint16 tiles (8 KiB each).
    let files = [single(1024, 64, 17, Compression::None)];
    let cog = parse_cog(&files[0]).unwrap();
    let tile = 64 * 64 * 2; // 8 KiB
    let view = |coords: &[_]| query(&cog, coords, vec![binding(0, 0)], Expr::band(0));

    let mut engine = register(
        &files,
        Config {
            max_inflight_fetches: 2,
            retain_warm: true,
            ..Default::default()
        },
    );
    // Coalesce tile (0, 0) and tile (11, 0) into one 12-tile (96 KiB) span.
    engine.set_coalescing(11 * tile as u64, 128 * 1024, 2, 65536);
    engine.submit_native(view(&[(0, 0), (11, 0)]));
    let (id, _, r) = fetch(&mut engine);
    assert_eq!(r.len(), 12 * tile);

    // Advance cursor to 7 * tile (56 KiB received, 40 KiB remaining).
    engine
        .ingest_bytes(id, &files[0][r.start..r.start + 7 * tile])
        .unwrap();

    // Tighten fixed max_gap_bytes to exactly 1 tile (8 KiB).
    engine.set_coalescing(tile as u64, 128 * 1024, 2, 65536);

    // Query 1 supersedes Query 0 and late-joins tile (8, 0), exhausting the 1-tile gap budget.
    engine.submit_native(view(&[(8, 0)]));
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
    // Feed through end of tile (8, 0): 9 * tile (72 KiB) received, 3 * tile (24 KiB) remaining.
    // 72 KiB >= 3 * 24 KiB and 24 KiB <= 64 KiB -> fetch survives clean completion as Draining!
    engine
        .ingest_bytes(id, &files[0][r.start + 7 * tile..r.start + 9 * tile])
        .unwrap();
    let mut done_q1 = false;
    loop {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::NativeStrip { token, .. } => engine.release(token),
            Action::Done { .. } => {
                done_q1 = true;
                break;
            }
            Action::Idle => break,
            other => panic!("unexpected action during Q1 completion: {other:?}"),
        }
    }
    assert!(done_q1, "Q1 must complete cleanly");
    assert!(
        engine.has_fetch(id),
        "draining tail must survive Q1 clean completion"
    );

    // Query 2 starts after clean completion (no active query -> detach_all is not called).
    // Tile (10, 0) is 1 tile past cursor (9 * tile): must late-join with a fresh gap budget!
    let q2 = view(&[(10, 0)]);
    let (expected_q2, _) = native_strips(&files, &q2, 42);
    engine.submit_native(q2.clone());
    assert!(
        matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle),
        "Q2 should late-join the surviving draining fetch with a fresh gap budget"
    );
    engine
        .ingest_bytes(id, &files[0][r.start + 9 * tile..r.start + 11 * tile])
        .unwrap();
    let mut pixels = Vec::new();
    let stats = SimNet::new(1, 5, 20)
        .drive(&mut engine, |e, a| {
            match a {
                Action::NativeStrip { token, data, .. } => {
                    pixels.extend_from_slice(&data);
                    e.release(token);
                }
                Action::Cancel { id: old } if old == id => {}
                other => panic!("unexpected action during Q2: {other:?}"),
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(pixels, expected_q2[&q2.tiles[0].tile_id]);
    assert_eq!(stats.http_block_fetches, 0);
}

use super::*;

fn query(
    inputs: Vec<InputBinding>,
    width: u32,
    height: u32,
    affine: Option<Affine2D>,
    expr: Expr,
) -> QuerySpec {
    QuerySpec {
        inputs,
        window: Rect::new(0, 0, width, height),
        reproj: affine.map(|dst_pixel_to_crs| ReprojTarget {
            dst_crs: CrsModel::WEB_MERCATOR,
            dst_pixel_to_crs,
            width,
            height,
            patch_size: 32,
            resample_halo: 0,
        }),
        program: Program::compile(&expr).unwrap(),
        output: OutputSpec {
            format: PixelFormat::R32ui,
            ramp: None,
            histogram: None,
        },
        resample: ResampleMode::Nearest,
    }
}

#[test]
fn single_input_rows_execute_on_a_polynomial_gcp_tiff() {
    let mut bytes = synth_step_cog(64, 64, 32, [0., 0., 64., 64.], 3857, false, 1, 0.5);
    let ifd = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(bytes[ifd..ifd + 2].try_into().unwrap()) as usize;
    let offset = bytes.len() as u32;
    // Nine tiepoints describe a quadratic surface. Remove ModelPixelScale
    // so the TIFF parser fits the GCPs instead of using a scale and origin.
    for x in [0., 31., 63.] {
        for y in [0., 31., 63.] {
            let tiepoint: [f64; 6] = [x, y, 0., x + 0.005 * y * y, 100. - y, 0.];
            bytes.extend(tiepoint.into_iter().flat_map(f64::to_le_bytes));
        }
    }
    for entry in bytes[ifd + 2..ifd + 2 + 12 * count].chunks_exact_mut(12) {
        match u16::from_le_bytes(entry[..2].try_into().unwrap()) {
            33550 => entry[..2].copy_from_slice(&33551u16.to_le_bytes()),
            33922 => {
                entry[4..8].copy_from_slice(&54u32.to_le_bytes());
                entry[8..12].copy_from_slice(&offset.to_le_bytes());
            }
            _ => {}
        }
    }
    let cog = parse_cog(&bytes).unwrap();
    assert_eq!(
        cog.ifds[0].gcp_poly.as_ref().unwrap().order(),
        rg_format::PolyOrder::Quadratic
    );
    let source = SourceId(17);
    let mut net = SimNet::new(3, 128, 1024);
    net.add_source(source, bytes, "gcp");
    let (out, _) = net
        .run_query(
            &mut Engine::new(Config::default()),
            query(
                vec![InputBinding::fixed(source, 0, 0)],
                64,
                64,
                None,
                Expr::band(0),
            ),
        )
        .unwrap();
    for (i, pixel) in out.chunks_exact(4).enumerate() {
        let x = i % 64;
        let expected =
            (if x < 32 { 100. } else { 900. }) + x as f32 * 0.01 + (i / 64) as f32 * 0.001;
        assert_eq!(texel(pixel).0.to_bits(), expected.to_bits());
        assert_eq!(texel(pixel).1, 1.);
    }
}

#[test]
fn curved_screen_patch_nearest_matches_f64_owners() {
    let (w, h) = (256, 192);
    let bbox = [600_000., -1_000_000., 1_400_000., -400_000.];
    // A unique, exactly representable value per source texel detects a one-row
    // or one-column ownership change anywhere in the interior.
    let raw: Vec<_> = (0..w * h).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let bytes = encode_geotiff_f32_with_options(
        w,
        h,
        &raw,
        bbox,
        3413,
        false,
        GeoTiffWriteOptions {
            tile_size: Some(32),
            ..Default::default()
        },
    )
    .to_vec();
    let cog = parse_cog(&bytes).unwrap();
    let src = rg_georef::crs_from_geo_keys(&cog.geo_keys).unwrap();
    let merc = CrsModel::WEB_MERCATOR;
    let (cx, cy) = src
        .transformer_to(&merc)
        .point(1_000_000., -700_000.)
        .ok()
        .unwrap();
    let dst = Affine2D::from_gdal([cx - 2_100_000., 17_369., 0., cy + 2_000_000., 0., -19_123.]);
    let (width, height) = (244, 213);
    let mut net = SimNet::new(27, 512, 4096);
    let id = SourceId(13);
    net.add_source(id, bytes, "3413");
    let (out, _) = net
        .run_query(
            &mut Engine::new(Config::default()),
            query(
                vec![InputBinding::fixed(id, 0, 0)],
                width,
                height,
                Some(dst),
                Expr::band(0),
            ),
        )
        .unwrap();
    let mut interior_edges = 0;
    let mut outside = 0;
    for (i, pixel) in out.chunks_exact(4).enumerate() {
        let (x, y) = dst.forward(
            (i % width as usize) as f64 + 0.5,
            (i / width as usize) as f64 + 0.5,
        );
        let (x, y) = merc.transformer_to(&src).point(x, y).ok().unwrap();
        let (u, v) = (
            (x - bbox[0]) * f64::from(w) / (bbox[2] - bbox[0]),
            (bbox[3] - y) * f64::from(h) / (bbox[3] - bbox[1]),
        );
        let valid = (0.0..f64::from(w)).contains(&u) && (0.0..f64::from(h)).contains(&v);
        assert_eq!(texel(pixel).1, if valid { 1f32 } else { 0f32 });
        if valid {
            assert_eq!(
                texel(pixel).0,
                (v as u32 * w + u as u32) as f32,
                "at ({u}, {v})"
            );
            if u > 1.
                && u < f64::from(w - 1)
                && v > 1.
                && v < f64::from(h - 1)
                && ((u - u.round()).abs() < 0.02 || (v - v.round()).abs() < 0.02)
            {
                interior_edges += 1;
            }
        } else {
            outside += 1;
        }
    }
    assert!(interior_edges > 500 && outside > 1000);
}

#[test]
fn stale_overview_affines_match_native_strips_at_every_ifd() {
    let (w, h) = (95, 75);
    let bbox = [1000., 2000., 1950., 2750.];
    let ids = [SourceId(11), SourceId(29)];
    let mut net = SimNet::new(8, 128, 1024);
    let mut engine = Engine::new(Config::default());
    let mut sources = BTreeMap::new();
    for (i, id) in ids.into_iter().enumerate() {
        let bytes = synth_step_cog(w, h, 32, bbox, 3857, true, 1, [0.25, 0.75][i]);
        let mut cog = parse_cog(&bytes).unwrap();
        if i == 1 {
            for d in &mut std::sync::Arc::make_mut(&mut cog.ifds)[1..] {
                d.pixel_to_crs.c += 200.;
                d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
            }
        }
        net.add_source(id, bytes, "v1");
        engine.register_source_index(id, cog.clone());
        sources.insert(id, cog);
    }
    assert_eq!(sources[&ids[0]].ifds.len(), 3);
    for (idx, d) in sources[&ids[0]].ifds.iter().enumerate() {
        let (w, h) = (d.width, d.height);
        let inputs = ids
            .map(|id| InputBinding::fixed(id, idx as u16, 0))
            .to_vec();
        let expr = Expr::add(Expr::band(0), Expr::band(1));
        let mut tiles = Vec::new();
        for ty in 0..d.tiles_down {
            for tx in 0..d.tiles_across {
                let (x, y) = (tx * d.tile_width, ty * d.tile_height);
                tiles.push(NativeTileSpec {
                    tile_id: tiles.len() as u32,
                    primary_ifd: idx as u16,
                    tx,
                    ty,
                    valid_rect: Rect::new(
                        x,
                        y,
                        (x + d.tile_width).min(w),
                        (y + d.tile_height).min(h),
                    ),
                });
            }
        }
        let mut native = vec![0xFF; (w * h * 4) as usize];
        engine.submit_native(NativeQuerySpec {
            inputs: inputs.clone(),
            tiles,
            have: vec![],
            band_rows: 7,
            program: Program::compile(&expr).unwrap(),
            output_format: PixelFormat::R32ui,
        });
        net.drive(&mut engine, |e, action| {
            let Action::NativeStrip {
                tx,
                ty,
                row_start,
                tile_w,
                data,
                token,
                ..
            } = action
            else {
                panic!("expected strip")
            };
            for (i, row) in data.chunks_exact(tile_w as usize * 4).enumerate() {
                let start = (((ty * d.tile_height + row_start + i as u32) * w + tx * d.tile_width)
                    * 4) as usize;
                native[start..start + row.len()].copy_from_slice(row);
            }
            e.release(token);
            Ok(())
        })
        .unwrap();
        let affine = Affine2D::from_gdal([
            bbox[0],
            (bbox[2] - bbox[0]) / f64::from(w),
            0.,
            bbox[3],
            0.,
            -(bbox[3] - bbox[1]) / f64::from(h),
        ]);
        let (screen, _) = net
            .run_query(&mut engine, query(inputs, w, h, Some(affine), expr))
            .unwrap();
        for (i, (a, b)) in native
            .chunks_exact(4)
            .zip(screen.chunks_exact(4))
            .enumerate()
        {
            assert_eq!(texel(a).1, 1.);
            assert_eq!(a, b, "IFD {idx}, pixel {i}");
        }
    }
}

#[test]
fn reordered_anisotropic_levels_use_both_axis_decimations() {
    let mut bytes = synth_step_cog(128, 64, 32, [0., 0., 128., 64.], 3857, true, 1, 0.5);
    let mut ifd = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    // Crop the two images without changing their physical tile counts. Both
    // the on-disk order and cogzilla-tiff's x-resolution order now put the
    // 8x overview (64x8) before the ~4.27x overview (32x15).
    for height in [64u32, 8, 15] {
        let n = u16::from_le_bytes(bytes[ifd..ifd + 2].try_into().unwrap()) as usize;
        let next = ifd + 2 + n * 12;
        let entry = bytes[ifd + 2..next]
            .chunks_exact_mut(12)
            .find(|e| u16::from_le_bytes(e[..2].try_into().unwrap()) == 257)
            .unwrap();
        entry[8..12].copy_from_slice(&height.to_le_bytes());
        ifd = u32::from_le_bytes(bytes[next..next + 4].try_into().unwrap()) as usize;
    }
    assert_eq!(ifd, 0);
    let cog = parse_cog(&bytes).unwrap();
    assert_eq!(
        cog.ifds
            .iter()
            .map(|d| (d.width, d.height))
            .collect::<Vec<_>>(),
        [(128, 64), (64, 8), (32, 15)]
    );
    let id = SourceId(18);
    let sources = BTreeMap::from([(id, cog.clone().into())]);
    let inputs = [InputBinding::auto(id, 0)];
    for (width, expected) in [(128, 0), (64, 0), (32, 2), (16, 1)] {
        let height = width / 2;
        let dst = Affine2D::from_gdal([
            0.,
            128. / f64::from(width),
            0.,
            64.,
            0.,
            -64. / f64::from(height),
        ]);
        let t = query(inputs.to_vec(), width, height, Some(dst), Expr::band(0))
            .reproj
            .unwrap();
        assert_eq!(
            rg_plan::select_overview_for_target(&cog.clone().into(), &CrsModel::WEB_MERCATOR, &t),
            expected
        );
        let camera = Camera3857 {
            bounds: [0., 0., 128., 64.],
            width,
            height,
        };
        let view = plan_native_view(&sources, &inputs, camera).unwrap();
        assert_eq!(view.resolved_ifd, expected);
    }
}

#[test]
fn zoomed_out_global_geographic_pyramid_covers_both_polar_edges() {
    let bytes = synth_step_cog(1024, 512, 64, [-180., -85., 180., 85.], 4326, true, 1, 0.5);
    let cog = parse_cog(&bytes).unwrap();
    let id = SourceId(15);
    let cap = std::f64::consts::PI * 6378137.;
    let camera = Camera3857 {
        bounds: [-cap, -cap, cap, cap],
        width: 512,
        height: 128,
    };
    let view = plan_native_view(
        &BTreeMap::from([(id, cog.clone().into())]),
        &[InputBinding::auto(id, 0)],
        camera,
    )
    .expect("global fine mesh");
    assert!(view.tiles.iter().any(|t| t.level == MeshLevel::Underlay));
    let geo = CrsModel::from_epsg(4326).unwrap();
    for level in [MeshLevel::Fine, MeshLevel::Underlay] {
        let meshes = || view.tiles.iter().filter(|t| t.level == level);
        for lat in [-85.02, -84.9, 0.1, 84.9, 85.02] {
            for lon in [-179.9, -83.1, 0.1, 89.9, 179.9] {
                let (x, y) = geo
                    .transformer_to(&CrsModel::WEB_MERCATOR)
                    .point(lon, lat)
                    .ok()
                    .unwrap();
                let covers = meshes().any(|t| {
                    t.indices.chunks_exact(3).any(|tri| {
                        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| world(t, i));
                        let sides = [(a, b), (b, c), (c, a)]
                            .map(|(a, b)| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]));
                        sides.iter().all(|v| *v >= 0.) || sides.iter().all(|v| *v <= 0.)
                    })
                });
                assert_eq!(covers, lat.abs() < 85., "{level:?} at ({lon}, {lat})");
            }
        }
    }
    assert!(view.max_err_micro_px <= 250000);
}

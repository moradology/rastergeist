use super::*;
use rg_plan::MeshVertex;

fn resolution(z: u32) -> f64 {
    WORLD / f64::from(256 << z)
}

// Match each highp operation and uniform conversion in gl_native.js. Window
// coordinates below are the viewport transform of the shader's f32 gl_Position.
fn screen(vertex: MeshVertex, origin: [f64; 2], camera: Camera3857) -> [f64; 2] {
    std::array::from_fn(|i| {
        let start = camera.bounds[i];
        let end = camera.bounds[i + 2];
        let delta = origin[i] - (start + end) * 0.5;
        let hi = delta as f32;
        let lo = (delta - f64::from(hi)) as f32;
        let sum = hi + vertex.off_hi[i];
        let b = sum - hi;
        let a = sum - b;
        let error = (hi - a) + (vertex.off_hi[i] - b);
        let low = lo + vertex.off_lo[i];
        let clip = (sum + (error + low)) * (2. / (end - start)) as f32;
        (1. + f64::from(clip)) * f64::from([camera.width, camera.height][i]) * 0.5
    })
}

#[test]
fn split_vertices_and_half_pixel_camera_motion() {
    for span in [5120., 100_000., 1_000_000.] {
        // With integral scale and an axis-aligned grid every offset can be
        // exactly representable. Shear both axes to exercise both low words.
        let mut cog = grid(3857, [CAP - span - 10., -CAP + span + 10.], 2. * span);
        let d = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
        d.pixel_to_crs.b = span * 0.000017319 / 512.;
        d.pixel_to_crs.d = span * 0.000021765 / 512.;
        d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
        let affine = d.pixel_to_crs;
        let (cx, cy) = affine.forward(128., 128.);
        let sources = BTreeMap::from([(SourceId(1), cog.into())]);
        for z in [16, 18, 20, 22] {
            let res = resolution(z);
            let plan =
                plan_native_view(&sources, &[binding()], view(cx, cy, 256, 256, res)).unwrap();
            assert_eq!(plan.tiles.len(), 1);
            let m = &plan.tiles[0];
            assert_eq!((m.tile.tx, m.tile.ty), (0, 0));
            assert!(plan.max_err_micro_px <= 10_000);
            // Bring each vertex into the viewport, including opposite corners.
            for &v in &m.vertices {
                let (x, y) = affine.forward(f64::from(v.px[0]), f64::from(v.px[1]));
                let [dx, dy] = v.offset();
                let vertex_err = (m.origin[0] + dx - x).hypot(m.origin[1] + dy - y) / res;
                assert!(vertex_err <= 0.01, "{span}m z{z} vertex error {vertex_err}");
                let mut previous: Option<[f64; 2]> = None;
                for step in 0..=if z == 22 { 40 } else { 0 } {
                    let pan = f64::from(step) * 0.5;
                    let cam = view(
                        x + (pan - 61.123) * res,
                        y - (pan + 79.456) * res,
                        256,
                        240,
                        res,
                    );
                    let p = screen(v, m.origin, cam);
                    let expected = |i: usize, world, pixels: u32| {
                        (world - cam.bounds[i]) / (cam.bounds[i + 2] - cam.bounds[i])
                            * f64::from(pixels)
                    };
                    let error = (p[0] - expected(0, x, 256)).hypot(p[1] - expected(1, y, 240));
                    assert!(error <= 0.01, "{span}m z{z} screen error {error}");
                    if let Some(prev) = previous {
                        let (sx, sy) = (prev[0] - p[0], p[1] - prev[1]);
                        assert!(sx > 0. && sy > 0., "frozen or reversed at step {step}");
                        assert!((sx - 0.5).abs().max((sy - 0.5).abs()) <= 0.01);
                    }
                    previous = Some(p);
                }
            }
        }
    }
}

#[test]
fn resident_coarse_tile_has_no_fetch_or_strip_on_deep_pan() {
    let cog = grid(3857, [18_000_000., -18_000_000.], 2_000_000.);
    let (cx, cy) = cog.ifds[0].pixel_to_crs.forward(32., 34.);
    let mut engine = Engine::new(Config::default());
    let mut net = SimNet::new(42, 321, 4096);
    net.add_source(SourceId(1), TIFF.to_vec(), "coarse");
    engine.register_source_index(SourceId(1), cog);
    let mut have = vec![];
    for step in 0..=40 {
        let res = resolution(22);
        let cam = view(cx + f64::from(step) * 0.5 * res, cy, 256, 256, res);
        engine.submit_native_camera(
            vec![binding()],
            cam,
            Program::compile(&Expr::band(0)).unwrap(),
            have.clone(),
        );
        let stats = net
            .drive(&mut engine, |engine, action| {
                if let Action::NativeStrip {
                    ifd,
                    tx,
                    ty,
                    row_start,
                    row_count,
                    tile_h,
                    token,
                    ..
                } = action
                {
                    assert_eq!(step, 0);
                    if row_start + row_count == tile_h {
                        have.push(TileCoord { ifd, tx, ty });
                    }
                    engine.release(token);
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(
            have,
            [TileCoord {
                ifd: 0,
                tx: 0,
                ty: 0
            }]
        );
        assert_eq!(stats.native.tiles_visible, 1);
        if step == 0 {
            assert!(stats.http_block_fetches > 0 && stats.native.strips > 0);
        } else {
            assert_eq!(
                (
                    stats.http_block_fetches,
                    stats.bytes_ingested_metadata,
                    stats.native.strips
                ),
                (0, 0, 0)
            );
        }
    }
}

#[test]
fn reported_error_includes_clip_rounding_on_an_affine_grid() {
    let cog = grid(3857, [0., 0.], 512.);
    let affine = cog.ifds[0].pixel_to_crs;
    let camera = view(-128.125, 128.375, 311, 283, 0.923);
    let sources = BTreeMap::from([(SourceId(1), cog.into())]);
    let plan = plan_native_view(&sources, &[binding()], camera).unwrap();
    let mut worst = 0_f64;
    for mesh in &plan.tiles {
        let r = mesh.tile.valid_rect;
        for &v in &mesh.vertices {
            let (x, y) = affine.forward(
                f64::from(r.x0) + f64::from(v.px[0]),
                f64::from(r.y0) + f64::from(v.px[1]),
            );
            let [x0, y0, x1, y1] = camera.bounds;
            if (x0..=x1).contains(&x) && (y0..=y1).contains(&y) {
                let [px, py] = screen(v, mesh.origin, camera);
                worst = worst.max(
                    (px - (x - x0) / (x1 - x0) * f64::from(camera.width))
                        .hypot(py - (y - y0) / (y1 - y0) * f64::from(camera.height)),
                );
            }
        }
    }
    // The packed offsets here are exact. Only shader rounding can explain
    // an observed error above a micro-pixel.
    assert!(worst > 1e-6 && worst <= f64::from(plan.max_err_micro_px) / 1e6);
}

#[test]
fn curved_deep_zoom_vertices_match_projected_screen_positions() {
    let geo = CrsModel::from_epsg(4326).unwrap();
    for (epsg, lon, lat, span) in [
        (32610, -122.4, 37.7, 2400.),
        (4326, 12., 79., 0.002),
        (3413, 13., 78.6, 1200.),
    ] {
        let src = CrsModel::from_epsg(u32::from(epsg)).unwrap();
        let (x, y) = geo.transformer_to(&src).point(lon, lat).ok().unwrap();
        let mut cog = grid(epsg, [x, y], span);
        if epsg == 4326 {
            cog.geo_keys.model_type = Some(2);
            cog.geo_keys.projected_cs_type = None;
            cog.geo_keys.geographic_type = Some(4326);
            // Longitude is linear in Mercator. Span ~1,000 km per physical
            // tile in X while retaining high-latitude curvature in Y.
            let d = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
            d.pixel_to_crs.a = 18. / 1024.;
            d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
        }
        let affine = cog.ifds[0].pixel_to_crs;
        let project = |u, v| {
            let (x, y) = affine.forward(u, v);
            src.transformer_to(&CrsModel::WEB_MERCATOR)
                .point(x, y)
                .ok()
                .unwrap()
        };
        let (cx, cy) = project(128., 128.);
        let sources = BTreeMap::from([(SourceId(1), cog.into())]);
        for z in 16..=22 {
            let res = resolution(z);
            let camera = view(cx + 3.173 * res, cy - 7.345 * res, 257, 241, res);
            let plan = plan_native_view(&sources, &[binding()], camera).unwrap();
            assert!(!plan.tiles.is_empty());
            let mut visible_vertices = 0;
            for mesh in &plan.tiles {
                let r = mesh.tile.valid_rect;
                for &v in &mesh.vertices {
                    let (x, y) = project(
                        f64::from(r.x0) + f64::from(v.px[0]),
                        f64::from(r.y0) + f64::from(v.px[1]),
                    );
                    for cam in [
                        camera,
                        view(x + 31.123 * res, y - 72.456 * res, 257, 241, res),
                    ] {
                        let expected = |i: usize, world, size: u32| {
                            (world - cam.bounds[i]) * f64::from(size)
                                / (cam.bounds[i + 2] - cam.bounds[i])
                        };
                        let px = expected(0, x, cam.width);
                        let py = expected(1, y, cam.height);
                        if !(0. ..=257.).contains(&px) || !(0. ..=241.).contains(&py) {
                            continue;
                        }
                        let p = screen(v, mesh.origin, cam);
                        let err = (p[0] - px).hypot(p[1] - py);
                        assert!(err <= 0.01, "EPSG:{epsg} z{z}: {err} px");
                        if cam.bounds == camera.bounds {
                            visible_vertices += 1;
                            assert!(err <= f64::from(plan.max_err_micro_px) / 1e6);
                        }
                    }
                }
            }
            assert!(visible_vertices > 0);
        }
    }
}

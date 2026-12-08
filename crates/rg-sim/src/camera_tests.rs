use super::*;
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_tiff::{CogIndex, parse_cog};
use rg_exec::Config;
use rg_expr::{Expr, Program};
use rg_plan::{Camera3857, InputBinding, plan_native_view};

const CAP: f64 = 20_037_508.342_789_244;
const WORLD: f64 = 2. * CAP;
const TIFF: &[u8] = include_bytes!("../../../js/demo/fixtures/svalbard_deflate_3413.tif");

fn grid(epsg: u16, center: [f64; 2], span: f64) -> CogIndex {
    let mut cog = parse_cog(TIFF).unwrap();
    cog.geo_keys.projected_cs_type = Some(epsg);
    let d = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
    d.pixel_to_crs = Affine2D::from_gdal([
        center[0] - span / 2.,
        span / 1024.,
        0.,
        center[1] + span / 2.,
        0.,
        -span / 1024.,
    ]);
    d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
    cog
}
fn binding() -> InputBinding {
    InputBinding::auto(SourceId(1), 0)
}
fn view(x: f64, y: f64, width: u32, height: u32, res: f64) -> Camera3857 {
    let (w, h) = (f64::from(width) * res / 2., f64::from(height) * res / 2.);
    Camera3857 {
        bounds: [x - w, y - h, x + w, y + h],
        width,
        height,
    }
}
fn unwrap(x: f64, reference: f64) -> f64 {
    x + ((reference - x) / WORLD).round() * WORLD
}

fn check(cog: CogIndex, camera: Camera3857) -> (usize, u32) {
    let src = CrsModel::from_geo_keys(&cog.geo_keys).unwrap();
    let sources = BTreeMap::from([(SourceId(1), cog)]);
    let v = plan_native_view(&sources, &[binding()], camera).unwrap();
    let d = &sources[&SourceId(1)].ifds[usize::from(v.resolved_ifd)];
    let [x0, y0, x1, y1] = camera.bounds;
    let resolution = [
        (x1 - x0) / f64::from(camera.width),
        (y1 - y0) / f64::from(camera.height),
    ];
    let projected = |u: f64, v: f64| {
        let (x, y) = d.pixel_to_crs.forward(u, v);
        src.transform_point(&CrsModel::Epsg3857, x, y)
    };
    assert!(v.max_err_micro_px <= 250000);
    // Independent dense pixel-edge sweep and inverse framebuffer sampling; the
    // second oracle also catches a tiny viewport contained inside a large tile.
    let seen: std::collections::BTreeSet<_> =
        v.tiles.iter().map(|m| (m.tile.tx, m.tile.ty)).collect();
    let meshes = &v.tiles;
    let assert_covered = |u: f64, v: f64| {
        let key = (u as u32 / 512, v as u32 / 512);
        assert!(seen.contains(&key), "missing TIFF tile {key:?}");
        let tile = meshes
            .iter()
            .find(|t| (t.tile.tx, t.tile.ty) == key)
            .unwrap();
        let point = [
            u - f64::from(tile.tile.valid_rect.x0),
            v - f64::from(tile.tile.valid_rect.y0),
        ];
        assert!(
            tile.indices.chunks_exact(3).any(|idx| {
                let corners = [idx[0], idx[1], idx[2]].map(|i| tile.vertices[i as usize]);
                (0..3).all(|i| {
                    let (a, b) = (corners[i], corners[(i + 1) % 3]);
                    f64::from(b[2] - a[2]) * (point[1] - f64::from(a[3]))
                        - f64::from(b[3] - a[3]) * (point[0] - f64::from(a[2]))
                        >= -1e-8
                })
            }),
            "missing mesh coverage at {point:?} in {key:?}"
        );
    };
    let mut hits = 0;
    for row in 0..128 {
        for col in 0..128 {
            let (u, v) = (8. * f64::from(col) + 3.5, 8. * f64::from(row) + 3.5);
            if let Some((x, y)) = projected(u, v) {
                let x = unwrap(x, (x0 + x1) * 0.5);
                if (x0..x1).contains(&x) && (y0..y1).contains(&y) && y.abs() < CAP {
                    assert!(seen.contains(&(u as u32 / 512, v as u32 / 512)));
                    if row % 8 == 0 && col % 8 == 0 {
                        assert_covered(u, v);
                    }
                    hits += 1;
                }
            }
            let (x, y) = (
                x0 + (x1 - x0) * (f64::from(col) + 0.5) / 128.,
                y0 + (y1 - y0) * (f64::from(row) + 0.5) / 128.,
            );
            if y.abs() > CAP {
                continue;
            }
            if let Some((a, b)) = CrsModel::Epsg3857.transform_point(&src, unwrap(x, 0.), y) {
                let (u, v) = d.crs_to_pixel.forward(a, b);
                if (0.0..1024.).contains(&u) && (0.0..1024.).contains(&v) {
                    assert!(seen.contains(&(u as u32 / 512, v as u32 / 512)));
                    if row % 8 == 0 && col % 8 == 0 {
                        assert_covered(u, v);
                    }
                    hits += 1;
                }
            }
        }
    }
    assert!(hits > 0, "test camera missed its control footprint");
    for m in &v.tiles {
        for tri in m.indices.chunks_exact(3) {
            let t = [tri[0], tri[1], tri[2]].map(|i| m.vertices[i as usize]);
            for i in 0..3 {
                assert!((f64::from(t[i][0]) - f64::from(t[(i + 1) % 3][0])).abs() < CAP);
            }
            for (a, b) in [(0.5, 0.), (0.19, 0.37), (0.08, 0.81), (0.48, 0.52)] {
                let at = |i: usize| {
                    a * f64::from(t[0][i])
                        + b * f64::from(t[1][i])
                        + (1. - a - b) * f64::from(t[2][i])
                };
                let (x, y) = projected(
                    f64::from(m.tile.valid_rect.x0) + at(2),
                    f64::from(m.tile.valid_rect.y0) + at(3),
                )
                .unwrap();
                let px = m.origin[0] + at(0);
                let py = m.origin[1] + at(1);
                let err = ((unwrap(x, px) - px) / resolution[0]).hypot((y - py) / resolution[1]);
                assert!(
                    err <= 0.25,
                    "triangle interpolation error {err} at tile {:?}",
                    m.tile
                );
            }
        }
    }
    (v.tiles.len(), v.mesh_cells)
}

#[test]
fn curved_mesh_dense_reference_across_projected_grids_and_world_copies() {
    let geo = CrsModel::from_epsg(4326).unwrap();
    for (epsg, lon, lat) in [
        (3413, 179.98, 78.6),
        (3031, -62.9, -65.),
        (5070, -105., 40.),
        (32610, -122.4, 37.7),
    ] {
        let src = CrsModel::from_epsg(epsg).unwrap();
        let (cx, cy) = geo.transform_point(&src, lon, lat).unwrap();
        let (x, y) = geo.transform_point(&CrsModel::Epsg3857, lon, lat).unwrap();
        let cog = grid(epsg, [cx, cy], 24000.);
        let (tiles, _) = check(cog.clone(), view(x + 2. * WORLD, y, 380, 320, 250.));
        assert_eq!(tiles, 4);
        let inside = cog.ifds[0].pixel_to_crs.forward(217., 242.);
        let (ix, iy) = src
            .transform_point(&CrsModel::Epsg3857, inside.0, inside.1)
            .unwrap();
        assert_eq!(check(cog.clone(), view(ix, iy, 8, 8, 4.)).0, 1);
        let edge = cog.ifds[0].pixel_to_crs.forward(1023., 225.);
        let (ex, ey) = src
            .transform_point(&CrsModel::Epsg3857, edge.0, edge.1)
            .unwrap();
        assert_eq!(check(cog, view(ex, ey, 32, 16, 4.)).0, 1);
    }
}

#[test]
fn polar_cap_straddlers_and_pole_containing_tile() {
    for (epsg, sign) in [(3413, 1.), (3031, -1.)] {
        // Pole inside the upper left physical tile, with the cap cutting that tile.
        let cog = grid(epsg, [320000., -320000.], 1_800_000.);
        let camera = view(0., sign * CAP, 512, 128, 85000.);
        let (tiles, cells) = check(cog, camera);
        assert!(tiles >= 2 && cells >= 8);
    }
}

#[test]
fn empty_camera_publishes_manifest_then_done_without_block_io() {
    for cam in [
        view(0., CAP + 1e6, 500, 400, 20.),
        view(0., 0., 500, 400, 20.),
    ] {
        let mut engine = Engine::new(Config::default());
        let mut net = SimNet::new(19, 67, 2801);
        net.add_source(SourceId(1), TIFF.to_vec(), "frozen");
        engine.submit_native_camera(
            vec![binding()],
            cam,
            Program::compile(&Expr::band(0)).unwrap(),
            vec![],
        );
        let mut count = 0;
        let stats = net
            .drive(&mut engine, |_, a| {
                let Action::NativeView(bytes) = a else {
                    panic!("unexpected action {a:?}")
                };
                assert_eq!(bytes.len(), 24);
                assert_eq!(u32::from_le_bytes(bytes[..4].try_into().unwrap()), 0);
                count += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(count, 1);
        assert_eq!(
            (
                stats.native.tiles_visible,
                stats.http_block_fetches,
                stats.native.strips
            ),
            (0, 0, 0)
        );
    }
}

#[test]
fn common_level_uses_covered_sliver_and_actual_decimation() {
    let mut cog = grid(3857, [0., 0.], 1024.);
    let mut half = cog.ifds[0].clone();
    half.width = 512;
    half.height = 512;
    half.tiles_across = 1;
    half.tiles_down = 1;
    half.pixel_to_crs.a *= 2.;
    half.pixel_to_crs.e *= 2.;
    half.crs_to_pixel = half.pixel_to_crs.invert().unwrap();
    cog.ifds = vec![cog.ifds[0].clone(), half].into();
    let mut other = cog.clone();
    std::sync::Arc::make_mut(&mut other.ifds).swap(0, 1);
    let sources = BTreeMap::from([(SourceId(1), cog), (SourceId(2), other)]);
    for (res, expected) in [(1.72, 0), (1.78, 1)] {
        let cam = view(511. + res * 128., 0., 256, 160, res);
        let v = plan_native_view(
            &sources,
            &[binding(), InputBinding::auto(SourceId(2), 0)],
            cam,
        )
        .unwrap();
        assert_eq!(v.resolved_ifd, expected);
        assert!(!v.tiles.is_empty());
    }
}

#[test]
fn native_camera_refines_uniformly_and_reports_an_unattainable_tolerance() {
    let src = CrsModel::from_epsg(3413).unwrap();
    let (x, y) = src
        .transform_point(&CrsModel::Epsg3857, 1080000., -650000.)
        .unwrap();
    let sources = BTreeMap::from([(SourceId(1), grid(3413, [1080000., -650000.], 80_000.))]);
    let mut chosen = std::collections::BTreeSet::new();
    for res in [1000., 100., 10., 1., 0.1, 0.01] {
        let result = plan_native_view(&sources, &[binding()], view(x, y, 96, 96, res));
        match result {
            Ok(v) => {
                assert!(!v.tiles.is_empty());
                chosen.insert(v.mesh_cells);
            }
            Err(rg_plan::PlanError::GeometryLimit) => {
                chosen.insert(0);
            }
            Err(e) => panic!("{e}"),
        }
    }
    assert_eq!(chosen, std::collections::BTreeSet::from([0, 8, 16, 32]));
}

#[test]
fn sparse_strips_do_not_mask_the_first_physical_dependency() {
    let mut cog = parse_cog(TIFF).unwrap();
    let ifd = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
    ifd.tile_byte_counts[0] = 0;
    let counts = ifd.tile_byte_counts.clone();
    let mut first_count = None;
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(SourceId(1), cog);
    let geo = CrsModel::from_epsg(4326).unwrap();
    let (x, y) = geo
        .transform_point(&CrsModel::Epsg3857, 13.224009, 78.622254)
        .unwrap();
    engine.submit_native_camera(
        vec![binding()],
        view(x, y, 1024, 768, 95.),
        Program::compile(&Expr::band(0)).unwrap(),
        vec![],
    );
    let mut net = SimNet::new(11, 512, 1500);
    net.add_source(SourceId(1), TIFF.to_vec(), "fixture");
    let mut got_view = false;
    let mut got_sparse = false;
    let stats = net
        .drive(&mut engine, |engine, action| {
            match action {
                Action::NativeView(blob) => {
                    assert!(!got_view);
                    assert_eq!(u32::from_le_bytes(blob[..4].try_into().unwrap()), 4);
                    got_view = true;
                }
                Action::NativeStrip {
                    tx,
                    ty,
                    token,
                    format,
                    tile_w,
                    row_count,
                    data,
                    ..
                } => {
                    assert_eq!(format, rg_core::PixelFormat::R32ui);
                    assert_eq!(data.len(), (tile_w * row_count * 4) as usize);
                    assert!(got_view);
                    if tx == 0 && ty == 0 {
                        assert_eq!(engine.native_stats().first_strip_block_len, 0);
                        assert!(data.iter().all(|&byte| byte == 0));
                        got_sparse = true;
                    } else {
                        first_count.get_or_insert(counts[(ty * 2 + tx) as usize]);
                    }
                    engine.release(token);
                }
                a => panic!("{a:?}"),
            }
            Ok(())
        })
        .unwrap();
    assert!(got_sparse);
    assert_eq!(
        stats.native.first_strip_block_len,
        u64::from(first_count.unwrap())
    );
    assert!((1..stats.native.first_strip_block_len).contains(&stats.native.first_strip_bytes_seen));
    assert_eq!(
        (
            stats.native.strips,
            stats.native.warp_px,
            stats.native.warp_calls
        ),
        (128, 0, 0)
    );
}

const GRADIENT: &[u8] = include_bytes!("../../../js/demo/fixtures/seam_3857.tif");

#[test]
fn progressive_camera_orders_coarse_then_center_out_and_reuses_residency() {
    let sources = BTreeMap::from([(SourceId(1), parse_cog(GRADIENT).unwrap())]);
    let cam = view(1042., 1957., 100, 100, 1.);
    let v = plan_native_view(&sources, &[binding()], cam).unwrap();
    let order: Vec<_> = v
        .tiles
        .iter()
        .map(|m| (m.tile.primary_ifd, m.tile.tx, m.tile.ty))
        .collect();
    assert_eq!(
        order,
        [(1, 0, 0), (0, 1, 1), (0, 0, 1), (0, 1, 0), (0, 0, 0)]
    );
    assert_eq!(v.tiles[0].level, rg_plan::MeshLevel::Underlay);
    assert!(
        v.tiles[1..]
            .iter()
            .all(|m| m.level == rg_plan::MeshLevel::Fine)
    );

    let mut engine = Engine::new(Config::default());
    let mut net = SimNet::new(42, 37, 127);
    net.add_source(SourceId(1), GRADIENT.to_vec(), "gradient");
    let query = |e: &mut Engine, camera, expr, have| {
        e.submit_native_camera(
            vec![binding()],
            camera,
            Program::compile(&expr).unwrap(),
            have,
        );
    };
    let mut coarse_rows = 0;
    let mut next_rows = BTreeMap::new();
    query(&mut engine, cam, Expr::band(0), vec![]);
    let cold = net
        .drive(&mut engine, |e, action| {
            if let Action::NativeStrip {
                ifd,
                tile_id,
                row_start,
                row_count,
                token,
                ..
            } = action
            {
                let next = next_rows.entry(tile_id).or_insert(0);
                assert_eq!(row_start, *next);
                *next += row_count;
                if ifd == 1 {
                    coarse_rows += row_count;
                } else {
                    assert_eq!(coarse_rows, 32);
                }
                e.release(token);
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(cold.native.rows, 160);
    assert!(cold.http_block_fetches > 0);

    let pan = view(1043., 1957., 100, 100, 1.);
    query(&mut engine, pan, Expr::band(0), order);
    let resident = net
        .drive(&mut engine, |_, action| {
            assert!(matches!(action, Action::NativeView(_)));
            Ok(())
        })
        .unwrap();
    assert_eq!(
        (
            resident.http_block_fetches,
            resident.bytes_ingested_metadata,
            resident.native.rows,
            resident.native.strips,
            resident.units_emitted
        ),
        (0, 0, 0, 0, 0)
    );

    query(
        &mut engine,
        pan,
        Expr::add(Expr::band(0), Expr::constant(10.)),
        vec![],
    );
    let mut ready_order = vec![];
    let warm = net
        .drive(&mut engine, |e, action| {
            if let Action::NativeStrip {
                tx,
                ty,
                row_start,
                token,
                data,
                tile_id,
                ..
            } = action
            {
                if row_start == 0 {
                    ready_order.push(tile_id);
                }
                if tile_id != 0 {
                    let expected = 11 + tx * 32 + 2 * (ty * 32 + row_start);
                    assert_eq!(
                        u32::from_le_bytes(data[..4].try_into().unwrap()),
                        rg_core::r32ui::encode(expected as f32)
                    );
                }
                e.release(token);
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(ready_order, [0, 1, 2, 3, 4]);
    assert_eq!((warm.http_block_fetches, warm.native.rows), (0, 160));
}

#[test]
fn native_gpu_budget_and_one_texel_corner_support() {
    let sources = BTreeMap::from([(SourceId(1), parse_cog(GRADIENT).unwrap())]);
    // Camera is inside the top left tile, a quarter pixel short of its corner.
    let cam = view(1031.5, 1968.5, 4, 4, 0.125);
    let plan = |bytes| rg_plan::plan_native_view_with_budget(&sources, &[binding()], cam, bytes);
    let v = plan(1 << 20).unwrap();
    assert_eq!(v.tiles.len(), 5);
    assert_eq!(v.resolved_ifd, 0);
    let mesh_bytes = |m: &rg_plan::TileMesh| {
        let r = m.tile.valid_rect;
        u64::from(r.width() + 2) * u64::from(r.height() + 2) * 4
            + m.vertices.len() as u64 * 16
            + m.indices.len() as u64 * 2
    };
    let all = v.tiles.iter().map(mesh_bytes).sum();
    assert_eq!(plan(all).unwrap().resolved_ifd, 0);
    let coarse = plan(all - 1).unwrap();
    assert_eq!((coarse.resolved_ifd, coarse.tiles.len()), (1, 1));
    assert!(matches!(
        plan(mesh_bytes(&coarse.tiles[0]) - 1),
        Err(rg_plan::PlanError::GpuBudget)
    ));
}

#[test]
fn native_camera_grid_mismatch_propagates_typed_poll_code_before_block_io() {
    let mut engine = Engine::new(Config::default());
    let cog = parse_cog(GRADIENT).unwrap();
    engine.register_source_index(SourceId(1), cog.clone());
    let mut shifted = cog;
    for d in std::sync::Arc::make_mut(&mut shifted.ifds) {
        d.pixel_to_crs.c += 0.5;
        d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
    }
    engine.register_source_index(SourceId(2), shifted);
    engine.submit_native_camera(
        vec![binding(), InputBinding::auto(SourceId(2), 0)],
        view(1032., 1968., 64, 64, 1.),
        Program::compile(&Expr::add(Expr::band(0), Expr::band(1))).unwrap(),
        vec![],
    );
    let Action::Failed { err, .. } = engine.poll(WorkBudget::UNLIMITED) else {
        panic!("expected GridMismatch before fetching blocks");
    };
    assert_eq!(err.poll_code(), -2);
}

#[test]
fn high_offset_underlay_gets_its_own_first_range_in_both_targets() {
    let src = SourceId(1);
    let mut cog = parse_cog(GRADIENT).unwrap();
    let mut bytes = Vec::new();
    // Repack without a gap: an offset-only coalescer would fetch both levels together.
    for ifd in std::sync::Arc::make_mut(&mut cog.ifds) {
        let mut offsets = Vec::new();
        for (&off, &len) in ifd.tile_offsets.iter().zip(&ifd.tile_byte_counts) {
            offsets.push(bytes.len() as u64);
            bytes.extend_from_slice(&GRADIENT[off as usize..off as usize + len as usize]);
        }
        ifd.tile_offsets = offsets.into();
    }
    let coarse_start = cog.ifds[1].tile_offsets[0];
    let cam = view(1042., 1957., 100, 100, 1.);
    let view = plan_native_view(&BTreeMap::from([(src, cog.clone())]), &[binding()], cam).unwrap();
    let program = Program::compile(&Expr::band(0)).unwrap();
    for camera in [false, true] {
        let mut e = Engine::new(Config::default());
        e.set_transport(src, 0, rg_exec::Transport::Http1 { connections: 6 });
        e.register_source_index(src, cog.clone());
        if camera {
            e.submit_native_camera(vec![binding()], cam, program.clone(), vec![]);
        } else {
            e.submit_native(rg_exec::NativeQuerySpec {
                inputs: vec![binding()],
                // Deliberately admit fine candidates first at the API boundary.
                tiles: view.tiles.iter().rev().map(|m| m.tile).collect(),
                output_format: rg_core::PixelFormat::R32ui,
                program: program.clone(),
                have: vec![],
                band_rows: 16,
            });
        }
        let mut gets = 0;
        loop {
            match e.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id, offset, len, ..
                } => {
                    if gets == 0 {
                        assert_eq!(offset..offset + len, coarse_start..bytes.len() as u64);
                    } else {
                        assert!(offset + len <= coarse_start);
                    }
                    gets += 1;
                    e.ingest_bytes(id, &bytes[offset as usize..(offset + len) as usize])
                        .unwrap();
                    e.fetch_end(id, Ok(()));
                }
                Action::NativeView(_) => assert!(camera),
                Action::NativeStrip { token, .. } => e.release(token),
                Action::Done { stats, .. } => {
                    assert_eq!(gets, 2);
                    assert_eq!(stats.bytes_ingested_blocks, stats.total_planned_block_bytes);
                    assert_eq!(stats.native.rows, 160);
                    break;
                }
                unexpected => panic!("unexpected {unexpected:?}"),
            }
        }
    }
}

#[test]
fn interleaved_fine_coarse_fine_never_redownloads_underlay() {
    let src = SourceId(1);
    let mut cog = parse_cog(GRADIENT).unwrap();
    let mut bytes = vec![];
    for (level, tile) in [(0, 0), (1, 0), (0, 1), (0, 2), (0, 3)] {
        let ifd = &mut std::sync::Arc::make_mut(&mut cog.ifds)[level];
        let mut offsets = ifd.tile_offsets.to_vec();
        let orig = offsets[tile] as usize;
        offsets[tile] = bytes.len() as u64;
        bytes.extend_from_slice(&GRADIENT[orig..orig + ifd.tile_byte_counts[tile] as usize]);
        ifd.tile_offsets = offsets.into();
    }
    let start = cog.ifds[1].tile_offsets[0];
    let end = start + u64::from(cog.ifds[1].tile_byte_counts[0]);
    let cam = view(1042., 1957., 100, 100, 1.);
    let view = plan_native_view(&BTreeMap::from([(src, cog.clone())]), &[binding()], cam).unwrap();
    let tiles: Vec<_> = view.tiles.iter().rev().map(|m| m.tile).collect();
    for cached in [false, true] {
        let mut engine = Engine::new(Config::default());
        engine.set_transport(src, 0, rg_exec::Transport::Http1 { connections: 1 });
        engine.register_source_index(src, cog.clone());
        engine.submit_native(rg_exec::NativeQuerySpec {
            inputs: vec![binding()],
            tiles: tiles.clone(),
            output_format: rg_core::PixelFormat::R32ui,
            program: Program::compile(&Expr::band(0)).unwrap(),
            have: if cached { vec![(1, 0, 0)] } else { vec![] },
            band_rows: 16,
        });
        let mut coarse_rows = if cached { 32 } else { 0 };
        let mut coarse_gets = 0;
        loop {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id, offset, len, ..
                } => {
                    if offset == start {
                        coarse_gets += 1;
                        assert_eq!(offset + len, end);
                    } else {
                        assert_eq!(coarse_rows, 32);
                        assert!(offset + len <= start || offset >= end);
                    }
                    engine
                        .ingest_bytes(id, &bytes[offset as usize..(offset + len) as usize])
                        .unwrap();
                    engine.fetch_end(id, Ok(()));
                }
                Action::NativeStrip {
                    ifd,
                    row_count,
                    token,
                    ..
                } => {
                    if ifd == 1 {
                        coarse_rows += row_count;
                    }
                    engine.release(token);
                }
                Action::Done { stats, .. } => {
                    assert_eq!(coarse_gets, usize::from(!cached));
                    assert_eq!(stats.bytes_ingested_blocks, stats.total_planned_block_bytes);
                    assert_eq!(
                        stats.bytes_ingested_blocks,
                        bytes.len() as u64 - if cached { end - start } else { 0 }
                    );
                    break;
                }
                unexpected => panic!("{unexpected:?}"),
            }
        }
        // Reuse the fully decoded cache to observe fixed Native admission order
        // directly, independently of HTTP completion order.
        if !cached {
            engine.set_coalescing(0, 65536, 1, 65536);
            engine.set_transport(src, 0, rg_exec::Transport::Multiplexed);
            engine.submit_native(rg_exec::NativeQuerySpec {
                inputs: vec![binding()],
                tiles: tiles.clone(),
                output_format: rg_core::PixelFormat::R32ui,
                program: Program::compile(&Expr::band(0)).unwrap(),
                have: vec![],
                band_rows: 16,
            });
            let mut order = vec![];
            loop {
                match engine.poll(WorkBudget::UNLIMITED) {
                    Action::NativeStrip {
                        row_start,
                        tile_id,
                        token,
                        ..
                    } => {
                        if row_start == 0 {
                            order.push(tile_id);
                        }
                        engine.release(token);
                    }
                    Action::Done { .. } => break,
                    unexpected => panic!("{unexpected:?}"),
                }
            }
            assert_eq!(order, tiles.iter().map(|t| t.tile_id).collect::<Vec<_>>());
        }
    }
}

#[test]
fn native_and_camera_wait_for_first_headers_only_for_large_h2_bodies() {
    let src = SourceId(1);
    let cam = view(1042., 1957., 100, 100, 1.);
    for bytes in [64 * 1024, 800 * 1024] {
        let mut cog = parse_cog(GRADIENT).unwrap();
        let fine = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
        fine.tile_offsets = vec![1 << 20, 2 << 20, 3 << 20, 4 << 20].into();
        fine.tile_byte_counts = vec![bytes; 4].into();
        let view =
            plan_native_view(&BTreeMap::from([(src, cog.clone())]), &[binding()], cam).unwrap();
        for camera in [false, true] {
            let mut engine = Engine::new(Config::default());
            engine.register_source_index(src, cog.clone());
            engine.set_transport(src, 0, rg_exec::Transport::Multiplexed);
            let have = vec![(1, 0, 0)];
            let program = Program::compile(&Expr::band(0)).unwrap();
            if camera {
                engine.submit_native_camera(vec![binding()], cam, program, have);
                assert!(matches!(
                    engine.poll(WorkBudget::UNLIMITED),
                    Action::NativeView(_)
                ));
            } else {
                engine.submit_native(rg_exec::NativeQuerySpec {
                    inputs: vec![binding()],
                    tiles: view.tiles.iter().map(|m| m.tile).collect(),
                    output_format: rg_core::PixelFormat::R32ui,
                    program,
                    have,
                    band_rows: 16,
                });
            }
            let Action::Fetch { id, offset, .. } = engine.poll(WorkBudget::UNLIMITED) else {
                panic!()
            };
            if bytes > 600_000 {
                assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
                engine
                    .response_begin(
                        id,
                        &ResponseMeta {
                            status: 206,
                            content_range_start: Some(offset),
                            content_range_end_inclusive: None,
                            content_length: None,
                            validator: None,
                        },
                    )
                    .unwrap();
            }
            assert!(matches!(
                engine.poll(WorkBudget::UNLIMITED),
                Action::Fetch { .. }
            ));
        }
    }
}

#[test]
fn resident_underlay_requires_every_visible_tile_and_preserves_fine_geometry() {
    let mut cog = grid(3857, [0., 0.], 1024.);
    cog.ifds = [1, 2, 4]
        .into_iter()
        .map(|decimation| {
            let mut d = cog.ifds[0].clone();
            d.width /= decimation;
            d.height /= decimation;
            d.tile_width = 128;
            d.tile_height = 128;
            d.tiles_across = d.width.div_ceil(d.tile_width);
            d.tiles_down = d.height.div_ceil(d.tile_height);
            d.pixel_to_crs.a *= f64::from(decimation);
            d.pixel_to_crs.e *= f64::from(decimation);
            d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
            d
        })
        .collect();
    let sources = BTreeMap::from([(SourceId(1), cog)]);
    let plan = |have: &[_]| {
        rg_plan::plan_native_view_with_residency(
            &sources,
            &[binding()],
            view(0., 0., 1024, 1024, 1.),
            rg_plan::DEFAULT_GPU_BYTES,
            have,
        )
        .unwrap()
    };
    let cold = plan(&[]);
    let available = [(2, 0, 0), (2, 0, 1), (2, 1, 0), (2, 1, 1)];
    let incomplete = plan(&available[..3]);
    let resident = plan(&available);
    let keys = |v: &rg_plan::NativeView, role| {
        v.tiles
            .iter()
            .filter(|m| m.level == role)
            .map(|m| (m.tile.primary_ifd, m.tile.tx, m.tile.ty))
            .collect::<Vec<_>>()
    };
    let underlay = rg_plan::MeshLevel::Underlay;
    let fine = rg_plan::MeshLevel::Fine;
    assert_eq!(keys(&incomplete, underlay), keys(&cold, underlay));
    assert!(keys(&cold, underlay).iter().all(|k| k.0 == 1));
    let mut chosen = keys(&resident, underlay);
    chosen.sort();
    assert_eq!(chosen, available);
    assert_eq!(keys(&resident, fine), keys(&cold, fine));
    assert_eq!(
        (resident.resolved_ifd, resident.mesh_cells),
        (cold.resolved_ifd, cold.mesh_cells)
    );
}

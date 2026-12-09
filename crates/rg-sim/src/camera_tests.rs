use super::*;
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_tiff::{CogIndex, parse_cog};
use rg_core::TileCoord;
use rg_exec::Config;
use rg_expr::{Expr, Program};
use rg_plan::{Camera3857, InputBinding, MeshTopology, plan_native_view};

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
    let sources = BTreeMap::from([(SourceId(1), rg_format::SourceIndex::from_tiff(cog))]);
    let v = plan_native_view(&sources, &[binding()], camera).unwrap();
    let d = &sources[&SourceId(1)].tiff().ifds[usize::from(v.resolved_ifd)];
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
                let corners = [idx[0], idx[1], idx[2]].map(|i| tile.vertices[i as usize].px);
                (0..3).all(|i| {
                    let (a, b) = (corners[i], corners[(i + 1) % 3]);
                    f64::from(b[0] - a[0]) * (point[1] - f64::from(a[1]))
                        - f64::from(b[1] - a[1]) * (point[0] - f64::from(a[0]))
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
            let offsets = t.map(|v| v.offset());
            let uv = t.map(|v| v.px.map(f64::from));
            for i in 0..3 {
                assert!((offsets[i][0] - offsets[(i + 1) % 3][0]).abs() < CAP);
            }
            // A seventh-order barycentric lattice samples each edge and the
            // interior independently of the planner's midpoints and centroid,
            // plus off-lattice interior points.
            let lattice = (0..=7)
                .flat_map(|i| (0..=7 - i).map(move |j| (f64::from(i) / 7., f64::from(j) / 7.)));
            let extra = [(0.5, 0.), (0.19, 0.37), (0.08, 0.81), (0.48, 0.52)];
            for (a, b) in lattice.chain(extra) {
                let interp =
                    |p: [[f64; 2]; 3], i: usize| a * p[0][i] + b * p[1][i] + (1. - a - b) * p[2][i];
                let (x, y) = projected(
                    f64::from(m.tile.valid_rect.x0) + interp(uv, 0),
                    f64::from(m.tile.valid_rect.y0) + interp(uv, 1),
                )
                .unwrap();
                let px = m.origin[0] + interp(offsets, 0);
                let py = m.origin[1] + interp(offsets, 1);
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
    let sources = BTreeMap::from([
        (SourceId(1), rg_format::SourceIndex::from_tiff(cog)),
        (SourceId(2), rg_format::SourceIndex::from_tiff(other)),
    ]);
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
    let sources = BTreeMap::from([(
        SourceId(1),
        rg_format::SourceIndex::from_tiff(grid(3413, [1080000., -650000.], 80_000.)),
    )]);
    let mut chosen = std::collections::BTreeSet::new();
    for res in [1000., 100., 10., 1., 0.1, 0.01] {
        let result = plan_native_view(&sources, &[binding()], view(x, y, 96, 96, res));
        if res == 0.01 {
            assert!(matches!(result, Err(rg_plan::PlanError::GeometryLimit)));
        }
        match result {
            Ok(v) => {
                assert!(!v.tiles.is_empty());
                for m in &v.tiles {
                    let n = m.topology.to_wire() as usize;
                    assert_eq!(m.topology.to_wire(), v.mesh_cells);
                    assert_eq!(m.vertices.len(), (n + 1) * (n + 1));
                    for (i, vertex) in m.vertices.iter().enumerate() {
                        assert_eq!(
                            vertex.px[0],
                            (i % (n + 1)) as f32 * m.tile.valid_rect.width() as f32 / n as f32
                        );
                        assert_eq!(
                            vertex.px[1],
                            (i / (n + 1)) as f32 * m.tile.valid_rect.height() as f32 / n as f32
                        );
                    }
                }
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
    let sources = BTreeMap::from([(
        SourceId(1),
        rg_format::SourceIndex::from_tiff(parse_cog(GRADIENT).unwrap()),
    )]);
    let cam = view(1042., 1957., 100, 100, 1.);
    let v = plan_native_view(&sources, &[binding()], cam).unwrap();
    let order: Vec<_> = v
        .tiles
        .iter()
        .map(|m| m.tile.coord())
        .collect();
    assert_eq!(
        order,
        [(1, 0, 0), (0, 1, 1), (0, 0, 1), (0, 1, 0), (0, 0, 0)]
            .map(|(ifd, tx, ty)| TileCoord { ifd, tx, ty })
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
    let sources = BTreeMap::from([(
        SourceId(1),
        rg_format::SourceIndex::from_tiff(parse_cog(GRADIENT).unwrap()),
    )]);
    // Camera is inside the top left tile, a quarter pixel short of its corner.
    let cam = view(1031.5, 1968.5, 4, 4, 0.125);
    let plan = |bytes| rg_plan::plan_native_view_with_budget(&sources, &[binding()], cam, bytes);
    let v = plan(1 << 20).unwrap();
    assert_eq!(v.tiles.len(), 5);
    assert_eq!(v.resolved_ifd, 0);
    // R32UI texels plus the df64 vertex layout consumed by WebGL.
    assert_eq!(size_of::<rg_plan::MeshVertex>(), 24);
    let mesh_bytes = |m: &rg_plan::TileMesh| {
        let r = m.tile.valid_rect;
        u64::from(r.width() + 2) * u64::from(r.height() + 2) * 4
            + (m.vertices.len() * size_of::<rg_plan::MeshVertex>()) as u64
            + m.indices.len() as u64 * 2
    };
    let all = v.tiles.iter().map(mesh_bytes).sum();
    let full = plan(all).unwrap();
    assert_eq!((full.resolved_ifd, full.tiles.len()), (0, 5));
    // Optional underlay geometry never displaces a fine level that fits alone.
    let fine_bytes = v
        .tiles
        .iter()
        .filter(|t| t.level == rg_plan::MeshLevel::Fine)
        .map(mesh_bytes)
        .sum();
    for budget in [all - 1, fine_bytes] {
        let fine_only = plan(budget).unwrap();
        assert_eq!((fine_only.resolved_ifd, fine_only.tiles.len()), (0, 4));
        assert!(
            fine_only
                .tiles
                .iter()
                .all(|t| t.level == rg_plan::MeshLevel::Fine)
        );
    }
    let coarse = plan(fine_bytes - 1).unwrap();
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
fn mid_query_source_replacement_fails_query_and_replaces_entry() {
    let mut engine = Engine::new(Config::default());
    let cog = parse_cog(GRADIENT).unwrap();
    engine.register_source_index(SourceId(1), cog.clone());
    let old_bounds = engine.source_bounds_3857(SourceId(1)).unwrap();
    engine.submit_native_camera(
        vec![binding()],
        view(1032., 1968., 64, 64, 1.),
        Program::compile(&Expr::band(0)).unwrap(),
        vec![],
    );
    // Derive the per-source CRS cache before replacing the entry.
    let _ = engine.inspect_point_3857(1032., 1968.);
    let mut shifted = cog;
    for d in std::sync::Arc::make_mut(&mut shifted.ifds) {
        d.pixel_to_crs.c += 1000.;
        d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
    }
    engine.register_source_index(SourceId(1), shifted);
    let Action::Failed { err, .. } = engine.poll(WorkBudget::UNLIMITED) else {
        panic!("expected SourceReplaced failure");
    };
    assert!(matches!(
        err,
        rg_exec::ExecError::SourceReplaced(SourceId(1))
    ));
    assert!(engine.has_source_metadata(SourceId(1)));
    assert_ne!(engine.source_bounds_3857(SourceId(1)).unwrap(), old_bounds);
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
}

mod histogram;
mod deep_zoom;

#[test]
fn cap_and_seam_meshes_pair_shared_edges_after_packing() {
    let geo = CrsModel::from_epsg(4326).unwrap();
    let tm = CrsModel::from_epsg(32660).unwrap();
    let (x, y) = geo.transform_point(&tm, 180., 52.).unwrap();
    let mut arctic = grid(3413, [250_000., -250_000.], 1_600_000.);
    let d = &mut std::sync::Arc::make_mut(&mut arctic.ifds)[0];
    d.pixel_to_crs.b = 123.;
    d.pixel_to_crs.d = -77.;
    d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
    let mut geographic = grid(4326, [180., 85.], 12.);
    geographic.geo_keys.model_type = Some(2);
    geographic.geo_keys.projected_cs_type = None;
    geographic.geo_keys.geographic_type = Some(4326);
    for (cog, res) in [
        (arctic, 10_000.),
        (grid(3031, [0., 0.], 1_800_000.), 15_000.),
        (grid(32660, [x, y], 600_000.), 80.),
        (geographic, 800.),
        (grid(32631, [800_000., 8_860_000.], 1_200_000.), 20_000.),
        (grid(32631, [500_000., 9_950_000.], 1_600_000.), 40_000.),
    ] {
        let pixels = (WORLD / res).ceil() as u32;
        let camera = Camera3857 {
            bounds: [-CAP, -CAP, CAP, CAP],
            width: pixels,
            height: pixels,
        };
        let view =
            plan_native_view(
                &BTreeMap::from([(SourceId(1), rg_format::SourceIndex::from_tiff(cog))]),
                &[binding()],
                camera,
            )
            .unwrap();
        // Count undirected *segments*, using the actual packed UVs in a common
        // image coordinate system. A hanging vertex leaves three unpaired edges.
        let mut edges = BTreeMap::new();
        for m in &view.tiles {
            for v in &m.vertices {
                assert!((m.origin[1] + v.offset()[1]).abs() <= CAP);
            }
            for tri in m.indices.chunks_exact(3) {
                for i in 0..3 {
                    let endpoints = [tri[i], tri[(i + 1) % 3]].map(|j| m.vertices[usize::from(j)]);
                    let mut uv = endpoints.map(|v| {
                        [
                            f64::from(m.tile.valid_rect.x0) + f64::from(v.px[0]),
                            f64::from(m.tile.valid_rect.y0) + f64::from(v.px[1]),
                        ]
                        .map(f64::to_bits)
                    });
                    uv.sort();
                    let cap = endpoints
                        .iter()
                        .all(|v| CAP - (m.origin[1] + v.offset()[1]).abs() <= 1e-3);
                    let entry = edges.entry(uv).or_insert((0, false));
                    entry.0 += 1;
                    entry.1 |= cap;
                }
            }
        }
        assert!(!edges.is_empty());
        for (uv, (count, cap)) in edges {
            let [a, b] = uv.map(|p| p.map(f64::from_bits));
            let outer = (0..2).any(|i| a[i] == b[i] && (a[i] == 0. || a[i] == 1024.));
            assert!(
                count == 2 || (count == 1 && (outer || cap)),
                "unpaired or overlapping mesh edge {a:?} to {b:?}, count {count} at {res} m/px"
            );
        }
    }
}

#[test]
fn tm_pole_and_datum_shifted_utm_match_forward_oracle() {
    let camera = view(0., CAP - 900_000., 512, 240, 40_000.);
    // The north pole falls inside a 32631 raster spanning both TM branches.
    check(grid(32631, [500_000., 9_950_000.], 1_600_000.), camera);

    let nad27 = CrsModel::from_epsg(26710).unwrap();
    assert!(matches!(nad27, CrsModel::DatumShifted { .. }));
    let center = [540_000., 4_170_000.];
    let cog = grid(26710, center, 1_200.);
    // A few metres of datum shift would be visible at this resolution.
    let (x, y) = nad27
        .transform_point(&CrsModel::Epsg3857, center[0], center[1])
        .unwrap();
    check(cog.clone(), view(x, y, 160, 160, 0.3));
    let (ex, ey) = nad27
        .transform_point(&CrsModel::Epsg3857, center[0] + 599., center[1] + 300.)
        .unwrap();
    check(cog, view(ex, ey, 24, 24, 0.3));
}

#[test]
fn regular_classifier_falls_back_on_hidden_tm_cap_crossing() {
    let cog = grid(32631, [800_000., 8_860_000.], 1_200_000.);
    let tm = CrsModel::from_epsg(32631).unwrap();
    let at = |u, v| {
        let (x, y) = cog.ifds[0].pixel_to_crs.forward(u, v);
        tm.transform_point(&CrsModel::Epsg3857, x, y).unwrap()
    };
    for v in [0., 512., 1024.] {
        for u in [0., 512., 1024.] {
            let (x, y) = at(u, v);
            assert!(x.abs() < CAP / 2. && y.abs() < CAP);
        }
    }
    assert!(at(256., 0.).1 > CAP);
    let camera = view(0., CAP - 2_000_000., 600, 500, 20_000.);
    let sources = BTreeMap::from([(SourceId(1), rg_format::SourceIndex::from_tiff(cog.clone()))]);
    let view = plan_native_view(&sources, &[binding()], camera).unwrap();
    assert!(view.tiles.iter().any(|m| {
        matches!(m.topology, MeshTopology::Explicit(_))
            && m.vertices
                .iter()
                .any(|v| (m.origin[1] + v.offset()[1] - CAP).abs() <= 1e-3)
    }));
    assert!(
        view.tiles
            .iter()
            .any(|m| matches!(m.topology, MeshTopology::SharedGrid(8 | 16 | 32)))
    );
    check(cog, camera);
}

#[test]
fn adaptive_geometry_identity_survives_pan_and_tracks_zoom_in_wire_records() {
    let mut geographic = grid(4326, [180., 84.], 9.);
    geographic.geo_keys.model_type = Some(2);
    geographic.geo_keys.projected_cs_type = None;
    geographic.geo_keys.geographic_type = Some(4326);
    for (cog, cx) in [(grid(3413, [0., 0.], 1_800_000.), 0.), (geographic, CAP)] {
        let sources = BTreeMap::from([(SourceId(1), rg_format::SourceIndex::from_tiff(cog))]);
        let records = |x, res| {
            let camera = view(x, CAP - 600_000., 300, 240, res);
            let view = plan_native_view(&sources, &[binding()], camera).unwrap();
            let bytes = view.pack();
            let word = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            assert!([8, 16, 32].contains(&word(4)));
            let mut payload = BTreeMap::new();
            let vb = 24 + 80 * view.tiles.len();
            let ib = vb + size_of::<rg_plan::MeshVertex>() * word(20) as usize;
            for i in 0..word(0) as usize {
                let p = 24 + 80 * i;
                let key = word(p + 76);
                assert_ne!(key & 0x8000_0000, 0);
                let range = |base, stride, off| {
                    let start = base + stride * word(off) as usize;
                    start..start + stride * word(off + 4) as usize
                };
                payload.insert(
                    (word(p + 4), word(p + 8), word(p + 12)),
                    (
                        key,
                        bytes[p + 24..p + 40].to_vec(),
                        bytes[range(vb, size_of::<rg_plan::MeshVertex>(), p + 40)].to_vec(),
                        bytes[range(ib, 2, p + 48)].to_vec(),
                    ),
                );
            }
            assert!(!payload.is_empty());
            payload
        };
        let cold = records(cx, 8000.);
        assert_eq!(cold, records(cx + 800., 8000.));
        let zoom = records(cx, 1000.);
        let mut changed = 0;
        for (tile, (key, o, v, i)) in &zoom {
            if let Some((old, oo, ov, oi)) = cold.get(tile) {
                let different = (o, v, i) != (oo, ov, oi);
                assert_eq!(different, key != old);
                changed += usize::from(different);
            }
        }
        assert!(changed > 0);
    }
}

#[test]
fn affine_cap_crossings_keep_the_solved_uv_and_packed_y() {
    for epsg in [4326, 3857] {
        for sign in [-1., 1.] {
            let geographic = epsg == 4326;
            let limit = if geographic {
                cogzilla_raster::mercator::WEB_MERCATOR_MAX_LAT
            } else {
                CAP
            };
            let span = if geographic { 1.4 } else { 120_000. };
            let mut cog = grid(epsg, [0., sign * limit], span);
            if geographic {
                cog.geo_keys.model_type = Some(2);
                cog.geo_keys.projected_cs_type = None;
                cog.geo_keys.geographic_type = Some(4326);
            }
            let ifd = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
            ifd.pixel_to_crs.d = span / 7000.;
            ifd.crs_to_pixel = ifd.pixel_to_crs.invert().unwrap();
            let affine = ifd.pixel_to_crs;
            let sources = BTreeMap::from([(SourceId(1), rg_format::SourceIndex::from_tiff(cog))]);
            let view = plan_native_view(
                &sources,
                &[binding()],
                view(0., sign * CAP, 500, 500, 3000.),
            )
            .unwrap();
            let mut crossings = 0;
            for m in view.tiles {
                for v in &m.vertices {
                    let y = m.origin[1] + v.offset()[1];
                    assert!(y.abs() <= CAP);
                    if (y - sign * CAP).abs() <= 1e-3 {
                        let u = f64::from(m.tile.valid_rect.x0) + f64::from(v.px[0]);
                        let row = f64::from(m.tile.valid_rect.y0) + f64::from(v.px[1]);
                        let expected = (sign * limit - affine.f - affine.d * u) / affine.e;
                        // Two f32 UV coordinates, rounded independently in local tile units.
                        assert!((row - expected).abs() < 4e-5);
                        crossings += 1;
                    }
                }
            }
            assert!(crossings >= 8);
        }
    }
}

#[test]
fn one_web_mercator_tile_can_pack_both_caps() {
    let mut cog = grid(3857, [0., 0.], 1000.);
    let d = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
    d.pixel_to_crs.f = CAP + 1500.;
    d.pixel_to_crs.e = -(WORLD + 3000.) / 512.;
    d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
    let sources = BTreeMap::from([(SourceId(1), rg_format::SourceIndex::from_tiff(cog))]);
    let camera = Camera3857 {
        bounds: [-CAP, -CAP, CAP, CAP],
        width: 500,
        height: 500,
    };
    let plan = plan_native_view(&sources, &[binding()], camera).unwrap();
    assert!(!plan.tiles.is_empty());
    for m in plan.tiles {
        assert_eq!(m.tile.ty, 0);
        for sign in [-1., 1.] {
            assert!(
                m.vertices
                    .iter()
                    .any(|v| (m.origin[1] + v.offset()[1] - sign * CAP).abs() <= 1e-3)
            );
        }
    }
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
    let view = plan_native_view(
        &BTreeMap::from([(src, rg_format::SourceIndex::from_tiff(cog.clone()))]),
        &[binding()],
        cam,
    )
    .unwrap();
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
    let view = plan_native_view(
        &BTreeMap::from([(src, rg_format::SourceIndex::from_tiff(cog.clone()))]),
        &[binding()],
        cam,
    )
    .unwrap();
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
            have: if cached { vec![TileCoord { ifd: 1, tx: 0, ty: 0 }] } else { vec![] },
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
            plan_native_view(
                &BTreeMap::from([(src, rg_format::SourceIndex::from_tiff(cog.clone()))]),
                &[binding()],
                cam,
            )
            .unwrap();
        for camera in [false, true] {
            let mut engine = Engine::new(Config::default());
            engine.register_source_index(src, cog.clone());
            engine.set_transport(src, 0, rg_exec::Transport::Multiplexed);
            let have = vec![TileCoord { ifd: 1, tx: 0, ty: 0 }];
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
    let sources = BTreeMap::from([(SourceId(1), rg_format::SourceIndex::from_tiff(cog))]);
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
    let available =
        [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(tx, ty)| TileCoord { ifd: 2, tx, ty });
    let incomplete = plan(&available[..3]);
    let resident = plan(&available);
    let keys = |v: &rg_plan::NativeView, role| {
        v.tiles
            .iter()
            .filter(|m| m.level == role)
            .map(|m| m.tile.coord())
            .collect::<Vec<_>>()
    };
    let underlay = rg_plan::MeshLevel::Underlay;
    let fine = rg_plan::MeshLevel::Fine;
    assert_eq!(keys(&incomplete, underlay), keys(&cold, underlay));
    assert!(keys(&cold, underlay).iter().all(|k| k.ifd == 1));
    let mut chosen = keys(&resident, underlay);
    chosen.sort();
    assert_eq!(chosen, available);
    assert_eq!(keys(&resident, fine), keys(&cold, fine));
    assert_eq!(
        (resident.resolved_ifd, resident.mesh_cells),
        (cold.resolved_ifd, cold.mesh_cells)
    );
}

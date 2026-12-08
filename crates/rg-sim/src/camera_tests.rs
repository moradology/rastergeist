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
    let count = ifd.tile_byte_counts[1];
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
                Action::NativeStrip { tile_id, token, .. } => {
                    assert!(got_view);
                    if tile_id == 0 {
                        assert_eq!(engine.native_stats().first_strip_block_len, 0);
                        got_sparse = true;
                    }
                    engine.release(token);
                }
                a => panic!("{a:?}"),
            }
            Ok(())
        })
        .unwrap();
    assert!(got_sparse);
    assert_eq!(stats.native.first_strip_block_len, u64::from(count));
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

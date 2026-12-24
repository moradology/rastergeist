//! Continental rasters whose outline bends too much for a uniform scene grid.
use pure_proj::CrsModel;
use rg_core::{Affine2D, SourceId};
use rg_format::{CogIndex, parse_cog};
use rg_georef::InputBinding;
use rg_mesh::{Camera3857, ClipMask, MeshVertex, plan_paged_scene_with_masks, plan_scene_mesh};
use std::collections::BTreeMap;


/// A 512 px tiled raster over `[left, bottom, right, top]` with every overview.
fn pyramid(epsg: u16, extent: [f64; 4], size: [u32; 2]) -> CogIndex {
    let mut cog = parse_cog(include_bytes!(
        "../../../js/demo/fixtures/svalbard_deflate_3413.tif"
    ))
    .unwrap();
    cog.geo_keys.projected_cs_type = Some(epsg);
    let base = cog.ifds[0].clone();
    cog.ifds = (0..12)
        .map(|k| size.map(|n| n.div_ceil(1 << k)))
        .take_while(|s| s[0].max(s[1]) >= 256)
        .map(|[w, h]| {
            let mut d = base.clone();
            (d.width, d.height) = (w, h);
            (d.tiles_across, d.tiles_down) = (w.div_ceil(512), h.div_ceil(512));
            d.pixel_to_crs = Affine2D::from_gdal([
                extent[0],
                (extent[2] - extent[0]) / f64::from(w),
                0.,
                extent[3],
                0.,
                (extent[1] - extent[3]) / f64::from(h),
            ]);
            d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
            d
        })
        .collect();
    cog
}

type Triangle = [([f64; 2], [f64; 2]); 3];

/// `(raster position, Mercator position)` of every triangle corner.
fn triangles(
    [x0, y0]: [u32; 2],
    origin: [f64; 2],
    vertices: &[MeshVertex],
    indices: &[u16],
) -> Vec<Triangle> {
    let corner = |i: u16| {
        let v = vertices[usize::from(i)];
        let [dx, dy] = v.offset();
        (
            [
                f64::from(x0) + f64::from(v.px[0]),
                f64::from(y0) + f64::from(v.px[1]),
            ],
            [origin[0] + dx, origin[1] + dy],
        )
    };
    indices
        .chunks_exact(3)
        .map(|t| [corner(t[0]), corner(t[1]), corner(t[2])])
        .collect()
}

/// The largest distance, in framebuffer pixels, of the drawn position from the projected one.
fn dense_error(
    triangles: &[Triangle],
    pixel_to_crs: &Affine2D,
    src: &CrsModel,
    res: f64,
) -> f64 {
    let mercator = CrsModel::WEB_MERCATOR;
    let to_mercator = src.transformer_to(&mercator);
    let mut worst = 0f64;
    for t in triangles {
        let lattice = (0..=7).flat_map(|i| (0..=7 - i).map(move |j| (i, j)));
        for (i, j) in lattice {
            let w = [i, j, 7 - i - j].map(|n| f64::from(n) / 7.);
            let mix = |f: fn(&([f64; 2], [f64; 2])) -> [f64; 2], axis: usize| {
                (0..3).map(|k| w[k] * f(&t[k])[axis]).sum::<f64>()
            };
            let (a, b) = pixel_to_crs.forward(mix(|c| c.0, 0), mix(|c| c.0, 1));
            let (x, y) = to_mercator.point(a, b).ok().unwrap();
            worst = worst.max((x - mix(|c| c.1, 0)).hypot(y - mix(|c| c.1, 1)) / res);
        }
    }
    worst
}

/// Every interior edge joins exactly two triangles at bit-identical positions, every other
/// edge lies on the outline of `rect`, and the triangles fill it once.
fn assert_watertight(triangles: &[Triangle], rect: [u32; 4]) {
    let mut edges = BTreeMap::new();
    let mut area = 0.;
    for t in triangles {
        let [a, b, c] = t.map(|c| c.0);
        area += (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        for i in 0..3 {
            let mut edge = [t[i], t[(i + 1) % 3]]
                .map(|(uv, world)| (uv.map(f64::to_bits), world.map(f64::to_bits)));
            edge.sort();
            *edges.entry(edge).or_insert(0) += 1;
        }
    }
    let [x0, y0, x1, y1] = rect.map(f64::from);
    assert_eq!(area, 2. * (x1 - x0) * (y1 - y0));
    for (edge, count) in edges {
        let [a, b] = edge.map(|(uv, _)| uv.map(f64::from_bits));
        let outer = (a[0] == b[0] && (a[0] == x0 || a[0] == x1))
            || (a[1] == b[1] && (a[1] == y0 || a[1] == y1));
        assert_eq!(count, if outer { 1 } else { 2 }, "edge {a:?} to {b:?}");
    }
}

#[test]
fn continental_rasters_draw_within_tolerance_at_world_scales() {
    // A 30 m Canada and a 100 m Europe, centred, at scales where neither the 64-cell scene
    // grid nor, for Canada, the 32-cell tile grids stay within a quarter pixel.
    for (epsg, [left, bottom, right, top], size, scales) in [
        (
            3979,
            [-2_600_010., -885_060., 3_099_990., 3_914_940.],
            [190_000, 160_000],
            [39_136., 8_227.],
        ),
        (
            3035,
            [900_000., 900_000., 7_400_000., 5_500_000.],
            [65_000, 46_000],
            [11_635., 5_818.],
        ),
    ] {
        let cog = pyramid(epsg, [left, bottom, right, top], size);
        let src = CrsModel::from_epsg(epsg.into()).unwrap();
        let (x, y) = src
            .transformer_to(&CrsModel::WEB_MERCATOR)
            .point((left + right) / 2., (bottom + top) / 2.)
            .ok()
            .unwrap();
        let sources = BTreeMap::from([(SourceId(1), cog.clone().into())]);
        for res in scales {
            let camera = Camera3857 {
                bounds: [x - 720. * res, y - 450. * res, x + 720. * res, y + 450. * res],
                width: 1440,
                height: 900,
            };
            let plan = |masks| {
                let inputs = [InputBinding::auto(SourceId(1), 0)];
                plan_paged_scene_with_masks(&sources, &inputs, camera, masks)
                    .unwrap_or_else(|e| panic!("EPSG:{epsg} at {res} m/px: {e}"))
            };
            let (view, mesh) = plan(true);
            let (display, drawn) = plan(false);
            assert_eq!(mesh, drawn);
            let mesh = mesh.unwrap();
            // The count covers the seven uniform grids that failed first.
            let tried: usize = (0..7).map(|k| ((1 << k) + 1usize).pow(2)).sum();
            assert!(display.proj_points > (tried + mesh.vertices.len()) as u64);
            assert!(view.proj_points > display.proj_points);
            let d = &cog.ifds[usize::from(view.resolved_ifd)];

            let r = mesh.rect;
            let scene = triangles([r.x0, r.y0], mesh.origin, &mesh.vertices, &mesh.indices);
            assert_watertight(&scene, [r.x0, r.y0, r.x1, r.y1]);
            let tiles: Vec<_> = view
                .tiles
                .iter()
                .flat_map(|m| {
                    let r = m.tile.valid_rect;
                    triangles([r.x0, r.y0], m.origin, &m.vertices, &m.indices)
                })
                .collect();
            // A tile outside the camera leaves an open edge.
            if view.tiles.len() == (d.tiles_across * d.tiles_down) as usize {
                assert_watertight(&tiles, [0, 0, d.width, d.height]);
            }
            for (what, drawn, planned) in [
                ("scene", &scene, mesh.error),
                ("tile", &tiles, view.tiles.iter().map(|m| m.error).fold(0., f64::max)),
            ] {
                let error = dense_error(drawn, &d.pixel_to_crs, &src, res);
                assert!(planned <= 0.25 && error <= 0.25, "{what}: {planned}, {error} px");
            }
        }
    }
}

/// Web Mercator position of an EPSG:3979 one: the inverse Lambert conformal conic on GRS80
/// with standard parallels 49 and 77 N, from its defining formulas.
fn canada_to_mercator([x, y]: [f64; 2]) -> [f64; 2] {
    const A: f64 = 6_378_137.;
    let f = 1. / 298.257_222_101;
    let e = (f * (2. - f) as f64).sqrt();
    // The conformal colatitude factor and the parallel radius, both per unit A.
    let t = |lat: f64| {
        let s = e * lat.sin();
        (std::f64::consts::FRAC_PI_4 - lat / 2.).tan() / ((1. - s) / (1. + s)).powf(e / 2.)
    };
    let m = |lat: f64| lat.cos() / (1. - (e * lat.sin()).powi(2)).sqrt();
    let [p1, p2] = [49f64, 77.].map(f64::to_radians);
    let n = (m(p1).ln() - m(p2).ln()) / (t(p1).ln() - t(p2).ln());
    let scale = A * m(p1) / (n * t(p1).powf(n));
    let down = scale * t(p1).powf(n) - y;
    let lon = x.atan2(down) / n - 95f64.to_radians();
    let target = (x.hypot(down) / scale).powf(1. / n);
    let mut lat = p1;
    for _ in 0..12 {
        let s = e * lat.sin();
        lat = std::f64::consts::FRAC_PI_2
            - 2. * (target * ((1. - s) / (1. + s)).powf(e / 2.)).atan();
    }
    [A * lon, A * (std::f64::consts::FRAC_PI_4 + lat / 2.).tan().ln()]
}

#[test]
fn continental_clip_masks_match_every_pixel_centre() {
    let extent = [-2_600_010., -885_060., 3_099_990., 3_914_940.];
    // One tile, so that every mesh spans the raster and needs adaptive cells.
    let cog = pyramid(3979, extent, [512, 432]);
    let sources = BTreeMap::from([(SourceId(1), cog.clone().into())]);
    let res = 8_227.;
    // Every camera cuts the raster.
    for ([x, y], [width, height]) in [
        ([-10_300_000., 9_450_000.], [1440, 1200]),
        ([-13_100_000., 11_300_000.], [500, 400]),
        ([-7_200_000., 7_600_000.], [420, 360]),
    ] {
        let half = [width, height].map(|n| f64::from(n) / 2. * res);
        let camera = Camera3857 {
            bounds: [x - half[0], y - half[1], x + half[0], y + half[1]],
            width,
            height,
        };
        let inputs = [InputBinding::auto(SourceId(1), 0)];
        let (mut view, mesh) =
            plan_paged_scene_with_masks(&sources, &inputs, camera, true).unwrap();
        assert_eq!((mesh.unwrap().cells, view.mesh_cells), (1, 1));
        let masks = view.clip_masks(camera, &sources[&SourceId(1)]).unwrap();
        assert_eq!(masks.len(), view.tiles.len());
        let d = &cog.ifds[usize::from(view.resolved_ifd)];
        let mut masked = vec![false; (d.width * d.height) as usize];
        for (mask, tile) in masks.iter().zip(&view.tiles) {
            let r = tile.tile.valid_rect;
            for v in 0..r.height() {
                let full = [0..r.width()];
                let spans = match mask {
                    ClipMask::Empty => &[][..],
                    ClipMask::Full => &full,
                    ClipMask::Rows(rows) => rows.row(v as usize),
                };
                for u in spans.iter().cloned().flatten() {
                    masked[((r.y0 + v) * d.width + r.x0 + u) as usize] = true;
                }
            }
        }
        let [x0, y0, x1, y1] = camera.bounds;
        let mut visible = 0;
        for (i, &masked) in masked.iter().enumerate() {
            let (u, v) = (i as u32 % d.width, i as u32 / d.width);
            let centre = [u, v].map(|c| f64::from(c) + 0.5);
            let [x, y] = canada_to_mercator([
                extent[0] + centre[0] * (extent[2] - extent[0]) / f64::from(d.width),
                extent[3] - centre[1] * (extent[3] - extent[1]) / f64::from(d.height),
            ]);
            // The two projections agree to a micrometre, so no centre may tie with an edge.
            let clearance = [x - x0, x1 - x, y - y0, y1 - y];
            assert!(clearance.iter().all(|c| c.abs() > 1e-3));
            let inside = clearance.iter().all(|c| *c > 0.);
            assert_eq!(masked, inside, "pixel {u}, {v} at {x}, {y}");
            visible += u32::from(inside);
        }
        assert!((10_000..d.width * d.height).contains(&visible), "{visible}");
    }
}

/// A single level of `tile`-sized tiles.
fn flat(epsg: u16, extent: [f64; 4], size: [u32; 2], tile: [u32; 2]) -> CogIndex {
    let mut cog = pyramid(epsg, extent, size);
    let mut d = cog.ifds[0].clone();
    [d.tile_width, d.tile_height] = tile;
    (d.tiles_across, d.tiles_down) = (size[0].div_ceil(tile[0]), size[1].div_ceil(tile[1]));
    cog.ifds = [d].into_iter().collect();
    cog
}

const CANADA: [f64; 4] = [-2_600_010., -885_060., 3_099_990., 3_914_940.];

/// Web Mercator position of a pixel-edge coordinate of a north-up EPSG:3979 raster.
fn canada_pixel([u, v]: [f64; 2], [w, h]: [u32; 2]) -> [f64; 2] {
    canada_to_mercator([
        CANADA[0] + u * (CANADA[2] - CANADA[0]) / f64::from(w),
        CANADA[3] - v * (CANADA[3] - CANADA[1]) / f64::from(h),
    ])
}

fn view_of([x, y]: [f64; 2], res: f64, [width, height]: [u32; 2]) -> Camera3857 {
    let half = [width, height].map(|n| f64::from(n) / 2. * res);
    Camera3857 {
        bounds: [x - half[0], y - half[1], x + half[0], y + half[1]],
        width,
        height,
    }
}

#[test]
fn a_view_deep_inside_one_tile_draws_every_pixel_and_survives_short_pans() {
    let size = [594, 500];
    let sources = BTreeMap::from([(SourceId(1), flat(3979, CANADA, size, size).into())]);
    let inputs = [InputBinding::auto(SourceId(1), 0)];
    for (center, res) in [
        ([-10_600_000., 8_600_000.], 306.),
        ([-9_000_000., 7_400_000.], 1_223.),
        ([-13_900_000., 10_600_000.], 38.),
    ] {
        let camera = view_of(center, res, [1440, 900]);
        let (view, mesh) = plan_paged_scene_with_masks(&sources, &inputs, camera, true).unwrap();
        let (_, drawn) = plan_paged_scene_with_masks(&sources, &inputs, camera, false).unwrap();
        assert_eq!(mesh, drawn);
        let mesh = mesh.unwrap();
        assert!(
            mesh.error <= 0.25 && view.proj_points < 400_000,
            "{}",
            view.proj_points
        );
        let faces = triangles([0, 0], mesh.origin, &mesh.vertices, &mesh.indices);
        // Pixel centres of the camera and of an eighth of a view around it.
        let [x0, y0, ..] = camera.bounds;
        for (col, row) in (-180..1620)
            .step_by(37)
            .flat_map(|col| (-112..1012).step_by(37).map(move |row| (col, row)))
        {
            let p = [
                x0 + (f64::from(col) + 0.5) * res,
                y0 + (f64::from(row) + 0.5) * res,
            ];
            let mut covering = 0;
            let mut inside = false;
            for t in &faces {
                let [a, b, c] = t.map(|c| c.1);
                let cross = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
                    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                };
                let weights = [cross(p, b, c), cross(a, p, c), cross(a, b, p)]
                    .map(|area| area / cross(a, b, c));
                if weights.iter().all(|w| *w >= 0.) {
                    covering += 1;
                    let at = [0, 1].map(|i| (0..3).map(|k| weights[k] * t[k].0[i]).sum::<f64>());
                    let [x, y] = canada_pixel(at, size);
                    let error = (x - p[0]).hypot(y - p[1]) / res;
                    // The f32 raster coordinates hold a texel this size to 1/30,000.
                    let error = error - 9_600. / 30_000. / res * 2.;
                    assert!(error <= 0.25, "{error} px at {col}, {row}");
                    inside |= at.iter().all(|v| *v > 1.);
                }
            }
            assert!(
                covering > 0 && inside,
                "nothing drawn at {col}, {row} of {res} m/px"
            );
        }
        // The guard snaps to quarter views, so most short pans keep the uploaded buffers.
        let kept = (1..=10)
            .filter(|i| {
                let shift = f64::from(*i) * 14.4 * res;
                let camera = view_of([center[0] + shift, center[1]], res, [1440, 900]);
                let plan = plan_paged_scene_with_masks(&sources, &inputs, camera, false);
                plan.unwrap().1.unwrap().key == mesh.key
            })
            .count();
        assert!(kept >= 3, "{kept}");
    }
}

#[test]
fn scenes_of_many_tiles_share_one_mesh_and_clip_every_pixel_centre() {
    // Seven hundred one-row strips, and ten thousand small tiles.
    for (tile, center, res) in [
        ([512, 1], [-10_300_000., 9_450_000.], 8_227.),
        ([512, 1], [-9_300_000., 8_600_000.], 8_227.),
        ([5, 7], [-10_300_000., 9_450_000.], 8_227.),
    ] {
        let size = [512, 700];
        let cog = flat(3979, CANADA, size, tile);
        let sources = BTreeMap::from([(SourceId(1), cog.into())]);
        let camera = view_of(center, res, [700, 600]);
        let inputs = [InputBinding::auto(SourceId(1), 0)];
        let (mut view, _) = plan_paged_scene_with_masks(&sources, &inputs, camera, true).unwrap();
        // A grid of its own for every tile takes over 400 projections each.
        assert!(view.tiles.len() > 300, "{}", view.tiles.len());
        assert!(view.proj_points < 300_000, "{}", view.proj_points);
        let masks = view.clip_masks(camera, &sources[&SourceId(1)]).unwrap();
        // No strip lies inside the view, but most of the small tiles do.
        assert_eq!(masks.contains(&ClipMask::Full), tile == [5, 7]);
        let mut masked = vec![false; (size[0] * size[1]) as usize];
        for (mask, tile) in masks.iter().zip(&view.tiles) {
            let r = tile.tile.valid_rect;
            for v in 0..r.height() {
                let full = [0..r.width()];
                let spans = match mask {
                    ClipMask::Empty => &[][..],
                    ClipMask::Full => &full,
                    ClipMask::Rows(rows) => rows.row(v as usize),
                };
                for u in spans.iter().cloned().flatten() {
                    masked[((r.y0 + v) * size[0] + r.x0 + u) as usize] = true;
                }
            }
        }
        let [x0, y0, x1, y1] = camera.bounds;
        for (i, &masked) in masked.iter().enumerate() {
            let [u, v] = [i as u32 % size[0], i as u32 / size[0]];
            let [x, y] = canada_pixel([u, v].map(|c| f64::from(c) + 0.5), size);
            let clearance = [x - x0, x1 - x, y - y0, y1 - y];
            assert!(clearance.iter().all(|c| c.abs() > 1e-3));
            assert_eq!(masked, clearance.iter().all(|c| *c > 0.), "pixel {u}, {v}");
        }
    }
}

#[test]
fn no_tessellation_path_escapes_the_work_limit() {
    // Regular tiles, a polar ring and a chart across the antimeridian, all in view.
    for (epsg, extent, size, tile, res) in [
        (
            32633,
            [300_000., 4_000_000., 530_000., 4_230_000.],
            [3_000, 3_000],
            [15, 15],
            400.,
        ),
        (
            3413,
            [-3_850_000., -5_350_000., 3_750_000., 5_850_000.],
            [304, 448],
            [304, 448],
            1_200.,
        ),
        (
            3577,
            [-5e6, -9e6, 6e6, 1e6],
            [4_096, 3_724],
            [256, 256],
            19_568.,
        ),
    ] {
        let sources = BTreeMap::from([(SourceId(1), flat(epsg, extent, size, tile).into())]);
        let src = CrsModel::from_epsg(epsg.into()).unwrap();
        let (x, y) = src
            .transformer_to(&CrsModel::WEB_MERCATOR)
            .point((extent[0] + extent[2]) / 2., (extent[1] + extent[3]) / 2.)
            .ok()
            .unwrap();
        let inputs = [InputBinding::auto(SourceId(1), 0)];
        let camera = view_of([x, y.min(18e6)], res, [1440, 900]);
        let (view, mesh) = plan_paged_scene_with_masks(&sources, &inputs, camera, true).unwrap();
        assert!(mesh.unwrap().error <= 0.25);
        assert!(
            view.proj_points < 1_300_000,
            "EPSG:{epsg}: {}",
            view.proj_points
        );
    }
}

#[test]
fn a_world_wide_raster_draws_whatever_its_width_rounds_to() {
    // Half a texel off the antimeridian, like ERA5. At some widths, rounding puts one side
    // of the raster a whole turn away from the other.
    let extent = [-180.125, -90.125, 179.875, 90.125];
    for width in (1_325..1_345).chain(4_120..4_130) {
        let mut cog = flat(3857, extent, [width, width / 2], [512, 512]);
        cog.geo_keys.model_type = Some(2);
        cog.geo_keys.projected_cs_type = None;
        cog.geo_keys.geographic_type = Some(4326);
        let sources = BTreeMap::from([(SourceId(1), cog.into())]);
        let inputs = [InputBinding::auto(SourceId(1), 0)];
        for x in [0., 19_900_000.] {
            let camera = view_of([x, 5_000_000.], 40_000., [800, 600]);
            let (_, mesh) = plan_paged_scene_with_masks(&sources, &inputs, camera, false).unwrap();
            let mesh = mesh.unwrap();
            let level = &mesh.levels[usize::from(mesh.ref_level)];
            // The reference level samples itself.
            let shift = f64::from(level.anchor[0]) + f64::from(level.phase[0]);
            assert!(
                (shift - f64::from(mesh.rect.x0)).abs() < 1e-3,
                "{width}: {level:?}"
            );
            assert!((level.scale[0] - 1.).abs() < 1e-6, "{width}: {level:?}");
        }
    }
}

#[test]
fn deep_views_of_coarse_global_grids_draw_at_every_zoom() {
    // Longitude is linear, so that only f32 vertex placement limits the width of a face, and
    // latitude alone takes many more splits than any one edge needs bisections.
    let degrees = [-180., -90., 180., 90.];
    let era5 = [-180.125, -90.125, 179.875, 90.125];
    for (extent, size, tile, centre) in [
        (degrees, [3_600, 1_800], [512, 512], [1_124_326.857, 5_653_062.539]),
        (degrees, [3_600, 1_800], [3_600, 1], [1_124_326.857, 5_653_062.539]),
        (era5, [1_440, 721], [1_440, 721], [-3_681_852.756, 16_939_182.559]),
    ] {
        let mut cog = flat(3857, extent, size, tile);
        cog.geo_keys.model_type = Some(2);
        cog.geo_keys.projected_cs_type = None;
        cog.geo_keys.geographic_type = Some(4326);
        let sources = BTreeMap::from([(SourceId(1), cog.into())]);
        let inputs = [InputBinding::auto(SourceId(1), 0)];
        for zoom in 17..=22 {
            let res = 78_271.516964 / f64::from(1 << zoom);
            let camera = view_of(centre, res, [1440, 900]);
            let plan = plan_paged_scene_with_masks(&sources, &inputs, camera, false);
            let (_, mesh) = plan.unwrap_or_else(|e| panic!("{tile:?} at zoom {zoom}: {e}"));
            assert!(mesh.unwrap().error <= 0.25);
        }
    }
}

#[test]
fn masks_share_the_scene_mesh_where_no_tile_grid_fits() {
    // Views of a few metres in texels of 27 km and 48 km, whose tiles place vertices far away.
    for (epsg, extent, size, tile, centre, res, view) in [
        (
            3857,
            [-781_912.746, -2_601_667.283, 20_036_962.148, 18_738_850.566],
            [757, 1_034],
            [757, 1_034],
            [15_922_128.824, 3_086_331.077],
            0.024_94,
            [280, 106],
        ),
        (
            3395,
            [-16_320_233., -11_113_069., -695_885., 10_590_420.],
            [325, 360],
            [325, 41],
            [-8_992_527.853, -11_153_318.735],
            0.236,
            [366, 174],
        ),
    ] {
        let sources = BTreeMap::from([(SourceId(1), flat(epsg, extent, size, tile).into())]);
        let inputs = [InputBinding::auto(SourceId(1), 0)];
        let camera = view_of(centre, res, view);
        let (_, drawn) = plan_paged_scene_with_masks(&sources, &inputs, camera, false).unwrap();
        let plan = plan_paged_scene_with_masks(&sources, &inputs, camera, true);
        let (view, mesh) = plan.unwrap_or_else(|e| panic!("EPSG:{epsg}: {e}"));
        assert_eq!(mesh, drawn);
        assert!(!view.tiles.is_empty());
    }
}

#[test]
fn a_hard_scene_mesh_of_a_planned_view_ends() {
    // Australia and the south polar cap, whose mesh takes several steps.
    let extent = [-5_000_000., -9_000_000., 6_000_000., 1_000_000.];
    let sources = BTreeMap::from([(SourceId(1), flat(3577, extent, [4096; 2], [256; 2]).into())]);
    let inputs = [InputBinding::auto(SourceId(1), 0)];
    let camera = view_of([16_000_000., -10_000_000.], 19_568., [1440, 900]);
    let (view, paged) = plan_paged_scene_with_masks(&sources, &inputs, camera, true).unwrap();
    // A fit that never ends must fail the test instead of hanging it.
    let (done, planned) = std::sync::mpsc::channel();
    std::thread::spawn(move || done.send(plan_scene_mesh(&sources, &inputs, camera, &view)));
    let mesh = planned
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the fit ends");
    assert_eq!(mesh.unwrap(), paged);
}

#![cfg(feature = "contours")]
use rg_kernel::contour::*;

fn stream(n: usize, pixels: &[f32], op: VectorOp, strip: usize) -> Features {
    let mut rows = Rows::new(
        [0., 0., n as f64, n as f64].into(),
        n,
        n,
        op,
        Limits::default(),
    )
    .unwrap();
    for chunk in pixels.chunks(n * strip) {
        for row in chunk.chunks_exact(n) {
            rows.push(row).unwrap();
        }
    }
    rows.finish().unwrap()
}

#[test]
fn incremental_matches_whole_grid_across_nodata_saddles_and_seams() {
    for (n, kind) in [
        (2, 0),
        (3, 1),
        (4, 2),
        (9, 3),
        (17, 0),
        (33, 1),
        (35, 4),
        (37, 5),
    ] {
        let values = (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) as i32, (i / n) as i32);
                let d = (x - n as i32 / 2).pow(2) + (y - n as i32 / 2).pow(2);
                match kind {
                    0 => x as f32 * 10.,
                    1 => 100. * (-(d as f32) / 8.).exp(),
                    2 => ((x + y) % 2) as f32,
                    3 if d <= 1 => f32::NAN,
                    3 => x as f32,
                    4 => 2.,
                    _ if (x * 31 + y) % 23 == 0 => f32::NAN,
                    _ => ((x * y + x + y * 3) % 7 - 3) as f32,
                }
            })
            .collect::<Vec<_>>();
        let grid = ScalarGrid::from_bbox(
            [0., 0., n as f64, n as f64],
            n,
            n,
            &values,
            GridLayout::PixelCenters,
            None,
        )
        .unwrap();
        let z = vec![-2., 0., 0.5, 2., 2.001, 5., 8., 50., 95.];
        let lines = grid.contours(&z).unwrap();
        let bands = grid.isobands(&z).unwrap();
        let classes = grid.polygonize().unwrap();
        for h in [1, 2, 7, 16, 31] {
            let Features::Contours(actual) = stream(n, &values, VectorOp::Contours(z.clone()), h)
            else {
                unreachable!()
            };
            assert_eq!(actual, lines);
            let Features::Isobands(actual) = stream(n, &values, VectorOp::Isobands(z.clone()), h)
            else {
                unreachable!()
            };
            assert_eq!(actual, bands);
            let Features::Classes(actual) = stream(n, &values, VectorOp::Polygonize, h) else {
                unreachable!()
            };
            assert_eq!(actual, classes);
        }
        if kind == 2 {
            assert!(classes.iter().all(|c| c.polygons.len() == 8));
        }
        if kind == 4 {
            assert!(lines.is_empty());
        }
    }
}

#[test]
fn analytical_intersections_and_mvt_goldens() {
    let values = [0., 10., 0., 10.];
    let Features::Contours(lines) = stream(2, &values, VectorOp::Contours(vec![5.]), 1) else {
        unreachable!()
    };
    assert_eq!(lines[0].lines, vec![vec![[1., 0.5], [1., 1.5]]]);
    let Features::Isobands(bands) = stream(2, &values, VectorOp::Isobands(vec![2., 8.]), 1) else {
        unreachable!()
    };
    let rect = &bands[0].polygons[0].exterior;
    assert_eq!(rect.len(), 5);
    for x in [0.7, 1.3] {
        for y in [0.5, 1.5] {
            assert!(rect.contains(&[x, y]));
        }
    }
    let tile = [0.5, 0.5, 1.5, 1.5];
    let hex = |v: Vec<u8>| v.iter().map(|b| format!("{b:02x}")).collect::<String>();
    // These bytes are also decoded independently in analysis_abi.test.mjs.
    assert_eq!(
        hex(encode_contours_mvt("contours", tile, &lines, 4096, 0).unwrap()),
        "1a3678020a08636f6e746f75727312130801120200001802220909802080400a00ff3f1a056c6576656c2209190000000000001440288020"
    );
    assert_eq!(
        hex(encode_isobands_mvt("isobands", tile, &bands, 4096, 0).unwrap()),
        "1a5078020a0869736f62616e6473121b08011204000001011803220f09e60c001ab42600008040b326000f1a056c6f7765721a05757070657222091900000000000000402209190000000000002040288020"
    );
    let Features::Contours(peak) = stream(
        3,
        &[0., 0., 0., 0., 10., 0., 0., 0., 0.],
        VectorOp::Contours(vec![5.]),
        2,
    ) else {
        unreachable!()
    };
    let line = &peak[0].lines[0];
    assert_eq!(line.len(), 5);
    assert_eq!(line.first(), line.last());
    for p in [[1., 1.5], [2., 1.5], [1.5, 1.], [1.5, 2.]] {
        assert!(line.contains(&p))
    }
}

#[test]
fn edge_limit_is_global_across_rows() {
    let mut rows = Rows::new(
        [0., 0., 3., 20.].into(),
        3,
        20,
        VectorOp::Contours(vec![0.5]),
        Limits::vertices(50).with_max_edges(2),
    )
    .unwrap();
    rows.push(&[0., 1., 0.]).unwrap();
    rows.push(&[0., 1., 0.]).unwrap();
    assert!(matches!(
        rows.push(&[0., 1., 0.]),
        Err(IsolineError::LimitExceeded {
            resource: Resource::Edges,
            limit: 2
        })
    ));
}

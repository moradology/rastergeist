//! Replay the packed native manifest and the data shader at framebuffer pixel
//! centers. w is always 1, so the varying is affine across each triangle.
use super::*;

type Pair = [f32; 2];

fn cross(a: Pair, b: Pair) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

fn sub(a: Pair, b: Pair) -> Pair {
    [a[0] - b[0], a[1] - b[1]]
}

/// One axis of gl_native.js `relativePosition()`: the host splits the f64
/// camera-relative tile origin into hi/lo uniforms, then the vertex shader runs
/// a guarded Knuth TwoSum on the high words and adds both residuals. Rust f32
/// arithmetic rounds every operation, as the shader's XOR guard enforces.
pub(super) fn df64_relative(origin: f64, off_hi: f32, off_lo: f32) -> f32 {
    let hi = origin as f32;
    let lo = (origin - f64::from(hi)) as f32;
    let sum = hi + off_hi;
    let b = sum - hi;
    let a = sum - b;
    let error = (hi - a) + (off_hi - b);
    sum + (error + (lo + off_lo))
}

/// Replay nearest owning texels of every fragment, in manifest painter order.
pub(crate) fn fragments<'a>(
    meshes: impl Iterator<Item = &'a rg_plan::TileMesh>,
    camera: Camera3857,
    mut visit: impl FnMut(usize, [i32; 2], [i32; 2], Pair, [i32; 2], usize),
) {
    let [x0, y0, x1, y1] = camera.bounds;
    let center = [(x0 + x1) * 0.5, (y0 + y1) * 0.5];
    let scale = [(2. / (x1 - x0)) as f32, (2. / (y1 - y0)) as f32];
    let extent = [camera.width as f32, camera.height as f32];
    for (tile, m) in meshes.enumerate() {
        let size = [
            m.tile.valid_rect.width() as i32,
            m.tile.valid_rect.height() as i32,
        ];
        let coords = [m.tile.tx as i32, m.tile.ty as i32];
        let vertex = |index: u16| {
            let v = m.vertices[index as usize];
            let screen = std::array::from_fn(|axis| {
                let relative = df64_relative(
                    m.origin[axis] - center[axis],
                    v.off_hi[axis],
                    v.off_lo[axis],
                );
                let clip = relative * scale[axis];
                (1. + if axis == 0 { clip } else { -clip }) * 0.5 * extent[axis]
            });
            (screen, v.px)
        };
        for triangle in m.indices.as_chunks::<3>().0 {
            let [(a, uv), (b, uv_b), (c, uv_c)] = triangle.map(vertex);
            let (ab, ac) = (sub(b, a), sub(c, a));
            let det = cross(ab, ac);
            if det == 0. {
                continue;
            }
            let range = |axis: usize| {
                let lo = a[axis].min(b[axis]).min(c[axis]).floor().max(0.) as usize;
                let hi = a[axis].max(b[axis]).max(c[axis]).ceil().min(extent[axis]) as usize;
                lo..hi
            };
            for y in range(1) {
                for x in range(0) {
                    let ap = sub([x as f32 + 0.5, y as f32 + 0.5], a);
                    let (s, t) = (cross(ap, ac) / det, cross(ab, ap) / det);
                    if s < 0. || t < 0. || s + t > 1. {
                        continue;
                    }
                    let px: Pair = std::array::from_fn(|i| {
                        uv[i] + s * (uv_b[i] - uv[i]) + t * (uv_c[i] - uv[i])
                    });
                    let own = std::array::from_fn(|i| (px[i].floor() as i32).clamp(0, size[i] - 1));
                    visit(tile, coords, size, px, own, y * camera.width as usize + x);
                }
            }
        }
    }
}

pub(super) fn compare(
    meshes: &[rg_plan::TileMesh],
    camera: Camera3857,
    tile_size: u32,
    texture: &[f32],
    raster_width: usize,
    nodata: f32,
    mode: ResampleMode,
    reference: &[u8],
) {
    let mut frame = vec![[0., 0.]; reference.len() / 4];
    let (mut masked, mut partial, mut gutter) = (0, 0, 0);
    fragments(
        meshes.iter(),
        camera,
        |_, coords, size, px, own, dest_idx| {
            let origin = coords.map(|v| v * tile_size as i32);
            let fetch = |p: [i32; 2]| {
                // NativeRenderer fills the one-texel gutter from complete adjacent tiles.
                let (x, y) = (origin[0] + p[0], origin[1] + p[1]);
                if !(0..raster_width as i32).contains(&x)
                    || !(0..(texture.len() / raster_width) as i32).contains(&y)
                {
                    return None;
                }
                let value = texture[y as usize * raster_width + x as usize];
                (value != nodata).then_some(value)
            };
            let dest = &mut frame[dest_idx];
            let Some(mut value) = fetch(own) else {
                *dest = [0., 0.];
                masked += 1;
                return;
            };
            if mode == ResampleMode::Bilinear {
                let q: Pair = std::array::from_fn(|i| px[i].clamp(0., size[i] as f32) - 0.5);
                let [ix, iy] = q.map(|z| z.floor() as i32);
                let [fx, fy] = q.map(|z| z - z.floor());
                let (mut sum, mut weight) = (0., 0.);
                for (at, w) in [
                    ([ix, iy], (1. - fx) * (1. - fy)),
                    ([ix + 1, iy], fx * (1. - fy)),
                    ([ix, iy + 1], (1. - fx) * fy),
                    ([ix + 1, iy + 1], fx * fy),
                ] {
                    if let Some(tap) = fetch(at) {
                        sum += tap * w;
                        weight += w;
                        if (0..2).any(|i| !(0..size[i]).contains(&at[i])) {
                            gutter += 1;
                        }
                    } else if w > 0. {
                        partial += 1;
                    }
                }
                value = sum / weight;
            }
            *dest = [value, 1.];
        },
    );
    assert!(masked > 0, "no fragments exercised invalid owning texels");
    if mode == ResampleMode::Bilinear {
        assert!(gutter > 0 && partial > 0);
    }
    let tolerance = if mode == ResampleMode::Nearest {
        0.
    } else {
        0.002
    };
    let mut worst = 0f32;
    for (i, (&[value, mask], pixel)) in frame.iter().zip(reference.chunks_exact(4)).enumerate() {
        let (expected, expected_mask) = texel(pixel);
        worst = worst.max((value - expected).abs());
        assert_eq!(mask, expected_mask, "{mode:?} mask at {i}");
        assert!(
            (value - expected).abs() <= tolerance,
            "{mode:?} pixel {i}: native {value}, screen {expected}"
        );
    }
    eprintln!(
        "{mode:?}: {} pixels, {masked} invalid owning fragments, max value error {worst}",
        frame.len()
    );
}

use super::*;
use std::cell::Cell;

/// Casting just below an integer can round onto the next texel, even after
/// subtracting a small window origin. Preserve the owning texel at that tie.
fn local_coord(value: f64, origin: u32) -> f32 {
    let local = value - f64::from(origin);
    let rounded = local as f32;
    if f64::from(rounded).floor() > local.floor() {
        rounded.next_down()
    } else {
        rounded
    }
}

impl ReprojPlanMeta {
    pub fn tile_shape(&self, slot: usize) -> (u32, u32) {
        self.src_grids[slot].tile_shape()
    }

    /// Compute source-window-local coordinates and the half-open rectangle of owning
    /// texels. Planning and execution use the same projection and footprint test.
    pub fn fill_patch(
        &self,
        slot: usize,
        rect: Rect,
        origin: [u32; 2],
        u: &mut [f32],
        v: &mut [f32],
    ) -> (Rect, u64) {
        let grid = &self.src_grids[slot];
        let src = &self.src_crs_models[slot];
        let (w, h) = (rect.width() as usize, rect.height() as usize);
        let points = Cell::new(0);
        let exact = |i: usize, j: usize| {
            points.set(points.get() + 1);
            let (x, y) = self.dst_pixel_to_crs.forward(
                f64::from(rect.x0) + i as f64 + 0.5,
                f64::from(rect.y0) + j as f64 + 0.5,
            );
            self.dst_crs
                .transform_point(src, x, y)
                .map_or((f64::NAN, f64::NAN), |(x, y)| {
                    grid.unproject_in_crs(src, x, y)
                })
        };
        // Affine transforms are cheap to evaluate directly. For curved transforms
        // retain adaptive interpolation where its 0.05-texel precision is representable.
        let adaptive = src != &self.dst_crs && grid.width.max(grid.height) < (1 << 19);
        if adaptive {
            u.fill(f32::NAN);
            v.fill(f32::NAN);
            let cfg = AdaptiveGridConfig {
                grid_w: w,
                grid_h: h,
                halo: 0,
                out_w: w,
                out_h: h,
                src_w: grid.width as f32,
                src_h: grid.height as f32,
                check_subcell: false,
                jump_guard: true,
            };
            fill_adaptive_grid(
                &cfg,
                |i, j| {
                    let (x, y) = exact(i, j);
                    (x as f32, y as f32)
                },
                |_, _, _, _| false,
                u,
                v,
            );
        }
        let mut bounds = Rect::new(grid.width, grid.height, 0, 0);
        for j in 0..h {
            for i in 0..w {
                let k = j * w + i;
                // Interpolation can cross any texel boundary. Resolve ownership
                // before rounding to source-window-local f32 coordinates.
                let near_edge = |p: f32| (p - p.round()).abs() <= 0.1;
                let (x, y) = if !adaptive || near_edge(u[k]) || near_edge(v[k]) {
                    exact(i, j)
                } else {
                    (f64::from(u[k]), f64::from(v[k]))
                };
                if (0.0..f64::from(grid.width)).contains(&x)
                    && (0.0..f64::from(grid.height)).contains(&y)
                {
                    let (col, row) = (x as u32, y as u32);
                    bounds.x0 = bounds.x0.min(col);
                    bounds.y0 = bounds.y0.min(row);
                    bounds.x1 = bounds.x1.max(col + 1);
                    bounds.y1 = bounds.y1.max(row + 1);
                    u[k] = local_coord(x, origin[0]);
                    v[k] = local_coord(y, origin[1]);
                } else {
                    u[k] = f32::NAN;
                    v[k] = f32::NAN;
                }
            }
        }
        (bounds, points.get())
    }
}

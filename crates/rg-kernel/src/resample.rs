/// Resampling kernel for reprojected / misaligned source windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResampleMode {
    Nearest,
    Bilinear,
}

/// Contiguous decoded f32 + validity window covering `[src_x0..src_x0+w) × [src_y0..src_y0+h)`.
/// Used for reprojection, resampling, and stencil halos so inner loops never branch on tile edges.
pub struct SourceWindow {
    pub src_x0: i32,
    pub src_y0: i32,
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
    pub valid: Vec<u8>,
}

impl SourceWindow {
    pub fn new(src_x0: i32, src_y0: i32, width: usize, height: usize) -> Self {
        let len = width * height;
        Self {
            src_x0,
            src_y0,
            width,
            height,
            values: vec![0.0; len],
            valid: vec![0; len],
        }
    }

    /// Resample one row of `len` output pixels at source coordinates `(u_row, v_row)`
    /// into a contiguous f32+mask row buffer.
    pub fn resample_row(
        &self,
        mode: ResampleMode,
        u_row: &[f32],
        v_row: &[f32],
        out_f: &mut [f32],
        out_m: &mut [u8],
    ) {
        self.resample_with_alpha(mode, u_row, v_row, out_f, out_m, None)
    }

    /// Filter straight colors in associated space, then return straight values
    /// for calibration and expressions. Coverage is separate from validity: an
    /// invalid result keeps the opacity of the texel that owns it, and a position
    /// outside the window is opaque.
    pub fn resample_with_alpha(
        &self,
        mode: ResampleMode,
        u_row: &[f32],
        v_row: &[f32],
        out_f: &mut [f32],
        out_m: &mut [u8],
        mut alpha: Option<(&[f32], &mut [f32])>,
    ) {
        if let Some((_, dst)) = &mut alpha {
            dst.fill(1.);
        }
        let w = self.width as i32;
        let h = self.height as i32;
        let x0 = self.src_x0 as f32;
        let y0 = self.src_y0 as f32;

        match mode {
            ResampleMode::Nearest => {
                for i in 0..u_row.len() {
                    let u = u_row[i];
                    let v = v_row[i];
                    if !u.is_finite() || !v.is_finite() {
                        out_f[i] = 0.0;
                        out_m[i] = 0x00;
                        continue;
                    }
                    let lx = (u - x0).floor() as i32;
                    let ly = (v - y0).floor() as i32;
                    if lx < 0 || ly < 0 || lx >= w || ly >= h {
                        out_f[i] = 0.0;
                        out_m[i] = 0x00;
                        continue;
                    }
                    let idx = (ly as usize) * self.width + (lx as usize);
                    if let Some((src, dst)) = &mut alpha {
                        dst[i] = src[idx];
                    }
                    if self.valid[idx] != 0 {
                        out_f[i] = self.values[idx];
                        out_m[i] = 0xFF;
                    } else {
                        out_f[i] = 0.0;
                        out_m[i] = 0x00;
                    }
                }
            }
            ResampleMode::Bilinear => {
                for i in 0..u_row.len() {
                    let x = u_row[i] - x0;
                    let y = v_row[i] - y0;
                    // The mesh owns this fragment only inside its half-open pixel-edge
                    // footprint, and the owning texel owns the validity mask (matching
                    // the native WebGL2 shader). On an exact shared edge either equally
                    // near texel can supply the required half weight.
                    if !(0.0..self.width as f32).contains(&x)
                        || !(0.0..self.height as f32).contains(&y)
                    {
                        out_f[i] = 0.0;
                        out_m[i] = 0;
                        continue;
                    }
                    let own = (y as usize) * self.width + (x as usize);
                    if let Some((src, dst)) = &mut alpha {
                        dst[i] = src[own];
                    }
                    if (self.valid[own] == 0 || !self.values[own].is_finite())
                        && x.fract() != 0.0
                        && y.fract() != 0.0
                    {
                        out_f[i] = 0.0;
                        out_m[i] = 0;
                        continue;
                    }
                    // Extend edge texels to the boundary. Outside the raster
                    // there is no missing measurement to count against validity.
                    let fx = (x - 0.5).clamp(0., (w - 1) as f32);
                    let fy = (y - 0.5).clamp(0., (h - 1) as f32);
                    let ix = fx.floor() as i32;
                    let iy = fy.floor() as i32;
                    let dx = fx - (ix as f32);
                    let dy = fy - (iy as f32);

                    // Interior fast path: four in-bounds, valid, finite taps. The general
                    // loop below skips zero-weight taps, but adding `v * 0.` to a sum that
                    // starts at +0 never changes a bit, so the same sums in the same order
                    // are exact. Alpha keeps the general path.
                    if alpha.is_none() && ix + 1 < w && iy + 1 < h {
                        let i00 = (iy as usize) * self.width + (ix as usize);
                        let i01 = i00 + self.width;
                        let taps = [i00, i00 + 1, i01, i01 + 1];
                        if taps
                            .iter()
                            .all(|&t| self.valid[t] != 0 && self.values[t].is_finite())
                        {
                            let wts = [
                                (1.0 - dx) * (1.0 - dy),
                                dx * (1.0 - dy),
                                (1.0 - dx) * dy,
                                dx * dy,
                            ];
                            let mut wsum = 0.0f32;
                            let mut vsum = 0.0f32;
                            for (&t, wt) in taps.iter().zip(wts) {
                                vsum += self.values[t] * wt;
                                wsum += wt;
                            }
                            if wsum >= 0.5 {
                                out_f[i] = vsum / wsum;
                                out_m[i] = 0xFF;
                            } else {
                                out_f[i] = 0.0;
                                out_m[i] = 0x00;
                            }
                            continue;
                        }
                    }

                    let mut wsum = 0.0f32;
                    let mut vsum = 0.0f32;
                    let mut coverage = 0.0f32;
                    let coords = [
                        (ix, iy, (1.0 - dx) * (1.0 - dy)),
                        (ix + 1, iy, dx * (1.0 - dy)),
                        (ix, iy + 1, (1.0 - dx) * dy),
                        (ix + 1, iy + 1, dx * dy),
                    ];
                    for (cx, cy, wt) in coords {
                        if wt > 0.0 && cx >= 0 && cy >= 0 && cx < w && cy < h {
                            let idx = (cy as usize) * self.width + (cx as usize);
                            if self.valid[idx] != 0 && self.values[idx].is_finite() {
                                let weight = if let Some((src, _)) = &alpha {
                                    let aw = wt * src[idx];
                                    coverage += aw;
                                    aw
                                } else {
                                    wt
                                };
                                vsum += self.values[idx] * weight;
                                // Transparent measurements still occupy their geometric weight.
                                wsum += wt;
                            }
                        }
                    }
                    if wsum >= 0.5 && (alpha.is_none() || coverage > 0.) {
                        out_f[i] = if let Some((_, dst)) = &mut alpha {
                            dst[i] = coverage / wsum;
                            vsum / coverage
                        } else {
                            vsum / wsum
                        };
                        out_m[i] = 0xFF;
                    } else {
                        out_f[i] = 0.0;
                        out_m[i] = 0x00;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bilinear_masks_invalid_owning_texel_matching_gpu_shader() {
        let mut win = SourceWindow::new(0, 0, 2, 2);
        for (value, mask) in [(90., 0), (f32::NAN, 255)] {
            win.values.copy_from_slice(&[value, 10., 10., 10.]);
            win.valid.copy_from_slice(&[mask, 255, 255, 255]);
            let mut f = [0.];
            let mut m = [0];
            win.resample_row(ResampleMode::Bilinear, &[0.9], &[0.9], &mut f, &mut m);
            assert_eq!(m, [0]);
            assert_eq!(f, [0.]);
        }
    }

    #[test]
    fn bilinear_requires_half_finite_valid_weight() {
        let mut win = SourceWindow::new(0, 0, 2, 1);
        for (neighbor, mask) in [(90., 0), (f32::NAN, 255), (f32::INFINITY, 255)] {
            win.values.copy_from_slice(&[10., neighbor]);
            win.valid.copy_from_slice(&[255, mask]);
            let mut f = [0.; 3];
            let mut m = [0; 3];
            win.resample_row(
                ResampleMode::Bilinear,
                &[0.75, 1., 1.25],
                &[0.5; 3],
                &mut f,
                &mut m,
            );
            assert_eq!(f, [10., 10., 0.]);
            assert_eq!(m, [255, 255, 0]);
        }
    }

    /// The general four-tap loop as it was before the interior fast path.
    fn reference_bilinear(win: &SourceWindow, x: f32, y: f32) -> (f32, u8) {
        let (w, h) = (win.width as i32, win.height as i32);
        if !(0.0..win.width as f32).contains(&x) || !(0.0..win.height as f32).contains(&y) {
            return (0.0, 0);
        }
        let own = (y as usize) * win.width + (x as usize);
        if (win.valid[own] == 0 || !win.values[own].is_finite())
            && x.fract() != 0.0
            && y.fract() != 0.0
        {
            return (0.0, 0);
        }
        let fx = (x - 0.5).clamp(0., (w - 1) as f32);
        let fy = (y - 0.5).clamp(0., (h - 1) as f32);
        let (ix, iy) = (fx.floor() as i32, fy.floor() as i32);
        let (dx, dy) = (fx - ix as f32, fy - iy as f32);
        let (mut wsum, mut vsum) = (0.0f32, 0.0f32);
        for (cx, cy, wt) in [
            (ix, iy, (1.0 - dx) * (1.0 - dy)),
            (ix + 1, iy, dx * (1.0 - dy)),
            (ix, iy + 1, (1.0 - dx) * dy),
            (ix + 1, iy + 1, dx * dy),
        ] {
            if wt > 0.0 && cx >= 0 && cy >= 0 && cx < w && cy < h {
                let idx = (cy as usize) * win.width + (cx as usize);
                if win.valid[idx] != 0 && win.values[idx].is_finite() {
                    vsum += win.values[idx] * wt;
                    wsum += wt;
                }
            }
        }
        if wsum >= 0.5 {
            (vsum / wsum, 0xFF)
        } else {
            (0.0, 0)
        }
    }

    #[test]
    fn bilinear_interior_fast_path_is_bit_exact() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for (width, height) in [(1, 1), (2, 1), (1, 3), (2, 2), (5, 4), (17, 9)] {
            let mut win = SourceWindow::new(3, -2, width, height);
            for _ in 0..64 {
                for i in 0..width * height {
                    let r = next();
                    win.values[i] = match r % 11 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => -0.0,
                        3 => 0.0,
                        4 => f32::MAX,
                        5 => -f32::MAX,
                        _ => ((r >> 8) as u32 as f32 / u32::MAX as f32 - 0.5) * 1e4,
                    };
                    win.valid[i] = if r % 7 == 0 { 0 } else { 255 };
                }
                let mut us = Vec::new();
                let mut vs = Vec::new();
                for _ in 0..256 {
                    let pick = |r: u64, n: usize| {
                        let base = (r >> 8) as u32 as f32 / u32::MAX as f32 * (n as f32 + 1.) - 0.5;
                        match r % 6 {
                            0 => base.round(),
                            1 => base.floor() + 0.5,
                            2 => base.round().next_up(),
                            3 => base.round().next_down(),
                            _ => base,
                        }
                    };
                    us.push(3. + pick(next(), width));
                    vs.push(-2. + pick(next(), height));
                }
                us.push(f32::NAN);
                vs.push(0.5);
                let mut f = vec![0.; us.len()];
                let mut m = vec![0; us.len()];
                win.resample_row(ResampleMode::Bilinear, &us, &vs, &mut f, &mut m);
                for i in 0..us.len() {
                    let (rf, rm) = reference_bilinear(&win, us[i] - 3., vs[i] + 2.);
                    assert_eq!(
                        (f[i].to_bits(), m[i]),
                        (rf.to_bits(), rm),
                        "{width}x{height} at ({}, {})",
                        us[i],
                        vs[i]
                    );
                }
            }
        }
    }
}

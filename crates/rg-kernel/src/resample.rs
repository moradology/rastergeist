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
                    // footprint. Its own texel also owns the validity mask.
                    if !(0.0..self.width as f32).contains(&x)
                        || !(0.0..self.height as f32).contains(&y)
                        || self.valid[y as usize * self.width + x as usize] == 0
                    {
                        out_f[i] = 0.0;
                        out_m[i] = 0;
                        continue;
                    }
                    let fx = x - 0.5;
                    let fy = y - 0.5;
                    let ix = fx.floor() as i32;
                    let iy = fy.floor() as i32;
                    let dx = fx - (ix as f32);
                    let dy = fy - (iy as f32);

                    let mut wsum = 0.0f32;
                    let mut vsum = 0.0f32;
                    let coords = [
                        (ix, iy, (1.0 - dx) * (1.0 - dy)),
                        (ix + 1, iy, dx * (1.0 - dy)),
                        (ix, iy + 1, (1.0 - dx) * dy),
                        (ix + 1, iy + 1, dx * dy),
                    ];
                    for (cx, cy, wt) in coords {
                        if wt > 0.0 && cx >= 0 && cy >= 0 && cx < w && cy < h {
                            let idx = (cy as usize) * self.width + (cx as usize);
                            if self.valid[idx] != 0 {
                                vsum += self.values[idx] * wt;
                                wsum += wt;
                            }
                        }
                    }
                    if wsum > 0.0 {
                        out_f[i] = vsum / wsum;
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

/// 256-entry RGBA8 color ramp / discrete palette LUT (1 KiB — stays hot in L1d).
#[derive(Debug, Clone, Copy)]
pub struct ColorRamp {
    pub min: f32,
    pub max: f32,
    pub discrete: bool,
    pub lut: [[u8; 4]; 256],
}

/// Clamp and truncate a continuous ramp coordinate, as used by the display packer.
#[inline]
pub fn lut_index(v: f32, min: f32, inv_span: f32) -> usize {
    ((v - min) * inv_span).clamp(0.0, 255.0) as usize
}

/// Map a categorical class value to an exact integer palette index `0..=255`.
/// Non-finite or out-of-range values return `None` (never clamped to valid classes).
#[inline]
pub fn discrete_index(v: f32) -> Option<usize> {
    if !v.is_finite() {
        return None;
    }
    let r = (v + 0.5).floor();
    if (0.0..=255.0).contains(&r) {
        Some(r as usize)
    } else {
        None
    }
}

impl ColorRamp {
    pub fn fill_lut(&self, out: &mut [u8; 1024]) {
        out.copy_from_slice(self.lut.as_flattened());
    }

    pub fn grayscale(min: f32, max: f32) -> Self {
        let mut lut = [[0u8; 4]; 256];
        for (i, entry) in lut.iter_mut().enumerate() {
            let v = i as u8;
            *entry = [v, v, v, 255];
        }
        Self {
            min,
            max,
            discrete: false,
            lut,
        }
    }

    /// Classic red-yellow-green NDVI ramp over `[min, max]`.
    pub fn ndvi(min: f32, max: f32) -> Self {
        let mut lut = [[0u8; 4]; 256];
        for (i, entry) in lut.iter_mut().enumerate() {
            let t = i as f32 / 255.0;
            let (r, g, b) = if t < 0.5 {
                let u = t * 2.0;
                (215.0 + u * 40.0, 48.0 + u * 207.0, 39.0 + u * 152.0)
            } else {
                let u = (t - 0.5) * 2.0;
                (255.0 - u * 229.0, 255.0 - u * 103.0, 191.0 - u * 111.0)
            };
            *entry = [r as u8, g as u8, b as u8, 255];
        }
        Self {
            min,
            max,
            discrete: false,
            lut,
        }
    }

    /// Perceptually uniform Viridis colormap over `[min, max]`.
    pub fn viridis(min: f32, max: f32) -> Self {
        const STOPS: [[f32; 3]; 5] = [
            [68.0, 1.0, 84.0],
            [59.0, 82.0, 139.0],
            [33.0, 145.0, 140.0],
            [94.0, 201.0, 98.0],
            [253.0, 231.0, 37.0],
        ];
        Self::from_stops(min, max, &STOPS)
    }

    /// High-contrast Magma colormap over `[min, max]`.
    pub fn magma(min: f32, max: f32) -> Self {
        const STOPS: [[f32; 3]; 5] = [
            [0.0, 0.0, 4.0],
            [81.0, 18.0, 124.0],
            [183.0, 55.0, 121.0],
            [251.0, 136.0, 97.0],
            [252.0, 253.0, 191.0],
        ];
        Self::from_stops(min, max, &STOPS)
    }

    /// Build a discrete categorical palette from `(class_id, [r, g, b, a])` pairs.
    /// Unmapped class IDs remain transparent `[0, 0, 0, 0]`.
    pub fn palette(entries: &[(u8, [u8; 4])]) -> Self {
        let mut lut = [[0u8; 4]; 256];
        for &(id, rgba) in entries {
            lut[id as usize] = rgba;
        }
        Self {
            min: 0.0,
            max: 255.0,
            discrete: true,
            lut,
        }
    }

    /// Official USGS NLCD Land Cover discrete palette (all 20 CONUS + Alaska classes).
    pub fn nlcd() -> Self {
        Self::palette(&[
            (11, [70, 107, 159, 255]),  // Open Water
            (12, [209, 222, 248, 255]), // Perennial Ice/Snow
            (21, [222, 197, 197, 255]), // Developed, Open Space
            (22, [217, 146, 130, 255]), // Developed, Low Intensity
            (23, [235, 0, 0, 255]),     // Developed, Medium Intensity
            (24, [171, 0, 0, 255]),     // Developed, High Intensity
            (31, [179, 172, 159, 255]), // Barren Land
            (41, [104, 171, 95, 255]),  // Deciduous Forest
            (42, [28, 95, 44, 255]),    // Evergreen Forest
            (43, [181, 197, 143, 255]), // Mixed Forest
            (51, [175, 150, 60, 255]),  // Dwarf Scrub (Alaska)
            (52, [204, 184, 121, 255]), // Shrub/Scrub
            (71, [223, 223, 194, 255]), // Grassland/Herbaceous
            (72, [209, 209, 130, 255]), // Sedge/Herbaceous (Alaska)
            (73, [163, 204, 81, 255]),  // Lichens (Alaska)
            (74, [130, 186, 158, 255]), // Moss (Alaska)
            (81, [220, 217, 57, 255]),  // Pasture/Hay
            (82, [171, 108, 40, 255]),  // Cultivated Crops
            (90, [184, 217, 235, 255]), // Woody Wetlands
            (95, [108, 159, 184, 255]), // Emergent Herbaceous Wetlands
        ])
    }

    /// Official ESA WorldCover discrete palette (11 classes).
    pub fn worldcover() -> Self {
        Self::palette(&[
            (10, [0, 100, 0, 255]),      // Tree cover
            (20, [255, 187, 34, 255]),   // Shrubland
            (30, [255, 255, 76, 255]),   // Grassland
            (40, [240, 150, 255, 255]),  // Cropland
            (50, [250, 0, 0, 255]),      // Built-up
            (60, [180, 180, 180, 255]),  // Bare / sparse vegetation
            (70, [240, 240, 240, 255]),  // Snow and ice
            (80, [0, 100, 200, 255]),    // Permanent water bodies
            (90, [0, 150, 160, 255]),    // Herbaceous wetland
            (95, [0, 207, 117, 255]),    // Mangroves
            (100, [250, 230, 160, 255]), // Moss and lichen
        ])
    }

    fn from_stops(min: f32, max: f32, stops: &[[f32; 3]]) -> Self {
        let mut lut = [[0u8; 4]; 256];
        let segs = (stops.len() - 1) as f32;
        for (i, entry) in lut.iter_mut().enumerate() {
            let t = (i as f32 / 255.0) * segs;
            let idx = (t.floor() as usize).min(stops.len() - 2);
            let u = t - idx as f32;
            let a = stops[idx];
            let b = stops[idx + 1];
            *entry = [
                (a[0] + (b[0] - a[0]) * u) as u8,
                (a[1] + (b[1] - a[1]) * u) as u8,
                (a[2] + (b[2] - a[2]) * u) as u8,
                255,
            ];
        }
        Self {
            min,
            max,
            discrete: false,
            lut,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Frame;
    use rg_core::{LANES, Summary};

    #[test]
    fn discrete_palette_exact_lookup_no_clamping_or_blending() {
        let nlcd = ColorRamp::nlcd();
        assert!(nlcd.discrete);
        assert_eq!(nlcd.lut[11], [70, 107, 159, 255]); // Open Water
        assert_eq!(nlcd.lut[42], [28, 95, 44, 255]); // Evergreen Forest
        assert_eq!(nlcd.lut[51], [175, 150, 60, 255]); // Alaska Dwarf Scrub
        assert_eq!(nlcd.lut[74], [130, 186, 158, 255]); // Alaska Moss
        assert_eq!(nlcd.lut[13], [0, 0, 0, 0]); // Unmapped class stays transparent

        // Also test opaque, distinct endpoint classes (0 and 255) so clamping -1 -> 0 or 256 -> 255 fails loudly!
        let endpoints = ColorRamp::palette(&[
            (0, [1, 2, 3, 255]),
            (11, [70, 107, 159, 255]),
            (255, [250, 240, 230, 255]),
        ]);
        let mut ep_frame = Frame::new();
        let ep_vals = [0.0f32, -0.49, -0.51, -1.0, 255.0, 255.49, 255.5, 256.0];
        ep_frame.f[0].0[..ep_vals.len()].copy_from_slice(&ep_vals);
        ep_frame.s[0] = Summary::AllValid;
        let mut ep_out = vec![0xAAu8; ep_vals.len() * 4];
        ep_frame.pack_rgba8(0, ep_vals.len(), &endpoints, &mut ep_out);
        assert_eq!(&ep_out[0..4], &[1, 2, 3, 255]);       // 0.0 -> class 0
        assert_eq!(&ep_out[4..8], &[1, 2, 3, 255]);       // -0.49 -> rounds to 0
        assert_eq!(&ep_out[8..12], &[0, 0, 0, 0]);        // -0.51 -> -1 -> invalid (NOT clamped to 0!)
        assert_eq!(&ep_out[12..16], &[0, 0, 0, 0]);       // -1.0 -> invalid
        assert_eq!(&ep_out[16..20], &[250, 240, 230, 255]); // 255.0 -> class 255
        assert_eq!(&ep_out[20..24], &[250, 240, 230, 255]); // 255.49 -> rounds to 255
        assert_eq!(&ep_out[24..28], &[0, 0, 0, 0]);       // 255.5 -> 256 -> invalid (NOT clamped to 255!)
        assert_eq!(&ep_out[28..32], &[0, 0, 0, 0]);       // 256.0 -> invalid

        let wc = ColorRamp::worldcover();
        assert!(wc.discrete);
        assert_eq!(wc.lut[10], [0, 100, 0, 255]);
        assert_eq!(wc.lut[80], [0, 100, 200, 255]);
        assert_eq!(wc.lut[15], [0, 0, 0, 0]);

        let mut frame = Frame::new();
        let vals = [
            11.0f32,     // Open Water
            42.0,        // Evergreen Forest
            13.0,        // Unmapped -> [0,0,0,0]
            -1.0,        // Negative -> must NOT clamp to 0
            256.0,       // >255 -> must NOT clamp to 255
            f32::NAN,    // NaN -> [0,0,0,0]
            f32::INFINITY,
            10.6,        // rounds to 11
            -0.4,        // rounds to 0 (unmapped)
            -0.6,        // rounds to -1 -> out of range
        ];
        frame.f[0].0[..vals.len()].copy_from_slice(&vals);
        frame.s[0] = Summary::AllValid;

        let mut out = vec![0xAAu8; vals.len() * 4];
        frame.pack_rgba8(0, vals.len(), &nlcd, &mut out);

        assert_eq!(&out[0..4], &[70, 107, 159, 255]);
        assert_eq!(&out[4..8], &[28, 95, 44, 255]);
        assert_eq!(&out[8..12], &[0, 0, 0, 0]);
        assert_eq!(&out[12..16], &[0, 0, 0, 0]);
        assert_eq!(&out[16..20], &[0, 0, 0, 0]);
        assert_eq!(&out[20..24], &[0, 0, 0, 0]);
        assert_eq!(&out[24..28], &[0, 0, 0, 0]);
        assert_eq!(&out[28..32], &[70, 107, 159, 255]);
        assert_eq!(&out[32..36], &[0, 0, 0, 0]);
        assert_eq!(&out[36..40], &[0, 0, 0, 0]);
    }

    #[test]
    fn exported_lut_and_index_match_display_bytes() {
        let mut frame = Frame::new();
        let mut values: Vec<_> = (-512..=1536).map(|i| i as f32 / 4.).collect();
        values.extend([
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::MIN,
            f32::MAX,
            -1.,
            254.,
        ]);
        for ramp in [
            ColorRamp::grayscale(-1., 254.),
            ColorRamp::ndvi(-1., 254.),
            ColorRamp::viridis(-1., 254.),
            ColorRamp::magma(-1., 254.),
        ] {
            let mut lut = [0; 1024];
            ramp.fill_lut(&mut lut);
            for chunk in values.chunks(LANES) {
                let mut packed = [0; LANES * 4];
                frame.f[0].0[..chunk.len()].copy_from_slice(chunk);
                frame.pack_rgba8(0, chunk.len(), &ramp, &mut packed);
                for (i, &v) in chunk.iter().enumerate() {
                    let idx = lut_index(v, ramp.min, 255. / (ramp.max - ramp.min));
                    assert_eq!(idx, ((v + 1.) as usize).min(255));
                    let expected = if v.is_nan() {
                        &[0; 4]
                    } else {
                        &lut[idx * 4..idx * 4 + 4]
                    };
                    assert_eq!(&packed[i * 4..i * 4 + 4], expected);
                }
            }
        }
    }
}

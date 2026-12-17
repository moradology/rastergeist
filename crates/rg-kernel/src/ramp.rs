use cmaps::{ColormapError, ColormapLut, ColormapName};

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

    /// Build a continuous ramp over `[min, max]` from any [`ColormapLut`].
    pub fn from_lut(min: f32, max: f32, lut: &ColormapLut) -> Self {
        Self {
            min,
            max,
            discrete: false,
            lut: lut.rgba_u32().map(u32::to_le_bytes),
        }
    }

    /// Build a continuous ramp over `[min, max]` from a built-in [`ColormapName`].
    pub fn from_cmaps(min: f32, max: f32, name: ColormapName) -> Self {
        Self::from_lut(min, max, name.lut())
    }

    /// Parse any built-in `cmaps` colormap name (case-insensitive, including `_r` reversed
    /// variants and aliases such as `grey` and `ndvi`) into a continuous ramp over `[min, max]`.
    pub fn from_name(name: &str, min: f32, max: f32) -> Result<Self, ColormapError> {
        Ok(Self::from_cmaps(min, max, name.parse::<ColormapName>()?))
    }

    /// Identity `0..=255` grayscale ramp over `[min, max]`.
    pub fn grayscale(min: f32, max: f32) -> Self {
        Self::from_cmaps(min, max, ColormapName::Grayscale)
    }

    /// Classic red-yellow-green NDVI (`rdylgn`) ramp over `[min, max]`.
    pub fn ndvi(min: f32, max: f32) -> Self {
        Self::from_cmaps(min, max, ColormapName::Ndvi)
    }

    /// Perceptually uniform Viridis colormap over `[min, max]`.
    pub fn viridis(min: f32, max: f32) -> Self {
        Self::from_cmaps(min, max, ColormapName::Viridis)
    }

    /// High-contrast Magma colormap over `[min, max]`.
    pub fn magma(min: f32, max: f32) -> Self {
        Self::from_cmaps(min, max, ColormapName::Magma)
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

    #[test]
    fn cmaps_backed_ramps_and_name_lookup() {
        let gray = ColorRamp::grayscale(0.0, 1.0);
        assert!(!gray.discrete);
        for (i, entry) in gray.lut.iter().enumerate() {
            let v = i as u8;
            assert_eq!(*entry, [v, v, v, 255]);
        }

        assert_eq!(
            ColorRamp::from_name("grayscale", 0.0, 1.0).unwrap().lut,
            gray.lut
        );
        assert_eq!(
            ColorRamp::from_name("ndvi", -1.0, 1.0).unwrap().lut,
            ColorRamp::ndvi(-1.0, 1.0).lut
        );
        assert_eq!(
            ColorRamp::from_name("RdYlGn", -1.0, 1.0).unwrap().lut,
            ColorRamp::ndvi(-1.0, 1.0).lut
        );
        assert_eq!(
            ColorRamp::from_name("viridis", 0.0, 100.0).unwrap().lut,
            ColorRamp::viridis(0.0, 100.0).lut
        );
        assert_eq!(
            ColorRamp::from_name("magma", 0.0, 100.0).unwrap().lut,
            ColorRamp::magma(0.0, 100.0).lut
        );

        let turbo = ColorRamp::from_name("turbo", 0.0, 1.0).unwrap();
        let turbo_lut = ColormapName::Turbo.lut();
        for i in 0..=255u8 {
            assert_eq!(turbo.lut[usize::from(i)], turbo_lut.rgba_at(i));
        }

        let viridis = ColorRamp::viridis(0.0, 1.0);
        let viridis_r = ColorRamp::from_name("viridis_r", 0.0, 1.0).unwrap();
        assert_eq!(viridis.lut[0], viridis_r.lut[255]);
        assert_eq!(viridis.lut[255], viridis_r.lut[0]);

        // Independent golden RGBA endpoint & midpoint assertions (Matplotlib / ColorBrewer):
        // Canonical NDVI (`RdYlGn`): #a50026 -> #fefebd -> #006837.
        let ndvi = ColorRamp::ndvi(-1.0, 1.0);
        assert_eq!(ndvi.lut[0], [165, 0, 38, 255]);
        assert_eq!(ndvi.lut[128], [254, 254, 189, 255]);
        assert_eq!(ndvi.lut[255], [0, 104, 55, 255]);

        // Viridis: #440154 -> #20908c -> #fde724.
        assert_eq!(viridis.lut[0], [68, 1, 84, 255]);
        assert_eq!(viridis.lut[128], [32, 144, 140, 255]);
        assert_eq!(viridis.lut[255], [253, 231, 36, 255]);

        // Magma (rio-tiler / Matplotlib 256-entry table): #000003 -> #b63679 -> #fbfcbf.
        let magma = ColorRamp::magma(0.0, 1.0);
        assert_eq!(magma.lut[0], [0, 0, 3, 255]);
        assert_eq!(magma.lut[128], [182, 54, 121, 255]);
        assert_eq!(magma.lut[255], [251, 252, 191, 255]);

        // Non-opaque custom ColormapLut preserves straight alpha < 255 through ColorRamp::from_lut.
        let custom_rgba: [[u8; 4]; 256] =
            std::array::from_fn(|i| [i as u8, 255 - i as u8, 42, (i / 2) as u8]);
        let custom_lut = ColormapLut::from_rgba(&custom_rgba);
        let custom_ramp = ColorRamp::from_lut(0.0, 255.0, &custom_lut);
        assert!(!custom_ramp.discrete);
        assert_eq!(custom_ramp.lut[0], [0, 255, 42, 0]);
        assert_eq!(custom_ramp.lut[128], [128, 127, 42, 64]);
        assert_eq!(custom_ramp.lut[255], [255, 0, 42, 127]);

        assert!(ColorRamp::from_name("not_a_real_colormap", 0.0, 1.0).is_err());
    }
}

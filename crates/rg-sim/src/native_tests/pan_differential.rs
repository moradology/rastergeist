//! Compare all pixels from the actual packed manifests and evaluated R32UI
//! strips. A fresh engine with no GPU residency provides the cold reference frame.
use super::*;
use crate::registration_tests::shader::fragments;
use cogzilla_proj::CrsModel;
use rg_exec::{MosaicResidency, MosaicScene, ResidentPixels};
use rg_plan::Camera3857;

type Key = (u32, u16, u32, u32); // physical source, IFD, tile x, tile y
type Textures = BTreeMap<Key, Vec<u32>>;

fn cog(epsg: u16, left: f64, top: f64, step: f64, dim: u32, upper: bool) -> Vec<u8> {
    let width = f64::from(dim) * step;
    let spec = GeoTiffSpec {
        width: dim,
        height: dim,
        bands: 1,
        sample: GeoTiffSample::U16,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: Some("65535"),
        bbox: [left, top - width, left + width, top],
        epsg,
    };
    let options = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(16),
        ..Default::default()
    };
    write_geotiff_with_options(&spec, options, |buf| {
        for y in 0..dim {
            for x in 0..dim {
                let hole = upper && (68..77).contains(&x) && (64..73).contains(&y);
                let sample = if hole {
                    u16::MAX
                } else {
                    (x + dim * y) as u16 + if upper { 32000 } else { 1 }
                };
                buf.extend_from_slice(&sample.to_le_bytes());
            }
        }
    })
    .to_vec()
}

struct Capture {
    frame: Vec<u32>,
    stats: QueryStats,
    textures: Textures,
    shadows: usize,
}

fn render(
    files: &[Vec<u8>],
    order: &[u32],
    camera: Camera3857,
    mut textures: Textures,
    analytics: bool,
) -> Capture {
    let mut net = SimNet::new(873, 37, 911);
    let mut engine = Engine::new(Config::default());
    for (i, file) in files.iter().enumerate() {
        let id = SourceId(i as u32);
        engine.register_source_index(id, parse_cog(file).unwrap());
        net.add_source(id, file.clone(), "fixture");
    }
    let scenes = order
        .iter()
        .map(|&source| MosaicScene {
            inputs: vec![binding(source, 0)],
            bounds: None,
        })
        .collect();
    let mut have = MosaicResidency::new();
    let mut pixels = ResidentPixels {
        bilinear: false,
        ..Default::default()
    };
    for (&(source, ifd, x, y), data) in &textures {
        have.entry(vec![binding(source, 0)])
            .or_default()
            .insert(TileCoord { ifd, tx: x, ty: y });
        if data.iter().all(|&v| v != 0) {
            pixels
                .opaque
                .entry(vec![binding(source, 0)])
                .or_default()
                .insert(TileCoord { ifd, tx: x, ty: y });
        }
    }
    let query = engine.submit_native_mosaic_with_pixels(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        have,
        pixels,
        analytics,
        analytics.then_some((0., 50000., 64)),
    );
    let mut keys = Vec::new();
    let mut manifest = Vec::new();
    let mut shadows = 0;
    let stats = net
        .drive(&mut engine, |engine, action| {
            match action {
                Action::NativeView(blob) => {
                    let word = |i| u32::from_le_bytes(blob[i..i + 4].try_into().unwrap());
                    assert_eq!(word(0), 0x5247_4d32);
                    for id in 0..word(8) {
                        let p = 32 + id as usize * 88;
                        let key = (
                            order[word(p + 80) as usize],
                            word(p + 4) as u16,
                            word(p + 8),
                            word(p + 12),
                        );
                        keys.push(key);
                        if analytics && textures.contains_key(&key) {
                            assert!(engine.resume_native_rows(query, id, word(p + 20)));
                        }
                    }
                    manifest = blob;
                }
                Action::NativeStrip {
                    tile_id,
                    tile_w,
                    tile_h,
                    row_start,
                    data,
                    token,
                    ..
                } => {
                    let words = textures
                        .entry(keys[tile_id as usize])
                        .or_insert_with(|| vec![0; (tile_w * tile_h) as usize]);
                    let start = (tile_w * row_start) as usize;
                    for (i, p) in data.as_chunks::<4>().0.iter().enumerate() {
                        words[start + i] = u32::from_le_bytes(*p);
                    }
                    engine.release(token);
                }
                Action::Yield => {
                    let [id, y, rows, w] = engine.resident_analytics_request().unwrap();
                    let data =
                        &textures[&keys[id as usize]][(y * w) as usize..((y + rows) * w) as usize];
                    assert!(engine.supply_resident_analytics(query, id, y, data));
                    shadows += 1;
                }
                _ => unreachable!(),
            }
            Ok(())
        })
        .unwrap();
    let mut frame = vec![0; (camera.width * camera.height) as usize];
    fragments(&manifest, camera, |tile, _, size, _, own, idx| {
        let value = textures[&keys[tile]][(own[1] * size[0] + own[0]) as usize];
        if value != 0 {
            frame[idx] = value;
        } // discard invalid owning texels
    });
    Capture {
        frame,
        stats,
        textures,
        shadows,
    }
}

#[test]
fn curved_lower_under_resident_mercator_matches_every_pixel_and_sketch() {
    let (lon, lat) = (-120.01, 37.);
    let utm = CrsModel::from_epsg(32610).unwrap();
    let (e, n) = CrsModel::Geographic
        .transform_point(&utm, lon, lat)
        .unwrap();
    let (x, y) = CrsModel::Geographic
        .transform_point(&CrsModel::Epsg3857, lon, lat)
        .unwrap();
    let files = [
        cog(32610, e - 800., n + 1200., 20., 120, false),
        cog(3857, x - 1600., y + 1075., 16., 144, true),
    ];
    let camera = |left| Camera3857 {
        bounds: [left, y - 700.125, left + 2048., y + 707.875],
        width: 192,
        height: 132,
    };
    let warm = render(&files, &[1], camera(x - 1200.), Textures::new(), false);
    let panned = camera(x - 688.); // 25% east
    for analytics in [false, true] {
        let cold = render(&files, &[0, 1], panned, Textures::new(), analytics);
        let delta = render(&files, &[0, 1], panned, warm.textures.clone(), analytics);
        assert_eq!(delta.frame, cold.frame);
        assert!(
            cold.frame
                .iter()
                .any(|&word| word != 0 && (word ^ 0x7f800000) < 32000f32.to_bits())
        );
        assert!(
            cold.frame
                .iter()
                .any(|&word| (word ^ 0x7f800000) >= 32000f32.to_bits() && word != 0)
        );
        assert_eq!(delta.stats.histogram, cold.stats.histogram);
        assert_eq!(delta.stats.sketch, cold.stats.sketch);
        if analytics {
            // Analytics must never drop curved UTM tiles based on sampled mesh.error.
            assert_eq!(delta.stats.native.resident_hidden_tiles, 0);
            assert!(delta.shadows > 0);
            assert!(delta.stats.sketch.as_ref().unwrap().valid_count() > 0);
            assert!(delta.stats.sketch.as_ref().unwrap().invalid_count() > 0);
        } else {
            assert!(delta.stats.native.resident_hidden_tiles > 0);
        }
        assert!(delta.stats.bytes_ingested_blocks < cold.stats.bytes_ingested_blocks);
        eprintln!(
            "analytics={analytics} pixels={} spatial_skips={} valid={:?} bytes={} vs {}",
            delta.frame.len(),
            delta.stats.native.resident_hidden_tiles,
            delta.stats.sketch.as_ref().map(|s| s.valid_count()),
            delta.stats.bytes_ingested_blocks,
            cold.stats.bytes_ingested_blocks
        );
    }
}

use rg_format::parse_cog;
use rg_testkit::oracle::{BandIndex, SampleValue};
use std::path::Path;

fn main() {
    let dir = Path::new("../cogzilla/benches/fixtures");
    for name in [
        "landsat_c2_B2.tif",
        "landsat_c2_B3.tif",
        "landsat_c2_B4.tif",
        "opera_rtc_s1_VV.tif",
        "opera_rtc_s1_VH.tif",
        "satellite_utm10n_rgb_zstd_p3.tif",
        "coastal_sparse_4k_zstd_p3.tif",
        "geo4326_4k_deflate_p3.tif",
        "albers5070_2k_zstd_p3.tif",
        "codec_deflate_p2.tif",
    ] {
        let path = dir.join(name);
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        match parse_cog(&bytes) {
            Ok(cog) => {
                let ifd = &cog.ifds[0];
                // Sample center tile for value range
                let tx = ifd.tiles_across / 2;
                let ty = ifd.tiles_down / 2;
                let mut vals = Vec::new();
                let oracle_cog = rg_testkit::oracle::parse_cog(&bytes).unwrap();
                if let Ok(Some(blk)) = oracle_cog.block(0, (tx, ty), BandIndex::new(1).unwrap()) {
                    if let Ok(dec) = blk.decode_from_slice(&bytes) {
                        for i in 0..dec.len() {
                            if let Some(s) = dec.sample(i) {
                                if s.valid {
                                    let v = match s.value {
                                        SampleValue::U8(x) => x as f64,
                                        SampleValue::I8(x) => x as f64,
                                        SampleValue::U16(x) => x as f64,
                                        SampleValue::I16(x) => x as f64,
                                        SampleValue::U32(x) => x as f64,
                                        SampleValue::I32(x) => x as f64,
                                        SampleValue::F32(x) => x as f64,
                                        SampleValue::F64(x) => x,
                                        _ => continue,
                                    };
                                    if v.is_finite() {
                                        vals.push(v);
                                    }
                                }
                            }
                        }
                    }
                }
                vals.sort_by(|a, b| a.total_cmp(b));
                let (p2, p50, p98) = if !vals.is_empty() {
                    (
                        vals[vals.len() * 2 / 100],
                        vals[vals.len() / 2],
                        vals[vals.len() * 98 / 100],
                    )
                } else {
                    (0.0, 0.0, 0.0)
                };
                println!(
                    "{name:34} {}x{} tile={}x{} spp={} {:?} {:?}/{:?} ifds={} nd={:?} p2={:.3} p50={:.3} p98={:.3}",
                    ifd.width,
                    ifd.height,
                    ifd.tile_width,
                    ifd.tile_height,
                    ifd.samples_per_pixel,
                    ifd.sample_type,
                    ifd.compression,
                    ifd.predictor,
                    cog.ifds.len(),
                    cog.nodata,
                    p2,
                    p50,
                    p98
                );
            }
            Err(e) => println!("{name}: ERR {e}"),
        }
    }
}

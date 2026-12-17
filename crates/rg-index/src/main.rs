use rg_format::{
    pack::{HeaderPackView, PackEntry, encode_pack},
    stats::StatsView,
};
use rg_index::{Error, index_stats, snapshot};
use serde_json::Value;
use std::{
    env, fs,
    io::{BufRead, BufReader},
    path::Path,
};
mod expression;
mod geoparquet;
mod source;
mod zarr;
use source::Source;

type Result<T> = std::result::Result<T, Error>;
const USAGE: &str = "rg-index pack --out FILE [--page-entries 256] [--zstd] INPUT...\nrg-index pack --out FILE [--base-url PUBLIC_STORE_URL] STORE.zarr\nrg-index stats --out FILE [--sketch-bits 5] [--expr name=EXPR --bind red,nir] INPUT\nrg-index geoparquet manifest --out FILE INPUT.parquet...\nrg-index verify FILE";
fn main() {
    if let Err(e) = run() {
        eprintln!("rg-index: {e}");
        std::process::exit(1);
    }
}
fn run() -> Result<()> {
    let mut args = env::args().skip(1);
    let cmd = args.next().ok_or(USAGE)?;
    if cmd == "--help" || cmd == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    if cmd == "verify" {
        let bytes = fs::read(args.next().ok_or(USAGE)?)?;
        if args.next().is_some() {
            return Err(USAGE.into());
        }
        match bytes.get(..4) {
            Some(b"RGPK") => HeaderPackView::parse(&bytes)?.verify()?,
            Some(b"RGBS") => {
                StatsView::parse(&bytes)?;
            }
            _ => return Err("unknown metadata file".into()),
        }
        println!("verified {} bytes", bytes.len());
        return Ok(());
    }
    if cmd == "geoparquet" && args.next().as_deref() != Some("manifest") {
        return Err(USAGE.into());
    }
    let mut expressions = Vec::new();
    let mut bind = None;
    let mut out = None;
    let mut inputs = Vec::new();
    let mut page_entries = 256;
    let mut bits = 5;
    let mut zstd = false;
    let mut base_url = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--base-url" if cmd == "pack" => {
                base_url = Some(
                    args.next()
                        .ok_or("--base-url requires the public Zarr store URL")?,
                )
            }
            "--out" => out = Some(args.next().ok_or("--out requires path")?),
            "--page-entries" if cmd == "pack" => {
                page_entries = args
                    .next()
                    .ok_or("--page-entries requires count")?
                    .parse()?
            }
            "--sketch-bits" if cmd == "stats" => {
                bits = args
                    .next()
                    .ok_or("--sketch-bits requires precision")?
                    .parse()?
            }
            "--expr" if cmd == "stats" => {
                expressions.push(args.next().ok_or("--expr requires expression")?)
            }
            "--bind" if cmd == "stats" => {
                bind = Some(args.next().ok_or("--bind requires band list")?)
            }
            "--zstd" if cmd == "pack" => zstd = true,
            _ if a.starts_with('-') => return Err(format!("unknown argument {a}").into()),
            _ => inputs.push(a),
        }
    }
    if base_url.is_some()
        && !(inputs.len() == 1
            && (Path::new(&inputs[0]).is_dir()
                || Path::new(&inputs[0])
                    .file_name()
                    .is_some_and(|n| n == "zarr.json")))
    {
        return Err("--base-url requires a single local Zarr store".into());
    }
    let out = out.ok_or(USAGE)?;
    let bytes = match cmd.as_str() {
        "geoparquet" if !inputs.is_empty() => geoparquet::manifest(&inputs, Path::new(&out))?,
        "pack" if !inputs.is_empty() => {
            let mut entries = Vec::new();
            for input in inputs {
                if input.ends_with(".ndjson") || input.ends_with(".jsonl") {
                    let base = Path::new(&input).parent().unwrap_or(Path::new("."));
                    for line in BufReader::new(fs::File::open(&input)?).lines() {
                        let line = line?;
                        if !line.trim().is_empty() {
                            add_item(&mut entries, &serde_json::from_str(&line)?, base)?;
                        }
                    }
                } else if Path::new(&input).is_dir() {
                    entries.extend(zarr::pack(Path::new(&input), base_url.as_deref())?);
                } else if Path::new(&input)
                    .file_name()
                    .is_some_and(|n| n == "zarr.json")
                {
                    let root = Path::new(&input)
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or(Path::new("."));
                    entries.extend(zarr::pack(root, base_url.as_deref())?);
                } else {
                    entries.push(entry(&input)?);
                }
            }
            encode_pack(&entries, page_entries, zstd)?
        }
        "stats" if inputs.len() == 1 => {
            let mut s = Source::open(&inputs[0])?;
            let (cog, _) = snapshot(&mut s)?;
            let id = s.identity()?.clone();
            let stats = index_stats(&mut s, &cog, id.size, id.validator(), bits)?;
            if expressions.is_empty() {
                if bind.is_some() {
                    return Err("--bind requires --expr".into());
                }
                stats
            } else {
                let (bands, names) =
                    expression::bindings(bind.as_deref().ok_or("--expr requires --bind")?)?;
                let mut sketches = Vec::new();
                for expr in expressions {
                    let program = expression::compile(&expr, &names)?;
                    sketches.push(rg_index::index_program(
                        &mut s, &cog, id.size, bits, &program, &bands,
                    )?);
                }
                rg_format::stats::program::append_programs(stats, &sketches)?
            }
        }
        _ => return Err(USAGE.into()),
    };
    fs::write(out, bytes)?;
    Ok(())
}

fn outward(b: [f64; 4]) -> [f32; 4] {
    std::array::from_fn(|i| {
        let v = b[i] as f32;
        if i < 2 && f64::from(v) > b[i] {
            v.next_down()
        } else if i >= 2 && f64::from(v) < b[i] {
            v.next_up()
        } else {
            v
        }
    })
}
fn entry(url: &str) -> Result<PackEntry> {
    let mut s = Source::open(url)?;
    let (index, chunks) = snapshot(&mut s)?;
    let id = s.identity()?;
    let key = if url.starts_with("http://") || url.starts_with("https://") {
        url.split(['?', '#']).next().unwrap_or(url)
    } else {
        url
    };
    let mut e = PackEntry::tiff(key.to_owned(), id.size, chunks);
    e.last_modified_s = id.modified_s;
    e.validator = id.etag.clone();
    e.validator_kind = if e.validator.is_empty() {
        0
    } else if e.validator.starts_with("W/") {
        2
    } else {
        1
    };
    if let Some(b) = rg_georef::footprint_3857(&index.into()) {
        use rg_core::mercator::{CAP, EARTH_RADIUS};
        let lon = |x: f64| {
            let d = x / CAP * 180.;
            if d > 180. {
                d - 360.
            } else if d < -180. {
                d + 360.
            } else {
                d
            }
        };
        let lat = |y: f64| {
            if y.abs() >= CAP {
                90f64.copysign(y)
            } else {
                (y / EARTH_RADIUS).sinh().atan().to_degrees()
            }
        };
        e.bbox = outward([lon(b.min_x), lat(b.min_y), lon(b.max_x), lat(b.max_y)]);
    }
    Ok(e)
}
fn add_item(entries: &mut Vec<PackEntry>, item: &Value, base: &Path) -> Result<()> {
    let id = item["id"].as_str().ok_or("STAC item id")?;
    let coords = item["bbox"].as_array().ok_or("STAC bbox")?;
    let axes = match coords.len() {
        4 => [0, 1, 2, 3],
        6 => [0, 1, 3, 4],
        _ => return Err("STAC bbox length".into()),
    };
    let mut bbox = [0.; 4];
    for (i, k) in axes.into_iter().enumerate() {
        bbox[i] = coords[k].as_f64().ok_or("STAC bbox coordinate")?;
    }
    let props = &item["properties"];
    let stamp = |key: &str, open: i64| -> Result<i64> {
        Ok(match props[key].as_str().or(props["datetime"].as_str()) {
            Some(s) => chrono::DateTime::parse_from_rfc3339(s)?.timestamp_millis(),
            None => open,
        })
    };
    let time = [
        stamp("start_datetime", i64::MIN)?,
        stamp("end_datetime", i64::MAX)?,
    ];
    for (asset, info) in item["assets"].as_object().ok_or("STAC assets")? {
        let href = info["href"].as_str().ok_or("missing asset href")?;
        let path = href
            .split(['?', '#'])
            .next()
            .unwrap_or(href)
            .to_ascii_lowercase();
        if !path.ends_with(".tif")
            && !path.ends_with(".tiff")
            && !info["type"].as_str().is_some_and(|s| s.contains("tiff"))
        {
            continue;
        }
        let resolved = if href.contains("://") || Path::new(href).is_absolute() {
            href.to_owned()
        } else {
            base.join(href).to_string_lossy().into_owned()
        };
        let mut e = entry(&resolved)?;
        e.item_id = id.to_owned();
        e.asset_key = asset.clone();
        e.time = time;
        e.bbox = outward(bbox);
        entries.push(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn named_ndvi_uses_paired_pixels_and_ordered_bindings() {
        let mut bytes = Vec::new();
        for (red, nir) in [(1f32, 3f32), (1., 3.), (3., 1.), (0., 0.)] {
            bytes.extend(red.to_le_bytes());
            bytes.extend(nir.to_le_bytes());
        }
        let tiff = rg_testkit::GeoTiffBuilder::new(4, 1)
            .bands(2)
            .bps(32)
            .sample_format(3)
            .geo_4326(0.0, 1.0, 1.0)
            .pixels_bytes(bytes)
            .build();
        let mut source = &tiff[..];
        let (index, _) = snapshot(&mut source).unwrap();
        let (bands, names) = expression::bindings("red,nir").unwrap();
        let program = expression::compile("ndvi=(nir-red)/(nir+red)", &names).unwrap();
        let result =
            rg_index::index_program(&mut source, &index, tiff.len() as u64, 5, &program, &bands)
                .unwrap();
        let words = result.words.clone();
        let stats = index_stats(&mut source, &index, tiff.len() as u64, "\"asset\"", 5).unwrap();
        let combined = rg_format::stats::program::append_programs(stats, &[result]).unwrap();
        let table = StatsView::parse(&combined).unwrap();
        let found = table.program_sketch(&words, &bands, 0, 0).unwrap();
        let mut expected = rg_kernel::CoarseSketch::new(5).unwrap();
        for v in [0.5, 0.5, -0.5] {
            expected.add(v);
        }
        assert_eq!(found, expected.encode());
        assert!(table.program_sketch(&words, &[1, 0], 0, 0).is_none());
    }
}

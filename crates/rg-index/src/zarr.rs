//! Build a header pack from a local Zarr hierarchy. Walk existing shard objects,
//! so sparse arrays cost time proportional to the occupied store.
use crate::{Result, Source};
use rg_core::ObjectId;
use rg_format::{pack::PackEntry, zarr::ZarrIndex};
use rg_index::RangeRead;
use std::{collections::BTreeMap, fs, path::Path};

fn metadata(root: &Path, base: &str, key: &str, entries: &mut Vec<PackEntry>) -> Result<Vec<u8>> {
    let path = root.join(key);
    let mut source = Source::open(path.to_str().ok_or("non-UTF8 store path")?)?;
    let id = source.identity()?.clone();
    if id.size > 16 << 20 {
        return Err("Zarr metadata limit".into());
    }
    let json = source.read(0, id.size)?;
    let mut entry = PackEntry::zarr_metadata(format!("{base}/{key}"), key.into(), json.clone());
    entry.last_modified_s = id.modified_s;
    entries.push(entry);
    Ok(json)
}

pub fn pack(root: &Path, base_url: Option<&str>) -> Result<Vec<PackEntry>> {
    let base = base_url
        .unwrap_or(root.to_str().ok_or("non-UTF8 store path")?)
        .trim_end_matches('/');
    if base.contains(['?', '#']) {
        return Err("Zarr pack URL must be canonical".into());
    }
    let mut entries = Vec::new();
    let doc = metadata(root, base, "zarr.json", &mut entries)?;
    let mut index = if serde_json::from_slice::<serde_json::Value>(&doc)?["node_type"] == "group" {
        let mut levels = BTreeMap::new();
        for path in ZarrIndex::dataset_paths(&doc)? {
            let bytes = metadata(root, base, &format!("{path}/zarr.json"), &mut entries)?;
            levels.insert(path, bytes);
        }
        ZarrIndex::multiscale(&doc, &levels)?
    } else {
        ZarrIndex::parse(&doc)?
    };
    let mut dirs = vec![root.to_owned()];
    while let Some(dir) = dirs.pop() {
        for child in fs::read_dir(dir)? {
            let child = child?;
            let kind = child.file_type()?;
            let path = child.path();
            if kind.is_dir() {
                dirs.push(path);
                continue;
            }
            if !kind.is_file() {
                continue;
            }
            let key = path
                .strip_prefix(root)?
                .to_str()
                .ok_or("non-UTF8 shard path")?;
            let Some(object) = index.object_for_key(key) else {
                continue;
            };
            if object == ObjectId::ROOT {
                continue;
            }
            let url = path.to_str().ok_or("non-UTF8 shard path")?;
            let mut source = Source::open(url)?;
            let id = source.identity()?.clone();
            let range = index.index_range(object, id.size)?;
            if range.is_empty() {
                continue;
            }
            let bytes = source.read(range.start, range.end)?;
            index.install_shard(object, id.size, &bytes)?;
            let mut e =
                PackEntry::shard_index(format!("{base}/{key}"), id.size, range.start, bytes);
            e.last_modified_s = id.modified_s;
            entries.push(e);
        }
    }
    Ok(entries)
}

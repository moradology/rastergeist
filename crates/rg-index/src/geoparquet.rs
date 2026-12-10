//! Read only the Parquet trailer and compact-Thrift FileMetaData. Unknown fields
//! are consumed according to their wire type; unsupported statistics widen hulls.
use crate::{Result, Source};
use rg_index::RangeRead;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

#[derive(Debug)]
enum Field<'a> {
    Int(i64),
    Bytes(&'a [u8]),
    Struct(BTreeMap<i16, Field<'a>>),
    List(Vec<Field<'a>>),
    Other,
}
impl<'a> Field<'a> {
    fn get(&self, id: i16) -> Option<&Self> {
        match self {
            Self::Struct(s) => s.get(&id),
            _ => None,
        }
    }
    fn list(&self) -> Option<&[Self]> {
        match self {
            Self::List(v) => Some(v),
            _ => None,
        }
    }
    fn bytes(&self) -> Option<&'a [u8]> {
        match self {
            Self::Bytes(v) => Some(v),
            _ => None,
        }
    }
    fn text(&self) -> Option<&'a str> {
        std::str::from_utf8(self.bytes()?).ok()
    }
    fn int(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }
}

struct Compact<'a> {
    input: &'a [u8],
    nodes: usize,
}
impl<'a> Compact<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self
            .input
            .split_at_checked(n)
            .ok_or("truncated Parquet metadata")?;
        self.input = tail;
        Ok(head)
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn varint(&mut self) -> Result<u64> {
        let mut result = 0;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            if shift == 63 && b > 1 {
                break;
            }
            result |= u64::from(b & 127) << shift;
            if b < 128 {
                return Ok(result);
            }
        }
        Err("invalid Parquet varint".into())
    }
    fn signed(&mut self) -> Result<i64> {
        let n = self.varint()?;
        Ok((n >> 1) as i64 ^ -(n as i64 & 1))
    }
    fn value(&mut self, ty: u8, depth: usize, collection: bool) -> Result<Field<'a>> {
        if depth > 64 || self.nodes >= 1_000_000 {
            return Err("Parquet metadata limit".into());
        }
        self.nodes += 1;
        Ok(match ty {
            1 | 2 => {
                if collection {
                    self.byte()?;
                }
                Field::Other
            }
            3 => Field::Int(i64::from(self.byte()? as i8)),
            4..=6 => Field::Int(self.signed()?),
            7 => {
                self.take(8)?;
                Field::Other
            }
            8 => {
                let n = usize::try_from(self.varint()?)?;
                Field::Bytes(self.take(n)?)
            }
            9 | 10 => {
                let header = self.byte()?;
                let mut n = u64::from(header >> 4);
                if n == 15 {
                    n = self.varint()?
                }
                let mut v = Vec::new();
                for _ in 0..n {
                    v.push(self.value(header & 15, depth + 1, true)?);
                }
                Field::List(v)
            }
            11 => {
                let n = self.varint()?;
                if n > 0 {
                    let h = self.byte()?;
                    for _ in 0..n {
                        self.value(h >> 4, depth + 1, true)?;
                        self.value(h & 15, depth + 1, true)?;
                    }
                }
                Field::Other
            }
            12 => {
                let mut fields = BTreeMap::new();
                let mut last = 0i16;
                loop {
                    let h = self.byte()?;
                    if h == 0 {
                        break;
                    }
                    last = if h >> 4 == 0 {
                        self.signed()?.try_into()?
                    } else {
                        last.checked_add(i16::from(h >> 4))
                            .ok_or("field id overflow")?
                    };
                    let item = self.value(h & 15, depth + 1, false)?;
                    if fields.insert(last, item).is_some() {
                        return Err("duplicate Parquet field".into());
                    }
                }
                Field::Struct(fields)
            }
            _ => return Err("invalid compact-Thrift type".into()),
        })
    }
}

fn datetime_units(meta: &Field) -> Option<i64> {
    let schema = meta.get(2)?.list()?;
    // Root children are represented by a DFS list. Only a root datetime
    // describes the STAC item's time; nested asset timestamps are unrelated.
    let mut depth_remaining = vec![schema.first()?.get(5)?.int()?];
    for field in &schema[1..] {
        while depth_remaining.last() == Some(&0) {
            depth_remaining.pop();
        }
        if depth_remaining.len() == 1 && field.get(4)?.text()? == "datetime" {
            let unit = field.get(10).and_then(|t| t.get(8)).and_then(|t| t.get(2));
            if let Some(unit) = unit {
                return [1_000, 1_000_000, 1_000_000_000]
                    .into_iter()
                    .enumerate()
                    .find(|(i, _)| unit.get((*i + 1) as i16).is_some())
                    .map(|(_, n)| n);
            }
            return match field.get(6)?.int()? {
                9 => Some(1_000),
                10 => Some(1_000_000),
                _ => None,
            };
        }
        *depth_remaining.last_mut()? -= 1;
        if let Some(n) = field.get(5).and_then(Field::int) {
            depth_remaining.push(n);
        }
    }
    None
}

fn timestamp(ty: i64, bytes: &[u8], units: Option<i64>) -> Option<chrono::DateTime<chrono::Utc>> {
    match ty {
        2 => {
            let units = units?;
            let t = i64::from_le_bytes(bytes.try_into().ok()?);
            chrono::DateTime::from_timestamp(
                t.div_euclid(units),
                (t.rem_euclid(units) * (1_000_000_000 / units)) as u32,
            )
        }
        // String statistics use lexical ordering, which need not preserve timezone ordering.
        _ => None,
    }
}

fn partition(url: &str, input: &str) -> Result<Value> {
    let mut source = Source::open(input)?;
    if source.read(0, 4)? != b"PAR1" {
        return Err("missing Parquet magic".into());
    }
    let id = source.identity()?.clone();
    let tail = id
        .size
        .checked_sub(8)
        .filter(|off| *off >= 4)
        .ok_or("short Parquet file")?;
    let trailer = source.read(tail, id.size)?;
    if &trailer[4..] != b"PAR1" {
        return Err("invalid Parquet trailer".into());
    }
    let n = u64::from(u32::from_le_bytes(trailer[..4].try_into()?));
    if n == 0 || n > tail - 4 || n > 64 << 20 {
        return Err("invalid Parquet footer size".into());
    }
    let bytes = source.read(tail - n, tail)?;
    let mut reader = Compact {
        input: &bytes,
        nodes: 0,
    };
    let meta = reader.value(12, 0, false)?;
    if !reader.input.is_empty() {
        return Err("trailing Parquet metadata bytes".into());
    }
    let groups = meta
        .get(4)
        .and_then(Field::list)
        .ok_or("missing row groups")?;
    let units = datetime_units(&meta);
    let mut hull = [180f64, 90., -180., -90.];
    let mut dates = (None, None);
    let (mut has_bbox, mut has_time) = (!groups.is_empty(), !groups.is_empty());
    for group in groups {
        let mut bb = [None; 4];
        let mut tt = None;

        let mut west_max = None;
        let mut east_min = None;
        for chunk in group
            .get(1)
            .and_then(Field::list)
            .ok_or("missing columns")?
        {
            let Some(col) = chunk.get(3) else { continue };
            let Some(stats) = col.get(12) else { continue };
            // A null bbox can fall back to geometry. A null instant can
            // represent an interval in start_datetime and end_datetime.
            if stats.get(3).and_then(Field::int) != Some(0) {
                continue;
            }
            let path = col
                .get(3)
                .and_then(Field::list)
                .ok_or("missing column path")?;
            let ty = col
                .get(1)
                .and_then(Field::int)
                .ok_or("missing physical type")?;
            let bound = |min| {
                stats
                    .get(if min { 6 } else { 5 })
                    .or_else(|| stats.get(if min { 2 } else { 1 }))
                    .and_then(Field::bytes)
            };
            if path.len() == 2 && path[0].text() == Some("bbox") {
                if let Some(axis) = ["xmin", "ymin", "xmax", "ymax"]
                    .iter()
                    .position(|&k| path[1].text() == Some(k))
                {
                    let num = |min| -> Option<f64> {
                        let b = bound(min)?;
                        let v = match ty {
                            5 => f64::from_le_bytes(b.try_into().ok()?),
                            4 => f64::from(f32::from_le_bytes(b.try_into().ok()?)),
                            _ => return None,
                        };
                        v.is_finite().then_some(v)
                    };
                    bb[axis] = num(axis < 2);
                    if axis == 0 {
                        west_max = num(false);
                    }
                    if axis == 2 {
                        east_min = num(true);
                    }
                }
            } else if path.len() == 1 && path[0].text() == Some("datetime") {
                if let (Some(lo), Some(hi)) = (bound(true), bound(false)) {
                    tt = timestamp(ty, lo, units).zip(timestamp(ty, hi, units));
                }
            }
        }
        if let [Some(w), Some(s), Some(e), Some(n)] = bb {
            // A wrapped row makes an ordinary linear longitude hull unsound.
            let wraps = west_max.zip(east_min).is_none_or(|(a, b)| a > b);
            hull = [
                hull[0].min(if wraps { -180. } else { w }),
                hull[1].min(s),
                hull[2].max(if wraps { 180. } else { e }),
                hull[3].max(n),
            ];
        } else {
            has_bbox = false;
        }
        if let Some((lo, hi)) = tt {
            dates = (
                Some(dates.0.map_or(lo, |d: chrono::DateTime<_>| d.min(lo))),
                Some(dates.1.map_or(hi, |d: chrono::DateTime<_>| d.max(hi))),
            );
        } else {
            has_time = false;
        }
    }
    let mut record = json!({"url":url,"size":id.size,"bbox":if has_bbox { hull } else { [-180.,-90.,180.,90.] }});
    if let (true, Some(lo), Some(hi)) = (has_time, dates.0, dates.1) {
        record["datetime"] = json!([lo.to_rfc3339(), hi.to_rfc3339()]);
    }
    if input.starts_with("https://") || input.starts_with("http://") {
        if !id.validator().is_empty() {
            record["validator"] = json!(id.validator());
        }
    }
    Ok(record)
}

pub fn manifest(paths: &[String], output: &Path) -> Result<Vec<u8>> {
    let dir = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()?;
    let mut partitions = BTreeMap::new();
    for input in paths {
        let url = if input.contains("://") {
            input.clone()
        } else {
            let p = Path::new(input).canonicalize()?;
            let common = dir
                .ancestors()
                .find(|a| p.starts_with(a))
                .ok_or("no common partition path")?;
            let mut relative = std::path::PathBuf::new();
            for _ in dir.strip_prefix(common)?.components() {
                relative.push("..");
            }
            relative.push(p.strip_prefix(common)?);
            relative
                .to_str()
                .ok_or("non-UTF8 partition path")?
                .bytes()
                .map(|b| match b {
                    b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => {
                        char::from(b).to_string()
                    }
                    _ => format!("%{b:02X}"),
                })
                .collect()
        };
        if partitions.contains_key(&url) {
            return Err(format!("duplicate partition {url}").into());
        }
        partitions.insert(url.clone(), partition(&url, input)?);
    }
    let mut bytes = serde_json::to_vec_pretty(
        &json!({"partitions":partitions.into_values().collect::<Vec<_>>()}),
    )?;
    bytes.push(b'\n');
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    // Three rows written by PyArrow 26.0.1 in two row groups with page indexes,
    // nested bbox fields and TIMESTAMP_MICROS datetimes.
    #[test]
    fn file_footer_yields_exact_partition_size_hulls_and_relative_url() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let path = dir.join("catalog.parquet");
        let inputs = [path.to_str().unwrap().to_owned()];
        let a = manifest(&inputs, &dir.join("manifest.json")).unwrap();
        let b = manifest(&inputs, &dir.join("manifest.json")).unwrap();
        assert_eq!(a, b);
        let value: Value = serde_json::from_slice(&a).unwrap();
        assert_eq!(
            value["partitions"][0],
            json!({
                "url":"catalog.parquet","size":std::fs::metadata(path).unwrap().len(),
                "bbox":[-105.,37.,13.,46.],
                "datetime":["2023-01-01T00:00:00+00:00","2023-01-03T00:00:00+00:00"]
            })
        );
    }
}

//! RGPK v1. The directory and all uncompressed sections borrow the input bytes.
use crate::wire::*;
use std::{borrow::Cow, hash::Hasher};
use twox_hash::XxHash64;

const PAGE_CAP: u64 = 64 << 20;
const SNAPSHOT_CAP: u64 = 192 << 20;
const CHUNK_CAP: usize = 4096;

#[derive(Debug, Clone, Copy)]
pub struct HeaderPackView<'a> {
    bytes: &'a [u8],
    table: &'a [u8],
}
impl<'a> HeaderPackView<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let h = slice(bytes, 0, 128)?;
        require(
            &h[..4] == b"RGPK" && u16le(h, 4) == 1 && u32le(h, 8) == 128 && u32le(h, 64) == 4326,
            "header pack version",
        )?;
        require(u32le(h, 124) == crc32c(&h[..124]), "header pack checksum")?;
        let off = u64le(h, 24);
        let len = u64le(h, 32);
        require(
            off >= 128 && off % 8 == 0 && len == u64::from(u32le(h, 12)) * 64,
            "page table length",
        )?;
        let table = slice(bytes, off, len)?;
        let mut last_end = off + len;
        let mut entries = 0u64;
        for r in table.chunks_exact(64) {
            let pos = u64le(r, 32);
            let size = u64le(r, 40);
            let n = u64::from(u32le(r, 48));
            require(
                pos >= last_end && pos % 8 == 0 && size <= PAGE_CAP && n > 0 && n * 80 <= size,
                "page extent",
            )?;
            check_geo(r)?;
            let page = slice(bytes, pos, size)?;
            require(crc32c(page) == u32le(r, 52), "page checksum")?;
            check_page_directory(page, (n * 80) as usize)?;
            entries += n;
            last_end = pos + size;
        }
        require(entries == u64le(h, 16), "entry count")?;
        Ok(Self { bytes, table })
    }
    pub fn pack_rev(&self) -> [u8; 16] {
        self.bytes[48..64].try_into().unwrap()
    }
    pub fn pages(&self) -> impl Iterator<Item = PageView<'a>> + '_ {
        self.table.chunks_exact(64).map(move |r| PageView {
            data: slice(self.bytes, u64le(r, 32), u64le(r, 40)).expect("validated immutable page"),
            n: u32le(r, 48) as usize,
            bbox: bbox(r),
            time: [u64le(r, 16) as i64, u64le(r, 24) as i64],
            hilbert_first: u32le(r, 56),
        })
    }
    pub fn verify(&self) -> Result<()> {
        for p in self.pages() {
            for e in p.entries() {
                let e = e?;
                e.sections(&e.payload()?)?;
            }
        }
        Ok(())
    }
}
// String and payload extents may appear in any physical order inside a page.
// Verify bounds, payload alignment, expansion cap, and pairwise disjointness
// before any per-entry checksum, decompression, or UTF-8 scan.
fn check_page_directory(page: &[u8], dir_len: usize) -> Result<()> {
    let records = page[..dir_len].chunks_exact(80);
    let mut extents = Vec::with_capacity(records.len() * 2);
    let mut expansion = 0u64;
    for r in records {
        let s_len = [52, 54, 68, 74]
            .into_iter()
            .map(|i| u64::from(u16le(r, i)))
            .sum::<u64>();
        let s = u64::from(u32le(r, 48));
        let se = s + s_len;
        let p = u64::from(u32le(r, 56));
        let pe = p + u64::from(u32le(r, 60));
        require(
            s >= dir_len as u64
                && se <= page.len() as u64
                && p >= dir_len as u64
                && pe <= page.len() as u64
                && p % 8 == 0,
            "aliased or out-of-bounds entry extent",
        )?;
        extents.push((s, se));
        extents.push((p, pe));
        expansion += u64::from(u32le(r, 64));
        require(expansion <= SNAPSHOT_CAP, "page expansion limit")?;
    }
    extents.sort_unstable();
    for pair in extents.windows(2) {
        require(
            pair[0].1 <= pair[1].0,
            "overlapping or aliased entry extents",
        )?;
    }
    Ok(())
}
fn bbox(r: &[u8]) -> [f32; 4] {
    std::array::from_fn(|i| f32::from_bits(u32le(r, i * 4)))
}
fn check_geo(r: &[u8]) -> Result<()> {
    let [w, s, e, n] = bbox(r);
    require(
        (-180.0..=180.).contains(&w)
            && (-180.0..=180.).contains(&e)
            && s >= -90.
            && n <= 90.
            && s <= n
            && ((u64le(r, 24) as i64) == i64::MIN
                || (u64le(r, 16) as i64) <= (u64le(r, 24) as i64)),
        "bbox or time interval",
    )
}
pub struct PageView<'a> {
    data: &'a [u8],
    n: usize,
    pub bbox: [f32; 4],
    pub time: [i64; 2],
    pub hilbert_first: u32,
}
impl<'a> PageView<'a> {
    pub fn entries(&self) -> impl Iterator<Item = Result<EntryView<'a>>> + '_ {
        self.data[..self.n * 80]
            .chunks_exact(80)
            .map(move |r| EntryView::parse(self.data, self.n * 80, r))
    }
}
#[derive(Debug, Clone, Copy)]
pub struct EntryView<'a> {
    pub bbox: [f32; 4],
    pub time: [i64; 2],
    pub object_size: u64,
    pub last_modified_s: i64,
    pub url: &'a str,
    pub validator: &'a str,
    pub item_id: &'a str,
    pub asset_key: &'a str,
    pub validator_kind: u8,
    pub format: u8,
    stored: &'a [u8],
    codec: u8,
    raw_len: u32,
    flags: u8,
}
impl<'a> EntryView<'a> {
    fn parse(page: &'a [u8], dir_len: usize, r: &[u8]) -> Result<Self> {
        check_geo(r)?;
        let so = u64::from(u32le(r, 48));
        let po = u64::from(u32le(r, 56));
        let raw_len = u32le(r, 64);
        let lengths = [u16le(r, 52), u16le(r, 54), u16le(r, 68), u16le(r, 74)];
        let strings_len = lengths.iter().copied().map(u64::from).sum::<u64>();
        let stored_len = u64::from(u32le(r, 60));
        require(
            so >= dir_len as u64
                && po >= dir_len as u64
                && po % 8 == 0
                && (so + strings_len <= po || po + stored_len <= so)
                && u64::from(raw_len) <= SNAPSHOT_CAP
                && r[71] <= 1
                && r[72] <= 2
                && (r[71] != 0 || u64::from(raw_len) == stored_len)
                && lengths[0] > 0
                && ((r[72] == 0) == (lengths[1] == 0))
                && u64le(r, 32) > 0,
            "invalid entry fields",
        )?;
        let mut strings = slice(page, so, strings_len)?;
        let mut take = |n: u16| {
            let (s, rest) = strings.split_at(usize::from(n));
            strings = rest;
            std::str::from_utf8(s).map_err(|_| WireError("entry UTF-8"))
        };
        let [u, v, i, a] = lengths;
        let url = take(u)?;
        let validator = take(v)?;
        let item_id = take(i)?;
        let asset_key = take(a)?;
        let stored = slice(page, po, stored_len)?;
        require(crc32c(stored) == u32le(r, 76), "payload checksum")?;
        Ok(Self {
            bbox: bbox(r),
            time: [u64le(r, 16) as i64, u64le(r, 24) as i64],
            object_size: u64le(r, 32),
            last_modified_s: u64le(r, 40) as i64,
            url,
            validator,
            item_id,
            asset_key,
            validator_kind: r[72],
            format: r[70],
            stored,
            codec: r[71],
            raw_len,
            flags: r[73],
        })
    }
    pub fn payload(&self) -> Result<Cow<'a, [u8]>> {
        if self.codec == 0 {
            return Ok(Cow::Borrowed(self.stored));
        }
        // Use the same bounded zstd frame reader as TIFF, including checksum,
        // declared frame length, block output ceiling and end-of-stream checks.
        let spec = crate::BlockSpec {
            width: self.raw_len,
            height: 1,
            sample_type: rg_core::SampleType::Uint8,
            layout: crate::SampleLayout::Interleaved { spp: 1 },
            zarr_codec: None,
            samples_per_pixel: 1,
            planar_config: cogzilla_codec::PlanarConfig::Chunky,
            compression: cogzilla_codec::Compression::Zstd,
            predictor: cogzilla_codec::Predictor::None,
            byte_order: rg_core::ByteOrder::Little,
            photometric: 1,
            nodata: None,
        };
        require(self.raw_len > 0, "empty zstd payload")?;
        let mut decoder =
            crate::StreamBlockDecoder::new(spec).map_err(|_| WireError("zstd output limit"))?;
        decoder.set_zstd_window_limit(PAGE_CAP);
        decoder
            .push_bytes(self.stored)
            .map_err(|_| WireError("invalid zstd frame"))?;
        let block = decoder
            .finish()
            .map_err(|_| WireError("zstd payload length"))?;
        Ok(Cow::Owned(block.buf))
    }
    pub fn sections<'b>(&self, mut raw: &'b [u8]) -> Result<PayloadView<'b>> {
        require(raw.len() == self.raw_len as usize, "raw payload length")?;
        let mut p = PayloadView {
            zarr_json: None,
            snapshot: None,
            stats: None,
        };
        while !raw.is_empty() {
            let h = slice(raw, 0, 8)?;
            let len = u64::from(u32le(h, 4));
            let data = slice(raw, 8, len)?;
            match h[0] {
                1 => {
                    require(p.snapshot.is_none(), "duplicate snapshot")?;
                    p.snapshot = Some(SnapshotView::parse(data, self.object_size)?);
                }
                2 => {
                    require(p.stats.is_none(), "duplicate stats")?;
                    let stats = crate::stats::StatsView::parse(data)?;
                    require(
                        stats.object_size == self.object_size
                            && (self.validator_kind != 1 || stats.validator == self.validator),
                        "embedded stats identity",
                    )?;
                    p.stats = Some(data);
                }
                3 => {
                    require(p.zarr_json.is_none() && data.len() >= 2, "invalid ZarrJson")?;
                    let n = usize::from(u16le(data, 0));
                    let key = std::str::from_utf8(slice(data, 2, n as u64)?)
                        .map_err(|_| WireError("ZarrJson key UTF-8"))?;
                    let json = &data[2 + n..];
                    require(
                        !key.is_empty() && json.len() as u64 == self.object_size,
                        "ZarrJson extent",
                    )?;
                    p.zarr_json = Some((key, json));
                }
                _ => {}
            }
            let skip = 8 + align8(len)?;
            raw = raw
                .get(usize::try_from(skip).map_err(|_| WireError("section size"))?..)
                .ok_or(WireError("section padding"))?;
        }
        require(
            (!matches!(self.format, 1 | 3) || p.snapshot.is_some())
                && (self.format != 2 || p.zarr_json.is_some())
                && (self.flags & 1 != 0) == p.stats.is_some(),
            "required section missing",
        )?;
        Ok(p)
    }
}
pub struct PayloadView<'a> {
    pub zarr_json: Option<(&'a str, &'a [u8])>,
    pub snapshot: Option<SnapshotView<'a>>,
    pub stats: Option<&'a [u8]>,
}
#[derive(Clone, Copy, Debug)]
pub struct SnapshotView<'a> {
    dir: &'a [u8],
    data: &'a [u8],
}
impl<'a> SnapshotView<'a> {
    fn parse(b: &'a [u8], size: u64) -> Result<Self> {
        let header = slice(b, 0, 8)?;
        let n = u32le(header, 0) as usize;
        require(
            n <= CHUNK_CAP && b.len() as u64 <= SNAPSHOT_CAP,
            "snapshot limit",
        )?;
        let dir = slice(b, 8, n as u64 * 16)?;
        let data = &b[8 + dir.len()..];
        let mut consumed = 0u64;
        let mut previous_end = 0u64;
        for d in dir.chunks_exact(16) {
            let len = u64::from(u32le(d, 8));
            let start = u64le(d, 0);
            require(
                len > 0
                    && start >= previous_end
                    && start.checked_add(len).is_some_and(|e| e <= size),
                "snapshot object extent",
            )?;
            previous_end = start + len;
            consumed += len;
        }
        require(consumed == data.len() as u64, "snapshot data length")?;
        Ok(Self { dir, data })
    }
    pub fn chunks(&self) -> impl Iterator<Item = (u64, &'a [u8])> + '_ {
        let mut data = self.data;
        self.dir.chunks_exact(16).map(move |d| {
            let (chunk, rest) = data.split_at(u32le(d, 8) as usize);
            data = rest;
            (u64le(d, 0), chunk)
        })
    }
}

#[derive(Debug, Clone)]
pub struct PackEntry {
    pub format: u8,
    pub zarr_json: Option<(String, Vec<u8>)>,
    pub bbox: [f32; 4],
    pub time: [i64; 2],
    pub object_size: u64,
    pub last_modified_s: i64,
    pub url: String,
    pub validator: String,
    pub item_id: String,
    pub asset_key: String,
    pub validator_kind: u8,
    pub chunks: Vec<(u64, Vec<u8>)>,
    pub stats: Option<Vec<u8>>,
}
impl PackEntry {
    pub fn zarr_metadata(url: String, key: String, json: Vec<u8>) -> Self {
        let mut entry = Self::tiff(url, json.len() as u64, Vec::new());
        entry.format = 2;
        entry.zarr_json = Some((key, json));
        entry
    }
    pub fn shard_index(url: String, size: u64, offset: u64, bytes: Vec<u8>) -> Self {
        let mut entry = Self::tiff(url, size, vec![(offset, bytes)]);
        entry.format = 3;
        entry
    }
    pub fn tiff(url: String, object_size: u64, chunks: Vec<(u64, Vec<u8>)>) -> Self {
        Self {
            format: 1,
            zarr_json: None,
            bbox: [-180., -90., 180., 90.],
            time: [i64::MIN, i64::MAX],
            object_size,
            last_modified_s: 0,
            url,
            validator: String::new(),
            item_id: String::new(),
            asset_key: String::new(),
            validator_kind: 0,
            chunks,
            stats: None,
        }
    }
}
fn hilbert(b: [f32; 4]) -> u32 {
    let [w, s, e, n] = b.map(f64::from);
    let mut lon = (w + e + if w > e { 360. } else { 0. }) / 2.;
    if lon > 180. {
        lon -= 360.;
    }
    let mut x = ((lon + 180.) / 360. * 65535.).round() as i64;
    let mut y = (((s + n) / 2. + 90.) / 180. * 65535.).round() as i64;
    let mut d = 0;
    for bit in (0..16).rev() {
        let scale = 1i64 << bit;
        let rx = i64::from(x & scale != 0);
        let ry = i64::from(y & scale != 0);
        d += scale * scale * ((3 * rx) ^ ry);
        if ry == 0 {
            if rx == 1 {
                x = scale - 1 - x;
                y = scale - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
    }
    d as u32
}
fn geometry(r: &mut [u8], b: [f32; 4], t: [i64; 2]) {
    for (i, v) in b.into_iter().enumerate() {
        put(r, i * 4, v.to_le_bytes());
    }
    put(r, 16, t[0].to_le_bytes());
    put(r, 24, t[1].to_le_bytes());
}
fn section(raw: &mut Vec<u8>, tag: u8, data: &[u8]) -> Result<()> {
    raw.extend([tag, 0, 0, 0]);
    raw.extend(
        u32::try_from(data.len())
            .map_err(|_| WireError("section size"))?
            .to_le_bytes(),
    );
    raw.extend(data);
    pad8(raw);
    Ok(())
}
fn payload(e: &PackEntry) -> Result<Vec<u8>> {
    if e.format == 2 {
        let (key, json) = e.zarr_json.as_ref().ok_or(WireError("missing ZarrJson"))?;
        let mut body = u16::try_from(key.len())
            .map_err(|_| WireError("ZarrJson key length"))?
            .to_le_bytes()
            .to_vec();
        require(
            !key.is_empty() && json.len() as u64 <= PAGE_CAP && json.len() as u64 == e.object_size,
            "ZarrJson extent",
        )?;
        body.extend(key.as_bytes());
        body.extend(json);
        let mut raw = Vec::new();
        section(&mut raw, 3, &body)?;
        return Ok(raw);
    }
    require(matches!(e.format, 1 | 3), "unknown pack entry format")?;
    require(e.chunks.len() <= CHUNK_CAP, "snapshot chunk count")?;
    let mut ordered = e.chunks.iter().collect::<Vec<_>>();
    ordered.sort_by_key(|(off, _)| *off);
    let mut chunks: Vec<(u64, Cow<'_, [u8]>)> = Vec::new();
    let mut total = 0u64;
    for (off, bytes) in ordered {
        total = total
            .checked_add(bytes.len() as u64)
            .ok_or(WireError("snapshot size"))?;
        require(
            total <= SNAPSHOT_CAP
                && !bytes.is_empty()
                && off
                    .checked_add(bytes.len() as u64)
                    .is_some_and(|end| end <= e.object_size),
            "snapshot chunk extent",
        )?;
        if let Some((start, prev)) = chunks.last_mut() {
            let end = *start + prev.len() as u64;
            if *off < end {
                let i = (*off - *start) as usize;
                let overlap = bytes.len().min(prev.len() - i);
                require(
                    prev[i..i + overlap] == bytes[..overlap],
                    "conflicting snapshot chunks",
                )?;
                if overlap < bytes.len() {
                    prev.to_mut().extend_from_slice(&bytes[overlap..]);
                }
                continue;
            }
        }
        chunks.push((*off, Cow::Borrowed(bytes)));
    }
    let mut snap = Vec::new();
    snap.extend((chunks.len() as u32).to_le_bytes());
    snap.extend([0; 4]);
    for (off, bytes) in &chunks {
        snap.extend(off.to_le_bytes());
        snap.extend(
            u32::try_from(bytes.len())
                .map_err(|_| WireError("chunk size"))?
                .to_le_bytes(),
        );
        snap.extend([0; 4]);
    }
    for (_, bytes) in &chunks {
        require(
            snap.len() as u64 + bytes.len() as u64 <= SNAPSHOT_CAP,
            "snapshot size",
        )?;
        snap.extend_from_slice(bytes);
    }
    let mut raw = Vec::new();
    section(&mut raw, 1, &snap)?;
    if let Some(s) = &e.stats {
        section(&mut raw, 2, s)?;
    }
    require(raw.len() as u64 <= SNAPSHOT_CAP, "payload limit")?;
    Ok(raw)
}
fn write_entry(page: &mut Vec<u8>, i: usize, e: &PackEntry, zstd: bool) -> Result<()> {
    let mut r = [0; 80];
    geometry(&mut r, e.bbox, e.time);
    put(&mut r, 32, e.object_size.to_le_bytes());
    put(&mut r, 40, e.last_modified_s.to_le_bytes());
    put(&mut r, 48, (page.len() as u32).to_le_bytes());
    for (s, field) in [
        (&e.url, 52),
        (&e.validator, 54),
        (&e.item_id, 68),
        (&e.asset_key, 74),
    ] {
        put(
            &mut r,
            field,
            u16::try_from(s.len())
                .map_err(|_| WireError("entry string length"))?
                .to_le_bytes(),
        );
        page.extend(s.as_bytes());
    }
    pad8(page);
    let raw = payload(e)?;
    put(&mut r, 64, (raw.len() as u32).to_le_bytes());
    let stored = if zstd {
        ruzstd::encoding::compress_to_vec(&raw[..], ruzstd::encoding::CompressionLevel::Fastest)
    } else {
        raw
    };
    put(&mut r, 56, (page.len() as u32).to_le_bytes());
    put(&mut r, 60, (stored.len() as u32).to_le_bytes());
    r[70] = e.format;
    r[71] = zstd as u8;
    r[72] = e.validator_kind;
    r[73] = e.stats.is_some() as u8;
    put(&mut r, 76, crc32c(&stored).to_le_bytes());
    require(
        page.len() as u64 + stored.len() as u64 <= PAGE_CAP,
        "page limit",
    )?;
    page.extend(stored);
    pad8(page);
    put(page, i * 80, r);
    Ok(())
}
pub fn encode_pack(entries: &[PackEntry], page_entries: usize, zstd: bool) -> Result<Vec<u8>> {
    require(
        page_entries > 0 && page_entries as u64 <= PAGE_CAP / 80,
        "page entries",
    )?;
    // The Hilbert transform performs signed integer rotations. Validate its
    // geographical inputs before converting any externally supplied coordinate.
    for e in entries {
        let mut geo = [0; 32];
        geometry(&mut geo, e.bbox, e.time);
        check_geo(&geo)?;
    }
    let mut sorted = entries.iter().collect::<Vec<_>>();
    sorted.sort_by(|a, b| {
        hilbert(a.bbox)
            .cmp(&hilbert(b.bbox))
            .then_with(|| a.url.cmp(&b.url))
            .then_with(|| a.item_id.cmp(&b.item_id))
            .then_with(|| a.asset_key.cmp(&b.asset_key))
    });
    let n = sorted.len().div_ceil(page_entries);
    let mut out = vec![0; 128 + n * 64];
    put(&mut out, 0, *b"RGPK");
    put(&mut out, 4, 1u16.to_le_bytes());
    put(&mut out, 8, 128u32.to_le_bytes());
    put(
        &mut out,
        12,
        u32::try_from(n)
            .map_err(|_| WireError("page count"))?
            .to_le_bytes(),
    );
    put(&mut out, 16, (sorted.len() as u64).to_le_bytes());
    put(&mut out, 24, 128u64.to_le_bytes());
    put(&mut out, 32, (n as u64 * 64).to_le_bytes());
    put(&mut out, 64, 4326u32.to_le_bytes());
    for (idx, group) in sorted.chunks(page_entries).enumerate() {
        let mut page = vec![0; group.len() * 80];
        let mut b = [180f32, 90., -180., -90.];
        let mut t = [i64::MAX, i64::MIN];
        for (i, &e) in group.iter().enumerate() {
            write_entry(&mut page, i, e, zstd)?;
            if e.bbox[0] > e.bbox[2] {
                b[0] = -180.;
                b[2] = 180.;
            }
            b[0] = b[0].min(e.bbox[0]);
            b[1] = b[1].min(e.bbox[1]);
            b[2] = b[2].max(e.bbox[2]);
            b[3] = b[3].max(e.bbox[3]);
            t[0] = t[0].min(e.time[0]);
            t[1] = t[1].max(if e.time[1] == i64::MIN {
                i64::MAX
            } else {
                e.time[1]
            });
        }
        let off = out.len() as u64;
        let r = &mut out[128 + idx * 64..][..64];
        geometry(r, b, t);
        put(r, 32, off.to_le_bytes());
        put(r, 40, (page.len() as u64).to_le_bytes());
        put(r, 48, (group.len() as u32).to_le_bytes());
        put(r, 52, crc32c(&page).to_le_bytes());
        put(r, 56, hilbert(group[0].bbox).to_le_bytes());
        out.extend(page);
    }
    for (i, seed) in [0, 0xd6e8feb86659fd93u64].into_iter().enumerate() {
        let mut h = XxHash64::with_seed(seed);
        h.write(&out[128..]);
        put(&mut out, 48 + i * 8, h.finish().to_le_bytes());
    }
    let crc = crc32c(&out[..124]);
    put(&mut out, 124, crc.to_le_bytes());
    HeaderPackView::parse(&out)?.verify()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(url: &str) -> PackEntry {
        let mut e = PackEntry::tiff(
            url.into(),
            4096,
            vec![(0, vec![3; 32]), (3072, vec![6; 128])],
        );
        e.validator_kind = 1;
        e.validator = "\"revision\"".into();
        e
    }
    #[test]
    fn round_trip_raw_and_zstd_is_deterministic() {
        assert_eq!(crc32c(b"123456789"), 0xe3069283);
        for compressed in [false, true] {
            let mut a = sample("a.tif");
            a.bbox = [178., 0., -179., 8.];
            let mut b = sample("b.tif");
            b.bbox = [-179., -80., -160., -70.];
            let bytes = encode_pack(&[a.clone(), b.clone()], 1, compressed).unwrap();
            assert_eq!(bytes, encode_pack(&[b, a], 1, compressed).unwrap());
            let pack = HeaderPackView::parse(&bytes).unwrap();
            let pages = pack.pages().collect::<Vec<_>>();
            assert_eq!(pages.len(), 2);
            assert!(pages[0].hilbert_first <= pages[1].hilbert_first);
            for page in pages {
                let e = page.entries().next().unwrap().unwrap();
                let raw = e.payload().unwrap();
                assert_eq!(matches!(raw, Cow::Borrowed(_)), !compressed);
                let sections = e.sections(&raw).unwrap();
                assert_eq!(
                    sections.snapshot.unwrap().chunks().collect::<Vec<_>>(),
                    [(0, &[3; 32][..]), (3072, &[6; 128][..])]
                );
            }
        }
    }
    #[test]
    fn cross_entry_aliases_expansion_and_overlapping_chunks_are_rejected() {
        let pair = encode_pack(&[sample("first"), sample("second")], 2, true).unwrap();
        for field in [48, 56, 64] {
            let mut b = pair.clone();
            let value = if field == 64 {
                SNAPSHOT_CAP as u32
            } else {
                u32le(&b, 192 + field)
            };
            put(&mut b, 192 + 80 + field, value.to_le_bytes());
            let crc = crc32c(&b[192..]);
            put(&mut b, 128 + 52, crc.to_le_bytes());
            assert!(HeaderPackView::parse(&b).is_err());
        }
        let mut e = sample("a");
        e.chunks = vec![(3, vec![3, 4]), (0, vec![0, 1, 2, 3])];
        let b = encode_pack(&[e.clone()], 1, false).unwrap();
        let pack = HeaderPackView::parse(&b).unwrap();
        let page = pack.pages().next().unwrap();
        let entry = page.entries().next().unwrap().unwrap();
        let payload = entry.payload().unwrap();
        assert_eq!(
            entry
                .sections(&payload)
                .unwrap()
                .snapshot
                .unwrap()
                .chunks()
                .collect::<Vec<_>>(),
            [(0, &[0, 1, 2, 3, 4][..])]
        );
        e.chunks[0].1[0] = 0;
        assert!(encode_pack(&[e], 1, false).is_err());
        let mut b = encode_pack(&[sample("bad-offset")], 1, false).unwrap();
        let payload = 192 + u32le(&b, 192 + 56) as usize;
        put(&mut b, payload + 32, 1u64.to_le_bytes()); // second range overlaps the first
        let end = payload + u32le(&b, 192 + 60) as usize;
        let crc = crc32c(&b[payload..end]);
        put(&mut b, 192 + 76, crc.to_le_bytes());
        let crc = crc32c(&b[192..]);
        put(&mut b, 128 + 52, crc.to_le_bytes());
        assert!(HeaderPackView::parse(&b).unwrap().verify().is_err());
    }

    #[test]
    fn compressed_frame_must_match_its_declared_output_extent() {
        let original = encode_pack(&[sample("zstd")], 1, true).unwrap();
        let len = u32le(&original, 192 + 64);
        for wrong in [len - 1, len + 1] {
            let mut b = original.clone();
            put(&mut b, 192 + 64, wrong.to_le_bytes());
            let crc = crc32c(&b[192..]);
            put(&mut b, 128 + 52, crc.to_le_bytes());
            assert!(HeaderPackView::parse(&b).unwrap().verify().is_err());
        }
    }
    #[test]
    fn corrupted_directory_payload_and_snapshot_extents_are_rejected() {
        let bytes = encode_pack(&[sample("fixture")], 1, false).unwrap();
        for n in 0..bytes.len() {
            assert!(HeaderPackView::parse(&bytes[..n]).is_err());
        }
        let mut b = bytes.clone();
        b[4] = 2;
        let c = crc32c(&b[..124]);
        put(&mut b, 124, c.to_le_bytes());
        assert!(HeaderPackView::parse(&b).is_err());
        for i in [0, 64, 124, 128 + 52, 192 + 64, bytes.len() - 1] {
            let mut b = bytes.clone();
            b[i] ^= 1;
            assert!(HeaderPackView::parse(&b).and_then(|p| p.verify()).is_err());
        }
        let mut b = bytes;
        let page = 192;
        let off = page + u32le(&b[page..], 56) as usize;
        put(&mut b, off + 16, u64::MAX.to_le_bytes());
        let n = u32le(&b[page..], 60) as usize;
        let payload_crc = crc32c(&b[off..off + n]);
        put(&mut b, page + 76, payload_crc.to_le_bytes());
        let page_crc = crc32c(&b[page..]);
        put(&mut b, 128 + 52, page_crc.to_le_bytes());
        assert!(HeaderPackView::parse(&b).unwrap().verify().is_err());
    }

    #[test]
    fn non_monotonic_disjoint_extents_are_accepted_while_overlaps_and_oob_fail() {
        let mut b = encode_pack(&[sample("first"), sample("second")], 2, false).unwrap();
        // Swap the two 80-byte directory records so entry 0's string & payload
        // extents sit physically after entry 1's extents (reverse order).
        let mut r0 = [0u8; 80];
        let mut r1 = [0u8; 80];
        r0.copy_from_slice(&b[192..272]);
        r1.copy_from_slice(&b[272..352]);
        assert!(u32le(&r0, 48) < u32le(&r1, 48));
        assert!(u32le(&r0, 56) < u32le(&r1, 56));
        b[192..272].copy_from_slice(&r1);
        b[272..352].copy_from_slice(&r0);
        let page_crc = crc32c(&b[192..]);
        put(&mut b, 128 + 52, page_crc.to_le_bytes());

        let pack = HeaderPackView::parse(&b).unwrap();
        pack.verify().unwrap();
        let page = pack.pages().next().unwrap();
        let entries: Vec<_> = page.entries().map(|e| e.unwrap()).collect();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].url, "second");
        assert_eq!(entries[1].url, "first");
        for e in &entries {
            let raw = e.payload().unwrap();
            let sections = e.sections(&raw).unwrap();
            assert_eq!(
                sections.snapshot.unwrap().chunks().collect::<Vec<_>>(),
                [(0, &[3; 32][..]), (3072, &[6; 128][..])]
            );
        }

        // Overlapping extents in reverse order must still be rejected.
        let mut overlap = b.clone();
        let s1 = u32le(&overlap, 272 + 48);
        put(&mut overlap, 192 + 48, (s1 + 1).to_le_bytes());
        let crc = crc32c(&overlap[192..]);
        put(&mut overlap, 128 + 52, crc.to_le_bytes());
        assert!(HeaderPackView::parse(&overlap).is_err());

        // Out-of-bounds extents in reverse order must still be rejected.
        let mut oob = b;
        let page_len = (oob.len() - 192) as u32;
        put(&mut oob, 192 + 48, page_len.to_le_bytes());
        let crc = crc32c(&oob[192..]);
        put(&mut oob, 128 + 52, crc.to_le_bytes());
        assert!(HeaderPackView::parse(&oob).is_err());
    }
}

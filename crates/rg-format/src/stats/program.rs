//! Optional RGBS joint sketches for co-registered bands of one object.
//! Flag 3 announces a trailer of header[88..92] bytes at the end of the sketch
//! heap. Old readers ignore it. The outer body CRC covers the entire directory.
//! Entries carry the full canonical GPU bytecode and ordered physical band ids.
//! Each entry has a sorted (IFD, spatial tile) directory for binary lookup.
use super::{MAX_STATS_BYTES, StatsView};
use crate::wire::*;
use std::collections::BTreeMap;

const MAX_PROGRAMS: usize = 64;
const MAX_WORDS: usize = 4096;
const HEADER: usize = 16;

pub struct ProgramSketches {
    pub words: Vec<u32>,
    pub bands: Vec<u16>,
    pub blocks: BTreeMap<(u16, u32), Vec<u8>>,
}

struct Entry<'a> {
    words: &'a [u8],
    bands: &'a [u8],
    records: &'a [u8],
    data: &'a [u8],
}

fn entry(bytes: &[u8]) -> Result<(Entry<'_>, &[u8])> {
    let h = slice(bytes, 0, HEADER as u64)?;
    let nw = usize::from(u16le(h, 0));
    let nb = usize::from(u16le(h, 2));
    let nr = u64::from(u32le(h, 4));
    let len = u64::from(u32le(h, 8));
    require(
        nw > 0 && nw <= MAX_WORDS && (1..=256).contains(&nb) && nr > 0 && len % 8 == 0,
        "joint sketch header",
    )?;
    let b = slice(bytes, 0, len)?;
    let words = slice(b, 16, 4 * nw as u64)?;
    let bands_at = 16 + 4 * nw as u64;
    let bands = slice(b, bands_at, 2 * nb as u64)?;
    let records_at = align8(bands_at + 2 * nb as u64)?;
    let records = slice(b, records_at, nr * 16)?;
    let data_at =
        usize::try_from(records_at + nr * 16).map_err(|_| WireError("joint directory width"))?;
    Ok((
        Entry {
            words,
            bands,
            records,
            data: &b[data_at..],
        },
        &bytes[b.len()..],
    ))
}

impl Entry<'_> {
    fn count(&self) -> usize {
        self.records.len() / 16
    }
    fn record(&self, idx: usize) -> &[u8] {
        &self.records[idx * 16..(idx + 1) * 16]
    }
}

fn id(record: &[u8]) -> (u16, u32) {
    (u16le(record, 0), u32le(record, 4))
}

pub(super) fn validate(view: &StatsView<'_>) -> Result<()> {
    let mut bytes = view.programs;
    if bytes.is_empty() {
        return Ok(());
    }
    let h = slice(bytes, 0, 8)?;
    let n = usize::from(u16le(h, 4));
    require(
        &h[..4] == b"RGQ1" && (1..=MAX_PROGRAMS).contains(&n),
        "joint sketch catalog",
    )?;
    bytes = &bytes[8..];
    for _ in 0..n {
        let e;
        (e, bytes) = entry(bytes)?;
        let mut prev = None;
        let mut last_end = 0;
        for i in 0..e.count() {
            let r = e.record(i);
            let (ifd, tile) = id(r);
            let l = view
                .level(ifd.into())
                .ok_or(WireError("joint sketch IFD"))?;
            require(
                u64::from(tile) < u64::from(l.blocks_across) * u64::from(l.blocks_down)
                    && prev.is_none_or(|p| p < (ifd, tile)),
                "joint sketch record order",
            )?;
            prev = Some((ifd, tile));
            let pos = u64::from(u32le(r, 8));
            let len = u64::from(u32le(r, 12));
            require(
                pos >= last_end && (1..=u16::MAX as u64).contains(&len),
                "joint sketch extent",
            )?;
            let bytes = slice(e.data, pos, len)?;
            let sketch = rg_core::coarse::CoarseWire::parse(view.sketch_bits, bytes)
                .ok_or(WireError("invalid joint sketch"))?;
            let pixels = view
                .record(usize::from(ifd), tile, 0)
                .ok_or(WireError("joint tile outside image"))?
                .total_count;
            require(
                sketch.total <= u64::from(pixels),
                "joint sketch exceeds tile population",
            )?;
            last_end = pos + len;
        }
    }
    require(bytes.is_empty(), "joint sketch trailing directory")
}

impl<'a> StatsView<'a> {
    pub fn program_sketch(
        &self,
        words: &[u32],
        bands: &[u16],
        ifd: u16,
        tile: u32,
    ) -> Option<&'a [u8]> {
        let mut bytes = self.programs.get(8..)?;
        while !bytes.is_empty() {
            let e;
            (e, bytes) = entry(bytes).ok()?;
            if !e
                .words
                .chunks_exact(4)
                .map(|w| u32le(w, 0))
                .eq(words.iter().copied())
                || !e
                    .bands
                    .chunks_exact(2)
                    .map(|b| u16le(b, 0))
                    .eq(bands.iter().copied())
            {
                continue;
            }
            let mut lo = 0;
            let mut hi = e.count();
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let r = e.record(mid);
                match id(r).cmp(&(ifd, tile)) {
                    std::cmp::Ordering::Equal => {
                        return slice(e.data, u32le(r, 8).into(), u32le(r, 12).into()).ok();
                    }
                    std::cmp::Ordering::Less => lo = mid + 1,
                    std::cmp::Ordering::Greater => hi = mid,
                }
            }
        }
        None
    }
}

pub fn append_programs(mut stats: Vec<u8>, programs: &[ProgramSketches]) -> Result<Vec<u8>> {
    let view = StatsView::parse(&stats)?;
    require(view.programs.is_empty(), "joint sketches already set")?;
    if programs.is_empty() {
        return Ok(stats);
    }
    require(programs.len() <= MAX_PROGRAMS, "too many joint programs")?;
    let mut sorted: Vec<_> = programs.iter().collect();
    sorted.sort_by_key(|p| (&p.words, &p.bands));
    require(
        sorted
            .windows(2)
            .all(|p| p[0].words != p[1].words || p[0].bands != p[1].bands),
        "duplicate joint program",
    )?;
    let mut out = Vec::from(*b"RGQ1");
    out.extend((sorted.len() as u16).to_le_bytes());
    out.extend([0; 2]);
    for p in sorted {
        require(
            !p.words.is_empty()
                && p.words.len() <= MAX_WORDS
                && (1..=256).contains(&p.bands.len())
                && !p.blocks.is_empty(),
            "joint program size",
        )?;
        let base = out.len();
        out.extend((p.words.len() as u16).to_le_bytes());
        out.extend((p.bands.len() as u16).to_le_bytes());
        out.extend(
            u32::try_from(p.blocks.len())
                .map_err(|_| WireError("joint block count"))?
                .to_le_bytes(),
        );
        out.extend([0; 8]);
        for w in &p.words {
            out.extend(w.to_le_bytes());
        }
        for b in &p.bands {
            out.extend(b.to_le_bytes());
        }
        pad8(&mut out);
        let mut offset = 0u32;
        for (&(ifd, tile), sketch) in &p.blocks {
            let len = u16::try_from(sketch.len()).map_err(|_| WireError("joint sketch length"))?;
            require(len != 0, "empty joint sketch encoding")?;
            out.extend(ifd.to_le_bytes());
            out.extend([0; 2]);
            out.extend(tile.to_le_bytes());
            out.extend(offset.to_le_bytes());
            out.extend(u32::from(len).to_le_bytes());
            offset = offset
                .checked_add(len.into())
                .ok_or(WireError("joint sketch offset"))?;
        }
        require(
            stats.len() as u64 + out.len() as u64 + u64::from(offset) + 7 <= MAX_STATS_BYTES as u64,
            "joint sketch catalog too large",
        )?;
        for sketch in p.blocks.values() {
            out.extend_from_slice(sketch);
        }
        pad8(&mut out);
        let len = (out.len() - base) as u32;
        put(&mut out, base + 8, len.to_le_bytes());
    }
    let flags = u16le(&stats, 6) | 8;
    let extent = u64le(&stats, 80) + out.len() as u64;
    put(&mut stats, 6, flags.to_le_bytes());
    put(&mut stats, 80, extent.to_le_bytes());
    put(&mut stats, 88, (out.len() as u32).to_le_bytes());
    stats.extend(out);
    let body = crc32c(&stats[96..]);
    put(&mut stats, 36, body.to_le_bytes());
    let header = crc32c(&stats[..92]);
    put(&mut stats, 92, header.to_le_bytes());
    StatsView::parse(&stats)?;
    Ok(stats)
}

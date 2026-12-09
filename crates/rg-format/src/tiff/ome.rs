//! Physical-plane preview and XML-mapped single-series locator.
use super::{
    ifd::{Array, Directory, DirectoryWalker, Header, Invalid, NeedRange, Result, WalkError},
    ome_xml::{Pixels, Run},
};
use rg_core::{AxesDesc, BlockLoc, ImageMeta, LevelMeta, ObjectFetchMode, ObjectId, TableId};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct OmeLocator {
    object: ObjectId,
    reader: DirectoryWalker,
    header: Header,
    meta: ImageMeta,
    // Logical planes can be sparse (explicit TiffData runs).
    levels: Vec<BTreeMap<u64, TableId>>,
    tables: Vec<(Array, Array)>,
}

impl DirectoryWalker {
    /// Preview physical IFD0 independently of its eventual logical T/C/Z.
    /// Returns base and coarsest level only. Tag 330 lists children finest first.
    pub fn preview(&self, object: ObjectId) -> Result<OmeLocator> {
        let h = self.header()?;
        let root = self.directory(h, h.first)?;
        let mut coarse = None;
        if let Some(a) = root.sub {
            let p = a.get(self, h, a.n - 1, 0)?;
            if p == h.first {
                return Err(Invalid("cyclic SubIFD"));
            }
            coarse = Some(self.directory(h, p)?);
        } else {
            let mut seen = BTreeSet::from([h.first]);
            let mut next = root.next;
            while next != 0 {
                if !seen.insert(next) {
                    return Err(Invalid("cyclic IFD chain"));
                }
                let d = self.directory(h, next)?;
                if d.reduced
                    && coarse
                        .as_ref()
                        .is_none_or(|c: &Directory| (d.width, d.height) < (c.width, c.height))
                {
                    coarse = Some(d.clone());
                }
                if !d.reduced && coarse.is_some() {
                    break;
                }
                next = d.next;
            }
        }
        let mut dirs = vec![root];
        if let Some(d) = coarse {
            dirs.push(d)
        }
        OmeLocator::build(self, h, object, AxesDesc::SINGLE, [1.; 3], [(0, dirs)])
    }

    /// Project the first OME Pixels series onto canonical T/C/Z planes. IFD
    /// numbers in TiffData refer to the primary chain, including legacy overviews.
    pub fn ome_locator(&self, object: ObjectId) -> Result<OmeLocator> {
        let h = self.header()?;
        let first = self.directory(h, h.first)?;
        let xml = first
            .description
            .ok_or(Invalid("missing OME description"))?;
        let p = Pixels::parse(self.read(xml.start, xml.n, 0)?, first.samples)?;
        let mut bases = Vec::new();
        let mut numbered = BTreeMap::new();
        let mut legacy: BTreeMap<(u32, u32), Vec<Directory>> = BTreeMap::new();
        let mut seen = BTreeSet::new();
        let mut at = h.first;
        let mut index = 0u64;
        while at != 0 {
            if !seen.insert(at) {
                return Err(Invalid("duplicate IFD pointer"));
            }
            let d = self.directory(h, at)?;
            at = d.next;
            if d.reduced {
                legacy.entry((d.width, d.height)).or_default().push(d);
            } else {
                numbered.insert(index, bases.len());
                let children = d.sub;
                let mut dirs = vec![d];
                if let Some(a) = children {
                    for i in 0..a.n {
                        let child = a.get(self, h, i, 4096)?;
                        if !seen.insert(child) {
                            return Err(Invalid("duplicate SubIFD pointer"));
                        }
                        dirs.push(self.directory(h, child)?);
                    }
                }
                bases.push(dirs);
            }
            index += 1;
        }
        for group in legacy.into_values().rev() {
            if group.len() != bases.len() {
                return Err(Invalid("ambiguous legacy overview planes"));
            }
            for (dirs, overview) in bases.iter_mut().zip(group) {
                dirs.push(overview)
            }
        }
        let mut mapped = BTreeMap::new();
        let mut used = BTreeSet::new();
        for run in if p.runs.is_empty() {
            std::slice::from_ref(&DEFAULT_RUN)
        } else {
            &p.runs
        } {
            let begin = p.ordinal(run.first)?;
            let start = *numbered
                .get(&u64::from(run.ifd.unwrap_or(0)))
                .ok_or(Invalid("TiffData IFD"))?;
            let remaining = p.axes.planes() - begin;
            let count = run.count.map(u64::from).unwrap_or_else(|| {
                if run.ifd.is_some() {
                    1
                } else {
                    remaining.min((bases.len() - start) as u64)
                }
            });
            if count > remaining || count > (bases.len() - start) as u64 {
                return Err(Invalid("TiffData PlaneCount"));
            }
            for j in 0..count {
                let i = start + j as usize;
                if !used.insert(i) {
                    return Err(Invalid("duplicate mapped IFD"));
                }
                let dirs = std::mem::take(&mut bases[i]);
                if [dirs[0].width, dirs[0].height] != p.xy {
                    return Err(Invalid("Pixels and IFD dimensions disagree"));
                }
                if mapped.insert(p.canonical(begin + j), dirs).is_some() {
                    return Err(Invalid("overlapping TiffData runs"));
                }
            }
        }
        OmeLocator::build(self, h, object, p.axes, p.scale, mapped)
    }
}
const DEFAULT_RUN: Run = Run {
    ifd: None,
    first: [0; 3],
    count: None,
};

impl OmeLocator {
    fn build(
        reader: &DirectoryWalker,
        header: Header,
        object: ObjectId,
        axes: AxesDesc,
        scale: [f64; 3],
        planes: impl IntoIterator<Item = (u64, Vec<Directory>)>,
    ) -> Result<Self> {
        let mut loc = Self {
            object,
            reader: reader.clone(),
            header,
            meta: ImageMeta {
                axes,
                levels: Vec::new(),
            },
            levels: Vec::new(),
            tables: Vec::new(),
        };
        for (plane, dirs) in planes {
            let base = &dirs[0];
            let xy = [base.width, base.height];
            let components = (base.samples, base.sample_type);
            let mut previous = xy;
            let first = loc.levels.is_empty();
            if !first && dirs.len() != loc.levels.len() {
                return Err(Invalid("inconsistent pyramid depth"));
            }
            if dirs.len() > 65536 {
                return Err(Invalid("too many levels"));
            }
            for (level, d) in dirs.into_iter().enumerate() {
                if level > 0
                    && (d.width > previous[0]
                        || d.height > previous[1]
                        || [d.width, d.height] == previous)
                {
                    return Err(Invalid("unordered pyramid dimensions"));
                }
                if (d.samples, d.sample_type) != components {
                    return Err(Invalid("inconsistent pyramid samples"));
                }
                previous = [d.width, d.height];
                axes.planes()
                    .checked_mul(d.offsets.n)
                    .ok_or(Invalid("chunk count overflow"))?;
                let meta = LevelMeta {
                    shape: [axes.t, axes.c, axes.z, d.height, d.width],
                    chunk_shape: [1, 1, 1, d.th, d.tw],
                    samples_per_pixel: d.samples,
                    sample_type: d.sample_type,
                    scale_xyz: [
                        scale[0] * f64::from(xy[0]) / f64::from(d.width),
                        scale[1] * f64::from(xy[1]) / f64::from(d.height),
                        scale[2],
                    ],
                    translation_xyz: [0.; 3],
                };
                if first {
                    loc.meta.levels.push(meta);
                    loc.levels.push(BTreeMap::new());
                } else if loc.meta.levels[level] != meta {
                    return Err(Invalid("inconsistent plane layout"));
                }
                let id = TableId(
                    loc.tables
                        .len()
                        .try_into()
                        .map_err(|_| Invalid("too many tables"))?,
                );
                loc.tables.push((d.offsets, d.counts));
                loc.levels[level].insert(plane, id);
            }
        }
        if loc.levels.is_empty() {
            return Err(Invalid("empty OME series"));
        }
        Ok(loc)
    }
    /// Interned handle for the single TIFF object. Pending windows use this same object.
    pub fn object(&self) -> ObjectId {
        self.object
    }
    pub fn meta(&self) -> &ImageMeta {
        &self.meta
    }
    pub fn push(&mut self, offset: u64, bytes: Vec<u8>) -> Result<()> {
        self.reader.push(offset, bytes)
    }
    /// Missing offset and count windows can be fetched in the same network round.
    /// A window is clipped at its table's end. The returned ranges address this object's bytes.
    pub fn pending_ranges(
        &self,
        table: TableId,
        entry: u64,
        window: u64,
    ) -> Result<Vec<NeedRange>> {
        let &(a, b) = self
            .tables
            .get(table.0 as usize)
            .ok_or(Invalid("table id"))?;
        let mut ranges = Vec::new();
        for col in [a, b] {
            match col.get(&self.reader, self.header, entry, window) {
                Err(WalkError::NeedRange(r)) => ranges.push(r),
                Err(e) => return Err(e),
                Ok(_) => {}
            }
        }
        Ok(ranges)
    }
    /// Checked form distinguishes invalid pixel ranges from sparse blocks.
    pub fn try_locate(&self, level: u16, chunk: u64) -> Result<BlockLoc> {
        let level = usize::from(level);
        let Some(m) = self.meta.levels.get(level) else {
            return Ok(BlockLoc::Absent);
        };
        let tiles = u64::from(m.tiles_across()) * u64::from(m.tiles_down());
        let Some(&table) = self.levels[level].get(&(chunk / tiles)) else {
            return Ok(BlockLoc::Absent);
        };
        let entry = chunk % tiles;
        let (a, b) = self.tables[table.0 as usize];
        let get = |col: Array| col.get(&self.reader, self.header, entry, 0);
        match (get(a), get(b)) {
            (Ok(0), _) | (_, Ok(0)) => Ok(BlockLoc::Absent),
            (Ok(offset), Ok(len)) => {
                self.reader.check(offset, len)?;
                Ok(BlockLoc::Fetch {
                    object: self.object,
                    mode: ObjectFetchMode::Range { offset, len },
                })
            }
            (Err(WalkError::Invalid(e)), _) | (_, Err(WalkError::Invalid(e))) => Err(Invalid(e)),
            _ => Ok(BlockLoc::Pending { table, entry }),
        }
    }
    pub fn locate(&self, level: u16, chunk: u64) -> BlockLoc {
        self.try_locate(level, chunk).unwrap_or(BlockLoc::Absent)
    }
}

use super::{
    ChunkCodec, ChunkCompression, Crc32c,
    json::{self, Value},
    shard::{Entries, IndexLayout},
};
use crate::{
    BlockLocation, BlockSpec, CogIndex, FormatError, GeoKeys, Georef, IfdMeta, SampleLayout,
    TiffByteOrder,
};
use cogzilla_codec::{BlockLayout, PlanarConfig, Predictor};
use cogzilla_raster::{Affine2D, SampleType, is_geographic_epsg};
use rg_core::{ByteOrder, ObjectId};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::Arc,
};

type Result<T> = std::result::Result<T, FormatError>;
use FormatError::Zarr;

#[derive(Debug, Clone)]
struct Array {
    path: String,
    shape: Vec<u32>,
    chunk: Vec<u32>,
    chunk_grid: Vec<u32>,
    chunks_per_shard: Vec<u32>,
    shard_grid: Vec<u32>,
    y: usize,
    x: usize,
    object_base: u32,
    objects: u32,
    blocks: u32,
    geometry_blocks: u32,
    separator: char,
    key_prefix: bool,
    index: Option<IndexLayout>,
    codec: ChunkCodec,
    fill: Option<f64>,
    nodata: Option<f64>,
    layout: SampleLayout,
}

#[derive(Debug, Clone)]
enum Shard {
    Missing,
    Present(Entries),
}

#[derive(Debug, Clone)]
pub struct ZarrIndex {
    geometry: CogIndex,
    arrays: Vec<Array>,
    shards: BTreeMap<ObjectId, Shard>,
}

fn dimensions(v: &Value) -> Result<Vec<u32>> {
    let dims = v.as_array().ok_or(Zarr("expected shape"))?;
    if !(2..=32).contains(&dims.len()) {
        return Err(Zarr("unsupported array rank"));
    }
    dims.iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or(Zarr("invalid dimension"))
        })
        .collect()
}

fn product(dims: impl Iterator<Item = u32>) -> Result<u32> {
    let mut dims = dims;
    dims.try_fold(1u32, u32::checked_mul)
        .ok_or(Zarr("grid exceeds u32 address space"))
}

fn flatten(coords: &[u32], grid: &[u32]) -> Option<u32> {
    if coords.len() != grid.len() {
        return None;
    }
    coords.iter().zip(grid).try_fold(0u32, |n, (&c, &d)| {
        if c >= d {
            return None;
        }
        n.checked_mul(d)?.checked_add(c)
    })
}

fn unflatten(mut n: u32, shape: &[u32]) -> Vec<u32> {
    let mut coords = vec![0; shape.len()];
    for (v, &d) in coords.iter_mut().zip(shape).rev() {
        *v = n % d;
        n /= d;
    }
    coords
}

fn json_any(bytes: &[u8]) -> Result<Value> {
    if bytes.len() > 16 << 20 {
        return Err(Zarr("metadata exceeds size limit"));
    }
    json::parse(bytes)
}

fn json(bytes: &[u8]) -> Result<Value> {
    let v = json_any(bytes)?;
    if v["zarr_format"].as_u64() != Some(3) {
        return Err(Zarr("expected zarr_format 3"));
    }
    Ok(v)
}

pub(super) fn parse_v3_dtype(name: &str) -> Result<SampleType> {
    match name {
        "uint8" => Ok(SampleType::Uint8),
        "uint16" => Ok(SampleType::Uint16),
        "uint32" => Ok(SampleType::Uint32),
        "int8" => Ok(SampleType::Int8),
        "int16" => Ok(SampleType::Int16),
        "int32" => Ok(SampleType::Int32),
        "float32" => Ok(SampleType::Float32),
        "float64" => Ok(SampleType::Float64),
        _ => Err(Zarr("unsupported sample type")),
    }
}

pub(super) fn parse_v2_dtype(dtype: &str) -> Result<(SampleType, ByteOrder)> {
    let mut chars = dtype.chars();
    let order = match chars.next() {
        Some('<' | '|') => ByteOrder::Little,
        Some('>') => ByteOrder::Big,
        _ => return Err(Zarr("unsupported sample type")),
    };
    let sample = match chars.as_str() {
        "u1" => SampleType::Uint8,
        "i1" => SampleType::Int8,
        "u2" => SampleType::Uint16,
        "i2" => SampleType::Int16,
        "u4" => SampleType::Uint32,
        "i4" => SampleType::Int32,
        "f4" => SampleType::Float32,
        "f8" => SampleType::Float64,
        _ => return Err(Zarr("unsupported sample type")),
    };
    Ok((sample, order))
}

fn scalar(v: &Value) -> Result<Option<f64>> {
    if v.is_null() {
        return Ok(None);
    }
    let n = v
        .as_f64()
        .or_else(|| match v.as_str()? {
            "NaN" => Some(f64::NAN),
            "Infinity" => Some(f64::INFINITY),
            "-Infinity" => Some(f64::NEG_INFINITY),
            _ => None,
        })
        .ok_or(Zarr("invalid fill value"))?;
    Ok(Some(n))
}

pub(super) fn parse_hex_fill(hex: &str, dtype: SampleType) -> Result<f64> {
    match dtype {
        SampleType::Float32 if hex.len() == 8 => Ok(f64::from(f32::from_bits(
            u32::from_str_radix(hex, 16).map_err(|_| Zarr("invalid float32 fill bits"))?,
        ))),
        SampleType::Float64 if hex.len() == 16 => Ok(f64::from_bits(
            u64::from_str_radix(hex, 16).map_err(|_| Zarr("invalid float64 fill bits"))?,
        )),
        _ => Err(Zarr("invalid fill bits for dtype")),
    }
}

pub(super) fn validate_fill_value(n: f64, dtype: SampleType) -> Result<f64> {
    let valid = match dtype {
        SampleType::Int8 => f64::from(n as i8) == n,
        SampleType::Uint8 => f64::from(n as u8) == n,
        SampleType::Int16 => f64::from(n as i16) == n,
        SampleType::Uint16 => f64::from(n as u16) == n,
        SampleType::Int32 => f64::from(n as i32) == n,
        SampleType::Uint32 => f64::from(n as u32) == n,
        SampleType::Float32 => !n.is_finite() || (n as f32).is_finite(),
        SampleType::Float64 => true,
        _ => false,
    };
    if !valid {
        return Err(Zarr("fill value outside dtype range"));
    }
    Ok(if dtype == SampleType::Float32 {
        f64::from(n as f32)
    } else {
        n
    })
}

/// Numeric v3 arrays require a fill value representable by their declared
/// dtype. Rejecting malformed metadata here keeps absent chunks unambiguous.
fn fill_value(value: &Value, dtype: SampleType) -> Result<f64> {
    let n = if let Some(hex) = value.as_str().and_then(|s| s.strip_prefix("0x")) {
        parse_hex_fill(hex, dtype)?
    } else {
        scalar(value)?.ok_or(Zarr("numeric array requires a fill value"))?
    };
    validate_fill_value(n, dtype)
}

fn codecs(codecs: &Value, index: bool) -> Result<ChunkCodec> {
    let chain = codecs.as_array().ok_or(Zarr("missing codecs"))?;
    let (bytes, rest) = chain.split_first().ok_or(Zarr("missing bytes codec"))?;
    if bytes["name"] != "bytes" {
        return Err(Zarr("expected bytes codec; unsupported array transform"));
    }
    let endian = match bytes["configuration"]["endian"]
        .as_str()
        .unwrap_or("little")
    {
        "little" => ByteOrder::Little,
        "big" => ByteOrder::Big,
        _ => return Err(Zarr("invalid bytes endian")),
    };
    let mut result = ChunkCodec {
        endian,
        compression: ChunkCompression::None,
        crc32c: Crc32c::None,
    };
    for codec in rest {
        match codec["name"].as_str() {
            Some("crc32c") if result.crc32c == Crc32c::None => {
                result.crc32c = Crc32c::Outer;
            }
            Some(name)
                if !index
                    && result.compression == ChunkCompression::None
                    && ChunkCompression::from_v3_name(name).is_some() =>
            {
                result.compression = ChunkCompression::from_v3_name(name).unwrap();
                if result.crc32c == Crc32c::Outer {
                    result.crc32c = Crc32c::Inner;
                }
            }
            _ => return Err(Zarr("unsupported codec chain")),
        }
    }
    Ok(result)
}

fn path_ok(path: &str) -> bool {
    path.split('/')
        .all(|s| !s.is_empty() && s != "." && s != ".." && !s.contains(['\\', '?', '#', '%', ':']))
}

fn multiscales(attrs: &Value) -> &Value {
    let scales = attrs
        .get("multiscales")
        .unwrap_or(&attrs["ome"]["multiscales"]);
    scales.as_array().and_then(|a| a.first()).unwrap_or(scales)
}

fn datasets(group: &Value) -> Result<&[Value]> {
    if group["node_type"] != "group" {
        return Err(Zarr("expected multiscales group"));
    }
    let scales = multiscales(&group["attributes"]);
    let sets = scales
        .get("datasets")
        .or_else(|| scales.get("layout"))
        .and_then(Value::as_array)
        .ok_or(Zarr("missing multiscales datasets"))?;
    if sets.is_empty() || sets.len() > 256 {
        return Err(Zarr("invalid multiscale level count"));
    }
    Ok(sets)
}

fn dataset_path(dataset: &Value) -> Result<&str> {
    dataset
        .get("path")
        .or_else(|| dataset.get("asset"))
        .and_then(Value::as_str)
        .filter(|s| path_ok(s))
        .ok_or(Zarr("invalid dataset path"))
}

impl ZarrIndex {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let doc = json_any(bytes)?;
        match doc["zarr_format"].as_u64() {
            Some(2 | 3) => Self::build(vec![(String::new(), doc, Value::Null)], &Value::Null),
            _ => Err(Zarr("expected zarr_format 2 or 3")),
        }
    }

    pub fn dataset_paths(bytes: &[u8]) -> Result<Vec<String>> {
        datasets(&json(bytes)?)?
            .iter()
            .map(|d| dataset_path(d).map(str::to_owned))
            .collect()
    }

    /// Level metadata is keyed by the dataset path from the group's multiscales attribute.
    pub fn multiscale(group: &[u8], levels: &BTreeMap<String, Vec<u8>>) -> Result<Self> {
        let group = json(group)?;
        let mut sources = Vec::new();
        let mut seen = BTreeSet::new();
        for dataset in datasets(&group)? {
            let path = dataset_path(dataset)?;
            if !seen.insert(path) {
                return Err(Zarr("duplicate multiscale path"));
            }
            let bytes = levels.get(path).ok_or(Zarr("missing level metadata"))?;
            sources.push((path.to_owned(), json(bytes)?, dataset.clone()));
        }
        Self::build(sources, &group["attributes"])
    }

    fn build(sources: Vec<(String, Value, Value)>, group_attrs: &Value) -> Result<Self> {
        let mut arrays = Vec::new();
        let mut ifds = Vec::new();
        let mut object_count = 0u32;
        let mut common_epsg = None;
        let mut georef = Georef::None;
        for (path, doc, dataset) in sources {
            let base = object_count
                .checked_add(1)
                .ok_or(Zarr("too many shard objects"))?;
            let (array, ifd, epsg, spatial) = if doc["zarr_format"].as_u64() == Some(2) {
                Array::parse_v2(path, &doc, group_attrs, &dataset, base)?
            } else {
                Array::parse(path, &doc, group_attrs, &dataset, base)?
            };
            object_count = object_count
                .checked_add(array.objects)
                .ok_or(Zarr("too many shard objects"))?;
            if let Some(first) = ifds.first() {
                let first: &IfdMeta = first;
                if first.samples_per_pixel != ifd.samples_per_pixel
                    || first.sample_type != ifd.sample_type
                    || common_epsg != epsg
                {
                    return Err(Zarr("incompatible multiscale levels"));
                }
                if ifd.width > first.width || ifd.height > first.height {
                    return Err(Zarr("first dataset must be full resolution"));
                }
            } else {
                common_epsg = epsg;
                if spatial {
                    georef = Georef::Affine;
                }
            }
            arrays.push(array);
            ifds.push(ifd);
        }
        let mut geo_keys = GeoKeys::default();
        geo_keys.raster_type = Some(1);
        if let Some(epsg) = common_epsg {
            if is_geographic_epsg(epsg) {
                geo_keys.geographic_type = Some(epsg);
                geo_keys.model_type = Some(2);
            } else {
                geo_keys.projected_cs_type = Some(epsg);
                geo_keys.model_type = Some(1);
            }
        }
        let nodata = arrays[0].nodata;
        let geometry = CogIndex {
            byte_order: ifds[0].layout.byte_order,
            is_bigtiff: false,
            georef,
            rpc: None,
            main_ifd_offset: 0,
            ifd_offsets: Vec::new(),
            nodata: nodata.map(|v| v as f32),
            nodata_f64: nodata,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            scales: Vec::new(),
            offsets: Vec::new(),
            scales_f64: Vec::new(),
            offsets_f64: Vec::new(),
            band_metadata: Vec::new(),
            band_descriptions: Vec::new(),
            color_map: None,
            geo_keys,
            ifds: Arc::from(ifds),
        };
        Ok(Self {
            geometry,
            arrays,
            shards: BTreeMap::new(),
        })
    }

    pub fn geometry(&self) -> &CogIndex {
        &self.geometry
    }

    fn array_for(&self, object: ObjectId) -> Option<&Array> {
        let i = self
            .arrays
            .partition_point(|a| a.object_base <= object.0)
            .checked_sub(1)?;
        let a = &self.arrays[i];
        (object.0 - a.object_base < a.objects).then_some(a)
    }

    pub fn object_key(&self, object: ObjectId) -> Option<String> {
        let a = self.array_for(object)?;
        let mut key = String::new();
        if !a.path.is_empty() {
            key.push_str(&a.path);
            key.push('/');
        }
        if a.key_prefix {
            key.push('c');
            key.push(a.separator);
        }
        for (i, c) in unflatten(object.0 - a.object_base, &a.shard_grid)
            .iter()
            .enumerate()
        {
            if i > 0 {
                key.push(a.separator);
            }
            key.push_str(&c.to_string());
        }
        Some(key)
    }

    pub fn object_for_key(&self, key: &str) -> Option<ObjectId> {
        self.arrays.iter().find_map(|a| {
            let mut k = key;
            if !a.path.is_empty() {
                k = k.strip_prefix(&a.path)?.strip_prefix('/')?;
            }
            if a.key_prefix {
                k = k.strip_prefix('c')?.strip_prefix(a.separator)?;
            }
            let coords = k
                .split(a.separator)
                .map(|s| s.parse::<u32>().ok())
                .collect::<Option<Vec<_>>>()?;
            let object = ObjectId(a.object_base + flatten(&coords, &a.shard_grid)?);
            (self.object_key(object)?.as_str() == key).then_some(object)
        })
    }

    pub fn object_count(&self) -> u32 {
        self.arrays
            .last()
            .map_or(0, |a| a.object_base - 1 + a.objects)
    }

    pub fn index_range(&self, object: ObjectId, size: u64) -> Result<Range<u64>> {
        match self.array_for(object).ok_or(Zarr("unknown shard"))?.index {
            Some(index) => index.range(size),
            None => Ok(0..0),
        }
    }

    pub fn index_prefix(&self, object: ObjectId) -> Option<u32> {
        let index = self.array_for(object)?.index?;
        index.at_start.then(|| index.len() as u32)
    }

    fn parse_shard(&self, object: ObjectId, size: u64, bytes: &[u8]) -> Result<Entries> {
        let array = self.array_for(object).ok_or(Zarr("unknown shard"))?;
        let entries = match array.index {
            Some(index) => index.parse(size, bytes)?,
            None if bytes.is_empty() && size > 0 => vec![Some((
                0,
                u32::try_from(size).map_err(|_| Zarr("chunk exceeds u32 length"))?,
            ))],
            None => return Err(Zarr("invalid unsharded chunk")),
        };
        Ok(entries)
    }

    /// Publish only if every chunk has data. A later window may read any
    /// fill entry without issuing a data request to validate the snapshot.
    pub fn install_dense_shard(
        &mut self,
        object: ObjectId,
        size: u64,
        bytes: &[u8],
    ) -> Result<bool> {
        let entries = self.parse_shard(object, size, bytes)?;
        if entries.iter().any(Option::is_none) {
            return Ok(false);
        }
        self.shards.insert(object, Shard::Present(entries));
        Ok(true)
    }

    pub fn install_shard(&mut self, object: ObjectId, size: u64, bytes: &[u8]) -> Result<()> {
        let entries = self.parse_shard(object, size, bytes)?;
        self.shards.insert(object, Shard::Present(entries));
        Ok(())
    }

    /// Drop a cached page so planning can request its current index again.
    pub fn forget_shard(&mut self, object: ObjectId) {
        self.shards.remove(&object);
    }

    pub fn mark_missing(&mut self, object: ObjectId) -> Result<()> {
        self.array_for(object).ok_or(Zarr("unknown shard"))?;
        self.shards.insert(object, Shard::Missing);
        Ok(())
    }

    pub fn band(&self, level: u16, indices: &[u32]) -> Option<u16> {
        let a = self.arrays.get(usize::from(level))?;
        let dims = a.plane_dims(&a.shape);
        let flat = if indices.is_empty() {
            0
        } else {
            flatten(indices, &dims)?
        };
        u16::try_from(flat).ok()
    }

    /// Offset of this logical band within its decoded chunk.
    pub fn plane_for(&self, level: u16, band: u16) -> Option<u16> {
        let a = self.arrays.get(usize::from(level))?;
        let (_, plane) = a.chunk_plane(band)?;
        Some(plane)
    }

    /// Convert the geometry planner's logical band tile into a unique physical chunk index.
    pub fn physical_block(&self, level: u16, geometry_idx: u32) -> Option<u32> {
        let a = self.arrays.get(usize::from(level))?;
        let ifd = &self.geometry.ifds[usize::from(level)];
        if geometry_idx >= a.geometry_blocks {
            return None;
        }
        let spatial = ifd.tiles_across * ifd.tiles_down;
        let (group, _) = a.chunk_plane((geometry_idx / spatial) as u16)?;
        Some(group * spatial + geometry_idx % spatial)
    }

    pub fn block(&self, level: u16, bx: u32, by: u32, band: u16) -> Option<(u32, BlockLocation)> {
        let a = self.arrays.get(usize::from(level))?;
        if bx >= a.chunk_grid[a.x] || by >= a.chunk_grid[a.y] {
            return None;
        }
        let (group, _) = a.chunk_plane(band)?;
        let idx = (group * a.chunk_grid[a.y] + by) * a.chunk_grid[a.x] + bx;
        Some((idx, self.block_by_index(level, idx)?))
    }

    pub fn block_by_index(&self, level: u16, idx: u32) -> Option<BlockLocation> {
        let a = self.arrays.get(usize::from(level))?;
        if idx >= a.blocks {
            return None;
        }
        let bx = idx % a.chunk_grid[a.x];
        let row = idx / a.chunk_grid[a.x];
        let by = row % a.chunk_grid[a.y];
        let mut plane = row / a.chunk_grid[a.y];
        let mut object = 0u32;
        let mut entry = 0u32;
        let (mut object_stride, mut entry_stride) = (1, 1);
        // Unravel the logical plane while accumulating C-order shard and inner
        // addresses. All products were checked when this level was parsed.
        for axis in (0..a.shape.len()).rev() {
            let coord = if axis == a.x {
                bx
            } else if axis == a.y {
                by
            } else {
                let component = plane % a.chunk_grid[axis];
                plane /= a.chunk_grid[axis];
                component
            };
            let chunks = a.chunks_per_shard[axis];
            object += object_stride * (coord / chunks);
            entry += entry_stride * (coord % chunks);
            object_stride *= a.shard_grid[axis];
            entry_stride *= chunks;
        }
        let object = ObjectId(a.object_base + object);
        Some(match self.shards.get(&object) {
            None => BlockLocation::Unresolved {
                shard_key: self.object_key(object)?,
                object,
            },
            Some(Shard::Missing) => BlockLocation::Fill { value: a.fill },
            Some(Shard::Present(entries)) => match entries.get(entry as usize)? {
                Some((offset, len)) => BlockLocation::Data {
                    object,
                    offset: *offset,
                    len: *len,
                },
                None => BlockLocation::Fill { value: a.fill },
            },
        })
    }

    pub fn block_spec(&self, level: u16, idx: u32, nodata: Option<f64>) -> Option<BlockSpec> {
        let a = self.arrays.get(usize::from(level))?;
        if idx >= a.blocks {
            return None;
        }
        let effective_nodata =
            if nodata.is_some() && !same_opt_f64(nodata, self.geometry.nodata_f64) {
                nodata
            } else {
                a.nodata
            };
        let level = &self.geometry.ifds[usize::from(level)];
        let spec = BlockSpec {
            width: a.chunk[a.x],
            height: a.chunk[a.y],
            sample_type: level.sample_type,
            layout: a.layout,
            band_layout: level.band_layout(),
            encoding: crate::BlockEncoding::Chunk(a.codec.into()),
            predictor: crate::SampleEncoding::None,
            byte_order: a.codec.endian,
            interpretation: crate::SampleInterpretation::Gray,
            nodata: effective_nodata,
        };
        Some(spec)
    }
}

fn same_opt_f64(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x == y || (x.is_nan() && y.is_nan()),
        (None, None) => true,
        _ => false,
    }
}

fn spatial_axes(doc: &Value, group: &Value, rank: usize) -> Result<(usize, usize)> {
    let names = doc
        .get("dimension_names")
        .filter(|v| !v.is_null())
        .or_else(|| doc["attributes"].get("_ARRAY_DIMENSIONS"))
        .or_else(|| multiscales(group).get("axes"));
    let Some(names) = names else {
        return Ok((rank - 2, rank - 1));
    };
    let names = names
        .as_array()
        .filter(|v| v.len() == rank)
        .ok_or(Zarr("dimension_names rank mismatch"))?;
    let axis = |v: &Value| {
        v.as_str()
            .or_else(|| v["name"].as_str())
            .map(str::to_ascii_lowercase)
    };
    let xs = names
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            matches!(
                axis(v).as_deref(),
                Some("x" | "lon" | "longitude" | "easting")
            )
            .then_some(i)
        })
        .collect::<Vec<_>>();
    let ys = names
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            matches!(
                axis(v).as_deref(),
                Some("y" | "lat" | "latitude" | "northing")
            )
            .then_some(i)
        })
        .collect::<Vec<_>>();
    match (ys.as_slice(), xs.as_slice()) {
        ([y], [x]) if (*x == rank - 1 && *y == rank - 2) || (rank == 3 && *y == 0 && *x == 1) => {
            Ok((*y, *x))
        }
        _ => Err(Zarr("unsupported spatial axis order")),
    }
}

fn numbers<const N: usize>(v: &Value) -> Result<[f64; N]> {
    let values = v
        .as_array()
        .filter(|a| a.len() == N)
        .ok_or(Zarr("invalid spatial metadata length"))?;
    let mut out = [0.; N];
    for (i, n) in values.iter().enumerate() {
        out[i] = n
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or(Zarr("invalid spatial coordinate"))?;
    }
    Ok(out)
}

fn epsg(attrs: &Value, group: &Value) -> Result<Option<u16>> {
    for source in [attrs, group] {
        for key in [
            "proj:epsg",
            "epsg",
            "epsg_code",
            "proj:code",
            "crs",
            "spatial:crs",
            "proj:projjson",
        ] {
            let Some(value) = source.get(key) else {
                continue;
            };
            if value.is_null() {
                continue;
            }
            let id = value.get("id");
            if id.is_some_and(|id| id["authority"] != "EPSG") {
                return Err(Zarr("unsupported CRS authority"));
            }
            let code = id
                .and_then(|id| id.get("code"))
                .or(value.get("epsg"))
                .unwrap_or(value);
            let numeric = code
                .as_u64()
                .or_else(|| {
                    let text = code.as_str()?;
                    text.strip_prefix("EPSG:")
                        .or_else(|| text.strip_prefix("epsg:"))
                        .unwrap_or(text)
                        .parse()
                        .ok()
                })
                .and_then(|n| u16::try_from(n).ok())
                .ok_or(Zarr("invalid EPSG code"))?;
            return Ok(Some(numeric));
        }
    }
    Ok(None)
}

fn transform(
    attrs: &Value,
    group: &Value,
    dataset: &Value,
    shape: &[u32],
    y: usize,
    x: usize,
) -> Result<(Affine2D, bool)> {
    let parent_transform = multiscales(group)["coordinateTransformations"].as_array();
    for (a, parent) in [(attrs, None), (dataset, parent_transform), (group, None)] {
        for field in ["proj:transform", "spatial:transform", "affine", "transform"] {
            if let Some(v) = a.get(field) {
                let [a, b, c, d, e, f] = if v.as_array().is_some_and(|v| v.len() == 9) {
                    let [a, b, c, d, e, f, g, h, i] = numbers(v)?;
                    if [g, h, i] != [0., 0., 1.] {
                        return Err(Zarr("unsupported projective transform"));
                    }
                    [a, b, c, d, e, f]
                } else {
                    numbers(v)?
                };
                return Ok((Affine2D { a, b, c, d, e, f }, true));
            }
        }
        if let Some(v) = a.get("GeoTransform").or_else(|| a.get("geotransform")) {
            return Ok((Affine2D::from_gdal(numbers(v)?), true));
        }
        let transforms = a["coordinateTransformations"].as_array();
        if transforms.is_some() || parent.is_some() {
            let mut affine = Affine2D {
                a: 1.,
                b: 0.,
                c: 0.,
                d: 0.,
                e: 1.,
                f: 0.,
            };
            for transform in transforms.into_iter().chain(parent).flatten() {
                let kind = transform["type"]
                    .as_str()
                    .ok_or(Zarr("missing coordinate transform type"))?;
                let vector = transform[kind]
                    .as_array()
                    .filter(|v| v.len() == shape.len())
                    .ok_or(Zarr("invalid coordinate transform"))?;
                let (vx, vy) = (
                    vector[x].as_f64().ok_or(Zarr("invalid x transform"))?,
                    vector[y].as_f64().ok_or(Zarr("invalid y transform"))?,
                );
                match kind {
                    "scale" => {
                        affine.a *= vx;
                        affine.c *= vx;
                        affine.e *= vy;
                        affine.f *= vy;
                    }
                    "translation" => {
                        affine.c += vx;
                        affine.f += vy;
                    }
                    _ => return Err(Zarr("unsupported coordinate transform")),
                }
            }
            // NGFF transforms reference array indices at sample centers; the
            // renderer uses pixel edges throughout its geometry operations.
            affine.c -= 0.5 * affine.a;
            affine.f -= 0.5 * affine.e;
            return Ok((affine, true));
        }
        if let Some(bounds) = a
            .get("spatial:bbox")
            .or(a.get("proj:bbox"))
            .or(a.get("bounds"))
            .or(a.get("bbox"))
        {
            let [w, s, e, n] = numbers(bounds)?;
            if w >= e || s >= n {
                return Err(Zarr("invalid spatial bounds"));
            }
            return Ok((
                Affine2D::from_gdal([
                    w,
                    (e - w) / f64::from(shape[x]),
                    0.,
                    n,
                    0.,
                    (s - n) / f64::from(shape[y]),
                ]),
                true,
            ));
        }
    }
    Ok((Affine2D::from_gdal([0., 1., 0., 0., 0., 1.]), false))
}

impl Array {
    fn plane_dims(&self, shape: &[u32]) -> Vec<u32> {
        shape
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (i != self.x && i != self.y).then_some(n))
            .collect()
    }

    fn chunk_plane(&self, band: u16) -> Option<(u32, u16)> {
        let mut band = u32::from(band);
        let (mut group, mut plane) = (0, 0);
        let (mut group_stride, mut plane_stride) = (1, 1);
        for axis in (0..self.shape.len())
            .rev()
            .filter(|&i| i != self.x && i != self.y)
        {
            let coord = band % self.shape[axis];
            band /= self.shape[axis];
            let chunk = self.chunk[axis];
            group += group_stride * (coord / chunk);
            plane += plane_stride * (coord % chunk);
            group_stride *= self.chunk_grid[axis];
            plane_stride *= chunk;
        }
        (band == 0).then_some((group, plane as u16))
    }

    fn parse(
        path: String,
        doc: &Value,
        group: &Value,
        dataset: &Value,
        object_base: u32,
    ) -> Result<(Self, IfdMeta, Option<u16>, bool)> {
        if doc["node_type"] != "array" || doc["chunk_grid"]["name"] != "regular" {
            return Err(Zarr("expected regular v3 array"));
        }
        if doc["storage_transformers"]
            .as_array()
            .is_some_and(|v| !v.is_empty())
        {
            return Err(Zarr("unsupported storage transformer"));
        }
        let shape = dimensions(&doc["shape"])?;
        let outer = dimensions(&doc["chunk_grid"]["configuration"]["chunk_shape"])?;
        let (y, x) = spatial_axes(doc, group, shape.len())?;
        let attrs = &doc["attributes"];
        let encoding = &doc["chunk_key_encoding"];
        let key_prefix = match encoding["name"].as_str() {
            Some("default") => true,
            Some("v2") => false,
            _ => return Err(Zarr("unsupported chunk key encoding")),
        };
        let separator = match encoding["configuration"]["separator"].as_str() {
            None if key_prefix => '/',
            None => '.',
            Some("/") => '/',
            Some(".") => '.',
            _ => return Err(Zarr("unsupported key separator")),
        };
        let chain = doc["codecs"]
            .as_array()
            .ok_or(Zarr("expected codec chain"))?;
        let sharding = match chain {
            [only] if only["name"] == "sharding_indexed" => Some(&only["configuration"]),
            _ => None,
        };
        let chunk = match sharding {
            Some(cfg) => dimensions(&cfg["chunk_shape"])?,
            None => outer.clone(),
        };
        if chunk.len() != shape.len() || outer.len() != shape.len() {
            return Err(Zarr("chunk shape rank mismatch"));
        }
        let mut chunk_grid = Vec::new();
        let mut shard_grid = Vec::new();
        let mut chunks_per_shard = Vec::new();
        for (i, &n) in shape.iter().enumerate() {
            if outer[i] % chunk[i] != 0 {
                return Err(Zarr("shard shape must be a multiple of chunk shape"));
            }
            chunk_grid.push(n.div_ceil(chunk[i]));
            shard_grid.push(n.div_ceil(outer[i]));
            chunks_per_shard.push(outer[i] / chunk[i]);
        }
        let blocks = product(chunk_grid.iter().copied())?;
        let objects = product(shard_grid.iter().copied())?;
        let codec = codecs(sharding.map_or(&doc["codecs"], |c| &c["codecs"]), false)?;
        let index = match sharding {
            Some(config) => {
                let index_codecs = codecs(&config["index_codecs"], true)?;
                let at_start = match config["index_location"].as_str().unwrap_or("end") {
                    "start" => true,
                    "end" => false,
                    _ => return Err(Zarr("invalid shard index location")),
                };
                let index = IndexLayout {
                    entries: product(chunks_per_shard.iter().copied())?,
                    at_start,
                    endian: index_codecs.endian,
                    crc32c: index_codecs.has_crc32c(),
                };
                if index.len() > 64 << 20 {
                    return Err(Zarr("shard index exceeds metadata limit"));
                }
                Some(index)
            }
            None => None,
        };
        let sample_type = doc["data_type"]
            .as_str()
            .ok_or(Zarr("unsupported sample type"))
            .and_then(parse_v3_dtype)?;
        let plane_count = |dims: &[u32]| -> Result<u16> {
            let n = product(
                dims.iter()
                    .enumerate()
                    .filter_map(|(i, &n)| (i != x && i != y).then_some(n)),
            )?;
            u16::try_from(n).map_err(|_| Zarr("plane count exceeds u16"))
        };
        let bands = plane_count(&shape)?;
        let planes = plane_count(&chunk)?;
        let layout = if x == shape.len() - 1 && shape.len() > 2 {
            SampleLayout::PlaneSequential { planes }
        } else {
            SampleLayout::Interleaved { spp: planes }
        };
        let planar_config = if (0..shape.len()).any(|i| i != x && i != y && chunk_grid[i] > 1) {
            PlanarConfig::Planar
        } else {
            PlanarConfig::Chunky
        };
        let bytes: u64 = u64::from(chunk[x]) * u64::from(chunk[y]);
        if bytes
            .checked_mul(u64::from(planes) * sample_type.bytes_per_sample() as u64)
            .is_none_or(|n| n > u64::from(u32::MAX))
        {
            return Err(Zarr("decoded chunk exceeds u32 address space"));
        }
        let geometry_blocks = product(
            [
                chunk_grid[x],
                chunk_grid[y],
                if planar_config == PlanarConfig::Planar {
                    u32::from(bands)
                } else {
                    1
                },
            ]
            .into_iter(),
        )?;
        let byte_order = match codec.endian {
            ByteOrder::Little => TiffByteOrder::Little,
            ByteOrder::Big => TiffByteOrder::Big,
        };
        let geocode = epsg(attrs, group)?;
        let (pixel_to_crs, spatial) = transform(attrs, group, dataset, &shape, y, x)?;
        let crs_to_pixel = pixel_to_crs.invert().ok_or(Zarr("singular affine"))?;
        // Geometry only. The physical chunk's decoder is selected by block_spec.
        let layout_meta = BlockLayout {
            tile_width: chunk[x],
            tile_height: chunk[y],
            sample_type,
            samples_per_pixel: bands,
            planar_config,
            compression: cogzilla_codec::Compression::None,
            predictor: Predictor::None,
            byte_order,
            photometric: 1,
            extra_samples: vec![],
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: None,
        };
        // The geometry pass only needs to identify visible tiles. Actual ranges
        // are resolved on the physical chunk after the index fetch barrier.
        // geometry_tile_block_index recognizes this directory without expanding
        // the regular grid into one offset and byte count per tile.
        let ifd = IfdMeta {
            width: shape[x],
            height: shape[y],
            tile_width: chunk[x],
            tile_height: chunk[y],
            tiles_across: chunk_grid[x],
            tiles_down: chunk_grid[y],
            sample_type,
            samples_per_pixel: bands,
            planar_config,
            compression: layout_meta.compression,
            predictor: Predictor::None,
            photometric: 1,
            extra_samples: vec![],
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout: layout_meta,
            pixel_to_crs,
            crs_to_pixel,
            gcp_poly: None,
            tile_summary: None,
            tile_offsets: Box::new([0]),
            tile_byte_counts: Box::new([]),
        };
        let fill = Some(fill_value(&doc["fill_value"], sample_type)?);
        let nodata = scalar(
            attrs
                .get("_FillValue")
                .or(attrs.get("nodata"))
                .or(attrs.get("spatial:nodata"))
                .unwrap_or(&Value::Null),
        )?;
        Ok((
            Self {
                path,
                shape,
                chunk,
                chunk_grid,
                chunks_per_shard,
                shard_grid,
                y,
                x,
                object_base,
                objects,
                blocks,
                geometry_blocks,
                separator,
                key_prefix,
                index,
                codec,
                fill,
                nodata,
                layout,
            },
            ifd,
            geocode,
            spatial,
        ))
    }

    fn parse_v2(
        path: String,
        doc: &Value,
        group: &Value,
        dataset: &Value,
        object_base: u32,
    ) -> Result<(Self, IfdMeta, Option<u16>, bool)> {
        if let Some(order) = doc.get("order").filter(|v| !v.is_null())
            && order.as_str() != Some("C")
        {
            return Err(Zarr("unsupported array order"));
        }
        match doc.get("filters") {
            None | Some(Value::Null) => {}
            Some(v) => match v.as_array() {
                Some(a) if a.is_empty() => {}
                _ => return Err(Zarr("unsupported v2 filters")),
            },
        }
        let shape = dimensions(&doc["shape"])?;
        let chunk = dimensions(&doc["chunks"])?;
        if chunk.len() != shape.len() {
            return Err(Zarr("chunk shape rank mismatch"));
        }
        let (y, x) = spatial_axes(doc, group, shape.len())?;
        let attrs = &doc["attributes"];
        let separator = match doc.get("dimension_separator") {
            None | Some(Value::Null) => '.',
            Some(v) => match v.as_str() {
                Some(".") => '.',
                Some("/") => '/',
                _ => return Err(Zarr("unsupported key separator")),
            },
        };
        let (sample_type, endian) = doc["dtype"]
            .as_str()
            .ok_or(Zarr("unsupported sample type"))
            .and_then(parse_v2_dtype)?;
        let compression = match doc.get("compressor") {
            None | Some(Value::Null) => ChunkCompression::None,
            Some(comp) => {
                let id = comp["id"]
                    .as_str()
                    .ok_or(Zarr("unsupported v2 compressor"))?;
                ChunkCompression::from_v2_id(Some(id)).ok_or(Zarr("unsupported v2 compressor"))?
            }
        };
        let codec = ChunkCodec {
            endian,
            compression,
            crc32c: Crc32c::None,
        };
        let chunk_grid: Vec<u32> = shape
            .iter()
            .zip(&chunk)
            .map(|(&n, &c)| n.div_ceil(c))
            .collect();
        let chunks_per_shard = vec![1u32; shape.len()];
        let blocks = product(chunk_grid.iter().copied())?;
        let plane_count = |dims: &[u32]| -> Result<u16> {
            let n = product(
                dims.iter()
                    .enumerate()
                    .filter_map(|(i, &n)| (i != x && i != y).then_some(n)),
            )?;
            u16::try_from(n).map_err(|_| Zarr("plane count exceeds u16"))
        };
        let bands = plane_count(&shape)?;
        let planes = plane_count(&chunk)?;
        let layout = if x == shape.len() - 1 && shape.len() > 2 {
            SampleLayout::PlaneSequential { planes }
        } else {
            SampleLayout::Interleaved { spp: planes }
        };
        let planar_config = if (0..shape.len()).any(|i| i != x && i != y && chunk_grid[i] > 1) {
            PlanarConfig::Planar
        } else {
            PlanarConfig::Chunky
        };
        let bytes: u64 = u64::from(chunk[x]) * u64::from(chunk[y]);
        if bytes
            .checked_mul(u64::from(planes) * sample_type.bytes_per_sample() as u64)
            .is_none_or(|n| n > u64::from(u32::MAX))
        {
            return Err(Zarr("decoded chunk exceeds u32 address space"));
        }
        let geometry_blocks = product(
            [
                chunk_grid[x],
                chunk_grid[y],
                if planar_config == PlanarConfig::Planar {
                    u32::from(bands)
                } else {
                    1
                },
            ]
            .into_iter(),
        )?;
        let byte_order = match codec.endian {
            ByteOrder::Little => TiffByteOrder::Little,
            ByteOrder::Big => TiffByteOrder::Big,
        };
        let geocode = epsg(attrs, group)?;
        let (pixel_to_crs, spatial) = transform(attrs, group, dataset, &shape, y, x)?;
        let crs_to_pixel = pixel_to_crs.invert().ok_or(Zarr("singular affine"))?;
        // Geometry only. The physical chunk's decoder is selected by block_spec.
        let layout_meta = BlockLayout {
            tile_width: chunk[x],
            tile_height: chunk[y],
            sample_type,
            samples_per_pixel: bands,
            planar_config,
            compression: cogzilla_codec::Compression::None,
            predictor: Predictor::None,
            byte_order,
            photometric: 1,
            extra_samples: vec![],
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: None,
        };
        let ifd = IfdMeta {
            width: shape[x],
            height: shape[y],
            tile_width: chunk[x],
            tile_height: chunk[y],
            tiles_across: chunk_grid[x],
            tiles_down: chunk_grid[y],
            sample_type,
            samples_per_pixel: bands,
            planar_config,
            compression: layout_meta.compression,
            predictor: Predictor::None,
            photometric: 1,
            extra_samples: vec![],
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout: layout_meta,
            pixel_to_crs,
            crs_to_pixel,
            gcp_poly: None,
            tile_summary: None,
            tile_offsets: Box::new([0]),
            tile_byte_counts: Box::new([]),
        };
        let fill = if doc["fill_value"].is_null() {
            None
        } else {
            Some(fill_value(&doc["fill_value"], sample_type)?)
        };
        let nodata = scalar(
            attrs
                .get("_FillValue")
                .or(attrs.get("nodata"))
                .or(attrs.get("spatial:nodata"))
                .unwrap_or(&Value::Null),
        )?;
        Ok((
            Self {
                path,
                shape,
                chunk,
                shard_grid: chunk_grid.clone(),
                chunk_grid,
                chunks_per_shard,
                y,
                x,
                object_base,
                objects: blocks,
                blocks,
                geometry_blocks,
                separator,
                key_prefix: false,
                index: None,
                codec,
                fill,
                nodata,
                layout,
            },
            ifd,
            geocode,
            spatial,
        ))
    }
}

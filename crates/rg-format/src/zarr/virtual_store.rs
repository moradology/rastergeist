//! Adapter bridging `zarr-virtual` (Kerchunk v1 and Icechunk v1/v2 virtual Zarr stores)
//! into `rg-format` chunk layouts, byte ranges (`Range<u64>`), and `BlockSpec`s.

use std::ops::Range;

use crate::{BandLayout, BlockEncoding, SampleEncoding, SampleInterpretation};
use rg_core::ByteOrder;
use rg_core::SampleType;
pub use zarr_virtual::{
    ArrayMeta, ArrayOrder, ByteRange, Bytes, ChunkKeyEncoding, ChunkLocation, ChunkResolver,
    CodecSpec, EndpointPolicy, IcechunkStore, KerchunkStore, LocalTargets, MemoryStore, Origin,
    ReadLimits, Store, ZarrHierarchy, ZarrVersion,
};

use super::codec::{ChunkCodec, ChunkCompression, Crc32c};
use super::json::Value;
use super::meta::{
    nodata_attribute, parse_hex_fill, parse_v2_dtype, parse_v3_dtype, validate_fill_value,
};
use crate::{BlockSpec, FormatError, SampleLayout};

/// Reuse one manifest index and location buffer across viewport requests.
pub struct KerchunkViewport<'a, const N: usize> {
    index: zarr_virtual::KerchunkIndex<'a, N>,
    locations: Vec<Option<ChunkLocation>>,
    fill: Option<f64>,
}

impl<const N: usize> KerchunkViewport<'_, N> {
    /// Resolve in input order, including duplicate coordinates and holes.
    pub fn resolve_chunks(
        &mut self,
        coords: &[[u64; N]],
    ) -> Result<Vec<VirtualChunkRef>, FormatError> {
        self.index
            .resolve_coords_batch(coords, &mut self.locations)?;
        self.locations
            .drain(..)
            .map(|loc| VirtualChunkRef::from_location(loc, self.fill))
            .collect()
    }
}

/// Convert a `zarr-virtual` [`ByteRange`] into a standard half-open `Range<u64>`.
#[inline]
pub fn byte_range_to_std(range: ByteRange) -> Range<u64> {
    range.start()..range.end()
}

/// Resolved byte location for a single virtual Zarr chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VirtualChunkRef {
    /// Chunk bytes are embedded inline in the manifest (Kerchunk inline/base64 or Icechunk inline).
    Inline(Bytes),
    /// Chunk lives in the backing store at `key`, with an optional byte range (`None` = whole object).
    Store {
        key: String,
        range: Option<Range<u64>>,
    },
    /// Chunk lives in an external object at `uri`, with an optional byte range (`None` = whole object).
    External {
        uri: String,
        range: Option<Range<u64>>,
    },
    /// External chunk with a manifest-pinned validator (ETag or Last-Modified bound).
    #[cfg(feature = "format-virtual-zarr")]
    ValidatedExternal {
        uri: String,
        range: Option<Range<u64>>,
        validator: zarr_virtual::ChunkValidator,
    },
    /// Chunk is absent (hole) and should be materialized from the array's fill value.
    Fill { value: Option<u64> },
}

impl VirtualChunkRef {
    /// Translate a resolved `zarr-virtual` [`ChunkLocation`] into a [`VirtualChunkRef`].
    pub fn from_location(
        location: Option<ChunkLocation>,
        fill: Option<f64>,
    ) -> Result<Self, FormatError> {
        match location {
            None => Ok(Self::Fill {
                value: fill.map(f64::to_bits),
            }),
            Some(ChunkLocation::Inline(bytes)) => Ok(Self::Inline(bytes)),
            Some(ChunkLocation::Store { key, range }) => Ok(Self::Store {
                key: key.to_string(),
                range: range.map(byte_range_to_std),
            }),
            Some(ChunkLocation::External { uri, range }) => Ok(Self::External {
                uri: uri.to_string(),
                range: range.map(byte_range_to_std),
            }),
            #[cfg(feature = "format-virtual-zarr")]
            Some(ChunkLocation::ValidatedExternal {
                uri,
                range,
                validator,
            }) => Ok(Self::ValidatedExternal {
                uri: uri.to_string(),
                range: range.map(byte_range_to_std),
                validator,
            }),
            Some(_) => Err(FormatError::Zarr("unsupported virtual chunk location")),
        }
    }

    /// Fill value as `f64` when this reference is [`Self::Fill`].
    #[inline]
    pub fn fill_value(&self) -> Option<f64> {
        match *self {
            Self::Fill { value } => value.map(f64::from_bits),
            _ => None,
        }
    }
}

/// `rg-format` chunk geometry and codec descriptor derived from a `zarr-virtual` [`ArrayMeta`].
///
/// Works identically for Zarr v2 and v3 arrays opened from either [`KerchunkStore`] or
/// [`IcechunkStore`].
#[derive(Debug, Clone)]
pub struct VirtualArrayLayout {
    path: String,
    version: ZarrVersion,
    shape: Vec<u32>,
    chunk_shape: Vec<u32>,
    chunk_grid: Vec<u32>,
    y: usize,
    x: usize,
    sample_type: SampleType,
    codec: ChunkCodec,
    layout: SampleLayout,
    band_layout: BandLayout,
    chunk_key: ChunkKeyEncoding,
    fill_value: Option<f64>,
    nodata: Option<f64>,
}

fn dims_to_u32(dims: &[u64]) -> Result<Vec<u32>, FormatError> {
    if !(2..=32).contains(&dims.len()) {
        return Err(FormatError::Zarr("unsupported array rank"));
    }
    dims.iter()
        .map(|&n| {
            u32::try_from(n)
                .ok()
                .filter(|&v| v > 0)
                .ok_or(FormatError::Zarr("invalid dimension"))
        })
        .collect()
}

fn spatial_axes_from_names(
    names: Option<&[Option<String>]>,
    rank: usize,
) -> Result<(usize, usize), FormatError> {
    let Some(names) = names else {
        return Ok((rank - 2, rank - 1));
    };
    if names.len() != rank {
        return Err(FormatError::Zarr("dimension_names rank mismatch"));
    }
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let Some(name) = name.as_deref() else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if matches!(lower.as_str(), "x" | "lon" | "longitude" | "easting") {
            xs.push(i);
        } else if matches!(lower.as_str(), "y" | "lat" | "latitude" | "northing") {
            ys.push(i);
        }
    }
    if xs.is_empty() && ys.is_empty() {
        return Ok((rank - 2, rank - 1));
    }
    match (ys.as_slice(), xs.as_slice()) {
        ([y], [x]) if (*x == rank - 1 && *y == rank - 2) || (rank == 3 && *y == 0 && *x == 1) => {
            Ok((*y, *x))
        }
        _ => Err(FormatError::Zarr("unsupported spatial axis order")),
    }
}

fn parse_v3_codec_specs(specs: &[CodecSpec]) -> Result<ChunkCodec, FormatError> {
    let (bytes, rest) = specs
        .split_first()
        .ok_or(FormatError::Zarr("missing bytes codec"))?;
    if bytes.name != "bytes" {
        return Err(FormatError::Zarr(
            "expected bytes codec; unsupported array transform",
        ));
    }
    let endian = match bytes
        .configuration
        .get("endian")
        .and_then(|v| v.as_str())
        .unwrap_or("little")
    {
        "little" => ByteOrder::Little,
        "big" => ByteOrder::Big,
        _ => return Err(FormatError::Zarr("invalid bytes endian")),
    };
    let mut result = ChunkCodec {
        endian,
        compression: ChunkCompression::None,
        crc32c: Crc32c::None,
    };
    for codec in rest {
        match codec.name.as_str() {
            "crc32c" if result.crc32c == Crc32c::None => {
                result.crc32c = Crc32c::Outer;
            }
            name if result.compression == ChunkCompression::None
                && ChunkCompression::from_v3_name(name).is_some() =>
            {
                result.compression = ChunkCompression::from_v3_name(name).unwrap();
                if result.crc32c == Crc32c::Outer {
                    result.crc32c = Crc32c::Inner;
                }
            }
            _ => return Err(FormatError::Zarr("unsupported codec chain")),
        }
    }
    Ok(result)
}

fn parse_v2_codec_specs(specs: &[CodecSpec], endian: ByteOrder) -> Result<ChunkCodec, FormatError> {
    let compression = match specs {
        [] => ChunkCompression::None,
        [comp] => ChunkCompression::from_v2_id(Some(comp.name.as_str()))
            .ok_or(FormatError::Zarr("unsupported v2 compressor"))?,
        _ => return Err(FormatError::Zarr("unsupported v2 filters")),
    };
    Ok(ChunkCodec {
        endian,
        compression,
        crc32c: Crc32c::None,
    })
}

fn fill_from_json(
    value: Option<&serde_json::Value>,
    dtype: SampleType,
    version: ZarrVersion,
) -> Result<Option<f64>, FormatError> {
    let Some(v) = value.filter(|v| !v.is_null()) else {
        return match version {
            ZarrVersion::V2 => Ok(None),
            ZarrVersion::V3 => Err(FormatError::Zarr("numeric array requires a fill value")),
            _ => Err(FormatError::Zarr("unsupported Zarr version")),
        };
    };
    let n = if let Some(hex) = v.as_str().and_then(|s| s.strip_prefix("0x")) {
        parse_hex_fill(hex, dtype)?
    } else {
        v.as_f64()
            .or_else(|| match v.as_str()? {
                "NaN" => Some(f64::NAN),
                "Infinity" => Some(f64::INFINITY),
                "-Infinity" => Some(f64::NEG_INFINITY),
                _ => None,
            })
            .ok_or(FormatError::Zarr("invalid fill value"))?
    };
    Ok(Some(validate_fill_value(n, dtype)?))
}

/// A scalar attribute as the crate's own JSON value. Anything else maps to a value that no
/// numeric attribute accepts.
fn attribute_value(value: &serde_json::Value) -> Value {
    match value {
        serde_json::Value::Null => Value::Null,
        serde_json::Value::String(s) => Value::String(s.clone()),
        _ => value.as_f64().map_or(Value::Bool(false), Value::Number),
    }
}

impl VirtualArrayLayout {
    /// Build a [`VirtualArrayLayout`] from a `zarr-virtual` [`ArrayMeta`] and its array path
    /// within the store (empty string `""` for a root array).
    pub fn from_array_meta(path: impl Into<String>, meta: &ArrayMeta) -> Result<Self, FormatError> {
        if meta.order == Some(ArrayOrder::F) {
            return Err(FormatError::Zarr("unsupported Fortran array order"));
        }
        let shape = dims_to_u32(&meta.shape)?;
        let chunk_shape = dims_to_u32(&meta.chunk_shape)?;
        if chunk_shape.len() != shape.len() {
            return Err(FormatError::Zarr("chunk shape rank mismatch"));
        }
        let (y, x) = spatial_axes_from_names(meta.dimension_names.as_deref(), shape.len())?;
        let (sample_type, codec) = match meta.version {
            ZarrVersion::V3 => {
                let sample_type = parse_v3_dtype(&meta.data_type)?;
                let codec = parse_v3_codec_specs(&meta.codecs)?;
                (sample_type, codec)
            }
            ZarrVersion::V2 => {
                let (sample_type, endian) = parse_v2_dtype(&meta.data_type)?;
                let codec = parse_v2_codec_specs(&meta.codecs, endian)?;
                (sample_type, codec)
            }
            _ => return Err(FormatError::Zarr("unsupported Zarr version")),
        };
        let chunk_grid: Vec<u32> = shape
            .iter()
            .zip(&chunk_shape)
            .map(|(&s, &c)| s.div_ceil(c))
            .collect();
        let planes_u32 = chunk_shape
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (i != x && i != y).then_some(n))
            .try_fold(1u32, u32::checked_mul)
            .ok_or(FormatError::Zarr("plane count exceeds u32"))?;
        let planes =
            u16::try_from(planes_u32).map_err(|_| FormatError::Zarr("plane count exceeds u16"))?;
        let layout = if x == shape.len() - 1 && shape.len() > 2 {
            SampleLayout::PlaneSequential { planes }
        } else {
            SampleLayout::Interleaved { spp: planes }
        };
        let band_layout = if (0..shape.len()).any(|i| i != x && i != y && chunk_grid[i] > 1) {
            BandLayout::Separate
        } else {
            BandLayout::Together
        };
        let decoded_bytes = u64::from(chunk_shape[x])
            .checked_mul(u64::from(chunk_shape[y]))
            .and_then(|px| px.checked_mul(u64::from(planes)))
            .and_then(|s| s.checked_mul(sample_type.bytes_per_sample() as u64))
            .ok_or(FormatError::BlockTooLarge)?;
        if decoded_bytes > u64::from(u32::MAX) {
            return Err(FormatError::Zarr("decoded chunk exceeds u32 address space"));
        }
        let fill_value = fill_from_json(meta.fill_value.as_ref(), sample_type, meta.version)?;
        let nodata = nodata_attribute(sample_type, |name| {
            meta.attributes.get(name).map(attribute_value)
        })?;
        let raw_path = path.into();
        let path = raw_path.trim_matches('/').to_string();
        Ok(Self {
            path,
            version: meta.version,
            shape,
            chunk_shape,
            chunk_grid,
            y,
            x,
            sample_type,
            codec,
            layout,
            band_layout,
            chunk_key: meta.chunk_key,
            fill_value,
            nodata,
        })
    }

    #[inline]
    pub fn path(&self) -> &str {
        &self.path
    }

    #[inline]
    pub fn version(&self) -> ZarrVersion {
        self.version
    }

    #[inline]
    pub fn shape(&self) -> &[u32] {
        &self.shape
    }

    #[inline]
    pub fn chunk_shape(&self) -> &[u32] {
        &self.chunk_shape
    }

    #[inline]
    pub fn chunk_grid(&self) -> &[u32] {
        &self.chunk_grid
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.shape[self.x]
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.shape[self.y]
    }

    #[inline]
    pub fn chunk_width(&self) -> u32 {
        self.chunk_shape[self.x]
    }

    #[inline]
    pub fn chunk_height(&self) -> u32 {
        self.chunk_shape[self.y]
    }

    #[inline]
    pub fn sample_type(&self) -> SampleType {
        self.sample_type
    }

    #[inline]
    pub fn codec(&self) -> ChunkCodec {
        self.codec
    }

    #[inline]
    pub fn layout(&self) -> SampleLayout {
        self.layout
    }

    #[inline]
    pub fn fill_value(&self) -> Option<f64> {
        self.fill_value
    }

    /// Nodata declared by the array's attributes. Unlike [`Self::fill_value`], which only
    /// materializes absent chunks, samples equal to this are invalid.
    #[inline]
    pub fn nodata(&self) -> Option<f64> {
        self.nodata
    }

    /// Build a [`BlockSpec`] ready to pass into [`crate::StreamBlockDecoder`].
    pub fn block_spec(&self, nodata: Option<f64>) -> BlockSpec {
        BlockSpec {
            width: self.chunk_width(),
            height: self.chunk_height(),
            sample_type: self.sample_type,
            layout: self.layout,
            band_layout: self.band_layout,
            encoding: BlockEncoding::Chunk(self.codec.into()),
            predictor: SampleEncoding::None,
            byte_order: self.codec.endian,
            interpretation: SampleInterpretation::Gray,
            nodata,
        }
    }

    /// Format the logical store key for chunk coordinates `coords` (e.g. `"temp/0.1"` or `"temp/c/0/1"`).
    pub fn chunk_key(&self, coords: &[u32]) -> Result<String, FormatError> {
        if coords.len() != self.chunk_grid.len() {
            return Err(FormatError::Zarr("chunk coordinate rank mismatch"));
        }
        for (&c, &bound) in coords.iter().zip(&self.chunk_grid) {
            if c >= bound {
                return Err(FormatError::Zarr("chunk coordinate out of bounds"));
            }
        }
        let coords_u64: Vec<u64> = coords.iter().map(|&c| u64::from(c)).collect();
        let rel = self.chunk_key.key(&coords_u64);
        Ok(if self.path.is_empty() {
            rel
        } else {
            format!("{}/{rel}", self.path)
        })
    }

    /// Resolve a single chunk's virtual reference via any [`ChunkResolver`]
    /// (`KerchunkStore`, `IcechunkStore`, `VirtualStore`, `DynChunkResolver`).
    pub async fn resolve_chunk<R: ChunkResolver>(
        &self,
        resolver: &R,
        coords: &[u32],
    ) -> Result<VirtualChunkRef, FormatError> {
        let key = self.chunk_key(coords)?;
        let loc = resolver.resolve(&key).await?;
        VirtualChunkRef::from_location(loc, self.fill_value)
    }

    /// Index this array once for repeated Kerchunk viewport lookups without formatting keys.
    pub fn kerchunk_viewport<'a, const N: usize>(
        &self,
        store: &'a KerchunkStore<impl Store>,
        hierarchy: &'a ZarrHierarchy,
    ) -> Result<KerchunkViewport<'a, N>, FormatError> {
        let array = hierarchy
            .array_ref(&self.path)
            .ok_or(FormatError::Zarr("missing virtual array"))?;
        Ok(KerchunkViewport {
            index: store.coordinate_index(array)?,
            locations: Vec::new(),
            fill: self.fill_value,
        })
    }

    /// Resolve an Icechunk viewport by coordinates with one manifest traversal.
    pub async fn resolve_icechunk_chunks<const N: usize>(
        &self,
        store: &IcechunkStore<impl Store>,
        coords: &[[u64; N]],
    ) -> Result<Vec<VirtualChunkRef>, FormatError> {
        let mut locations = Vec::new();
        store
            .resolve_coords_batch(&self.path, coords, &mut locations)
            .await?;
        locations
            .into_iter()
            .map(|loc| VirtualChunkRef::from_location(loc, self.fill_value))
            .collect()
    }

    /// Generic key-based fallback. For repeated viewports use [`Self::kerchunk_viewport`]
    /// or [`Self::resolve_icechunk_chunks`] to avoid allocating chunk keys.
    pub async fn resolve_chunks<R: ChunkResolver>(
        &self,
        resolver: &R,
        coords: &[&[u32]],
    ) -> Result<Vec<VirtualChunkRef>, FormatError> {
        let keys: Vec<String> = coords
            .iter()
            .map(|c| self.chunk_key(c))
            .collect::<Result<_, _>>()?;
        let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        let locs = resolver.resolve_many(&key_refs).await?;
        locs.into_iter()
            .map(|loc| VirtualChunkRef::from_location(loc, self.fill_value))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    use serde_json::json;

    use super::*;
    use crate::StreamBlockDecoder;

    fn block_on<F: Future>(fut: F) -> F::Output {
        fn raw_waker() -> RawWaker {
            fn clone(_: *const ()) -> RawWaker {
                raw_waker()
            }
            fn noop(_: *const ()) {}
            static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
            RawWaker::new(std::ptr::null(), &VTABLE)
        }
        let waker = unsafe { Waker::from_raw(raw_waker()) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = std::pin::pin!(fut);
        loop {
            match Pin::as_mut(&mut fut).poll(&mut cx) {
                Poll::Ready(out) => return out,
                Poll::Pending => panic!("in-memory future unexpectedly yielded Pending"),
            }
        }
    }

    fn make_blosc_stored(raw: &[u8], typesize: u8) -> Vec<u8> {
        let nbytes = raw.len() as u32;
        let cbytes = (16 + raw.len()) as u32;
        let mut out = Vec::with_capacity(cbytes as usize);
        out.extend_from_slice(&[2, 1, 0x02, typesize]);
        out.extend_from_slice(&nbytes.to_le_bytes());
        out.extend_from_slice(&nbytes.to_le_bytes());
        out.extend_from_slice(&cbytes.to_le_bytes());
        out.extend_from_slice(raw);
        out
    }

    #[test]
    fn kerchunk_v1_resolves_virtual_ranges_and_decodes_blosc_block_spec() {
        let chunk0_raw: Vec<u8> = (0u16..16).flat_map(u16::to_le_bytes).collect();
        let chunk0_blosc = make_blosc_stored(&chunk0_raw, 2);
        let prefix = vec![0xAA; 128];
        let mut granule = prefix.clone();
        granule.extend_from_slice(&chunk0_blosc);
        granule.extend_from_slice(&[0xBB; 64]);

        let mut backing = MemoryStore::new();
        backing.insert("data/granule.nc", granule);

        let manifest = json!({
            "version": 1,
            "templates": { "root": "data" },
            "refs": {
                ".zgroup": "{\"zarr_format\":2}",
                "temp/.zarray": json!({
                    "zarr_format": 2,
                    "shape": [8, 8],
                    "chunks": [4, 4],
                    "dtype": "<u2",
                    "order": "C",
                    "filters": null,
                    "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1},
                    "fill_value": 65535
                }).to_string(),
                "temp/.zattrs": "{\"_ARRAY_DIMENSIONS\":[\"y\",\"x\"]}",
                "temp/0.0": ["{{root}}/granule.nc", 128, chunk0_blosc.len()],
                "temp/0.1": ["{{root}}/granule.nc"],
                "temp/1.0": "base64:AQIDBA=="
            }
        });

        let store = KerchunkStore::builder(backing)
            .manifest_uri("manifest.json")
            .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
            .parse(&serde_json::to_vec(&manifest).unwrap())
            .unwrap();

        let hierarchy = block_on(store.open_hierarchy()).unwrap();
        let meta = hierarchy.array("temp").expect("temp array");
        let layout = VirtualArrayLayout::from_array_meta("temp", meta.meta()).unwrap();

        assert_eq!(layout.version(), ZarrVersion::V2);
        assert_eq!(layout.width(), 8);
        assert_eq!(layout.height(), 8);
        assert_eq!(layout.chunk_width(), 4);
        assert_eq!(layout.chunk_height(), 4);
        assert_eq!(layout.chunk_grid(), &[2, 2]);
        assert_eq!(layout.sample_type(), SampleType::Uint16);
        assert_eq!(layout.codec().compression, ChunkCompression::Blosc);
        assert_eq!(layout.codec().endian, ByteOrder::Little);
        assert_eq!(layout.fill_value(), Some(65535.0));

        let refs =
            block_on(layout.resolve_chunks(&store, &[&[0, 0], &[0, 1], &[1, 0], &[1, 1]])).unwrap();

        let mut viewport = layout.kerchunk_viewport::<2>(&store, &hierarchy).unwrap();
        assert_eq!(
            viewport
                .resolve_chunks(&[[0, 0], [0, 1], [1, 0], [1, 1]])
                .unwrap(),
            refs
        );
        assert!(viewport.resolve_chunks(&[[0, 0], [2, 0]]).is_err());
        assert_eq!(
            viewport.resolve_chunks(&[[1, 1], [0, 0], [1, 1]]).unwrap(),
            [refs[3].clone(), refs[0].clone(), refs[3].clone()]
        );
        assert!(viewport.resolve_chunks(&[]).unwrap().is_empty());

        // Byte-range reference -> External with exact Range<u64>
        assert_eq!(
            refs[0],
            VirtualChunkRef::External {
                uri: "data/granule.nc".to_string(),
                range: Some(128..128 + chunk0_blosc.len() as u64),
            }
        );
        // Whole-object reference -> External with range: None
        assert_eq!(
            refs[1],
            VirtualChunkRef::External {
                uri: "data/granule.nc".to_string(),
                range: None,
            }
        );
        // Inline base64 reference
        assert_eq!(
            refs[2],
            VirtualChunkRef::Inline(Bytes::from_static(&[1, 2, 3, 4]))
        );
        // Missing chunk -> Fill with array fill_value
        assert_eq!(refs[3].fill_value(), Some(65535.0));

        // End-to-end: fetch chunk (0, 0) from KerchunkStore and decode through StreamBlockDecoder
        let spec = layout.block_spec(Some(65535.0));
        let key = layout.chunk_key(&[0, 0]).unwrap();
        let got = block_on(store.get(&key, Default::default()))
            .unwrap()
            .expect("chunk 0.0");
        let mut decoder = StreamBlockDecoder::new(spec).unwrap();
        for piece in got.bytes.chunks(7) {
            decoder.push_bytes(piece).unwrap();
        }
        let decoded = decoder.finish().unwrap();
        assert_eq!(decoded.buf, chunk0_raw);
    }

    #[test]
    fn virtual_array_layout_rejects_fortran_order_and_supports_v3_zstd() {
        let f_manifest = json!({
            "version": 1,
            "refs": {
                ".zgroup": "{\"zarr_format\":2}",
                "f_arr/.zarray": json!({
                    "zarr_format": 2,
                    "shape": [4, 4],
                    "chunks": [4, 4],
                    "dtype": "<f4",
                    "order": "F",
                    "filters": null,
                    "compressor": null,
                    "fill_value": 0.0
                }).to_string()
            }
        });
        let f_store = KerchunkStore::builder(MemoryStore::new())
            .parse(&serde_json::to_vec(&f_manifest).unwrap())
            .unwrap();
        let f_hier = block_on(f_store.open_hierarchy()).unwrap();
        let f_meta = f_hier.array("f_arr").unwrap();
        assert!(VirtualArrayLayout::from_array_meta("f_arr", f_meta.meta()).is_err());

        // Zarr v3 array inside Kerchunk v1 manifest
        let v3_manifest = json!({
            "version": 1,
            "refs": {
                "zarr.json": json!({
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [3, 8, 8],
                    "dimension_names": ["band", "y", "x"],
                    "data_type": "float32",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3, 4, 4]}},
                    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                    "fill_value": "NaN",
                    "codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "blosc", "configuration": {"cname": "zstd", "clevel": 3, "shuffle": "shuffle", "typesize": 4}},
                        {"name": "crc32c"}
                    ]
                }).to_string(),
                "c/0/1/0": ["https://example.org/data.bin", 4096, 512]
            }
        });
        let v3_store = KerchunkStore::builder(MemoryStore::new())
            .parse(&serde_json::to_vec(&v3_manifest).unwrap())
            .unwrap();
        let v3_hier = block_on(v3_store.open_hierarchy()).unwrap();
        let v3_meta = v3_hier.array("").unwrap();
        let layout = VirtualArrayLayout::from_array_meta("", v3_meta.meta()).unwrap();
        assert_eq!(layout.version(), ZarrVersion::V3);
        assert_eq!(layout.layout(), SampleLayout::PlaneSequential { planes: 3 });
        assert_eq!(layout.codec().compression, ChunkCompression::Blosc);
        assert_eq!(layout.codec().crc32c, Crc32c::Outer);
        assert!(layout.fill_value().unwrap().is_nan());
        let resolved = block_on(layout.resolve_chunk(&v3_store, &[0, 1, 0])).unwrap();
        assert_eq!(
            resolved,
            VirtualChunkRef::External {
                uri: "https://example.org/data.bin".to_string(),
                range: Some(4096..4608),
            }
        );
    }

    #[test]
    fn nodata_attributes_match_the_direct_zarr_reader() {
        let nodata = |attributes: serde_json::Value| {
            let manifest = json!({
                "version": 1,
                "refs": {
                    "zarr.json": json!({
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [4, 4],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                        "chunk_key_encoding": {"name": "default"},
                        "fill_value": 0.0,
                        "attributes": attributes,
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
                    }).to_string()
                }
            });
            let store = KerchunkStore::builder(MemoryStore::new())
                .parse(&serde_json::to_vec(&manifest).unwrap())
                .unwrap();
            let hier = block_on(store.open_hierarchy()).unwrap();
            VirtualArrayLayout::from_array_meta("", hier.array("").unwrap().meta())
                .map(|layout| layout.nodata())
        };
        assert_eq!(nodata(json!({})).unwrap(), None);
        assert_eq!(nodata(json!({"_FillValue": -9999.0})).unwrap(), Some(-9999.0));
        assert_eq!(nodata(json!({"nodata": 7})).unwrap(), Some(7.0));
        assert_eq!(nodata(json!({"spatial:nodata": 8})).unwrap(), Some(8.0));
        assert_eq!(nodata(json!({"_FillValue": 1, "nodata": 2})).unwrap(), Some(1.0));
        assert!(nodata(json!({"_FillValue": "NaN"})).unwrap().unwrap().is_nan());
        // xarray writes v3 float attributes as base64 of the little-endian f64.
        assert!(nodata(json!({"_FillValue": "AAAAAAAA+H8="})).unwrap().unwrap().is_nan());
        assert_eq!(nodata(json!({"_FillValue": "AAAAAICHw8A="})).unwrap(), Some(-9999.0));
        // Compared at stored precision: the f64 text of an f32 sentinel names that f32.
        for text in [json!(12.1), json!("MzMzMzMzKEA="), json!("AAAAQDMzKEA=")] {
            for name in ["_FillValue", "nodata", "spatial:nodata"] {
                assert_eq!(nodata(json!({name: text})).unwrap(), Some(f64::from(12.1f32)));
            }
        }
        // The usual short spelling of the lowest f32 is slightly beyond it.
        assert_eq!(nodata(json!({"_FillValue": -3.4028235e38})).unwrap(), Some(f64::from(f32::MIN)));
        // No f32 sample can equal a value that rounds to infinity.
        assert_eq!(nodata(json!({"nodata": 1e300})).unwrap(), Some(1e300));
        assert!(nodata(json!({"_FillValue": "not a number"})).is_err());
    }

    #[test]
    fn virtual_array_layout_validates_typed_fill_values() {
        for bad in [json!(256), json!(-1), json!("NaN")] {
            let manifest = json!({
                "version": 1,
                "refs": {
                    "zarr.json": json!({
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [4, 4],
                        "data_type": "uint8",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                        "chunk_key_encoding": {"name": "default"},
                        "fill_value": bad,
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
                    }).to_string()
                }
            });
            let store = KerchunkStore::builder(MemoryStore::new())
                .parse(&serde_json::to_vec(&manifest).unwrap())
                .unwrap();
            let hier = block_on(store.open_hierarchy()).unwrap();
            let meta = hier.array("").unwrap();
            assert!(
                VirtualArrayLayout::from_array_meta("", meta.meta()).is_err(),
                "uint8 fill_value {bad} must be rejected"
            );
        }

        // v3 hex float32 fill value and f32 rounding
        let hex_manifest = json!({
            "version": 1,
            "refs": {
                "zarr.json": json!({
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [4, 4],
                    "data_type": "float32",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                    "chunk_key_encoding": {"name": "default"},
                    "fill_value": "0x3fc00000",
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
                }).to_string()
            }
        });
        let hex_store = KerchunkStore::builder(MemoryStore::new())
            .parse(&serde_json::to_vec(&hex_manifest).unwrap())
            .unwrap();
        let hex_hier = block_on(hex_store.open_hierarchy()).unwrap();
        let hex_layout =
            VirtualArrayLayout::from_array_meta("", hex_hier.array("").unwrap().meta()).unwrap();
        assert_eq!(hex_layout.fill_value(), Some(1.5));

        // v2 null fill_value is preserved as None
        let v2_null = json!({
            "version": 1,
            "refs": {
                ".zgroup": "{\"zarr_format\":2}",
                "a/.zarray": json!({
                    "zarr_format": 2,
                    "shape": [4, 4],
                    "chunks": [4, 4],
                    "dtype": "|u1",
                    "order": "C",
                    "filters": null,
                    "compressor": null,
                    "fill_value": null
                }).to_string()
            }
        });
        let v2_store = KerchunkStore::builder(MemoryStore::new())
            .parse(&serde_json::to_vec(&v2_null).unwrap())
            .unwrap();
        let v2_hier = block_on(v2_store.open_hierarchy()).unwrap();
        let v2_layout =
            VirtualArrayLayout::from_array_meta("a", v2_hier.array("a").unwrap().meta()).unwrap();
        assert_eq!(v2_layout.fill_value(), None);
    }
}

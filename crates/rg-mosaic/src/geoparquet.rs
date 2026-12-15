//! Sans-IO STAC-GeoParquet catalog reader and row-group pruner backed by [`parqour`].
//!
//! Opens STAC-GeoParquet files from a speculative tail slice (or wave-closure async fetch),
//! prunes non-overlapping row groups using [`parqour::geoparquet::GeoParquetSpatialIndex`]
//! and Parquet column min/max statistics (`eo:cloud_cover`, `datetime`) before any column
//! bytes are requested, projects only the required columns, scans string/numeric columns
//! zero-copy via [`parqour::DecodedColumn::iter_flat_str`], and materializes
//! [`crate::MosaicScene`] candidates in bottom-to-top painter order.

use std::cmp::Ordering;
use std::future::Future;
use std::ops::Range;

pub use parqour::WaveBudget;
use parqour::geoparquet::{BboxCols, GeoParquetSpatialIndex};
use parqour::{
    AdmittedRowGroup, ByteRange, DecodeOptions, DecodedColumn, DecodedRowGroup, FooterRequest,
    LogicalType, MemoryPool, Open, ParquetError, ParquetFile, PhysicalType, ReadError,
    RowGroupPlan, TimeUnit,
};
use rg_core::mercator::{CAP, EARTH_RADIUS, MAX_LAT};
use rg_plan::InputBinding;
use thiserror::Error;

use crate::MosaicScene;

/// Errors returned while opening, planning, or decoding a STAC-GeoParquet catalog.
#[derive(Debug, Error)]
pub enum CatalogError {
    #[error(transparent)]
    Parquet(#[from] ParquetError),
    #[error("required STAC-GeoParquet column missing: {}", path.join("."))]
    MissingColumn { path: Vec<String> },
    #[error("invalid catalog query: {0}")]
    InvalidQuery(&'static str),
    #[error("unexpected column type for `{column}`: {detail}")]
    InvalidColumnType { column: String, detail: String },
}

/// Errors returned by wave-closure async operations (`open_with`, `query_with`).
#[derive(Debug, Error)]
pub enum CatalogReadError<E> {
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error("transport fetch failed: {0}")]
    Fetch(E),
}

impl<E> From<ParquetError> for CatalogReadError<E> {
    fn from(err: ParquetError) -> Self {
        Self::Catalog(CatalogError::Parquet(err))
    }
}

impl<E> From<ReadError<E>> for CatalogReadError<E> {
    fn from(err: ReadError<E>) -> Self {
        match err {
            ReadError::Parquet(e) => Self::Catalog(CatalogError::Parquet(e)),
            ReadError::Fetch(e) => Self::Fetch(e),
        }
    }
}

/// Sync sans-IO result of opening a STAC-GeoParquet catalog from a tail slice.
#[derive(Debug)]
pub enum CatalogOpen {
    /// Tail slice contained the full Parquet footer and spatial index.
    Ready(Box<StacGeoParquetCatalog>),
    /// Tail slice was shorter than the Parquet footer; fetch [`CatalogFooterRequest::range`]
    /// and pass the bytes to [`CatalogFooterRequest::finish`].
    NeedFooter(CatalogFooterRequest),
}

/// Continuation returned by [`StacGeoParquetCatalog::open`] when the footer starts before the tail.
#[derive(Debug)]
pub struct CatalogFooterRequest {
    inner: FooterRequest,
}

impl CatalogFooterRequest {
    /// Exact byte range to fetch for the Parquet footer.
    #[inline]
    pub fn range(&self) -> ByteRange {
        self.inner.range()
    }

    /// Finish opening the catalog once [`Self::range`] has been fetched.
    pub fn finish(self, bytes: &[u8]) -> Result<StacGeoParquetCatalog, CatalogError> {
        let file = self.inner.finish(bytes)?;
        StacGeoParquetCatalog::from_parquet_file(file)
    }
}

/// One STAC asset `href` column to project from a STAC-GeoParquet catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetColumn {
    /// Logical asset key (e.g. `"visual"`, `"red"`, `"B04"`).
    pub key: String,
    /// Schema leaf path (e.g. `["assets", "visual", "href"]` or `["href"]`).
    pub path: Vec<String>,
}

impl AssetColumn {
    /// Standard STAC-GeoParquet asset `href` path: `assets.<key>.href`.
    pub fn stac(key: impl Into<String>) -> Self {
        let key = key.into();
        let path = vec!["assets".to_owned(), key.clone(), "href".to_owned()];
        Self { key, path }
    }

    /// Custom leaf column path for an asset `href`.
    pub fn path(key: impl Into<String>, path: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            key: key.into(),
            path: path.into_iter().map(Into::into).collect(),
        }
    }
}

/// Priority ordering applied to matching STAC scene candidates (best first).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CatalogSort {
    /// Lowest `eo:cloud_cover` first (`None` last), then newest `datetime` first, then `id`.
    #[default]
    LowestCloudThenNewest,
    /// Newest `datetime` first (`None` last), then lowest `eo:cloud_cover` first, then `id`.
    NewestThenLowestCloud,
    /// Preserve Parquet row-group / row order.
    FileOrder,
}

/// Viewport, quality, temporal, and asset projection filter for a STAC-GeoParquet query.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogQuery {
    /// Optional query viewport bbox `[west, south, east, north]` in the catalog's CRS
    /// (WGS84 degrees for standard STAC-GeoParquet; `west > east` denotes antimeridian wrap).
    pub bbox: Option<[f64; 4]>,
    /// Optional inclusive maximum `eo:cloud_cover` percentage (e.g. `20.0`).
    pub max_cloud_cover: Option<f64>,
    /// Optional inclusive UTC millisecond interval `(start_ms, end_ms)`.
    pub datetime_ms: Option<(Option<i64>, Option<i64>)>,
    /// Asset `href` columns to project and return.
    pub assets: Vec<AssetColumn>,
    /// When `true` (default), drop rows missing any requested asset `href`.
    pub require_all_assets: bool,
    /// Priority ordering of returned candidates (best first).
    pub sort: CatalogSort,
    /// Optional maximum number of candidates returned after sorting.
    pub limit: Option<usize>,
}

impl Default for CatalogQuery {
    fn default() -> Self {
        Self::new()
    }
}

impl CatalogQuery {
    /// Create an unfiltered query with default priority ordering ([`CatalogSort::LowestCloudThenNewest`]).
    pub fn new() -> Self {
        Self {
            bbox: None,
            max_cloud_cover: None,
            datetime_ms: None,
            assets: Vec::new(),
            require_all_assets: true,
            sort: CatalogSort::LowestCloudThenNewest,
            limit: None,
        }
    }

    /// Filter to scenes intersecting `[west, south, east, north]`.
    pub fn with_bbox(mut self, bbox: [f64; 4]) -> Self {
        self.bbox = Some(bbox);
        self
    }

    /// Filter to scenes with `eo:cloud_cover <= max_cloud_cover`.
    pub fn with_max_cloud_cover(mut self, max_cloud_cover: f64) -> Self {
        self.max_cloud_cover = Some(max_cloud_cover);
        self
    }

    /// Filter to scenes whose `datetime` falls within `[start_ms, end_ms]` (inclusive).
    pub fn with_datetime_ms(mut self, start_ms: Option<i64>, end_ms: Option<i64>) -> Self {
        self.datetime_ms = Some((start_ms, end_ms));
        self
    }

    /// Project a standard STAC-GeoParquet asset href (`assets.<key>.href`).
    pub fn with_stac_asset(mut self, key: impl Into<String>) -> Self {
        self.assets.push(AssetColumn::stac(key));
        self
    }

    /// Project an asset href at a custom schema path.
    pub fn with_asset(mut self, asset: AssetColumn) -> Self {
        self.assets.push(asset);
        self
    }

    /// Control whether rows missing any requested asset href are dropped.
    pub fn with_require_all_assets(mut self, require_all: bool) -> Self {
        self.require_all_assets = require_all;
        self
    }

    /// Set candidate priority sort order.
    pub fn with_sort(mut self, sort: CatalogSort) -> Self {
        self.sort = sort;
        self
    }

    /// Cap the number of returned candidates after sorting.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    fn validate(&self) -> Result<(), CatalogError> {
        if let Some([w, s, e, n]) = self.bbox
            && (!w.is_finite() || !s.is_finite() || !e.is_finite() || !n.is_finite() || s > n)
        {
            return Err(CatalogError::InvalidQuery(
                "bbox coordinates must be finite with south <= north",
            ));
        }
        if let Some(cap) = self.max_cloud_cover
            && !cap.is_finite()
        {
            return Err(CatalogError::InvalidQuery("max_cloud_cover must be finite"));
        }
        if let Some((Some(start), Some(end))) = self.datetime_ms
            && start > end
        {
            return Err(CatalogError::InvalidQuery(
                "datetime_ms start must be <= end",
            ));
        }
        Ok(())
    }
}

/// One resolved asset `(key, href)` materialized from a matching STAC row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneAsset {
    pub key: String,
    pub href: String,
}

/// One matching STAC item materialized from a STAC-GeoParquet catalog.
#[derive(Debug, Clone, PartialEq)]
pub struct StacSceneCandidate {
    pub id: String,
    /// Item bbox `[west, south, east, north]` in the catalog's CRS (WGS84 degrees for STAC).
    pub bbox: [f64; 4],
    /// UTC milliseconds since Unix epoch, when `datetime` is present and non-null.
    pub datetime_ms: Option<i64>,
    /// UTC milliseconds for `start_datetime`, when projected and non-null.
    pub start_datetime_ms: Option<i64>,
    /// UTC milliseconds for `end_datetime`, when projected and non-null.
    pub end_datetime_ms: Option<i64>,
    /// Cloud cover percentage (`eo:cloud_cover`), when present and non-null.
    pub cloud_cover: Option<f64>,
    /// Projected asset hrefs in the order requested by [`CatalogQuery::assets`].
    pub assets: Vec<SceneAsset>,
}

impl StacSceneCandidate {
    /// Look up a projected asset href by logical key.
    pub fn asset_href(&self, key: &str) -> Option<&str> {
        self.assets
            .iter()
            .find(|a| a.key == key)
            .map(|a| a.href.as_str())
    }

    /// Convert this scene's WGS84 `[west, south, east, north]` bbox to spherical Web Mercator
    /// (`EPSG:3857`) bounds `[min_x, min_y, max_x, max_y]`.
    ///
    /// Returns `None` for antimeridian-crossing (`west > east`) or degenerate boxes, matching
    /// `js/stac/mosaic.js::bboxTo3857` so [`MosaicScene::intersects`] remains conservative.
    pub fn bounds_3857(&self) -> Option<[f64; 4]> {
        bbox_4326_to_3857(self.bbox)
    }

    /// Materialize this candidate into an [`rg-mosaic`](crate) [`MosaicScene`].
    ///
    /// Assumes [`Self::bbox`] is in WGS84 degrees; for catalogs that may use a projected CRS,
    /// prefer [`CatalogSearchResult::to_mosaic_scenes`].
    pub fn to_mosaic_scene(&self, inputs: Vec<InputBinding>) -> MosaicScene {
        MosaicScene {
            inputs,
            bounds: self.bounds_3857(),
        }
    }
}

/// Result of querying a [`StacGeoParquetCatalog`].
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogSearchResult {
    /// Matching candidates ordered by [`CatalogQuery::sort`] (highest priority first).
    pub candidates: Vec<StacSceneCandidate>,
    /// Total row groups in the Parquet file.
    pub total_row_groups: usize,
    /// Row groups skipped by spatial / statistics pruning without fetching column bytes.
    pub pruned_row_groups: usize,
    /// Row groups actually fetched and scanned.
    pub scanned_row_groups: usize,
    /// Whether the catalog's geometry CRS is geographic WGS84/CRS84.
    ///
    /// When `false` (projected / non-WGS84 CRS), [`Self::to_mosaic_scenes`] emits conservative
    /// `bounds: None` instead of interpreting projected coordinates as WGS84 degrees.
    pub geographic: bool,
}

impl CatalogSearchResult {
    /// Materialize matching candidates into [`MosaicScene`]s in **bottom-to-top painter order**.
    ///
    /// [`Self::candidates`] is ordered highest-priority first, while [`MosaicScene`] slices are
    /// ordered bottom-to-top (last scene painted on top), so this reverses the candidate order.
    /// When [`Self::geographic`] is `false`, each scene receives `bounds: None` so
    /// `MosaicPlanner` never culls visible scenes using mis-projected bounds.
    pub fn to_mosaic_scenes(
        &self,
        mut bind: impl FnMut(&StacSceneCandidate) -> Vec<InputBinding>,
    ) -> Vec<MosaicScene> {
        self.candidates
            .iter()
            .rev()
            .map(|candidate| MosaicScene {
                inputs: bind(candidate),
                bounds: self.geographic.then(|| candidate.bounds_3857()).flatten(),
            })
            .collect()
    }
}

/// Resolved leaf column indices for one [`CatalogQuery`] projection.
#[derive(Debug, Clone)]
pub struct ProjectedColumns {
    id_leaf: usize,
    bbox_cols: BboxCols,
    datetime_leaf: Option<usize>,
    start_datetime_leaf: Option<usize>,
    end_datetime_leaf: Option<usize>,
    cloud_cover_leaf: Option<usize>,
    asset_leaves: Vec<(String, usize)>,
    all_leaves: Vec<usize>,
}

impl ProjectedColumns {
    /// Sorted, deduplicated Parquet leaf indices that must be planned and fetched.
    #[inline]
    pub fn leaves(&self) -> &[usize] {
        &self.all_leaves
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DatetimeEncoding {
    Timestamp(TimeUnit),
    Rfc3339String,
    Unsupported,
}

/// Opened STAC-GeoParquet catalog ready for sans-IO row-group pruning and column projection.
#[derive(Debug)]
pub struct StacGeoParquetCatalog {
    file: ParquetFile,
    spatial: GeoParquetSpatialIndex,
    id_leaf: usize,
    bbox_cols: BboxCols,
    datetime_leaf: Option<usize>,
    datetime_encoding: DatetimeEncoding,
    start_datetime_leaf: Option<usize>,
    start_datetime_encoding: DatetimeEncoding,
    end_datetime_leaf: Option<usize>,
    end_datetime_encoding: DatetimeEncoding,
    cloud_cover_leaf: Option<usize>,
    geographic: bool,
}

impl StacGeoParquetCatalog {
    /// Default speculative tail read size in bytes (re-exported from [`ParquetFile::TAIL_HINT`]).
    pub const TAIL_HINT: u64 = ParquetFile::TAIL_HINT;

    /// Compute the speculative tail byte range for a file of `file_len` bytes.
    #[inline]
    pub fn tail_range(file_len: u64, hint: u64) -> ByteRange {
        ParquetFile::tail_range(file_len, hint)
    }

    /// Open a STAC-GeoParquet catalog from a complete in-memory byte slice.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, CatalogError> {
        let file = ParquetFile::from_slice(bytes)?;
        Self::from_parquet_file(file)
    }

    /// Sync sans-IO open from a speculative `tail` slice of a `file_len`-byte file.
    pub fn open(tail: &[u8], file_len: u64) -> Result<CatalogOpen, CatalogError> {
        match ParquetFile::open(tail, file_len)? {
            Open::Ready(file) => Ok(CatalogOpen::Ready(Box::new(Self::from_parquet_file(file)?))),
            Open::NeedFooter(inner) => Ok(CatalogOpen::NeedFooter(CatalogFooterRequest { inner })),
        }
    }

    /// Async wave-closure open from a speculative `tail` slice, calling `fetch` at most once
    /// if the Parquet footer extends before `tail`.
    pub async fn open_with<B, E, F, Fut>(
        tail: &[u8],
        file_len: u64,
        fetch: F,
    ) -> Result<Self, CatalogReadError<E>>
    where
        B: AsRef<[u8]>,
        F: FnOnce(Vec<Range<u64>>) -> Fut,
        Fut: Future<Output = Result<Vec<B>, E>>,
    {
        let file = ParquetFile::open_with(tail, file_len, fetch).await?;
        Self::from_parquet_file(file).map_err(CatalogReadError::Catalog)
    }

    /// Wrap an already-opened [`ParquetFile`] and validate its STAC-GeoParquet schema.
    pub fn from_parquet_file(file: ParquetFile) -> Result<Self, CatalogError> {
        let meta = file.metadata();
        let spatial = GeoParquetSpatialIndex::from_meta_with_heuristic_bbox(meta)?;

        let id_leaf = file
            .leaf_index(&["id"])
            .map_err(|_| CatalogError::MissingColumn {
                path: vec!["id".to_owned()],
            })?;

        let bbox_cols = match spatial.bbox_cols() {
            Some(cols) => cols,
            None => resolve_conventional_bbox(&file)?,
        };

        let datetime_leaf = file.leaf_index(&["datetime"]).ok();
        let datetime_encoding = datetime_leaf.map_or(DatetimeEncoding::Unsupported, |leaf| {
            classify_datetime_leaf(meta, leaf)
        });
        let start_datetime_leaf = file.leaf_index(&["start_datetime"]).ok();
        let start_datetime_encoding = start_datetime_leaf
            .map_or(DatetimeEncoding::Unsupported, |leaf| {
                classify_datetime_leaf(meta, leaf)
            });
        let end_datetime_leaf = file.leaf_index(&["end_datetime"]).ok();
        let end_datetime_encoding = end_datetime_leaf
            .map_or(DatetimeEncoding::Unsupported, |leaf| {
                classify_datetime_leaf(meta, leaf)
            });
        let cloud_cover_leaf = file.leaf_index(&["eo:cloud_cover"]).ok();
        let geographic = spatial
            .crs_state()
            .is_none_or(|crs| crs.is_default_crs84() || crs.is_wgs84());

        Ok(Self {
            file,
            spatial,
            id_leaf,
            bbox_cols,
            datetime_leaf,
            datetime_encoding,
            start_datetime_leaf,
            start_datetime_encoding,
            end_datetime_leaf,
            end_datetime_encoding,
            cloud_cover_leaf,
            geographic,
        })
    }

    /// Whether this catalog's geometry CRS is geographic WGS84/CRS84.
    #[inline]
    pub fn is_geographic_wgs84(&self) -> bool {
        self.geographic
    }

    /// Borrow the underlying [`ParquetFile`].
    #[inline]
    pub fn file(&self) -> &ParquetFile {
        &self.file
    }

    /// Borrow the resolved [`GeoParquetSpatialIndex`].
    #[inline]
    pub fn spatial_index(&self) -> &GeoParquetSpatialIndex {
        &self.spatial
    }

    /// Total number of rows declared in the Parquet footer.
    #[inline]
    pub fn num_rows(&self) -> u64 {
        self.file.num_rows()
    }

    /// Total number of row groups in the Parquet file.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        self.file.num_row_groups()
    }

    /// Return the row-group indices that cannot be ruled out by footer spatial bounds
    /// (`GeoParquetSpatialIndex::intersecting_row_groups`) or column min/max statistics
    /// (`eo:cloud_cover`, `datetime`).
    ///
    /// Performs zero I/O; operates strictly on the already-parsed footer.
    pub fn candidate_row_groups(&self, query: &CatalogQuery) -> Result<Vec<usize>, CatalogError> {
        query.validate()?;
        let mut rgs: Vec<usize> = match query.bbox {
            Some(bbox) => self.spatial.intersecting_row_groups(bbox),
            None => (0..self.file.num_row_groups()).collect(),
        };

        if let (Some(max_cloud), Some(cloud_leaf)) = (query.max_cloud_cover, self.cloud_cover_leaf)
        {
            rgs.retain(|&rg| {
                self.file
                    .min_max::<f64>(rg, cloud_leaf)
                    .is_none_or(|(lo, _hi)| lo <= max_cloud)
            });
        }

        let has_interval_columns =
            self.start_datetime_leaf.is_some() || self.end_datetime_leaf.is_some();
        if let (Some((start_ms, end_ms)), Some(dt_leaf)) = (query.datetime_ms, self.datetime_leaf)
            && let DatetimeEncoding::Timestamp(unit) = self.datetime_encoding
        {
            rgs.retain(|&rg| {
                // Mirror js/stac/geoparquet.js: when start_datetime/end_datetime interval
                // columns exist and datetime has nulls, non-null datetime stats cannot prune.
                if has_interval_columns {
                    let null_count = self
                        .file
                        .metadata()
                        .row_groups()
                        .get(rg)
                        .and_then(|g| g.column(dt_leaf))
                        .and_then(|c| c.statistics())
                        .and_then(|s| s.null_count());
                    if null_count != Some(0) {
                        return true;
                    }
                }
                let Some((raw_lo, raw_hi)) = self.file.min_max::<i64>(rg, dt_leaf) else {
                    return true;
                };
                let lo_ms = timestamp_to_millis(raw_lo, unit);
                let hi_ms = timestamp_to_millis(raw_hi, unit);
                if let Some(end) = end_ms
                    && lo_ms > end
                {
                    return false;
                }
                if let Some(start) = start_ms
                    && hi_ms < start
                {
                    return false;
                }
                true
            });
        }

        Ok(rgs)
    }

    /// Resolve only the leaf column indices required to evaluate `query`.
    pub fn project(&self, query: &CatalogQuery) -> Result<ProjectedColumns, CatalogError> {
        query.validate()?;
        let mut all_leaves = vec![
            self.id_leaf,
            self.bbox_cols.xmin,
            self.bbox_cols.ymin,
            self.bbox_cols.xmax,
            self.bbox_cols.ymax,
        ];
        if let Some(dt) = self.datetime_leaf {
            all_leaves.push(dt);
        }
        let (start_datetime_leaf, end_datetime_leaf) = if query.datetime_ms.is_some() {
            if let Some(s) = self.start_datetime_leaf {
                all_leaves.push(s);
            }
            if let Some(e) = self.end_datetime_leaf {
                all_leaves.push(e);
            }
            (self.start_datetime_leaf, self.end_datetime_leaf)
        } else {
            (None, None)
        };
        if let Some(cc) = self.cloud_cover_leaf {
            all_leaves.push(cc);
        }
        let mut asset_leaves = Vec::with_capacity(query.assets.len());
        for asset in &query.assets {
            let path_refs: Vec<&str> = asset.path.iter().map(String::as_str).collect();
            let leaf =
                self.file
                    .leaf_index(&path_refs)
                    .map_err(|_| CatalogError::MissingColumn {
                        path: asset.path.clone(),
                    })?;
            asset_leaves.push((asset.key.clone(), leaf));
            all_leaves.push(leaf);
        }
        all_leaves.sort_unstable();
        all_leaves.dedup();
        Ok(ProjectedColumns {
            id_leaf: self.id_leaf,
            bbox_cols: self.bbox_cols,
            datetime_leaf: self.datetime_leaf,
            start_datetime_leaf,
            end_datetime_leaf,
            cloud_cover_leaf: self.cloud_cover_leaf,
            asset_leaves,
            all_leaves,
        })
    }

    /// Plan the exact byte ranges needed to read `projected` columns from `row_group`.
    pub fn plan_row_group(
        &self,
        row_group: usize,
        projected: &ProjectedColumns,
    ) -> Result<RowGroupPlan<'_>, CatalogError> {
        Ok(self.file.plan(row_group, projected.leaves())?)
    }

    /// Filter and materialize matching rows from a decoded row group into `out`.
    ///
    /// Scans `id`, `bbox`, `datetime`, `eo:cloud_cover`, and asset `href` columns using
    /// zero-copy flat iterators (`iter_flat_str`, `iter_flat_f64`, `iter_flat_i64`) so
    /// filtered-out rows incur zero `String` heap allocations.
    pub fn collect_row_group(
        &self,
        decoded: &DecodedRowGroup,
        projected: &ProjectedColumns,
        query: &CatalogQuery,
        out: &mut Vec<StacSceneCandidate>,
    ) -> Result<(), CatalogError> {
        let num_rows = usize::try_from(decoded.num_rows())
            .map_err(|_| CatalogError::InvalidQuery("row group row count exceeds usize"))?;
        if num_rows == 0 {
            return Ok(());
        }

        let id_col = required_decoded(decoded, projected.id_leaf, "id")?;
        let xmin_col = required_decoded(decoded, projected.bbox_cols.xmin, "bbox.xmin")?;
        let ymin_col = required_decoded(decoded, projected.bbox_cols.ymin, "bbox.ymin")?;
        let xmax_col = required_decoded(decoded, projected.bbox_cols.xmax, "bbox.xmax")?;
        let ymax_col = required_decoded(decoded, projected.bbox_cols.ymax, "bbox.ymax")?;

        let mut id_iter = id_col.iter_flat_str()?;
        let mut xmin_iter = xmin_col.iter_flat_f64()?;
        let mut ymin_iter = ymin_col.iter_flat_f64()?;
        let mut xmax_iter = xmax_col.iter_flat_f64()?;
        let mut ymax_iter = ymax_col.iter_flat_f64()?;

        let mut cloud_iter = match projected.cloud_cover_leaf {
            Some(leaf) => Some(required_decoded(decoded, leaf, "eo:cloud_cover")?.iter_flat_f64()?),
            None => None,
        };

        let mut dt_iter = DatetimeIter::open(
            decoded,
            projected.datetime_leaf,
            self.datetime_encoding,
            "datetime",
        )?;
        let mut start_dt_iter = DatetimeIter::open(
            decoded,
            projected.start_datetime_leaf,
            self.start_datetime_encoding,
            "start_datetime",
        )?;
        let mut end_dt_iter = DatetimeIter::open(
            decoded,
            projected.end_datetime_leaf,
            self.end_datetime_encoding,
            "end_datetime",
        )?;

        let mut asset_iters = Vec::with_capacity(projected.asset_leaves.len());
        for (key, leaf) in &projected.asset_leaves {
            let col = required_decoded(decoded, *leaf, key)?;
            asset_iters.push((key.as_str(), col.iter_flat_str()?));
        }

        let mut scratch_hrefs: Vec<(&str, &str)> = Vec::with_capacity(asset_iters.len());

        for _row in 0..num_rows {
            let id_opt = id_iter.next().transpose()?.flatten();
            let xmin = xmin_iter.next().flatten();
            let ymin = ymin_iter.next().flatten();
            let xmax = xmax_iter.next().flatten();
            let ymax = ymax_iter.next().flatten();
            let cloud = cloud_iter.as_mut().and_then(|it| it.next().flatten());
            let datetime_ms = dt_iter.next_millis()?;
            let start_datetime_ms = start_dt_iter.next_millis()?;
            let end_datetime_ms = end_dt_iter.next_millis()?;

            // Advance every asset iterator on every row to keep lockstep alignment,
            // borrowing `&str` slices directly from `ByteArrayBuffer` with zero allocations.
            scratch_hrefs.clear();
            let mut missing_asset = false;
            for (key, iter) in &mut asset_iters {
                match iter.next().transpose()?.flatten() {
                    Some(href) if !href.is_empty() => scratch_hrefs.push((*key, href)),
                    _ => missing_asset = true,
                }
            }

            let Some(id) = id_opt.filter(|s| !s.is_empty()) else {
                continue;
            };
            let (Some(w), Some(s), Some(e), Some(n)) = (xmin, ymin, xmax, ymax) else {
                continue;
            };
            if !w.is_finite() || !s.is_finite() || !e.is_finite() || !n.is_finite() || s > n {
                continue;
            }
            let item_bbox = [w, s, e, n];

            if let Some(qbbox) = query.bbox
                && !bboxes_intersect(item_bbox, qbbox, self.geographic)
            {
                continue;
            }

            if let Some(cap) = query.max_cloud_cover {
                match cloud {
                    Some(c) if c.is_finite() && c <= cap => {}
                    _ => continue,
                }
            }

            if let Some((q_start, q_end)) = query.datetime_ms {
                let (item_start, item_end) = match datetime_ms {
                    Some(ts) => (ts, ts),
                    None => match (start_datetime_ms, end_datetime_ms) {
                        (Some(s), Some(e)) if s <= e => (s, e),
                        _ => continue,
                    },
                };
                if let Some(start) = q_start
                    && item_end < start
                {
                    continue;
                }
                if let Some(end) = q_end
                    && item_start > end
                {
                    continue;
                }
            }

            if query.require_all_assets && missing_asset {
                continue;
            }

            let assets = scratch_hrefs
                .iter()
                .map(|&(key, href)| SceneAsset {
                    key: key.to_owned(),
                    href: href.to_owned(),
                })
                .collect();

            out.push(StacSceneCandidate {
                id: id.to_owned(),
                bbox: item_bbox,
                datetime_ms,
                start_datetime_ms,
                end_datetime_ms,
                cloud_cover: cloud.filter(|c| c.is_finite()),
                assets,
            });
        }

        Ok(())
    }

    /// Sort and truncate collected candidates according to `query`.
    pub fn finalize_candidates(
        mut candidates: Vec<StacSceneCandidate>,
        query: &CatalogQuery,
        total_row_groups: usize,
        scanned_row_groups: usize,
        geographic: bool,
    ) -> CatalogSearchResult {
        match query.sort {
            CatalogSort::LowestCloudThenNewest => {
                candidates.sort_by(cmp_lowest_cloud_then_newest);
            }
            CatalogSort::NewestThenLowestCloud => {
                candidates.sort_by(cmp_newest_then_lowest_cloud);
            }
            CatalogSort::FileOrder => {}
        }
        if let Some(limit) = query.limit {
            candidates.truncate(limit);
        }
        CatalogSearchResult {
            candidates,
            total_row_groups,
            pruned_row_groups: total_row_groups.saturating_sub(scanned_row_groups),
            scanned_row_groups,
            geographic,
        }
    }

    /// Execute `query` asynchronously using `parqour`'s wave-closure [`AdmittedRowGroup::decode_with`].
    ///
    /// Only surviving row groups from [`Self::candidate_row_groups`] are planned, admitted
    /// against `pool`, and fetched (one wave per surviving row group containing all projected
    /// column-chunk byte ranges).
    pub async fn query_with<B, E, F, Fut>(
        &self,
        query: &CatalogQuery,
        pool: &dyn MemoryPool,
        opts: &DecodeOptions<'_>,
        mut fetch: F,
    ) -> Result<CatalogSearchResult, CatalogReadError<E>>
    where
        B: AsRef<[u8]>,
        F: FnMut(Vec<Range<u64>>) -> Fut,
        Fut: Future<Output = Result<Vec<B>, E>>,
    {
        let rgs = self
            .candidate_row_groups(query)
            .map_err(CatalogReadError::Catalog)?;
        let projected = self.project(query).map_err(CatalogReadError::Catalog)?;
        let mut candidates = Vec::new();
        for &rg in &rgs {
            let admitted: AdmittedRowGroup<'_> = self
                .plan_row_group(rg, &projected)
                .map_err(CatalogReadError::Catalog)?
                .admit(pool)?;
            let decoded = admitted.decode_with(&mut fetch, opts).await?;
            self.collect_row_group(&decoded, &projected, query, &mut candidates)
                .map_err(CatalogReadError::Catalog)?;
        }
        Ok(Self::finalize_candidates(
            candidates,
            query,
            self.num_row_groups(),
            rgs.len(),
            self.geographic,
        ))
    }

    /// Fetch surviving groups in order, coalescing adjacent ranges within each group.
    /// The pool must admit the whole wave before I/O. A single oversized row group
    /// travels alone and can exceed the byte or range budget.
    pub async fn query_with_waves<B, E, F, Fut>(
        &self,
        query: &CatalogQuery,
        pool: &dyn MemoryPool,
        opts: &DecodeOptions<'_>,
        budget: WaveBudget,
        mut fetch: F,
    ) -> Result<CatalogSearchResult, CatalogReadError<E>>
    where
        B: AsRef<[u8]>,
        F: FnMut(Vec<Range<u64>>) -> Fut,
        Fut: Future<Output = Result<Vec<B>, E>>,
    {
        let rgs = self
            .candidate_row_groups(query)
            .map_err(CatalogReadError::Catalog)?;
        let projected = self.project(query).map_err(CatalogReadError::Catalog)?;
        let mut candidates = Vec::new();
        for wave in self
            .file
            .plan_waves(rgs.iter().copied(), projected.leaves(), budget)
        {
            for decoded in wave?.decode_with(pool, &mut fetch, opts).await? {
                self.collect_row_group(&decoded, &projected, query, &mut candidates)
                    .map_err(CatalogReadError::Catalog)?;
            }
        }
        Ok(Self::finalize_candidates(
            candidates,
            query,
            self.num_row_groups(),
            rgs.len(),
            self.geographic,
        ))
    }

    /// Execute `query` against a complete in-memory Parquet byte slice.
    pub fn query_slice(
        &self,
        bytes: &[u8],
        query: &CatalogQuery,
        opts: &DecodeOptions<'_>,
    ) -> Result<CatalogSearchResult, CatalogError> {
        let rgs = self.candidate_row_groups(query)?;
        let projected = self.project(query)?;
        let mut candidates = Vec::new();
        for &rg in &rgs {
            let decoded = self
                .file
                .decode_slice(rg, projected.leaves(), bytes, opts)?;
            self.collect_row_group(&decoded, &projected, query, &mut candidates)?;
        }
        Ok(Self::finalize_candidates(
            candidates,
            query,
            self.num_row_groups(),
            rgs.len(),
            self.geographic,
        ))
    }
}

fn required_decoded<'a>(
    decoded: &'a DecodedRowGroup,
    leaf: usize,
    name: &str,
) -> Result<&'a DecodedColumn, CatalogError> {
    decoded
        .column(leaf)
        .ok_or_else(|| CatalogError::MissingColumn {
            path: vec![name.to_owned()],
        })
}

fn resolve_conventional_bbox(file: &ParquetFile) -> Result<BboxCols, CatalogError> {
    let get = |field: &str| {
        file.leaf_index(&["bbox", field])
            .map_err(|_| CatalogError::MissingColumn {
                path: vec!["bbox".to_owned(), field.to_owned()],
            })
    };
    Ok(BboxCols {
        xmin: get("xmin")?,
        ymin: get("ymin")?,
        xmax: get("xmax")?,
        ymax: get("ymax")?,
    })
}

enum DatetimeIter<'a> {
    None,
    Timestamp {
        unit: TimeUnit,
        iter: Box<dyn Iterator<Item = Option<i64>> + 'a>,
    },
    Rfc3339 {
        iter: Box<dyn Iterator<Item = Result<Option<&'a str>, ParquetError>> + 'a>,
    },
}

impl<'a> DatetimeIter<'a> {
    fn open(
        decoded: &'a DecodedRowGroup,
        leaf: Option<usize>,
        encoding: DatetimeEncoding,
        name: &str,
    ) -> Result<Self, CatalogError> {
        let Some(leaf) = leaf else {
            return Ok(Self::None);
        };
        match encoding {
            DatetimeEncoding::Timestamp(unit) => {
                let col = required_decoded(decoded, leaf, name)?;
                Ok(Self::Timestamp {
                    unit,
                    iter: Box::new(col.iter_flat_i64()?),
                })
            }
            DatetimeEncoding::Rfc3339String => {
                let col = required_decoded(decoded, leaf, name)?;
                Ok(Self::Rfc3339 {
                    iter: Box::new(col.iter_flat_str()?),
                })
            }
            DatetimeEncoding::Unsupported => Ok(Self::None),
        }
    }

    fn next_millis(&mut self) -> Result<Option<i64>, CatalogError> {
        match self {
            Self::None => Ok(None),
            Self::Timestamp { unit, iter } => Ok(iter
                .next()
                .flatten()
                .map(|raw| timestamp_to_millis(raw, *unit))),
            Self::Rfc3339 { iter } => Ok(iter
                .next()
                .transpose()?
                .flatten()
                .and_then(parse_rfc3339_millis)),
        }
    }
}

fn classify_datetime_leaf(meta: &parqour::FileMetaData, leaf: usize) -> DatetimeEncoding {
    let Some(col) = meta.leaves().get(leaf) else {
        return DatetimeEncoding::Unsupported;
    };
    if let Some(tu) = col.timestamp_unit() {
        return DatetimeEncoding::Timestamp(tu.unit);
    }
    match col.logical_type() {
        Some(LogicalType::String) => DatetimeEncoding::Rfc3339String,
        _ => match col.physical_type() {
            PhysicalType::Int64 => DatetimeEncoding::Timestamp(TimeUnit::Millis),
            PhysicalType::ByteArray => DatetimeEncoding::Rfc3339String,
            _ => DatetimeEncoding::Unsupported,
        },
    }
}

#[inline]
fn timestamp_to_millis(raw: i64, unit: TimeUnit) -> i64 {
    match unit {
        TimeUnit::Millis => raw,
        TimeUnit::Micros => raw.div_euclid(1_000),
        TimeUnit::Nanos => raw.div_euclid(1_000_000),
    }
}

/// Convert WGS84 `[west, south, east, north]` to spherical Web Mercator (`EPSG:3857`).
pub fn bbox_4326_to_3857(bbox: [f64; 4]) -> Option<[f64; 4]> {
    let [west, south, east, north] = bbox;
    if !west.is_finite() || !south.is_finite() || !east.is_finite() || !north.is_finite() {
        return None;
    }
    if south >= north || west >= east {
        return None;
    }
    let min_x = (west.clamp(-180.0, 180.0).to_radians() * EARTH_RADIUS).clamp(-CAP, CAP);
    let max_x = (east.clamp(-180.0, 180.0).to_radians() * EARTH_RADIUS).clamp(-CAP, CAP);
    let min_y =
        (EARTH_RADIUS * south.clamp(-MAX_LAT, MAX_LAT).to_radians().tan().asinh()).clamp(-CAP, CAP);
    let max_y =
        (EARTH_RADIUS * north.clamp(-MAX_LAT, MAX_LAT).to_radians().tan().asinh()).clamp(-CAP, CAP);
    if min_x >= max_x || min_y >= max_y {
        return None;
    }
    Some([min_x, min_y, max_x, max_y])
}

#[inline]
fn lon_spans_intersect([w, e]: [f64; 2], [x, y]: [f64; 2]) -> bool {
    (w <= y && x <= e) || (w == -180.0 && y == 180.0) || (e == 180.0 && x == -180.0)
}

#[inline]
fn bboxes_intersect(a: [f64; 4], b: [f64; 4], geographic: bool) -> bool {
    if a[1] > b[3] || b[1] > a[3] {
        return false;
    }
    if !geographic {
        return a[0] <= b[2] && b[0] <= a[2];
    }
    let spans = |box_: [f64; 4]| -> ([f64; 2], Option<[f64; 2]>) {
        if box_[0] <= box_[2] {
            ([box_[0], box_[2]], None)
        } else {
            ([box_[0], 180.0], Some([-180.0, box_[2]]))
        }
    };
    let (a0, a1) = spans(a);
    let (b0, b1) = spans(b);
    let pairs = [
        Some((a0, b0)),
        b1.map(|x| (a0, x)),
        a1.map(|x| (x, b0)),
        a1.zip(b1),
    ];
    pairs
        .into_iter()
        .flatten()
        .any(|(s1, s2)| lon_spans_intersect(s1, s2))
}

fn cmp_opt_f64_asc(a: Option<f64>, b: Option<f64>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.total_cmp(&y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn cmp_opt_i64_desc(a: Option<i64>, b: Option<i64>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => y.cmp(&x),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn cmp_lowest_cloud_then_newest(a: &StacSceneCandidate, b: &StacSceneCandidate) -> Ordering {
    cmp_opt_f64_asc(a.cloud_cover, b.cloud_cover)
        .then_with(|| cmp_opt_i64_desc(a.datetime_ms, b.datetime_ms))
        .then_with(|| a.id.cmp(&b.id))
}

fn cmp_newest_then_lowest_cloud(a: &StacSceneCandidate, b: &StacSceneCandidate) -> Ordering {
    cmp_opt_i64_desc(a.datetime_ms, b.datetime_ms)
        .then_with(|| cmp_opt_f64_asc(a.cloud_cover, b.cloud_cover))
        .then_with(|| a.id.cmp(&b.id))
}

/// Zero-dependency RFC 3339 timestamp parser (`YYYY-MM-DDTHH:MM:SS[.fff...](Z|±HH:MM)`) -> UTC ms.
fn parse_rfc3339_millis(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() < 20
        || b[4] != b'-'
        || b[7] != b'-'
        || (b[10] != b'T' && b[10] != b't' && b[10] != b' ')
        || b[13] != b':'
        || b[16] != b':'
    {
        return None;
    }
    let parse_u = |slice: &[u8]| -> Option<i64> {
        let mut acc: i64 = 0;
        for &c in slice {
            if !c.is_ascii_digit() {
                return None;
            }
            acc = acc * 10 + i64::from(c - b'0');
        }
        Some(acc)
    };
    let year = parse_u(&b[0..4])?;
    let month = parse_u(&b[5..7])?;
    let day = parse_u(&b[8..10])?;
    let hour = parse_u(&b[11..13])?;
    let min = parse_u(&b[14..16])?;
    let sec = parse_u(&b[17..19])?;
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => return None,
    };
    if day < 1 || day > max_day || hour > 23 || min > 59 || sec > 60 {
        return None;
    }

    let mut idx = 19;
    let mut millis: i64 = 0;
    if idx < b.len() && b[idx] == b'.' {
        idx += 1;
        let frac_start = idx;
        let mut scale = 100;
        while idx < b.len() && b[idx].is_ascii_digit() {
            if scale > 0 {
                millis += i64::from(b[idx] - b'0') * scale;
                scale /= 10;
            }
            idx += 1;
        }
        if idx == frac_start {
            return None;
        }
    }

    let tz_offset_secs: i64 = match *b.get(idx)? {
        b'Z' | b'z' if idx + 1 == b.len() => 0,
        sign @ (b'+' | b'-') if idx + 6 == b.len() && b[idx + 3] == b':' => {
            let tz_h = parse_u(&b[idx + 1..idx + 3])?;
            let tz_m = parse_u(&b[idx + 4..idx + 6])?;
            if tz_h > 23 || tz_m > 59 {
                return None;
            }
            let secs = tz_h * 3600 + tz_m * 60;
            if sign == b'+' { secs } else { -secs }
        }
        _ => return None,
    };

    // Howard Hinnant's civil-to-days algorithm (proleptic Gregorian, 1970-01-01 = 0).
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * m + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;

    let total_secs = days
        .checked_mul(86_400)?
        .checked_add(hour * 3600 + min * 60 + sec)?
        .checked_sub(tz_offset_secs)?;
    total_secs.checked_mul(1_000)?.checked_add(millis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use parqour::BoundedPool;
    use rg_core::SourceId;
    use std::cell::RefCell;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    /// Minimal synchronous poll executor for zero-dependency async tests.
    fn block_on<F: Future>(fut: F) -> F::Output {
        fn clone(_: *const ()) -> RawWaker {
            RawWaker::new(std::ptr::null(), &VTABLE)
        }
        fn noop(_: *const ()) {}
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = std::pin::pin!(fut);
        match Pin::as_mut(&mut fut).poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("in-memory wave-closure future unexpectedly returned Pending"),
        }
    }

    // -------------------------------------------------------------------------
    // Minimal spec-compliant Parquet v1 + GeoParquet 1.1 fixture writer
    // (UNCOMPRESSED, PLAIN, Thrift Compact footer, v2 min_value/max_value stats)
    // -------------------------------------------------------------------------

    struct CompactBuf(Vec<u8>);

    impl CompactBuf {
        fn new() -> Self {
            Self(Vec::new())
        }
        fn write_varint(&mut self, mut n: u64) {
            while n >= 0x80 {
                self.0.push((n as u8 & 0x7f) | 0x80);
                n >>= 7;
            }
            self.0.push(n as u8);
        }
        fn write_zigzag(&mut self, n: i64) {
            let zz = ((n << 1) ^ (n >> 63)) as u64;
            self.write_varint(zz);
        }
        fn write_field_header(&mut self, last_id: &mut i16, field_id: i16, ty: u8) {
            let delta = field_id - *last_id;
            if (1..=15).contains(&delta) {
                self.0.push(((delta as u8) << 4) | ty);
            } else {
                self.0.push(ty);
                self.write_zigzag(i64::from(field_id));
            }
            *last_id = field_id;
        }
        fn write_stop(&mut self) {
            self.0.push(0);
        }
        fn write_i32_field(&mut self, last_id: &mut i16, field_id: i16, v: i32) {
            self.write_field_header(last_id, field_id, 5);
            self.write_zigzag(i64::from(v));
        }
        fn write_i64_field(&mut self, last_id: &mut i16, field_id: i16, v: i64) {
            self.write_field_header(last_id, field_id, 6);
            self.write_zigzag(v);
        }
        fn write_bool_field(&mut self, last_id: &mut i16, field_id: i16, v: bool) {
            self.write_field_header(last_id, field_id, if v { 1 } else { 2 });
        }
        fn write_binary_field(&mut self, last_id: &mut i16, field_id: i16, bytes: &[u8]) {
            self.write_field_header(last_id, field_id, 8);
            self.write_varint(bytes.len() as u64);
            self.0.extend_from_slice(bytes);
        }
        fn write_str_field(&mut self, last_id: &mut i16, field_id: i16, s: &str) {
            self.write_binary_field(last_id, field_id, s.as_bytes());
        }
        fn write_list_header(&mut self, elem_type: u8, len: usize) {
            if len < 15 {
                self.0.push(((len as u8) << 4) | elem_type);
            } else {
                self.0.push(0xf0 | elem_type);
                self.write_varint(len as u64);
            }
        }
        fn write_struct_field(
            &mut self,
            last_id: &mut i16,
            field_id: i16,
            f: impl FnOnce(&mut Self),
        ) {
            self.write_field_header(last_id, field_id, 12);
            f(self);
            self.write_stop();
        }
        fn write_list_field(
            &mut self,
            last_id: &mut i16,
            field_id: i16,
            elem_type: u8,
            len: usize,
            f: impl FnOnce(&mut Self),
        ) {
            self.write_field_header(last_id, field_id, 9);
            self.write_list_header(elem_type, len);
            f(self);
        }
    }

    #[derive(Clone)]
    struct FixtureRow {
        id: &'static str,
        bbox: [f64; 4],
        datetime_ms: Option<i64>,
        start_datetime_ms: Option<i64>,
        end_datetime_ms: Option<i64>,
        datetime_str: Option<&'static str>,
        cloud_cover: Option<f64>,
        visual_href: Option<&'static str>,
        red_href: Option<&'static str>,
        geometry_blob: Vec<u8>,
    }

    #[derive(Clone, Copy)]
    enum FixtureDatetimeMode {
        TimestampMillis,
        LegacyTimestampMicros,
        Rfc3339String,
    }

    struct ChunkMeta {
        path: Vec<&'static str>,
        phys_type: i32,
        num_values: i64,
        data_page_offset: i64,
        total_bytes: i64,
        min_bytes: Option<Vec<u8>>,
        max_bytes: Option<Vec<u8>>,
        null_count: i64,
    }

    fn write_rle_def_levels(def: &[u8]) -> Vec<u8> {
        // Bit-width 1 RLE/bit-packed hybrid with 4-byte LE length prefix.
        let mut body = Vec::new();
        let mut i = 0;
        while i < def.len() {
            let v = def[i];
            let mut run = 1usize;
            while i + run < def.len() && def[i + run] == v {
                run += 1;
            }
            // RLE run header = run << 1
            let mut hdr = (run as u64) << 1;
            while hdr >= 0x80 {
                body.push((hdr as u8 & 0x7f) | 0x80);
                hdr >>= 7;
            }
            body.push(hdr as u8);
            body.push(v);
            i += run;
        }
        let mut out = Vec::with_capacity(4 + body.len());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn encode_data_page_v1(num_values: i32, payload: &[u8]) -> Vec<u8> {
        let mut hdr = CompactBuf::new();
        let mut lid = 0;
        hdr.write_i32_field(&mut lid, 1, 0); // PageType::DATA_PAGE = 0
        hdr.write_i32_field(&mut lid, 2, payload.len() as i32); // uncompressed_page_size
        hdr.write_i32_field(&mut lid, 3, payload.len() as i32); // compressed_page_size
        hdr.write_struct_field(&mut lid, 5, |b| {
            let mut dlid = 0;
            b.write_i32_field(&mut dlid, 1, num_values); // num_values
            b.write_i32_field(&mut dlid, 2, 0); // Encoding::PLAIN = 0
            b.write_i32_field(&mut dlid, 3, 3); // def Encoding::RLE = 3
            b.write_i32_field(&mut dlid, 4, 3); // rep Encoding::RLE = 3
        });
        hdr.write_stop();
        let mut out = hdr.0;
        out.extend_from_slice(payload);
        out
    }

    fn write_req_str_chunk(buf: &mut Vec<u8>, path: Vec<&'static str>, vals: &[&str]) -> ChunkMeta {
        let mut payload = Vec::new();
        let mut min_v: Option<&str> = None;
        let mut max_v: Option<&str> = None;
        for &s in vals {
            payload.extend_from_slice(&(s.len() as u32).to_le_bytes());
            payload.extend_from_slice(s.as_bytes());
            min_v = Some(min_v.map_or(s, |m| m.min(s)));
            max_v = Some(max_v.map_or(s, |m| m.max(s)));
        }
        let offset = buf.len() as i64;
        let page = encode_data_page_v1(vals.len() as i32, &payload);
        let len = page.len() as i64;
        buf.extend_from_slice(&page);
        ChunkMeta {
            path,
            phys_type: 6, // BYTE_ARRAY
            num_values: vals.len() as i64,
            data_page_offset: offset,
            total_bytes: len,
            min_bytes: min_v.map(|s| s.as_bytes().to_vec()),
            max_bytes: max_v.map(|s| s.as_bytes().to_vec()),
            null_count: 0,
        }
    }

    fn write_opt_str_chunk(
        buf: &mut Vec<u8>,
        path: Vec<&'static str>,
        vals: &[Option<&str>],
    ) -> ChunkMeta {
        let def: Vec<u8> = vals.iter().map(|v| u8::from(v.is_some())).collect();
        let mut payload = write_rle_def_levels(&def);
        let mut min_v: Option<&str> = None;
        let mut max_v: Option<&str> = None;
        let mut nulls = 0i64;
        for &opt in vals {
            if let Some(s) = opt {
                payload.extend_from_slice(&(s.len() as u32).to_le_bytes());
                payload.extend_from_slice(s.as_bytes());
                min_v = Some(min_v.map_or(s, |m| m.min(s)));
                max_v = Some(max_v.map_or(s, |m| m.max(s)));
            } else {
                nulls += 1;
            }
        }
        let offset = buf.len() as i64;
        let page = encode_data_page_v1(vals.len() as i32, &payload);
        let len = page.len() as i64;
        buf.extend_from_slice(&page);
        ChunkMeta {
            path,
            phys_type: 6, // BYTE_ARRAY
            num_values: vals.len() as i64,
            data_page_offset: offset,
            total_bytes: len,
            min_bytes: min_v.map(|s| s.as_bytes().to_vec()),
            max_bytes: max_v.map(|s| s.as_bytes().to_vec()),
            null_count: nulls,
        }
    }

    fn write_req_bytes_chunk(
        buf: &mut Vec<u8>,
        path: Vec<&'static str>,
        vals: &[&[u8]],
    ) -> ChunkMeta {
        let mut payload = Vec::new();
        for &b in vals {
            payload.extend_from_slice(&(b.len() as u32).to_le_bytes());
            payload.extend_from_slice(b);
        }
        let offset = buf.len() as i64;
        let page = encode_data_page_v1(vals.len() as i32, &payload);
        let len = page.len() as i64;
        buf.extend_from_slice(&page);
        ChunkMeta {
            path,
            phys_type: 6, // BYTE_ARRAY
            num_values: vals.len() as i64,
            data_page_offset: offset,
            total_bytes: len,
            min_bytes: None,
            max_bytes: None,
            null_count: 0,
        }
    }

    fn write_req_f64_chunk(buf: &mut Vec<u8>, path: Vec<&'static str>, vals: &[f64]) -> ChunkMeta {
        let mut payload = Vec::with_capacity(vals.len() * 8);
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let offset = buf.len() as i64;
        let page = encode_data_page_v1(vals.len() as i32, &payload);
        let len = page.len() as i64;
        buf.extend_from_slice(&page);
        ChunkMeta {
            path,
            phys_type: 5, // DOUBLE
            num_values: vals.len() as i64,
            data_page_offset: offset,
            total_bytes: len,
            min_bytes: (!vals.is_empty()).then(|| min_v.to_le_bytes().to_vec()),
            max_bytes: (!vals.is_empty()).then(|| max_v.to_le_bytes().to_vec()),
            null_count: 0,
        }
    }

    fn write_opt_f64_chunk(
        buf: &mut Vec<u8>,
        path: Vec<&'static str>,
        vals: &[Option<f64>],
    ) -> ChunkMeta {
        let def: Vec<u8> = vals.iter().map(|v| u8::from(v.is_some())).collect();
        let mut payload = write_rle_def_levels(&def);
        let mut min_v: Option<f64> = None;
        let mut max_v: Option<f64> = None;
        let mut nulls = 0i64;
        for &opt in vals {
            if let Some(v) = opt {
                payload.extend_from_slice(&v.to_le_bytes());
                min_v = Some(min_v.map_or(v, |m| m.min(v)));
                max_v = Some(max_v.map_or(v, |m| m.max(v)));
            } else {
                nulls += 1;
            }
        }
        let offset = buf.len() as i64;
        let page = encode_data_page_v1(vals.len() as i32, &payload);
        let len = page.len() as i64;
        buf.extend_from_slice(&page);
        ChunkMeta {
            path,
            phys_type: 5, // DOUBLE
            num_values: vals.len() as i64,
            data_page_offset: offset,
            total_bytes: len,
            min_bytes: min_v.map(|v| v.to_le_bytes().to_vec()),
            max_bytes: max_v.map(|v| v.to_le_bytes().to_vec()),
            null_count: nulls,
        }
    }

    fn write_opt_i64_chunk(
        buf: &mut Vec<u8>,
        path: Vec<&'static str>,
        vals: &[Option<i64>],
    ) -> ChunkMeta {
        let def: Vec<u8> = vals.iter().map(|v| u8::from(v.is_some())).collect();
        let mut payload = write_rle_def_levels(&def);
        let mut min_v: Option<i64> = None;
        let mut max_v: Option<i64> = None;
        let mut nulls = 0i64;
        for &opt in vals {
            if let Some(v) = opt {
                payload.extend_from_slice(&v.to_le_bytes());
                min_v = Some(min_v.map_or(v, |m| m.min(v)));
                max_v = Some(max_v.map_or(v, |m| m.max(v)));
            } else {
                nulls += 1;
            }
        }
        let offset = buf.len() as i64;
        let page = encode_data_page_v1(vals.len() as i32, &payload);
        let len = page.len() as i64;
        buf.extend_from_slice(&page);
        ChunkMeta {
            path,
            phys_type: 2, // INT64
            num_values: vals.len() as i64,
            data_page_offset: offset,
            total_bytes: len,
            min_bytes: min_v.map(|v| v.to_le_bytes().to_vec()),
            max_bytes: max_v.map(|v| v.to_le_bytes().to_vec()),
            null_count: nulls,
        }
    }

    fn write_schema_group(b: &mut CompactBuf, name: &str, rep: Option<i32>, num_children: i32) {
        let mut lid = 0;
        if let Some(r) = rep {
            b.write_i32_field(&mut lid, 3, r);
        }
        b.write_str_field(&mut lid, 4, name);
        b.write_i32_field(&mut lid, 5, num_children);
        b.write_stop();
    }

    fn write_schema_leaf(
        b: &mut CompactBuf,
        name: &str,
        phys_type: i32,
        rep: i32,
        logical: Option<&str>,
    ) {
        let mut lid = 0;
        b.write_i32_field(&mut lid, 1, phys_type);
        b.write_i32_field(&mut lid, 3, rep);
        b.write_str_field(&mut lid, 4, name);
        match logical {
            Some("STRING") => {
                b.write_struct_field(&mut lid, 10, |lb| {
                    let mut llid = 0;
                    lb.write_struct_field(&mut llid, 1, |_| {}); // StringType
                });
            }
            Some("TIMESTAMP_MILLIS") => {
                b.write_struct_field(&mut lid, 10, |lb| {
                    let mut llid = 0;
                    lb.write_struct_field(&mut llid, 8, |tb| {
                        let mut tlid = 0;
                        tb.write_bool_field(&mut tlid, 1, true); // isAdjustedToUTC
                        tb.write_struct_field(&mut tlid, 2, |ub| {
                            let mut ulid = 0;
                            ub.write_struct_field(&mut ulid, 1, |_| {}); // MILLIS
                        });
                    });
                });
            }
            Some("LEGACY_TIMESTAMP_MICROS") => {
                // SchemaElement field 6 = converted_type; 10 = ConvertedType::TIMESTAMP_MICROS
                b.write_i32_field(&mut lid, 6, 10);
            }
            _ => {}
        }
        b.write_stop();
    }

    /// Synthesize a multi-row-group STAC-GeoParquet 1.1 fixture in memory.
    ///
    /// Schema:
    /// - `id` (REQUIRED UTF8)
    /// - `bbox` (REQUIRED STRUCT `{ xmin, ymin, xmax, ymax }` REQUIRED DOUBLE)
    /// - `datetime` (OPTIONAL TIMESTAMP(MILLIS, UTC) or OPTIONAL UTF8)
    /// - `eo:cloud_cover` (OPTIONAL DOUBLE)
    /// - `assets` (REQUIRED STRUCT `{ visual: STRUCT { href: OPT UTF8 }, red: STRUCT { href: OPT UTF8 } }`)
    /// - `geometry` (REQUIRED BYTE_ARRAY, unprojected WKB payload)
    const DEFAULT_GEO_JSON: &str = r#"{"version":"1.1.0","primary_column":"geometry","columns":{"geometry":{"encoding":"WKB","geometry_types":["Polygon"],"covering":{"bbox":{"xmin":["bbox","xmin"],"ymin":["bbox","ymin"],"xmax":["bbox","xmax"],"ymax":["bbox","ymax"]}}}}}"#;

    fn build_stac_geoparquet_fixture(
        row_groups: &[&[FixtureRow]],
        dt_mode: FixtureDatetimeMode,
    ) -> (Vec<u8>, Vec<Range<u64>>) {
        build_stac_geoparquet_fixture_with_opts(row_groups, dt_mode, false, DEFAULT_GEO_JSON)
    }

    fn build_stac_geoparquet_fixture_with_opts(
        row_groups: &[&[FixtureRow]],
        dt_mode: FixtureDatetimeMode,
        with_intervals: bool,
        geo_json: &str,
    ) -> (Vec<u8>, Vec<Range<u64>>) {
        let mut buf = b"PAR1".to_vec();
        let mut rg_chunks: Vec<(i64, Vec<ChunkMeta>)> = Vec::with_capacity(row_groups.len());
        let mut rg_byte_spans: Vec<Range<u64>> = Vec::with_capacity(row_groups.len());
        let mut total_rows = 0i64;

        for rows in row_groups {
            let rg_start = buf.len() as u64;
            let ids: Vec<&str> = rows.iter().map(|r| r.id).collect();
            let xmins: Vec<f64> = rows.iter().map(|r| r.bbox[0]).collect();
            let ymins: Vec<f64> = rows.iter().map(|r| r.bbox[1]).collect();
            let xmaxs: Vec<f64> = rows.iter().map(|r| r.bbox[2]).collect();
            let ymaxs: Vec<f64> = rows.iter().map(|r| r.bbox[3]).collect();
            let clouds: Vec<Option<f64>> = rows.iter().map(|r| r.cloud_cover).collect();
            let visuals: Vec<Option<&str>> = rows.iter().map(|r| r.visual_href).collect();
            let reds: Vec<Option<&str>> = rows.iter().map(|r| r.red_href).collect();
            let geoms: Vec<&[u8]> = rows.iter().map(|r| r.geometry_blob.as_slice()).collect();

            let dt_chunk = match dt_mode {
                FixtureDatetimeMode::TimestampMillis => {
                    let dts: Vec<Option<i64>> = rows.iter().map(|r| r.datetime_ms).collect();
                    write_opt_i64_chunk(&mut buf, vec!["datetime"], &dts)
                }
                FixtureDatetimeMode::LegacyTimestampMicros => {
                    let dts: Vec<Option<i64>> = rows
                        .iter()
                        .map(|r| r.datetime_ms.map(|ms| ms * 1_000))
                        .collect();
                    write_opt_i64_chunk(&mut buf, vec!["datetime"], &dts)
                }
                FixtureDatetimeMode::Rfc3339String => {
                    let dts: Vec<Option<&str>> = rows.iter().map(|r| r.datetime_str).collect();
                    write_opt_str_chunk(&mut buf, vec!["datetime"], &dts)
                }
            };

            let mut chunks = vec![
                write_req_str_chunk(&mut buf, vec!["id"], &ids),
                write_req_f64_chunk(&mut buf, vec!["bbox", "xmin"], &xmins),
                write_req_f64_chunk(&mut buf, vec!["bbox", "ymin"], &ymins),
                write_req_f64_chunk(&mut buf, vec!["bbox", "xmax"], &xmaxs),
                write_req_f64_chunk(&mut buf, vec!["bbox", "ymax"], &ymaxs),
                dt_chunk,
            ];
            if with_intervals {
                let starts: Vec<Option<i64>> = rows.iter().map(|r| r.start_datetime_ms).collect();
                let ends: Vec<Option<i64>> = rows.iter().map(|r| r.end_datetime_ms).collect();
                chunks.push(write_opt_i64_chunk(
                    &mut buf,
                    vec!["start_datetime"],
                    &starts,
                ));
                chunks.push(write_opt_i64_chunk(&mut buf, vec!["end_datetime"], &ends));
            }
            chunks.push(write_opt_f64_chunk(
                &mut buf,
                vec!["eo:cloud_cover"],
                &clouds,
            ));
            chunks.push(write_opt_str_chunk(
                &mut buf,
                vec!["assets", "visual", "href"],
                &visuals,
            ));
            chunks.push(write_opt_str_chunk(
                &mut buf,
                vec!["assets", "red", "href"],
                &reds,
            ));
            chunks.push(write_req_bytes_chunk(&mut buf, vec!["geometry"], &geoms));
            let rg_end = buf.len() as u64;
            rg_byte_spans.push(rg_start..rg_end);
            total_rows += rows.len() as i64;
            rg_chunks.push((rows.len() as i64, chunks));
        }

        let schema_len = if with_intervals { 17 } else { 15 };
        let root_children = if with_intervals { 8 } else { 6 };
        let num_leaves = if with_intervals { 12 } else { 10 };

        let mut footer = CompactBuf::new();
        let mut lid = 0;
        footer.write_i32_field(&mut lid, 1, 2); // version = 2
        // 2: schema
        footer.write_list_field(&mut lid, 2, 12, schema_len, |b| {
            write_schema_group(b, "schema", None, root_children);
            write_schema_leaf(b, "id", 6, 0, Some("STRING"));
            write_schema_group(b, "bbox", Some(0), 4);
            write_schema_leaf(b, "xmin", 5, 0, None);
            write_schema_leaf(b, "ymin", 5, 0, None);
            write_schema_leaf(b, "xmax", 5, 0, None);
            write_schema_leaf(b, "ymax", 5, 0, None);
            match dt_mode {
                FixtureDatetimeMode::TimestampMillis => {
                    write_schema_leaf(b, "datetime", 2, 1, Some("TIMESTAMP_MILLIS"));
                }
                FixtureDatetimeMode::LegacyTimestampMicros => {
                    write_schema_leaf(b, "datetime", 2, 1, Some("LEGACY_TIMESTAMP_MICROS"));
                }
                FixtureDatetimeMode::Rfc3339String => {
                    write_schema_leaf(b, "datetime", 6, 1, Some("STRING"));
                }
            }
            if with_intervals {
                write_schema_leaf(b, "start_datetime", 2, 1, Some("TIMESTAMP_MILLIS"));
                write_schema_leaf(b, "end_datetime", 2, 1, Some("TIMESTAMP_MILLIS"));
            }
            write_schema_leaf(b, "eo:cloud_cover", 5, 1, None);
            write_schema_group(b, "assets", Some(0), 2);
            write_schema_group(b, "visual", Some(0), 1);
            write_schema_leaf(b, "href", 6, 1, Some("STRING"));
            write_schema_group(b, "red", Some(0), 1);
            write_schema_leaf(b, "href", 6, 1, Some("STRING"));
            write_schema_leaf(b, "geometry", 6, 0, None);
        });
        footer.write_i64_field(&mut lid, 3, total_rows);
        // 4: row_groups
        footer.write_list_field(&mut lid, 4, 12, rg_chunks.len(), |b| {
            for (num_rows, chunks) in &rg_chunks {
                let mut rlid = 0;
                let total_byte_size: i64 = chunks.iter().map(|c| c.total_bytes).sum();
                b.write_list_field(&mut rlid, 1, 12, chunks.len(), |cb| {
                    for chunk in chunks {
                        let mut clid = 0;
                        cb.write_i64_field(&mut clid, 2, chunk.data_page_offset);
                        cb.write_struct_field(&mut clid, 3, |mb| {
                            let mut mlid = 0;
                            mb.write_i32_field(&mut mlid, 1, chunk.phys_type);
                            mb.write_list_field(&mut mlid, 2, 5, 2, |eb| {
                                eb.write_zigzag(0); // PLAIN
                                eb.write_zigzag(3); // RLE
                            });
                            mb.write_list_field(&mut mlid, 3, 8, chunk.path.len(), |pb| {
                                for part in &chunk.path {
                                    pb.write_varint(part.len() as u64);
                                    pb.0.extend_from_slice(part.as_bytes());
                                }
                            });
                            mb.write_i32_field(&mut mlid, 4, 0); // UNCOMPRESSED
                            mb.write_i64_field(&mut mlid, 5, chunk.num_values);
                            mb.write_i64_field(&mut mlid, 6, chunk.total_bytes);
                            mb.write_i64_field(&mut mlid, 7, chunk.total_bytes);
                            mb.write_i64_field(&mut mlid, 9, chunk.data_page_offset);
                            if chunk.min_bytes.is_some() || chunk.max_bytes.is_some() {
                                mb.write_struct_field(&mut mlid, 12, |sb| {
                                    let mut slid = 0;
                                    sb.write_i64_field(&mut slid, 3, chunk.null_count);
                                    if let Some(max_b) = &chunk.max_bytes {
                                        sb.write_binary_field(&mut slid, 5, max_b);
                                    }
                                    if let Some(min_b) = &chunk.min_bytes {
                                        sb.write_binary_field(&mut slid, 6, min_b);
                                    }
                                    sb.write_bool_field(&mut slid, 7, true); // is_max_value_exact
                                    sb.write_bool_field(&mut slid, 8, true); // is_min_value_exact
                                    if chunk.phys_type == 4 || chunk.phys_type == 5 {
                                        sb.write_i64_field(&mut slid, 9, 0); // nan_count (PARQUET-2249)
                                    }
                                });
                            }
                        });
                        cb.write_stop();
                    }
                });
                b.write_i64_field(&mut rlid, 2, total_byte_size);
                b.write_i64_field(&mut rlid, 3, *num_rows);
                b.write_stop();
            }
        });
        // 5: key_value_metadata
        footer.write_list_field(&mut lid, 5, 12, 1, |b| {
            let mut klid = 0;
            b.write_str_field(&mut klid, 1, "geo");
            b.write_str_field(&mut klid, 2, geo_json);
            b.write_stop();
        });
        // 7: column_orders (num_leaves -> all TYPE_DEFINED_ORDER)
        footer.write_list_field(&mut lid, 7, 12, num_leaves, |b| {
            for _ in 0..num_leaves {
                let mut olid = 0;
                b.write_struct_field(&mut olid, 1, |_| {}); // TypeDefinedOrder
                b.write_stop();
            }
        });
        footer.write_stop();

        let footer_len = footer.0.len() as u32;
        buf.extend_from_slice(&footer.0);
        buf.extend_from_slice(&footer_len.to_le_bytes());
        buf.extend_from_slice(b"PAR1");
        (buf, rg_byte_spans)
    }

    fn make_row(
        id: &'static str,
        bbox: [f64; 4],
        datetime_ms: Option<i64>,
        cloud_cover: Option<f64>,
        visual_href: Option<&'static str>,
        red_href: Option<&'static str>,
    ) -> FixtureRow {
        FixtureRow {
            id,
            bbox,
            datetime_ms,
            start_datetime_ms: None,
            end_datetime_ms: None,
            datetime_str: None,
            cloud_cover,
            visual_href,
            red_href,
            // 4 KiB unprojected WKB payload per row to make skipping unprojected columns obvious.
            geometry_blob: vec![0xAB; 4096],
        }
    }

    #[test]
    fn row_group_bbox_pruning_skips_non_overlapping_groups_and_counts_ranges() {
        let rg_europe = [
            make_row(
                "eu-1",
                [2.0, 48.0, 3.0, 49.0],
                Some(1_720_000_000_000),
                Some(5.0),
                Some("https://example.test/eu-1-visual.tif"),
                Some("https://example.test/eu-1-red.tif"),
            ),
            make_row(
                "eu-2",
                [10.0, 50.0, 11.0, 51.0],
                Some(1_720_100_000_000),
                Some(12.0),
                Some("https://example.test/eu-2-visual.tif"),
                Some("https://example.test/eu-2-red.tif"),
            ),
        ];
        let rg_na = [
            make_row(
                "na-cloudy",
                [-122.5, 37.5, -122.0, 38.0],
                Some(1_720_500_000_000),
                Some(45.0),
                Some("https://example.test/na-cloudy-visual.tif"),
                Some("https://example.test/na-cloudy-red.tif"),
            ),
            make_row(
                "na-clear-old",
                [-122.6, 37.4, -121.9, 38.1],
                Some(1_720_200_000_000),
                Some(3.5),
                Some("https://example.test/na-clear-old-visual.tif"),
                Some("https://example.test/na-clear-old-red.tif"),
            ),
            make_row(
                "na-clear-new",
                [-122.4, 37.6, -122.1, 37.9],
                Some(1_720_600_000_000),
                Some(3.5),
                Some("https://example.test/na-clear-new-visual.tif"),
                Some("https://example.test/na-clear-new-red.tif"),
            ),
            make_row(
                "na-outside-viewport",
                [-74.2, 40.5, -73.7, 40.9],
                Some(1_720_700_000_000),
                Some(1.0),
                Some("https://example.test/na-nyc-visual.tif"),
                Some("https://example.test/na-nyc-red.tif"),
            ),
        ];
        let rg_asia = [make_row(
            "as-1",
            [139.0, 35.0, 140.0, 36.0],
            Some(1_720_300_000_000),
            Some(2.0),
            Some("https://example.test/as-1-visual.tif"),
            Some("https://example.test/as-1-red.tif"),
        )];
        let rg_sa = [make_row(
            "sa-1",
            [-47.0, -24.0, -46.0, -23.0],
            Some(1_720_400_000_000),
            Some(4.0),
            Some("https://example.test/sa-1-visual.tif"),
            Some("https://example.test/sa-1-red.tif"),
        )];

        let (parquet_bytes, rg_spans) = build_stac_geoparquet_fixture(
            &[&rg_europe, &rg_na, &rg_asia, &rg_sa],
            FixtureDatetimeMode::TimestampMillis,
        );
        let file_len = parquet_bytes.len() as u64;

        // Open via ranged tail + wave-closure `open_with` (use a small 64-byte tail to exercise NeedFooter too).
        let open_waves: RefCell<Vec<Vec<Range<u64>>>> = RefCell::new(Vec::new());
        let tail_range = StacGeoParquetCatalog::tail_range(file_len, 64);
        let tail_slice = &parquet_bytes[tail_range.start() as usize..tail_range.end() as usize];
        let catalog = block_on(StacGeoParquetCatalog::open_with(
            tail_slice,
            file_len,
            |ranges| {
                open_waves.borrow_mut().push(ranges.clone());
                let bufs: Vec<Vec<u8>> = ranges
                    .into_iter()
                    .map(|r| parquet_bytes[r.start as usize..r.end as usize].to_vec())
                    .collect();
                async move { Ok::<_, &'static str>(bufs) }
            },
        ))
        .expect("open_with should succeed");

        assert_eq!(catalog.num_row_groups(), 4);
        assert_eq!(catalog.num_rows(), 8);
        assert_eq!(open_waves.borrow().len(), 1, "footer needed 1 range wave");

        // The same four groups must survive batching, including an oversized
        // singleton, with exactly the same results as the slice decoder.
        let all = CatalogQuery::new().with_stac_asset("visual");
        let opts = DecodeOptions::default();
        let expected = catalog.query_slice(&parquet_bytes, &all, &opts).unwrap();
        let pool = BoundedPool::new(4 << 20);
        for (budget, expected_calls) in [
            (WaveBudget::new(1 << 20, 64), 1),
            (WaveBudget::new(1, 64), 4),
        ] {
            let mut calls = 0;
            let actual = block_on(
                catalog.query_with_waves(&all, &pool, &opts, budget, |ranges| {
                    calls += 1;
                    let buffers = ranges
                        .into_iter()
                        .map(|r| &parquet_bytes[r.start as usize..r.end as usize])
                        .collect();
                    async move { Ok::<_, &'static str>(buffers) }
                }),
            )
            .unwrap();
            assert_eq!(actual, expected);
            assert_eq!(calls, expected_calls);
        }

        // Query San Francisco Bay Area with max_cloud_cover = 20% and only `visual` asset.
        let query = CatalogQuery::new()
            .with_bbox([-122.55, 37.65, -122.15, 37.95])
            .with_max_cloud_cover(20.0)
            .with_stac_asset("visual");

        let decode_waves: RefCell<Vec<Vec<Range<u64>>>> = RefCell::new(Vec::new());
        let pool = BoundedPool::new(4 << 20);
        let result =
            block_on(
                catalog.query_with(&query, &pool, &DecodeOptions::default(), |ranges| {
                    decode_waves.borrow_mut().push(ranges.clone());
                    let bufs: Vec<Vec<u8>> = ranges
                        .into_iter()
                        .map(|r| parquet_bytes[r.start as usize..r.end as usize].to_vec())
                        .collect();
                    async move { Ok::<_, &'static str>(bufs) }
                }),
            )
            .expect("query_with should succeed");

        // Verify row-group pruning: 3 of 4 row groups pruned, only rg 1 (North America) scanned!
        assert_eq!(result.total_row_groups, 4);
        assert_eq!(result.pruned_row_groups, 3);
        assert_eq!(result.scanned_row_groups, 1);

        // Verify exact wave count & byte ranges:
        // - Exactly 1 wave (all 8 projected leaves of rg 1 batched in ONE wave!)
        // - Zero bytes read from rg 0 (Europe), rg 2 (Asia), or rg 3 (South America)
        // - Zero bytes read from unprojected `assets.red.href` or 16 KiB `geometry` column
        let waves = decode_waves.borrow();
        assert_eq!(waves.len(), 1, "expected 1 batched wave for 1 surviving RG");
        let fetched_ranges = &waves[0];
        assert_eq!(
            fetched_ranges.len(),
            8,
            "projected leaves: id, bbox.(xmin,ymin,xmax,ymax), datetime, eo:cloud_cover, assets.visual.href"
        );
        let bytes_read: u64 = fetched_ranges.iter().map(|r| r.end - r.start).sum();
        for r in fetched_ranges {
            assert!(
                r.start >= rg_spans[1].start && r.end <= rg_spans[1].end,
                "range {r:?} leaked outside surviving row group 1 ({:?})",
                rg_spans[1]
            );
        }
        assert!(
            bytes_read < 2048,
            "projected column chunks should skip the 16 KiB geometry column, read {bytes_read} bytes (file={file_len})"
        );

        // Verify filtering + priority sorting:
        // `na-clear-new` and `na-clear-old` tie on cloud_cover=3.5, so newer datetime sorts first!
        // `na-cloudy` (45% > 20%) and `na-outside-viewport` (NYC) are excluded.
        let ids: Vec<&str> = result.candidates.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["na-clear-new", "na-clear-old"]);
        assert_eq!(
            result.candidates[0].asset_href("visual"),
            Some("https://example.test/na-clear-new-visual.tif")
        );
        assert_eq!(
            result.candidates[1].asset_href("visual"),
            Some("https://example.test/na-clear-old-visual.tif")
        );
    }

    #[test]
    fn cloud_cover_row_group_pruning_skips_all_cloudy_group() {
        let rg_cloudy = [
            make_row(
                "cloudy-1",
                [-122.5, 37.5, -122.0, 38.0],
                Some(1_720_000_000_000),
                Some(80.0),
                Some("https://example.test/c1.tif"),
                None,
            ),
            make_row(
                "cloudy-2",
                [-122.5, 37.5, -122.0, 38.0],
                Some(1_720_100_000_000),
                Some(95.0),
                Some("https://example.test/c2.tif"),
                None,
            ),
        ];
        let rg_clear = [make_row(
            "clear-1",
            [-122.5, 37.5, -122.0, 38.0],
            Some(1_720_200_000_000),
            Some(4.0),
            Some("https://example.test/clear1.tif"),
            None,
        )];

        let (bytes, _) = build_stac_geoparquet_fixture(
            &[&rg_cloudy, &rg_clear],
            FixtureDatetimeMode::TimestampMillis,
        );
        let catalog = StacGeoParquetCatalog::from_slice(&bytes).unwrap();
        let query = CatalogQuery::new()
            .with_bbox([-123.0, 37.0, -121.0, 39.0])
            .with_max_cloud_cover(15.0)
            .with_stac_asset("visual");

        let res = catalog
            .query_slice(&bytes, &query, &DecodeOptions::default())
            .unwrap();
        assert_eq!(res.total_row_groups, 2);
        assert_eq!(res.pruned_row_groups, 1);
        assert_eq!(res.scanned_row_groups, 1);
        assert_eq!(res.candidates.len(), 1);
        assert_eq!(res.candidates[0].id, "clear-1");
    }

    #[test]
    fn sorting_and_mosaic_scene_materialization_matches_explicit_list() {
        let rg = [
            make_row(
                "scene-b",
                [-122.4, 37.6, -122.1, 37.9],
                Some(1_720_500_000_000),
                Some(10.0),
                Some("https://example.test/b.tif"),
                Some("https://example.test/b-red.tif"),
            ),
            make_row(
                "scene-a",
                [-122.6, 37.4, -122.0, 38.0],
                Some(1_720_100_000_000),
                Some(2.0),
                Some("https://example.test/a.tif"),
                Some("https://example.test/a-red.tif"),
            ),
            make_row(
                "scene-c-null-cloud",
                [-122.5, 37.5, -122.2, 37.8],
                Some(1_720_900_000_000),
                None,
                Some("https://example.test/c.tif"),
                Some("https://example.test/c-red.tif"),
            ),
        ];

        let (bytes, _) =
            build_stac_geoparquet_fixture(&[&rg], FixtureDatetimeMode::TimestampMillis);
        let catalog = StacGeoParquetCatalog::from_slice(&bytes).unwrap();

        // 1. LowestCloudThenNewest: scene-a (2%) -> scene-b (10%) -> scene-c-null-cloud (None)
        let q_cloud = CatalogQuery::new()
            .with_bbox([-123.0, 37.0, -121.0, 39.0])
            .with_stac_asset("visual")
            .with_sort(CatalogSort::LowestCloudThenNewest);
        let res_cloud = catalog
            .query_slice(&bytes, &q_cloud, &DecodeOptions::default())
            .unwrap();
        let ids_cloud: Vec<&str> = res_cloud.candidates.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids_cloud, vec!["scene-a", "scene-b", "scene-c-null-cloud"]);

        // Materialize MosaicScenes in bottom-to-top painter order (highest priority scene-a LAST / on top).
        let source_for = |id: &str| match id {
            "scene-a" => SourceId(1),
            "scene-b" => SourceId(2),
            "scene-c-null-cloud" => SourceId(3),
            _ => unreachable!(),
        };
        let actual_scenes =
            res_cloud.to_mosaic_scenes(|c| vec![InputBinding::auto(source_for(&c.id), 0)]);
        let explicit_scenes = vec![
            MosaicScene {
                inputs: vec![InputBinding::auto(SourceId(3), 0)],
                bounds: bbox_4326_to_3857([-122.5, 37.5, -122.2, 37.8]),
            },
            MosaicScene {
                inputs: vec![InputBinding::auto(SourceId(2), 0)],
                bounds: bbox_4326_to_3857([-122.4, 37.6, -122.1, 37.9]),
            },
            MosaicScene {
                inputs: vec![InputBinding::auto(SourceId(1), 0)],
                bounds: bbox_4326_to_3857([-122.6, 37.4, -122.0, 38.0]),
            },
        ];
        assert_eq!(actual_scenes.len(), explicit_scenes.len());
        for (got, want) in actual_scenes.iter().zip(&explicit_scenes) {
            assert_eq!(got.inputs, want.inputs);
            assert_eq!(got.bounds, want.bounds);
        }

        // 2. NewestThenLowestCloud: scene-c-null-cloud -> scene-b -> scene-a
        let q_newest = q_cloud
            .with_sort(CatalogSort::NewestThenLowestCloud)
            .with_limit(2);
        let res_newest = catalog
            .query_slice(&bytes, &q_newest, &DecodeOptions::default())
            .unwrap();
        let ids_newest: Vec<&str> = res_newest
            .candidates
            .iter()
            .map(|c| c.id.as_str())
            .collect();
        assert_eq!(ids_newest, vec!["scene-c-null-cloud", "scene-b"]);
    }

    #[test]
    fn sync_sans_io_open_handles_short_tail_and_full_tail() {
        let rg = [make_row(
            "item-1",
            [0.0, 0.0, 1.0, 1.0],
            Some(1_720_000_000_000),
            Some(0.0),
            Some("https://example.test/1.tif"),
            None,
        )];
        let (bytes, _) =
            build_stac_geoparquet_fixture(&[&rg], FixtureDatetimeMode::TimestampMillis);
        let file_len = bytes.len() as u64;

        // 8-byte trailer triggers NeedFooter
        let short_tail = &bytes[bytes.len() - 8..];
        let CatalogOpen::NeedFooter(req) =
            StacGeoParquetCatalog::open(short_tail, file_len).unwrap()
        else {
            panic!("expected NeedFooter for 8-byte trailer");
        };
        let range = req.range();
        let catalog = req
            .finish(&bytes[range.start() as usize..range.end() as usize])
            .unwrap();
        assert_eq!(catalog.num_rows(), 1);

        // Full TAIL_HINT succeeds in one shot
        let full_tail_range =
            StacGeoParquetCatalog::tail_range(file_len, StacGeoParquetCatalog::TAIL_HINT);
        let full_tail = &bytes[full_tail_range.start() as usize..full_tail_range.end() as usize];
        let CatalogOpen::Ready(catalog2) =
            StacGeoParquetCatalog::open(full_tail, file_len).unwrap()
        else {
            panic!("expected Ready for full tail");
        };
        assert_eq!(catalog2.num_rows(), 1);
    }

    #[test]
    fn datetime_pruning_and_rfc3339_string_support() {
        let mut r1 = make_row(
            "jan",
            [-122.5, 37.5, -122.0, 38.0],
            None,
            Some(5.0),
            Some("https://example.test/jan.tif"),
            None,
        );
        r1.datetime_str = Some("2024-01-15T12:00:00Z");
        let mut r2 = make_row(
            "jul",
            [-122.5, 37.5, -122.0, 38.0],
            None,
            Some(5.0),
            Some("https://example.test/jul.tif"),
            None,
        );
        r2.datetime_str = Some("2024-07-15T12:00:00.500+02:00");

        let (bytes, _) =
            build_stac_geoparquet_fixture(&[&[r1], &[r2]], FixtureDatetimeMode::Rfc3339String);
        let catalog = StacGeoParquetCatalog::from_slice(&bytes).unwrap();
        let start = parse_rfc3339_millis("2024-06-01T00:00:00Z").unwrap();
        let end = parse_rfc3339_millis("2024-08-01T00:00:00Z").unwrap();
        let q = CatalogQuery::new()
            .with_datetime_ms(Some(start), Some(end))
            .with_stac_asset("visual");
        let res = catalog
            .query_slice(&bytes, &q, &DecodeOptions::default())
            .unwrap();
        assert_eq!(res.candidates.len(), 1);
        assert_eq!(res.candidates[0].id, "jul");
        assert_eq!(
            res.candidates[0].datetime_ms,
            parse_rfc3339_millis("2024-07-15T10:00:00.500Z")
        );
    }

    #[test]
    fn antimeridian_bbox_intersection_and_3857_conversion() {
        // Fiji box crossing 180° meridian
        let fiji = [177.0, -19.0, -178.0, -16.0];
        assert!(bboxes_intersect(fiji, [178.0, -18.0, 179.0, -17.0], true));
        assert!(bboxes_intersect(fiji, [-179.5, -18.0, -178.5, -17.0], true));
        assert!(!bboxes_intersect(fiji, [10.0, -18.0, 20.0, -17.0], true));
        assert_eq!(bbox_4326_to_3857(fiji), None);

        let sf = bbox_4326_to_3857([-122.5, 37.5, -122.0, 38.0]).unwrap();
        assert!(sf[0] < sf[2] && sf[1] < sf[3]);
        assert!(sf[0] > -CAP && sf[2] < CAP && sf[1] > -CAP && sf[3] < CAP);
    }

    #[test]
    fn datetime_timestamp_row_group_pruning_skips_disjoint_group() {
        let rg_2023 = [make_row(
            "old-2023",
            [-122.5, 37.5, -122.0, 38.0],
            Some(1_688_169_600_000), // 2023-07-01T00:00:00Z
            Some(5.0),
            Some("https://example.test/2023.tif"),
            None,
        )];
        let rg_2024 = [make_row(
            "new-2024",
            [-122.5, 37.5, -122.0, 38.0],
            Some(1_719_792_000_000), // 2024-07-01T00:00:00Z
            Some(5.0),
            Some("https://example.test/2024.tif"),
            None,
        )];
        let (bytes, rg_spans) = build_stac_geoparquet_fixture(
            &[&rg_2023, &rg_2024],
            FixtureDatetimeMode::TimestampMillis,
        );
        let catalog = StacGeoParquetCatalog::from_slice(&bytes).unwrap();
        let query = CatalogQuery::new()
            .with_bbox([-123.0, 37.0, -121.0, 39.0])
            .with_datetime_ms(Some(1_704_067_200_000), None) // >= 2024-01-01T00:00:00Z
            .with_stac_asset("visual");

        let ranges_read: RefCell<Vec<Range<u64>>> = RefCell::new(Vec::new());
        let pool = BoundedPool::new(4 << 20);
        let res =
            block_on(
                catalog.query_with(&query, &pool, &DecodeOptions::default(), |ranges| {
                    ranges_read.borrow_mut().extend(ranges.iter().cloned());
                    let bufs: Vec<Vec<u8>> = ranges
                        .into_iter()
                        .map(|r| bytes[r.start as usize..r.end as usize].to_vec())
                        .collect();
                    async move { Ok::<_, &'static str>(bufs) }
                }),
            )
            .unwrap();

        assert_eq!(res.total_row_groups, 2);
        assert_eq!(res.pruned_row_groups, 1);
        assert_eq!(res.scanned_row_groups, 1);
        assert_eq!(res.candidates.len(), 1);
        assert_eq!(res.candidates[0].id, "new-2024");
        for r in ranges_read.borrow().iter() {
            assert!(
                r.start >= rg_spans[1].start && r.end <= rg_spans[1].end,
                "pruned 2023 row group should never be fetched: {r:?}"
            );
        }
    }

    #[test]
    fn multi_asset_projection_and_require_all_assets_toggle() {
        let rg = [
            make_row(
                "complete",
                [-122.5, 37.5, -122.0, 38.0],
                Some(1_720_000_000_000),
                Some(5.0),
                Some("https://example.test/complete-visual.tif"),
                Some("https://example.test/complete-red.tif"),
            ),
            make_row(
                "missing-red",
                [-122.5, 37.5, -122.0, 38.0],
                Some(1_720_100_000_000),
                Some(1.0),
                Some("https://example.test/partial-visual.tif"),
                None,
            ),
        ];
        let (bytes, _) =
            build_stac_geoparquet_fixture(&[&rg], FixtureDatetimeMode::TimestampMillis);
        let catalog = StacGeoParquetCatalog::from_slice(&bytes).unwrap();

        let q_strict = CatalogQuery::new()
            .with_stac_asset("visual")
            .with_stac_asset("red")
            .with_require_all_assets(true);
        let res_strict = catalog
            .query_slice(&bytes, &q_strict, &DecodeOptions::default())
            .unwrap();
        assert_eq!(res_strict.candidates.len(), 1);
        assert_eq!(res_strict.candidates[0].id, "complete");
        assert_eq!(
            res_strict.candidates[0].asset_href("red"),
            Some("https://example.test/complete-red.tif")
        );

        let q_relaxed = q_strict.with_require_all_assets(false);
        let res_relaxed = catalog
            .query_slice(&bytes, &q_relaxed, &DecodeOptions::default())
            .unwrap();
        assert_eq!(res_relaxed.candidates.len(), 2);
        assert_eq!(res_relaxed.candidates[0].id, "missing-red");
        assert_eq!(res_relaxed.candidates[0].asset_href("red"), None);
    }

    #[test]
    fn interval_scenes_match_datetime_range_when_datetime_is_null() {
        let jan_1 = parse_rfc3339_millis("2024-01-01T00:00:00Z").unwrap();
        let mar_1 = parse_rfc3339_millis("2024-03-01T00:00:00Z").unwrap();
        let jun_1 = parse_rfc3339_millis("2024-06-01T00:00:00Z").unwrap();
        let jul_15 = parse_rfc3339_millis("2024-07-15T00:00:00Z").unwrap();
        let aug_1 = parse_rfc3339_millis("2024-08-01T00:00:00Z").unwrap();
        let dec_31 = parse_rfc3339_millis("2024-12-31T00:00:00Z").unwrap();

        let instant_hit = make_row(
            "instant-hit",
            [-122.5, 37.5, -122.0, 38.0],
            Some(jul_15),
            Some(3.0),
            Some("https://example.test/instant.tif"),
            None,
        );
        let mut interval_hit = make_row(
            "interval-hit",
            [-122.5, 37.5, -122.0, 38.0],
            None,
            Some(5.0),
            Some("https://example.test/interval-hit.tif"),
            None,
        );
        interval_hit.start_datetime_ms = Some(mar_1);
        interval_hit.end_datetime_ms = Some(dec_31);

        let mut interval_miss = make_row(
            "interval-miss",
            [-122.5, 37.5, -122.0, 38.0],
            None,
            Some(1.0),
            Some("https://example.test/interval-miss.tif"),
            None,
        );
        interval_miss.start_datetime_ms = Some(jan_1);
        interval_miss.end_datetime_ms = Some(mar_1);

        let (bytes, _) = build_stac_geoparquet_fixture_with_opts(
            &[&[instant_hit, interval_hit, interval_miss]],
            FixtureDatetimeMode::TimestampMillis,
            true,
            DEFAULT_GEO_JSON,
        );
        let catalog = StacGeoParquetCatalog::from_slice(&bytes).unwrap();
        let query = CatalogQuery::new()
            .with_bbox([-123.0, 37.0, -121.0, 39.0])
            .with_datetime_ms(Some(jun_1), Some(aug_1))
            .with_stac_asset("visual");

        let res = catalog
            .query_slice(&bytes, &query, &DecodeOptions::default())
            .unwrap();
        let ids: Vec<&str> = res.candidates.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["instant-hit", "interval-hit"]);
        assert_eq!(res.candidates[1].datetime_ms, None);
        assert_eq!(res.candidates[1].start_datetime_ms, Some(mar_1));
        assert_eq!(res.candidates[1].end_datetime_ms, Some(dec_31));
    }

    #[test]
    fn legacy_timestamp_micros_converted_type_prunes_and_decodes() {
        let ts_2023 = parse_rfc3339_millis("2023-07-01T00:00:00Z").unwrap();
        let ts_2024 = parse_rfc3339_millis("2024-07-01T12:34:56.789Z").unwrap();
        let rg_2023 = [make_row(
            "legacy-2023",
            [-122.5, 37.5, -122.0, 38.0],
            Some(ts_2023),
            Some(5.0),
            Some("https://example.test/2023.tif"),
            None,
        )];
        let rg_2024 = [make_row(
            "legacy-2024",
            [-122.5, 37.5, -122.0, 38.0],
            Some(ts_2024),
            Some(5.0),
            Some("https://example.test/2024.tif"),
            None,
        )];
        let (bytes, _) = build_stac_geoparquet_fixture(
            &[&rg_2023, &rg_2024],
            FixtureDatetimeMode::LegacyTimestampMicros,
        );
        let catalog = StacGeoParquetCatalog::from_slice(&bytes).unwrap();
        let cutoff = parse_rfc3339_millis("2024-01-01T00:00:00Z").unwrap();
        let query = CatalogQuery::new()
            .with_datetime_ms(Some(cutoff), None)
            .with_stac_asset("visual");
        let res = catalog
            .query_slice(&bytes, &query, &DecodeOptions::default())
            .unwrap();
        assert_eq!(res.total_row_groups, 2);
        assert_eq!(res.pruned_row_groups, 1);
        assert_eq!(res.scanned_row_groups, 1);
        assert_eq!(res.candidates.len(), 1);
        assert_eq!(res.candidates[0].id, "legacy-2024");
        assert_eq!(res.candidates[0].datetime_ms, Some(ts_2024));
    }

    #[test]
    fn projected_crs_catalog_emits_conservative_none_bounds() {
        let projected_geo_json = r#"{"version":"1.1.0","primary_column":"geometry","columns":{"geometry":{"encoding":"WKB","geometry_types":["Polygon"],"crs":{"type":"ProjectedCRS","name":"WGS 84 / UTM zone 10N","id":{"authority":"EPSG","code":32610}},"covering":{"bbox":{"xmin":["bbox","xmin"],"ymin":["bbox","ymin"],"xmax":["bbox","xmax"],"ymax":["bbox","ymax"]}}}}}"#;
        let rg = [make_row(
            "utm-scene",
            [500_000.0, 4_150_000.0, 600_000.0, 4_250_000.0],
            Some(1_720_000_000_000),
            Some(2.0),
            Some("https://example.test/utm.tif"),
            None,
        )];
        let (bytes, _) = build_stac_geoparquet_fixture_with_opts(
            &[&rg],
            FixtureDatetimeMode::TimestampMillis,
            false,
            projected_geo_json,
        );
        let catalog = StacGeoParquetCatalog::from_slice(&bytes).unwrap();
        assert!(!catalog.is_geographic_wgs84());

        let query = CatalogQuery::new()
            .with_bbox([520_000.0, 4_160_000.0, 580_000.0, 4_200_000.0])
            .with_stac_asset("visual");
        let res = catalog
            .query_slice(&bytes, &query, &DecodeOptions::default())
            .unwrap();
        assert!(!res.geographic);
        assert_eq!(res.candidates.len(), 1);
        let scenes = res.to_mosaic_scenes(|_| vec![InputBinding::auto(SourceId(1), 0)]);
        assert_eq!(scenes.len(), 1);
        assert_eq!(
            scenes[0].bounds, None,
            "projected CRS scenes must emit conservative None bounds instead of treating meters as WGS84 degrees"
        );
    }

    #[test]
    fn rfc3339_calendar_validation_and_antimeridian_180_contact() {
        assert_eq!(parse_rfc3339_millis("2023-02-29T00:00:00Z"), None);
        assert_eq!(parse_rfc3339_millis("2024-04-31T00:00:00Z"), None);
        assert!(parse_rfc3339_millis("2024-02-29T00:00:00Z").is_some());
        assert!(parse_rfc3339_millis("2000-02-29T00:00:00Z").is_some());
        assert_eq!(parse_rfc3339_millis("1900-02-29T00:00:00Z"), None);

        // Exact +180 vs -180 meridian contact on geographic boxes.
        assert!(bboxes_intersect(
            [170.0, -10.0, 180.0, 10.0],
            [-180.0, -10.0, -170.0, 10.0],
            true
        ));
        assert!(bboxes_intersect(
            [-180.0, -10.0, -170.0, 10.0],
            [170.0, -10.0, 180.0, 10.0],
            true
        ));
        // Planar boxes do not wrap at +/-180.
        assert!(!bboxes_intersect(
            [170.0, -10.0, 180.0, 10.0],
            [-180.0, -10.0, -170.0, 10.0],
            false
        ));
    }
}

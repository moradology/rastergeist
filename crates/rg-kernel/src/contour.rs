//! Client-side raster-to-vector extraction over `isoline`: marching-squares
//! contours, nested isobands, GDAL-style discrete polygonization, and direct
//! Mapbox Vector Tile (MVT 2.1) protobuf encoding.

use std::sync::OnceLock;

pub use isoline::{
    Bbox, CellGrid, ClassPolygons, Contour, Error as IsolineError, GridError, Isoband, Limits,
    NodeGrid, Polygon, Resource,
    mvt::{
        self, DEFAULT_BUFFER, DEFAULT_EXTENT, Layer, MvtError, Value as MvtValue, WorldLayer,
        encode_tile, encode_tile_into,
    },
    rows::{Features, Operation as VectorOp, Rows},
};

/// Node placement convention for contour and isoband extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GridLayout {
    /// Nodes at pixel centers `(col + 0.5, row + 0.5)` (standard GDAL/GeoTIFF
    /// raster convention).
    #[default]
    PixelCenters,
    /// Outer nodes lie exactly on the bounding-box edges so adjacent tiles that
    /// share an edge produce watertight seams.
    Vertices,
}

/// Georeferenced `f32` raster view ready for `isoline` contours, isobands,
/// and discrete class polygonization.
///
/// Extraction borrows the original samples. Only the compatibility accessor
/// [`Self::values`] materializes a NaN-masked slice when needed.
#[derive(Debug, Clone)]
pub struct ScalarGrid<'a> {
    node_grid: NodeGrid<'a, f32>,
    nodata: Option<f32>,
    sanitized: OnceLock<Vec<f32>>,
    layout: GridLayout,
}

impl<'a> ScalarGrid<'a> {
    /// Wrap a row-major `width × height` slice of `f32` samples covering
    /// north-up world `bbox = [min_x, min_y, max_x, max_y]`.
    ///
    /// If `nodata` is `Some(nd)` with a finite value, any sample equal to `nd`
    /// is masked during extraction without rewriting the input.
    pub fn from_bbox(
        bbox: impl Into<Bbox>,
        width: usize,
        height: usize,
        values: &'a [f32],
        layout: GridLayout,
        nodata: Option<f32>,
    ) -> Result<Self, GridError> {
        let bbox = bbox.into();
        let nodata = nodata.filter(|v| !v.is_nan());
        let node_grid = match layout {
            GridLayout::PixelCenters => NodeGrid::pixel_centers_f32(bbox, width, height, values)?,
            GridLayout::Vertices => NodeGrid::vertices_f32(bbox, width, height, values)?,
        };
        let node_grid = match nodata {
            Some(nd) => node_grid.with_nodata(nd),
            None => node_grid,
        };
        Ok(Self {
            node_grid,
            layout,
            nodata,
            sanitized: OnceLock::new(),
        })
    }

    /// Construct from a north-up GDAL/GeoTIFF affine transform
    /// `(origin_x, pixel_w, origin_y, pixel_h)` where `pixel_w > 0.0` and
    /// `pixel_h < 0.0` (top-left origin, Y-down rows).
    ///
    /// For [`GridLayout::PixelCenters`], the grid spans `width * pixel_w` by
    /// `height * |pixel_h|` (pixel edges). For [`GridLayout::Vertices`], outer
    /// nodes lie on the bounding box edges so the span is `(width - 1) * pixel_w`
    /// by `(height - 1) * |pixel_h|`, preserving exact `pixel_w` / `|pixel_h|`
    /// spacing between adjacent nodes.
    #[allow(clippy::too_many_arguments)]
    pub fn from_north_up_affine(
        origin_x: f64,
        pixel_w: f64,
        origin_y: f64,
        pixel_h: f64,
        width: usize,
        height: usize,
        values: &'a [f32],
        layout: GridLayout,
        nodata: Option<f32>,
    ) -> Result<Self, GridError> {
        if width < 2 || height < 2 {
            return Err(GridError::TooSmall {
                width,
                height,
                min_side: 2,
            });
        }
        if !(origin_x.is_finite()
            && pixel_w.is_finite()
            && origin_y.is_finite()
            && pixel_h.is_finite())
        {
            return Err(GridError::NonFiniteBbox {
                bbox: [origin_x, origin_y, origin_x, origin_y],
            });
        }
        if !(pixel_w > 0.0 && pixel_h < 0.0) {
            return Err(GridError::InvalidCellSize {
                step_x: pixel_w,
                step_y: -pixel_h,
            });
        }
        let (intervals_x, intervals_y) = match layout {
            GridLayout::PixelCenters => (width as f64, height as f64),
            GridLayout::Vertices => ((width - 1) as f64, (height - 1) as f64),
        };
        let min_x = origin_x;
        let max_x = origin_x + pixel_w * intervals_x;
        let max_y = origin_y;
        let min_y = origin_y + pixel_h * intervals_y;
        Self::from_bbox(
            [min_x, min_y, max_x, max_y],
            width,
            height,
            values,
            layout,
            nodata,
        )
    }

    /// Grid width in samples.
    #[inline]
    pub fn width(&self) -> usize {
        self.node_grid.width()
    }

    /// Grid height in samples.
    #[inline]
    pub fn height(&self) -> usize {
        self.node_grid.height()
    }

    /// World bounding box `[min_x, min_y, max_x, max_y]`.
    #[inline]
    pub fn bbox(&self) -> Bbox {
        self.node_grid.bbox()
    }

    /// Node layout convention used for contours and isobands.
    #[inline]
    pub fn layout(&self) -> GridLayout {
        self.layout
    }

    /// Sanitized row-major `f32` values (with any finite `nodata` sentinel
    /// replaced by `f32::NAN`).
    #[inline]
    pub fn values(&self) -> &[f32] {
        let values = self.node_grid.values();
        let Some(nd) = self.nodata else { return values };
        let masked = self.sanitized.get_or_init(|| {
            if !values.contains(&nd) {
                return Vec::new();
            }
            values
                .iter()
                .map(|&v| if v == nd { f32::NAN } else { v })
                .collect()
        });
        if masked.is_empty() { values } else { masked }
    }

    /// Borrow the underlying `isoline::NodeGrid<'_, f32>`.
    #[inline]
    pub fn as_node_grid(&self) -> &NodeGrid<'a, f32> {
        &self.node_grid
    }

    /// Borrow as an `isoline::CellGrid<'_, f32>` for discrete class polygonization.
    pub fn as_cell_grid(&self) -> CellGrid<'_, f32> {
        let grid = CellGrid::from_f32(
            self.node_grid.bbox(),
            self.node_grid.width(),
            self.node_grid.height(),
            self.node_grid.values(),
        )
        .expect("validated NodeGrid is always a valid CellGrid");
        match self.nodata {
            Some(nd) => grid.with_nodata(nd),
            None => grid,
        }
    }

    /// Finite `(min, max)` across all samples, or `None` if all samples are nodata.
    pub fn finite_min_max(&self) -> Option<(f64, f64)> {
        self.node_grid.finite_min_max()
    }

    /// Multiples of `interval` within this grid's finite value range
    /// (`NodeGrid::levels_every`).
    pub fn levels_every(&self, interval: f64) -> Result<Vec<f64>, IsolineError> {
        self.node_grid.levels_every(interval)
    }

    /// Extract marching-squares contour polylines at `levels`.
    pub fn contours(&self, levels: &[f64]) -> Result<Vec<Contour>, IsolineError> {
        self.node_grid.contours(levels)
    }

    /// Extract marching-squares contour polylines at every multiple of `interval`.
    pub fn contours_every(&self, interval: f64) -> Result<Vec<Contour>, IsolineError> {
        let levels = self.node_grid.levels_every(interval)?;
        self.node_grid.contours(&levels)
    }

    /// Extract marching-squares contour polylines with explicit resource [`Limits`].
    pub fn contours_with_limits(
        &self,
        levels: &[f64],
        limits: Limits,
    ) -> Result<Vec<Contour>, IsolineError> {
        self.node_grid.contours_with_limits(levels, limits)
    }

    /// Extract filled nested isoband polygons for sorted threshold `breaks`.
    pub fn isobands(&self, breaks: &[f64]) -> Result<Vec<Isoband>, IsolineError> {
        self.node_grid.isobands(breaks)
    }

    /// Extract filled nested isobands between consecutive multiples of `interval`.
    pub fn isobands_every(&self, interval: f64) -> Result<Vec<Isoband>, IsolineError> {
        let breaks = self.node_grid.levels_every(interval)?;
        if breaks.len() < 2 {
            return Ok(Vec::new());
        }
        self.node_grid.isobands(&breaks)
    }

    /// Extract filled nested isobands with explicit resource [`Limits`].
    pub fn isobands_with_limits(
        &self,
        breaks: &[f64],
        limits: Limits,
    ) -> Result<Vec<Isoband>, IsolineError> {
        self.node_grid.isobands_with_limits(breaks, limits)
    }

    /// Extract GDAL-style 4-connected class polygons from discrete values.
    pub fn polygonize(&self) -> Result<Vec<ClassPolygons>, IsolineError> {
        self.as_cell_grid().polygonize()
    }

    /// Extract discrete class polygons with explicit resource [`Limits`].
    pub fn polygonize_with_limits(
        &self,
        limits: Limits,
    ) -> Result<Vec<ClassPolygons>, IsolineError> {
        self.as_cell_grid().polygonize_with_limits(limits)
    }
}

/// Encode extracted [`Contour`] polylines into a single-layer Mapbox Vector
/// Tile (MVT 2.1) protobuf using [`Layer::in_world`].
///
/// Each surviving contour feature carries a `"level"` numeric property.
pub fn encode_contours_mvt(
    layer_name: &str,
    tile_bbox: impl Into<Bbox>,
    contours: &[Contour],
    extent: u32,
    buffer: u32,
) -> Result<Vec<u8>, MvtError> {
    let mut layer = Layer::with_extent(layer_name, extent, buffer)?;
    {
        let mut world = layer.in_world(tile_bbox)?;
        for (idx, contour) in contours.iter().enumerate() {
            world.push(
                Some(idx as u64 + 1),
                contour,
                [("level", MvtValue::from(contour.level))],
            );
        }
    }
    encode_tile(&[layer])
}

/// Encode extracted [`Isoband`] polygons into a single-layer Mapbox Vector
/// Tile (MVT 2.1) protobuf using [`Layer::in_world`].
///
/// Each surviving isoband feature carries `"lower"` and `"upper"` numeric properties.
pub fn encode_isobands_mvt(
    layer_name: &str,
    tile_bbox: impl Into<Bbox>,
    isobands: &[Isoband],
    extent: u32,
    buffer: u32,
) -> Result<Vec<u8>, MvtError> {
    let mut layer = Layer::with_extent(layer_name, extent, buffer)?;
    {
        let mut world = layer.in_world(tile_bbox)?;
        for (idx, band) in isobands.iter().enumerate() {
            world.push(
                Some(idx as u64 + 1),
                band,
                [
                    ("lower", MvtValue::from(band.lower)),
                    ("upper", MvtValue::from(band.upper)),
                ],
            );
        }
    }
    encode_tile(&[layer])
}

/// Encode extracted [`ClassPolygons`] into a single-layer Mapbox Vector Tile
/// (MVT 2.1) protobuf using [`Layer::in_world`].
///
/// Each surviving class feature carries a `"class"` integer property.
pub fn encode_classes_mvt(
    layer_name: &str,
    tile_bbox: impl Into<Bbox>,
    classes: &[ClassPolygons],
    extent: u32,
    buffer: u32,
) -> Result<Vec<u8>, MvtError> {
    let mut layer = Layer::with_extent(layer_name, extent, buffer)?;
    {
        let mut world = layer.in_world(tile_bbox)?;
        for (idx, class) in classes.iter().enumerate() {
            world.push(
                Some(idx as u64 + 1),
                class,
                [("class", MvtValue::from(class.class))],
            );
        }
    }
    encode_tile(&[layer])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decode the top-level protobuf length-delimited `Tile.layers` field (tag 3,
    /// wire type 2 => byte `0x1a`) to verify valid MVT 2.1 wire framing.
    fn assert_valid_mvt_tile_with_layer(bytes: &[u8], expected_layer_name: &str) {
        assert!(!bytes.is_empty(), "MVT tile must be non-empty");
        // First byte of a non-empty MVT Tile is field 3 (layers), wire type 2: (3 << 3) | 2 = 0x1a.
        assert_eq!(bytes[0], 0x1a, "expected MVT Tile.layers tag 0x1a");
        // Decode varint length of the layer message and confirm it fits exactly.
        let mut pos = 1;
        let mut len: usize = 0;
        let mut shift = 0;
        loop {
            assert!(pos < bytes.len(), "truncated varint in MVT tile");
            let b = bytes[pos];
            pos += 1;
            len |= ((b & 0x7f) as usize) << shift;
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
        }
        assert_eq!(
            pos + len,
            bytes.len(),
            "single-layer MVT tile length must match protobuf frame"
        );
        // Layer name is encoded as UTF-8 bytes inside the layer payload.
        let payload = &bytes[pos..];
        assert!(
            payload
                .windows(expected_layer_name.len())
                .any(|w| w == expected_layer_name.as_bytes()),
            "MVT layer payload must contain layer name {expected_layer_name:?}"
        );
    }

    #[test]
    fn gaussian_dem_produces_closed_contours_isobands_and_valid_mvt() {
        let (w, h) = (33usize, 33usize);
        let bbox = [100.0, 200.0, 132.0, 232.0];
        let mut dem = Vec::with_capacity(w * h);
        let cx = 16.0f64;
        let cy = 16.0f64;
        for r in 0..h {
            for c in 0..w {
                let dx = c as f64 - cx;
                let dy = r as f64 - cy;
                let elev = 100.0 * (-(dx * dx + dy * dy) / 50.0).exp();
                dem.push(elev as f32);
            }
        }

        let grid = ScalarGrid::from_bbox(bbox, w, h, &dem, GridLayout::Vertices, None)
            .expect("valid Gaussian DEM grid");
        assert!(std::ptr::eq(grid.values().as_ptr(), dem.as_ptr()));

        let levels = grid.levels_every(20.0).expect("levels_every");
        assert_eq!(levels, vec![20.0, 40.0, 60.0, 80.0, 100.0]);

        let contours = grid.contours(&[20.0, 40.0, 60.0, 80.0]).expect("contours");
        assert_eq!(contours.len(), 4);
        for c in &contours {
            assert_eq!(c.lines.len(), 1, "level {} should form one ring", c.level);
            let ring = &c.lines[0];
            assert!(ring.len() >= 8);
            assert_eq!(ring.first(), ring.last(), "Gaussian contour must be closed");
            for &[x, y] in ring {
                assert!(
                    (bbox[0]..=bbox[2]).contains(&x) && (bbox[1]..=bbox[3]).contains(&y),
                    "point [{x}, {y}] out of world bbox {bbox:?}"
                );
            }
        }

        let isobands = grid.isobands(&[20.0, 40.0, 60.0, 80.0]).expect("isobands");
        assert_eq!(isobands.len(), 3);
        for band in &isobands {
            assert!(!band.polygons.is_empty());
            // Annular isobands around a Gaussian peak should have a hole for inner bands.
            assert!(
                !band.polygons[0].holes.is_empty(),
                "band [{}, {}) should have an inner hole",
                band.lower,
                band.upper
            );
        }

        let contour_mvt =
            encode_contours_mvt("contours", bbox, &contours, DEFAULT_EXTENT, DEFAULT_BUFFER)
                .expect("encode_contours_mvt");
        assert_valid_mvt_tile_with_layer(&contour_mvt, "contours");

        let band_mvt =
            encode_isobands_mvt("isobands", bbox, &isobands, DEFAULT_EXTENT, DEFAULT_BUFFER)
                .expect("encode_isobands_mvt");
        assert_valid_mvt_tile_with_layer(&band_mvt, "isobands");
    }

    #[test]
    fn sloped_dem_from_north_up_affine_produces_open_isolines_in_world_coords() {
        let (w, h) = (17usize, 17usize);
        // Linear ramp along X: z(c, r) = 10 * c (0..=160).
        let mut dem = Vec::with_capacity(w * h);
        for _r in 0..h {
            for c in 0..w {
                dem.push((c as f32) * 10.0);
            }
        }
        // North-up affine with Vertices layout: 17 nodes spaced 2m apart span
        // 16 intervals (32m) -> bbox [500, 968, 532, 1000], so node c is at x = 500 + 2*c.
        let grid = ScalarGrid::from_north_up_affine(
            500.0,
            2.0,
            1000.0,
            -2.0,
            w,
            h,
            &dem,
            GridLayout::Vertices,
            None,
        )
        .expect("valid north-up affine grid");
        assert_eq!(grid.bbox(), [500.0, 968.0, 532.0, 1000.0]);

        let contours = grid.contours_every(50.0).expect("contours_every");
        // Levels 50, 100, 150 cross the interior at cols 5, 10, 15 -> x = 510, 520, 530.
        let interior: Vec<&Contour> = contours
            .iter()
            .filter(|c| [50.0, 100.0, 150.0].contains(&c.level))
            .collect();
        assert_eq!(interior.len(), 3);
        for c in interior {
            assert_eq!(c.lines.len(), 1);
            let line = &c.lines[0];
            // Open isoline spanning top edge to bottom edge.
            assert_ne!(line.first(), line.last(), "sloped isoline must be open");
            let expected_x = 500.0 + (c.level / 10.0) * 2.0;
            for &[x, y] in line {
                assert!(
                    (x - expected_x).abs() < 1e-6,
                    "level {}: x={x} expected {expected_x}",
                    c.level
                );
                assert!((968.0..=1000.0).contains(&y));
            }
        }

        // PixelCenters layout spans width * pixel_w = 34m -> bbox [500, 966, 534, 1000].
        let center_grid = ScalarGrid::from_north_up_affine(
            500.0,
            2.0,
            1000.0,
            -2.0,
            w,
            h,
            &dem,
            GridLayout::PixelCenters,
            None,
        )
        .expect("valid north-up pixel-centers grid");
        assert_eq!(center_grid.bbox(), [500.0, 966.0, 534.0, 1000.0]);
    }

    #[test]
    fn nodata_sentinel_and_nan_are_masked_cleanly() {
        let (w, h) = (9usize, 9usize);
        let bbox = [0.0, 0.0, 9.0, 9.0];
        let mut dem = Vec::with_capacity(w * h);
        for r in 0..h {
            for c in 0..w {
                dem.push((c as f32) * 10.0 + (r as f32));
            }
        }
        // Punch a 3x3 nodata hole in the center using both -9999.0 and NaN.
        for r in 3..6 {
            for c in 3..6 {
                dem[r * w + c] = if (r + c) % 2 == 0 { -9999.0 } else { f32::NAN };
            }
        }

        let grid = ScalarGrid::from_bbox(bbox, w, h, &dem, GridLayout::PixelCenters, Some(-9999.0))
            .expect("valid grid with nodata");
        assert!(std::ptr::eq(grid.as_node_grid().values(), dem.as_slice()));
        assert!(std::ptr::eq(grid.as_cell_grid().values(), dem.as_slice()));
        assert!(grid.polygonize().unwrap().iter().all(|c| c.class != -9999));
        assert!(grid.sanitized.get().is_none());
        assert!(grid.values()[3 * w + 3].is_nan());
        let (min, max) = grid.finite_min_max().expect("finite range");
        assert!(
            min >= 0.0 && max <= 88.0,
            "sentinel leaked into range: ({min}, {max})"
        );

        let contours = grid.contours(&[40.0]).expect("contours with nodata hole");
        assert_eq!(contours.len(), 1);
        // The 40.0 isoline runs along col 4, which is split in two by the 3x3 nodata hole.
        assert!(
            contours[0].lines.len() >= 2,
            "nodata hole must split the central isoline, got {} lines",
            contours[0].lines.len()
        );
    }

    #[test]
    fn polygonize_and_classes_mvt() {
        let (w, h) = (4usize, 4usize);
        let bbox = [0.0, 0.0, 4.0, 4.0];
        #[rustfmt::skip]
        let classes_grid: [f32; 16] = [
            1.0, 1.0, 2.0, 2.0,
            1.0, 1.0, 2.0, 2.0,
            -9999.0, -9999.0, 2.0, 2.0,
            -9999.0, -9999.0, 3.0, 3.0,
        ];

        let grid = ScalarGrid::from_bbox(
            bbox,
            w,
            h,
            &classes_grid,
            GridLayout::PixelCenters,
            Some(-9999.0),
        )
        .expect("valid class grid");
        let classes = grid.polygonize().expect("polygonize");
        let class_ids: Vec<i64> = classes.iter().map(|c| c.class).collect();
        assert_eq!(class_ids, vec![1, 2, 3]);
        for c in &classes {
            assert_eq!(c.polygons.len(), 1);
        }

        let mvt = encode_classes_mvt("landcover", bbox, &classes, DEFAULT_EXTENT, DEFAULT_BUFFER)
            .expect("encode_classes_mvt");
        assert_valid_mvt_tile_with_layer(&mvt, "landcover");
    }
}

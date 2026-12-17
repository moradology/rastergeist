//! Test-only GeoTIFF fixtures and an independent block decode oracle.
//!
//! - [`geotiff`] writes tiled or stripped GeoTIFFs with predictors, Deflate and 2× overviews.
//!   `cog_header::test_util::GeoTiffBuilder` lays out the IFDs; this crate encodes the pixels.
//! - [`oracle`] decodes single blocks with its own IFD reader, inflate call and predictor
//!   reversal. It shares no decode code with `rg-format`, so tests can check rastergeist's
//!   decode path against it.
//!
//! Both replace the parts of cogzilla-tiff 0.15 that rastergeist's tests used, with the same
//! tags, tile padding, Deflate stream, overview averaging and sample validity rules.

pub mod geotiff;
pub mod oracle;
mod overview;

pub use cog_header::test_util::GeoTiffBuilder;
pub use rg_format::{TiffCompression as Compression, TiffPredictor as Predictor};

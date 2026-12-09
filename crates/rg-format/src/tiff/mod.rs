//! Sparse, single-object OME-TIFF directory and plane indexing.
pub mod ifd;
pub mod ome;
mod ome_xml;
pub use ifd::{DirectoryWalker, NeedRange, WalkError};
pub use ome::OmeLocator;

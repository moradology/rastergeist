//! Zarr v3 regular chunk grids and indexed shards.
pub mod codec;
pub use codec::{ChunkCodec, Crc32c};
#[cfg(feature = "zarr")]
mod json;
#[cfg(feature = "zarr")]
pub mod meta;
#[cfg(feature = "zarr")]
pub use meta::ZarrIndex;
#[cfg(feature = "zarr")]
pub mod shard;
#[cfg(all(test, feature = "zarr"))]
mod tests;

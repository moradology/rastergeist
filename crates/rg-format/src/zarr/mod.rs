//! Zarr v2/v3 regular chunk grids, indexed shards, and virtual Zarr stores.
pub mod codec;
pub use codec::{ChunkCodec, ChunkCompression, Crc32c};
#[cfg(feature = "zarr")]
mod json;
#[cfg(feature = "zarr")]
pub mod meta;
#[cfg(feature = "zarr")]
pub use meta::ZarrIndex;
#[cfg(feature = "zarr")]
pub mod shard;
#[cfg(feature = "zarr")]
pub mod virtual_store;
#[cfg(feature = "zarr")]
pub use virtual_store::{VirtualArrayLayout, VirtualChunkRef};
#[cfg(feature = "format-virtual-zarr")]
pub mod kerchunk;
#[cfg(feature = "zarr")]
pub mod probe;
#[cfg(all(test, feature = "zarr"))]
mod tests;

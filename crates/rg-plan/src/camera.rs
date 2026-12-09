//! Camera/mesh API lives in `rg-mesh`; this module re-exports it and hosts the
//! occlusion pass, which still depends on mosaic types.
pub use rg_mesh::*;

mod occlusion;
#[cfg(test)]
pub(crate) use occlusion::exclude_occluded_reference;
pub(crate) use occlusion::{Occluder, exclude_occluded};

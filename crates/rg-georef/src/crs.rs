//! Bridge helpers between `rg-format` / `cog-header` metadata types and `pure-proj`.
use pure_proj::geotiff::GeoKeys;
use pure_proj::{CrsError, CrsModel};

/// Resolve a `cog-header` / `pure-proj` [`GeoKeys`] directory via `pure-proj`.
#[inline]
pub fn crs_from_geo_keys(gk: &GeoKeys) -> Result<CrsModel, CrsError> {
    CrsModel::from_geokeys(gk)
}

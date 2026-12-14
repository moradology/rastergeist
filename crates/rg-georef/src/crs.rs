//! Bridge helpers between `rg-format` / `cog-header` metadata types and `pure-proj`.
use cogzilla_raster::Affine2D as RasterAffine2D;
use pure_proj::geotiff::GeoKeys;
use pure_proj::{Affine2D as PureAffine2D, CrsError, CrsModel};

/// Convert a `cogzilla-raster` affine transform into a `pure-proj` [`PureAffine2D`].
#[inline]
pub const fn pure_affine(a: RasterAffine2D) -> PureAffine2D {
    PureAffine2D {
        a: a.a,
        b: a.b,
        c: a.c,
        d: a.d,
        e: a.e,
        f: a.f,
    }
}

/// Resolve a `cog-header` / `pure-proj` [`GeoKeys`] directory via `pure-proj`.
#[inline]
pub fn crs_from_geo_keys(gk: &GeoKeys) -> Result<CrsModel, CrsError> {
    CrsModel::from_geokeys(gk)
}

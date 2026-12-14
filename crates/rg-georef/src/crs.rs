//! Bridge helpers between `cogzilla-raster` metadata types and `pure-proj`.
use cogzilla_raster::{Affine2D as RasterAffine2D, GeoKeys as RasterGeoKeys};
use pure_proj::geotiff::GeoKeys as PureGeoKeys;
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

/// Resolve a `cogzilla-tiff` / `cogzilla-raster` [`RasterGeoKeys`] directory via `pure-proj`.
pub fn crs_from_geo_keys(gk: &RasterGeoKeys) -> Result<CrsModel, CrsError> {
    let RasterGeoKeys {
        model_type,
        raster_type,
        geographic_type,
        vertical_type,
        projected_cs_type,
        projection_code,
        proj_coord_trans,
        proj_linear_units,
        semi_major_axis,
        semi_minor_axis,
        inv_flattening,
        std_parallel_1,
        std_parallel_2,
        nat_origin_long,
        nat_origin_lat,
        false_easting,
        false_northing,
        center_long,
        center_lat,
        scale_at_nat_origin,
        geodetic_datum,
        prime_meridian,
        prime_meridian_long,
        geog_angular_units,
        ellipsoid,
        false_origin_long,
        false_origin_lat,
        false_origin_easting,
        false_origin_northing,
        center_easting,
        center_northing,
        scale_at_center,
        azimuth_angle,
        straight_vert_pole_long,
        rectified_grid_angle,
        gt_citation,
        pcs_citation,
    } = gk;

    let mut pure = PureGeoKeys::default();
    pure.model_type = *model_type;
    pure.raster_type = *raster_type;
    pure.geographic_type = *geographic_type;
    pure.vertical_type = *vertical_type;
    pure.projected_cs_type = *projected_cs_type;
    pure.projection_code = *projection_code;
    pure.proj_coord_trans = *proj_coord_trans;
    pure.proj_linear_units = *proj_linear_units;
    pure.semi_major_axis = *semi_major_axis;
    pure.semi_minor_axis = *semi_minor_axis;
    pure.inv_flattening = *inv_flattening;
    pure.std_parallel_1 = *std_parallel_1;
    pure.std_parallel_2 = *std_parallel_2;
    pure.nat_origin_long = *nat_origin_long;
    pure.nat_origin_lat = *nat_origin_lat;
    pure.false_easting = *false_easting;
    pure.false_northing = *false_northing;
    pure.center_long = *center_long;
    pure.center_lat = *center_lat;
    pure.scale_at_nat_origin = *scale_at_nat_origin;
    pure.geodetic_datum = *geodetic_datum;
    pure.prime_meridian = *prime_meridian;
    pure.prime_meridian_long = *prime_meridian_long;
    pure.geog_angular_units = *geog_angular_units;
    pure.ellipsoid = *ellipsoid;
    pure.false_origin_long = *false_origin_long;
    pure.false_origin_lat = *false_origin_lat;
    pure.false_origin_easting = *false_origin_easting;
    pure.false_origin_northing = *false_origin_northing;
    pure.center_easting = *center_easting;
    pure.center_northing = *center_northing;
    pure.scale_at_center = *scale_at_center;
    pure.azimuth_angle = *azimuth_angle;
    pure.straight_vert_pole_long = *straight_vert_pole_long;
    pure.rectified_grid_angle = *rectified_grid_angle;
    pure.gt_citation = gt_citation.clone();
    pure.pcs_citation = pcs_citation.clone();
    CrsModel::from_geokeys(&pure)
}

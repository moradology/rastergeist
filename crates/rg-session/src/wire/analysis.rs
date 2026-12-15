//! Submit 13. Polygon ends count rings, ring ends count XY pairs.
use super::*;
use rg_exec::analysis::*;

fn limit(r: &Rd, max: u32) -> R<()> {
    if Rd(r.0).u32()? > max {
        return err("analysis list too long");
    }
    Ok(())
}

pub(super) fn decode(r: &mut Rd) -> R<Submit> {
    // Bound all auxiliary allocations before decoding variable-length lists.
    if r.0.len() > 32 * 1024 * 1024 {
        return err("analysis command too large");
    }
    limit(r, crate::limits::MAX_BINDINGS)?;
    let bindings = r.pairs()?;
    let ir = r.bytes()?;
    let (grid, operation) = match r.u32()? {
        #[cfg(feature = "zonal-stats")]
        0 => decode_zonal(r)?,
        #[cfg(feature = "contours")]
        1 => decode_vector(r)?,
        _ => return err("unsupported analysis grid"),
    };
    Ok(Submit::Analysis {
        bindings,
        ir,
        grid,
        operation,
    })
}

#[cfg(feature = "zonal-stats")]
fn decode_zonal(r: &mut Rd) -> R<(AnalysisGrid, AnalysisOp)> {
    let grid = AnalysisGrid::Source { ifd: r.short()? };
    if r.u32()? != 0 {
        return err("unsupported analysis operation");
    }
    let crs = match r.u32()? {
        0 => GeometryCrs::Source,
        1 => GeometryCrs::Wgs84,
        2 => GeometryCrs::WebMercator,
        _ => return err("invalid geometry CRS"),
    };
    let weighting = match r.u32()? {
        0 => Weighting::Area,
        1 => Weighting::Coverage,
        _ => return err("invalid weighting"),
    };
    limit(r, 250_000)?;
    let polygon_ends = r.words()?;
    limit(r, 250_000)?;
    let ring_ends = r.words()?;
    let n = r.u32()? as usize;
    if n > 2_000_000
        || !n.is_multiple_of(2)
        || ring_ends.len() > n / 8
        || polygon_ends.len() > ring_ends.len()
    {
        return err("invalid polygon coordinate count");
    }
    let mut xy = Rd(r.take(n * 8)?);
    let mut polygons = Vec::new();
    let mut i = 0;
    let mut point = 0;
    for end in polygon_ends {
        let end = end as usize;
        if end <= i || end > ring_ends.len() {
            return err("invalid polygon offset");
        }
        let mut polygon = Vec::new();
        for &stop in &ring_ends[i..end] {
            let stop = stop as usize;
            if stop < point + 4 || stop > n / 2 {
                return err("invalid ring offset");
            }
            let ring = (point..stop)
                .map(|_| Ok([xy.f64()?, xy.f64()?]))
                .collect::<R<Vec<_>>>()?;
            polygon.push(ring);
            point = stop;
        }
        polygons.push(polygon);
        i = end;
    }
    if i != ring_ends.len() || point != n / 2 {
        return err("unclaimed polygon coordinates");
    }
    let geometry = if polygons.len() == 1 {
        ZoneGeometry::Polygon(polygons.pop().unwrap())
    } else {
        ZoneGeometry::MultiPolygon(polygons)
    };
    limit(r, MAX_QUANTILES as u32)?;
    let quantiles = r.items(8, |r| r.f64())?;
    let operation = AnalysisOp::Zonal(ZonalSpec {
        geometry,
        crs,
        weighting,
        quantiles,
    });
    Ok((grid, operation))
}

#[cfg(feature = "contours")]
fn decode_vector(r: &mut Rd) -> R<(AnalysisGrid, AnalysisOp)> {
    use rg_kernel::ResampleMode;
    let g = VectorGrid {
        bounds: r.bounds()?,
        width: r.u32()?,
        height: r.u32()?,
        resample: match r.u32()? {
            0 => ResampleMode::Nearest,
            1 => ResampleMode::Bilinear,
            _ => return err("invalid vector resampling"),
        },
    };
    let tag = r.u32()?;
    limit(r, MAX_LEVELS as u32)?;
    let levels = r.items(8, |r| r.f64())?;
    let operation = match tag {
        1 => VectorOp::Contours(levels),
        2 => VectorOp::Isobands(levels),
        3 if levels.is_empty() => VectorOp::Polygonize,
        _ => return err("invalid vector operation"),
    };
    let output = match r.u32()? {
        0 => VectorOutput::Geometry,
        1 => {
            limit(r, 256)?;
            VectorOutput::Mvt {
                layer: r.str()?,
                tile_bbox: r.bounds()?,
                extent: r.u32()?,
                buffer: r.u32()?,
            }
        }
        _ => return err("invalid vector output"),
    };
    Ok((
        AnalysisGrid::WebMercator(g),
        AnalysisOp::Vector(VectorSpec { operation, output }),
    ))
}

pub(super) fn encode(w: &mut Wr, grid: AnalysisGrid, op: &AnalysisOp) {
    match (grid, op) {
        #[cfg(feature = "zonal-stats")]
        (AnalysisGrid::Source { ifd }, AnalysisOp::Zonal(s)) => encode_zonal(w, ifd, s),
        #[cfg(feature = "contours")]
        (AnalysisGrid::WebMercator(g), AnalysisOp::Vector(s)) => {
            w.u32(1)
                .bounds(g.bounds)
                .u32(g.width)
                .u32(g.height)
                .u32(u32::from(g.resample == rg_kernel::ResampleMode::Bilinear));
            let (tag, levels) = match &s.operation {
                VectorOp::Contours(v) => (1, v.as_slice()),
                VectorOp::Isobands(v) => (2, v.as_slice()),
                VectorOp::Polygonize => (3, &[][..]),
            };
            w.u32(tag).u32(levels.len() as u32);
            for &z in levels {
                w.f64(z);
            }
            match &s.output {
                VectorOutput::Geometry => {
                    w.u32(0);
                }
                VectorOutput::Mvt {
                    layer,
                    tile_bbox,
                    extent,
                    buffer,
                } => {
                    w.u32(1)
                        .bytes(layer.as_bytes())
                        .bounds(*tile_bbox)
                        .u32(*extent)
                        .u32(*buffer);
                }
            }
        }
        #[cfg(all(feature = "zonal-stats", feature = "contours"))]
        _ => {
            w.u32(u32::MAX);
        }
    }
}

#[cfg(feature = "zonal-stats")]
fn encode_zonal(w: &mut Wr, ifd: u16, s: &ZonalSpec) {
    w.u32(0)
        .u32(ifd.into())
        .u32(0)
        .u32(match s.crs {
            GeometryCrs::Source => 0,
            GeometryCrs::Wgs84 => 1,
            GeometryCrs::WebMercator => 2,
        })
        .u32(u32::from(s.weighting == Weighting::Coverage));
    let polys = match &s.geometry {
        ZoneGeometry::Polygon(p) => std::slice::from_ref(p),
        ZoneGeometry::MultiPolygon(ps) => ps.as_slice(),
        _ => &[],
    };
    let mut rings = Vec::new();
    let mut ends = Vec::new();
    let mut count = 0;
    for poly in polys {
        for ring in poly {
            count += ring.len() as u32;
            rings.push(count);
        }
        ends.push(rings.len() as u32);
    }
    w.words(&ends).words(&rings).u32(count * 2);
    for &[x, y] in polys.iter().flatten().flatten() {
        w.f64(x).f64(y);
    }
    w.u32(s.quantiles.len() as u32);
    for &q in &s.quantiles {
        w.f64(q);
    }
}

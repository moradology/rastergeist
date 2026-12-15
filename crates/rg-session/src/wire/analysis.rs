//! Submit 13. Polygon ends count rings, ring ends count XY pairs.
use super::*;
use rg_exec::analysis::*;

pub(super) fn decode(r: &mut Rd) -> R<Submit> {
    // Bound all auxiliary allocations before decoding variable-length lists.
    if r.0.len() > 32 * 1024 * 1024 {
        return err("analysis command too large");
    }
    let limit = |r: &Rd, max| {
        if Rd(r.0).u32()? > max {
            return err("analysis list too long");
        }
        Ok(())
    };
    limit(r, crate::limits::MAX_BINDINGS)?;
    let bindings = r.pairs()?;
    let ir = r.bytes()?;
    if r.u32()? != 0 {
        return err("unsupported analysis grid");
    }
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
    Ok(Submit::Analysis {
        bindings,
        ir,
        grid,
        operation,
    })
}

pub(super) fn encode(w: &mut Wr, grid: AnalysisGrid, op: &AnalysisOp) {
    let AnalysisGrid::Source { ifd } = grid;
    let AnalysisOp::Zonal(s) = op;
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

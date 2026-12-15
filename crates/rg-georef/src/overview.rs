//! Overview (IFD) selection helpers over canonical pixel-edge grids.
use crate::SourceGrids;
use rg_format::SourceIndex;

/// Select the coarsest overview IFD in `cog` whose pixel scale is still `<= target_scale * 1.15`.
pub fn select_overview(cog: &SourceIndex, target_scale: f64) -> u16 {
    let grids = SourceGrids::new(cog);
    cog.iter()
        .enumerate()
        .filter_map(|(idx, _)| {
            let grid = grids.get(idx as u16).ok()?;
            let a = grid.pixel_to_crs;
            let scale = a.a.hypot(a.d).max(a.b.hypot(a.e));
            (scale > 0. && scale <= target_scale * 1.15).then_some((scale, idx as u16))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(0, |(_, idx)| idx)
}

/// IFDs of the primary sample layout as `(decimation, ifd)`, finest first, without duplicates.
pub fn overview_levels(grids: &SourceGrids) -> Vec<(f64, u16)> {
    let cog = grids.source;
    let mut levels: Vec<_> = cog
        .iter()
        .enumerate()
        .filter(|(_, d)| d.samples_per_pixel == cog.level_at(0).unwrap().samples_per_pixel)
        .filter_map(|(idx, _)| {
            grids
                .get(idx as u16)
                .ok()
                .map(|grid| (grid.decimation(), idx as u16))
        })
        .collect();
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    levels.dedup_by(|a, b| a.0 == b.0);
    levels
}

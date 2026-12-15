//! Project camera motion into physical TIFF block ranges. Forecasting reads
//! registered metadata only. It never creates a decode or output plan.
use super::{
    BlockStorage, Camera3857, IfdChoice, InputBinding, PlannedBlock, ReprojTarget, ResolvedBinding,
    TargetProjection, overview_scale, resolve_tile_blocks,
};
use cogzilla_raster::Affine2D;
use pure_proj::CrsModel;
use rg_core::{BlockKey, SourceId};
use rg_format::SourceIndex;
use rg_georef::{Footprint, SourceGrids, ViewProjection, corners, overview_levels};
use std::collections::BTreeMap;

const SAMPLES: u32 = 4;
// Bound the cost of a single prediction on tiny strips or projection
// discontinuities. An uncertain, excessively large region can wait for demand.
const MAX_TILES_PER_SAMPLE: u64 = 2048;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraForecast {
    pub bounds: [f64; 4],
    pub viewport_px: [u32; 2],
    /// Screen pixels per second (positive y north) and octaves per second.
    pub v: [f64; 2],
    pub vz: f64,
    /// RMS innovation, in pixels/s and octaves/s respectively.
    pub sigma: f64,
    pub sigma_z: f64,
    pub tau_d: Option<f64>,
    pub anchor: Option<[f64; 2]>,
    pub reversal_rate: f64,
    /// Destination bounds and remaining duration in milliseconds.
    pub intent: Option<([f64; 4], f64)>,
}

impl CameraForecast {
    /// Reversal probability applies only to a previously visible block.
    pub fn back_probability(&self, age_ms: f64, horizon_ms: f64) -> f64 {
        (self.reversal_rate * horizon_ms * 0.001 * (-age_ms.max(0.) / 2000.).exp()).clamp(0., 1.)
    }

    pub fn camera_at(&self, ms: f64) -> Camera3857 {
        let [w, h] = self.viewport_px;
        let bounds = if let Some((target, eta)) = self.intent {
            let t = (ms / eta.max(0.001)).clamp(0., 1.);
            std::array::from_fn(|i| self.bounds[i] + (target[i] - self.bounds[i]) * t)
        } else {
            let t = ms * 0.001;
            let dt = self.tau_d.map_or(t, |tau| -tau * (-t / tau).exp_m1());
            let scale = (self.vz * dt).exp2();
            let res = (self.bounds[2] - self.bounds[0]) / f64::from(w);
            let anchor = self.anchor.unwrap_or_else(|| {
                [
                    (self.bounds[0] + self.bounds[2]) * 0.5,
                    (self.bounds[1] + self.bounds[3]) * 0.5,
                ]
            });
            std::array::from_fn(|i| {
                self.bounds[i]
                    + (self.bounds[i] - anchor[i % 2]) * (scale - 1.)
                    + self.v[i % 2] * dt * res
            })
        };
        Camera3857 {
            bounds,
            width: w,
            height: h,
        }
    }
}

pub fn adaptive_horizon_ms(
    learned: bool,
    rtt_us: u64,
    throughput_bps: u64,
    mean_block_bytes: f64,
    forecast: &CameraForecast,
) -> f64 {
    if !learned {
        return 150.;
    }
    let zoom_speed = forecast.vz.abs() * f64::from(forecast.viewport_px[0]) * 0.5;
    let speed = forecast.v[0].hypot(forecast.v[1]).max(zoom_speed).max(1.);
    let ms = 2. * rtt_us as f64 / 1000. + mean_block_bytes * 8000. / throughput_bps.max(1) as f64;
    (ms / (1. + forecast.sigma / speed)).clamp(150., 1200.)
}

pub fn lookahead_bytes(throughput_bps: u64, horizon_ms: f64) -> u64 {
    (throughput_bps as f64 * horizon_ms / 8000.) as u64
}

#[derive(Debug, Clone)]
pub struct PredictedBlock {
    pub block: PlannedBlock,
    pub p_use: f32,
    pub eta_ms: f32,
}

// Abramowitz & Stegun 26.2.17; absolute error below 7.5e-8.
fn normal_cdf(z: f64) -> f64 {
    let x = z.abs();
    let t = 1. / (1. + 0.2316419 * x);
    let density = (-0.5 * x * x).exp() / (2. * std::f64::consts::PI).sqrt();
    let tail = density
        * t
        * (0.319381530
            + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    if z < 0. { tail } else { 1. - tail }
}

// All coordinates are relative to the sampled viewport's upper-left corner,
// expressed in its framebuffer pixels. Integration is separable in x and y.
fn visibility(b: [f64; 4], size: [f64; 2], sigma: [f64; 2]) -> f64 {
    if b[0] > b[2] || b[1] > b[3] {
        return 0.;
    }
    let axis = |i: usize| {
        if sigma[i] == 0. {
            f64::from(b[i] < size[i] && b[i + 2] > 0.)
        } else {
            normal_cdf(b[i + 2] / sigma[i]) - normal_cdf((b[i] - size[i]) / sigma[i])
        }
    };
    axis(0) * axis(1)
}

fn target(camera: Camera3857) -> ReprojTarget {
    let [l, b, r, t] = camera.bounds;
    ReprojTarget {
        dst_crs: CrsModel::WEB_MERCATOR,
        dst_pixel_to_crs: Affine2D {
            a: (r - l) / f64::from(camera.width),
            b: 0.,
            c: l,
            d: 0.,
            e: (b - t) / f64::from(camera.height),
            f: t,
        },
        width: camera.width,
        height: camera.height,
        patch_size: 64,
        resample_halo: 0,
    }
}

// Gaussian mass between consecutive overview thresholds. The threshold and
// scale come from the foreground Jacobian selector, including its 15% margin.
fn level_weights(
    levels: &[(f64, u16)],
    scale: f64,
    spread: f64,
) -> impl Iterator<Item = (u16, f64)> + '_ {
    let z = scale.log2();
    levels
        .iter()
        .enumerate()
        .filter_map(move |(i, &(dec, ifd))| {
            let lower = if i == 0 {
                f64::NEG_INFINITY
            } else {
                dec.log2()
            };
            let upper = levels.get(i + 1).map_or(f64::INFINITY, |l| l.0.log2());
            let mass = if spread <= 0. || !z.is_finite() {
                f64::from(z >= lower && (z < upper || upper.is_infinite()))
            } else {
                normal_cdf((upper - z) / spread) - normal_cdf((lower - z) / spread)
            };
            (mass >= 0.01).then_some((ifd, mass))
        })
}

/// Predict the physical blocks a future foreground view can use. Call once
/// per logical input group. A caller sharing a link across groups also caps
/// their combined range bytes against that origin's horizon.
pub fn predict_future_blocks(
    sources: &BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
    forecast: &CameraForecast,
    horizon_ms: impl Fn(SourceId) -> f64,
    exclude: impl Fn(&BlockKey) -> bool,
    budget_bytes: impl Fn(SourceId) -> u64,
) -> Vec<PredictedBlock> {
    predict(
        sources,
        inputs,
        forecast,
        horizon_ms,
        exclude,
        budget_bytes,
        None,
    )
}

/// Native scenes bind all input slots to the *primary* source's common
/// physical grid. A fixed secondary binding may constrain an automatic
/// primary, and the matching sibling IFD need not have the same number.
pub fn predict_native_blocks(
    sources: &BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
    forecast: &CameraForecast,
    horizon_ms: impl Fn(SourceId) -> f64,
    exclude: impl Fn(&BlockKey) -> bool,
    budget_bytes: impl Fn(SourceId) -> u64,
    paged: bool,
) -> Vec<PredictedBlock> {
    let mut grid = NativePredictionGrid::default();
    let mut work = usize::MAX;
    if !grid.advance(sources, inputs, &mut work) {
        return Vec::new();
    }
    grid.predict(
        sources,
        inputs,
        0..inputs.len(),
        forecast,
        horizon_ms,
        exclude,
        budget_bytes,
        paged,
    )
}

/// Incrementally resolve a scene's compatible physical IFDs. The metadata
/// depends only on registered sources and input bindings, not on camera motion.
#[derive(Default)]
pub struct NativePredictionGrid {
    level: usize,
    partial: Vec<ResolvedBinding>,
    common: Vec<(f64, Vec<ResolvedBinding>)>,
    ready: bool,
}

impl NativePredictionGrid {
    /// One work unit resolves one slot against one primary IFD. Missing
    /// metadata is retried on a future tick without opening a source.
    pub fn advance(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        work: &mut usize,
    ) -> bool {
        if self.ready {
            return true;
        }
        let Some(primary) = inputs.first() else {
            return false;
        };
        let Some(index) = sources.get(&primary.source) else {
            return false;
        };
        let mut grids = BTreeMap::from([(primary.source, SourceGrids::new(index))]);
        while self.level < index.levels().min(1 + u16::MAX as usize) {
            if *work == 0 {
                return false;
            }
            *work -= 1;
            let ifd = self.level as u16;
            let slot = self.partial.len();
            let input = inputs[slot];
            if let std::collections::btree_map::Entry::Vacant(entry) = grids.entry(input.source) {
                let Some(index) = sources.get(&input.source) else {
                    return false;
                };
                entry.insert(SourceGrids::new(index));
            }
            let pair = [*primary, input];
            let slots = if slot == 0 { &pair[..1] } else { &pair[..] };
            if let Ok(level) = rg_georef::resolve_cached_grid(&grids, slots, ifd) {
                self.partial.push(*level.bindings.last().unwrap());
                if self.partial.len() < inputs.len() {
                    continue;
                }
                self.common.push((
                    grids[&primary.source].get(ifd).unwrap().decimation(),
                    std::mem::take(&mut self.partial),
                ));
            }
            self.partial.clear();
            self.level += 1;
        }
        self.common.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.common.dedup_by(|a, b| a.0 == b.0);
        self.ready = true;
        true
    }

    pub fn predict(
        &self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        slots: std::ops::Range<usize>,
        forecast: &CameraForecast,
        horizon_ms: impl Fn(SourceId) -> f64,
        exclude: impl Fn(&BlockKey) -> bool,
        budget_bytes: impl Fn(SourceId) -> u64,
        paged: bool,
    ) -> Vec<PredictedBlock> {
        if !self.ready || self.common.is_empty() {
            return Vec::new();
        }
        let points = std::cell::Cell::new(0);
        let Some(primary) = inputs.first().and_then(|i| sources.get(&i.source)) else {
            return Vec::new();
        };
        let Ok(projection) = rg_mesh::Projection::for_ifd(primary, 0, &points) else {
            return Vec::new();
        };
        let offset = slots.start;
        let Some(selected) = inputs.get(slots) else {
            return Vec::new();
        };
        let native = NativeLevels {
            common: &self.common,
            projection,
            tolerance: if paged { 1. } else { 1.15 },
            offset,
        };
        predict(
            sources,
            selected,
            forecast,
            horizon_ms,
            exclude,
            budget_bytes,
            Some(native),
        )
    }
}

struct NativeLevels<'a> {
    common: &'a [(f64, Vec<ResolvedBinding>)],
    offset: usize,
    projection: rg_mesh::Projection<'a>,
    tolerance: f64,
}

fn predict(
    sources: &BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
    forecast: &CameraForecast,
    horizon_ms: impl Fn(SourceId) -> f64,
    exclude: impl Fn(&BlockKey) -> bool,
    budget_bytes: impl Fn(SourceId) -> u64,
    native: Option<NativeLevels<'_>>,
) -> Vec<PredictedBlock> {
    let mut candidates = BTreeMap::<BlockKey, PredictedBlock>::new();
    let [w, h] = forecast.viewport_px;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let screen = [f64::from(w), f64::from(h)];
    let base_res = (forecast.bounds[2] - forecast.bounds[0]) / screen[0];
    let mut native_scales = BTreeMap::new();
    for (slot, input) in inputs.iter().enumerate() {
        let Some(cog) = sources.get(&input.source) else {
            continue;
        };
        if cog.levels() == 0 || !cog.has_geo_transform() || budget_bytes(input.source) == 0 {
            continue;
        }
        let Ok(crs) = rg_georef::crs_from_geo_keys(cog.geo_keys()) else {
            continue;
        };
        let grids = SourceGrids::new(cog);
        let levels = native.as_ref().map_or_else(
            || overview_levels(&grids),
            |n| {
                n.common
                    .iter()
                    .map(|(dec, bindings)| (*dec, bindings[n.offset + slot].ifd))
                    .collect()
            },
        );
        let horizon = horizon_ms(input.source);
        if !(horizon > 0. && horizon.is_finite()) {
            continue;
        }
        for k in 1..=SAMPLES {
            let dt = horizon * f64::from(k) / f64::from(SAMPLES);
            let camera = forecast.camera_at(dt);
            let target = target(camera);
            let Some(inverse) = target.dst_pixel_to_crs.invert() else {
                continue;
            };
            let resolution = [target.dst_pixel_to_crs.a, -target.dst_pixel_to_crs.e];
            if resolution.iter().any(|r| !r.is_finite() || *r <= 0.) {
                continue;
            }
            let spread = if forecast.intent.is_some() {
                0.
            } else {
                0.03 + forecast.sigma_z * dt / 1000.
            };
            let selected = if native.is_none()
                && let IfdChoice::Fixed(i) = input.ifd
            {
                vec![(i, 1.)]
            } else if levels.len() == 1 {
                vec![(levels[0].1, 1.)]
            } else if let Some(n) = &native {
                let scale = native_scales
                    .entry(dt.to_bits())
                    .or_insert_with(|| camera.overview_scale(&n.projection).ok());
                let Some(scale) = *scale else { continue };
                level_weights(&levels, scale * n.tolerance, spread).collect()
            } else {
                let Some(scale) = overview_scale(&grids, &crs, &target) else {
                    continue;
                };
                level_weights(&levels, scale * 1.15, spread).collect()
            };
            for (ifd, weight) in selected {
                let Some(meta) = cog.level(ifd) else {
                    continue;
                };
                if input.band >= meta.samples_per_pixel {
                    continue;
                }
                let Ok(grid) = grids.get(ifd) else { continue };
                let view = TargetProjection {
                    grid,
                    center_x: (camera.bounds[0] + camera.bounds[2]) * 0.5,
                    src_crs: &crs,
                    target: &target,
                    inverse,
                };
                // Estimate the jitter floor from a physical tile diagonal in
                // this screen projection. Small strips and small synthetic
                // tiles should not inherit a fixed 256-pixel tile footprint.
                let mid = [f64::from(grid.width) * 0.5, f64::from(grid.height) * 0.5];
                let tile_px = view
                    .forward(mid)
                    .and_then(|q| {
                        let j = view.jacobian(mid, q, f64::INFINITY)?;
                        let w = j[0][0].hypot(j[0][1]) * f64::from(meta.tile_width);
                        let h = j[1][0].hypot(j[1][1]) * f64::from(meta.tile_height);
                        Some(w.min(h))
                    })
                    .unwrap_or(256.);
                let sigma = if forecast.intent.is_some() {
                    [0.; 2]
                } else {
                    resolution.map(|r| {
                        0.5 * tile_px.clamp(1., 256.) + forecast.sigma * dt * base_res / (1000. * r)
                    })
                };
                let cone = [
                    -2. * sigma[0],
                    -2. * sigma[1],
                    screen[0] + 2. * sigma[0],
                    screen[1] + 2. * sigma[1],
                ];
                let px = Footprint::new(&view, cone).tile_bounds(view.rect());
                let tile_span = |axis: usize, side: u32, limit: u32| {
                    let side = f64::from(side);
                    let pad = if native.is_some() { 2. } else { 0. };
                    (((px[axis] - pad) / side).floor() as u32).min(limit)
                        ..(((px[axis + 2] + pad) / side).ceil() as u32).min(limit)
                };
                let xs = tile_span(0, meta.tile_width, meta.tiles_across);
                let ys = tile_span(1, meta.tile_height, meta.tiles_down);
                if xs.len() as u64 * ys.len() as u64 > MAX_TILES_PER_SAMPLE {
                    continue;
                }
                let binding = ResolvedBinding {
                    source: input.source,
                    band: input.band,
                    ifd,
                };
                for ty in ys {
                    for tx in xs.clone() {
                        let rect = rg_georef::NativeTileSpec::physical(meta, tx, ty);
                        let tile = [rect.x0, rect.y0, rect.x1, rect.y1].map(f64::from);
                        let mut footprint = rg_core::mercator::EMPTY;
                        for p in corners(tile) {
                            if let Some(q) = view.forward(p) {
                                rg_core::mercator::extend(&mut footprint, q);
                            }
                        }
                        // Native mesh envelopes are outward-rounded. A
                        // deterministic viewport touching a shared tile edge
                        // includes both neighbours in the foreground plan.
                        if native.is_some() && sigma == [0.; 2] {
                            footprint[0] = footprint[0].next_down();
                            footprint[1] = footprint[1].next_down();
                            footprint[2] = footprint[2].next_up();
                            footprint[3] = footprint[3].next_up();
                        }
                        let p = (weight * visibility(footprint, screen, sigma)) as f32;
                        if p < 0.01 {
                            continue;
                        }
                        let Some((
                            key,
                            rg_format::LocatedBlock {
                                address:
                                    rg_format::BlockAddress::Range {
                                        object,
                                        offset,
                                        len,
                                    },
                                spec,
                                ..
                            },
                        )) = resolve_tile_blocks(cog, binding, tx, ty)
                        else {
                            continue;
                        };
                        if exclude(&key) {
                            continue;
                        }
                        let entry = candidates.entry(key).or_insert_with(|| PredictedBlock {
                            block: PlannedBlock {
                                delivery: crate::Delivery::Range,
                                storage: BlockStorage::Whole,
                                zstd_window: None,
                                object,
                                fill: None,
                                sparse: false,
                                key,
                                offset,
                                compressed_len: len,
                                spec,
                                total_uses: 0,
                                use_positions: Vec::new(),
                                needed_rows: 0,
                            },
                            p_use: p,
                            eta_ms: dt as f32,
                        });
                        entry.p_use = entry.p_use.max(p);
                        entry.eta_ms = entry.eta_ms.min(dt as f32);
                    }
                }
            }
        }
    }
    let mut ordered: Vec<_> = candidates.into_values().collect();
    ordered.sort_by(|a, b| {
        (b.p_use / b.eta_ms)
            .total_cmp(&(a.p_use / a.eta_ms))
            .then(a.block.key.cmp(&b.block.key))
    });
    let mut remaining = BTreeMap::new();
    ordered.retain(|item| {
        let source = item.block.key.source;
        let bytes = remaining
            .entry(source)
            .or_insert_with(|| budget_bytes(source));
        let Some(next) = bytes.checked_sub(u64::from(item.block.compressed_len)) else {
            return false;
        };
        *bytes = next;
        true
    });
    ordered
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Plan;
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};

    fn forecast() -> CameraForecast {
        CameraForecast {
            bounds: [0., 32., 64., 96.],
            viewport_px: [64, 64],
            v: [1000., 0.],
            vz: 0.,
            sigma: 0.,
            sigma_z: 0.,
            tau_d: None,
            anchor: None,
            reversal_rate: 0.,
            intent: None,
        }
    }

    #[test]
    fn gaussian_overlap_and_overview_boundary_mass() {
        let b = [0., 0., 10., 10.];
        assert!((visibility(b, [10.; 2], [10.; 2]) - (0.682689492_f64).powi(2)).abs() < 1e-6);
        assert_eq!(visibility(rg_core::mercator::EMPTY, [1.; 2], [1.; 2]), 0.);
        let levels = [(1., 0), (2., 2)];
        let weights: Vec<_> = level_weights(&levels, 2., 0.05).collect();
        assert_eq!(weights.len(), 2);
        assert!(weights.iter().all(|x| (x.1 - 0.5).abs() < 1e-6));
        assert_eq!(
            level_weights(&levels, 2., 0.).collect::<Vec<_>>(),
            vec![(2, 1.)]
        );
    }

    #[test]
    fn strict_origin_horizon_limits_and_reversal_age() {
        let mut f = forecast();
        assert_eq!(
            adaptive_horizon_ms(false, 400000, 1000000, 64000., &f),
            150.
        );
        assert_eq!(
            adaptive_horizon_ms(true, 400000, 1000000, 64000., &f),
            1200.
        );
        assert_eq!(adaptive_horizon_ms(true, 200000, 8000000, 20000., &f), 420.);
        f.sigma = 1000.;
        assert_eq!(adaptive_horizon_ms(true, 200000, 8000000, 20000., &f), 210.);
        assert_eq!(lookahead_bytes(8_000_000, 210.), 210_000);
        f.reversal_rate = 1.;
        assert_eq!(f.back_probability(0., 500.), 0.5);
        assert!(f.back_probability(2000., 500.) < 0.2);
    }

    #[test]
    fn forecast_matches_physical_foreground_ranges_at_zoomed_destination() {
        let level = |side: u32, offset: u64| {
            let n = side.div_ceil(16).pow(2);
            let scale = 256. / f64::from(side);
            IfdMetaBuilder::new(side, side)
                .tile_size(16, 16)
                .pixel_to_crs(Affine2D {
                    a: scale,
                    b: 0.,
                    c: 0.,
                    d: 0.,
                    e: -scale,
                    f: 256.,
                })
                .offsets_and_counts(
                    (0..n).map(|i| offset + u64::from(i) * 1024).collect(),
                    vec![33; n as usize],
                )
                .build()
        };
        let sources = BTreeMap::from([(
            SourceId(5),
            CogIndexBuilder::from_ifds(vec![level(256, 4096), level(128, 900000)])
                .epsg(3857)
                .build()
                .into(),
        )]);
        let inputs = [InputBinding::auto(SourceId(5), 0)];
        let mut f = forecast();
        let dst = [64., 64., 192., 192.];
        f.intent = Some((dst, 10.));
        let predicted =
            predict_future_blocks(&sources, &inputs, &f, |_| 150., |_| false, |_| u64::MAX);
        let plan =
            Plan::build_reprojected(&sources, &inputs, &target(f.camera_at(150.)), usize::MAX)
                .unwrap();
        assert_eq!(predicted.len(), plan.blocks.len());
        assert!(!predicted.is_empty());
        for p in &predicted {
            let pb = &p.block;
            let expected = &plan.blocks[&pb.key];
            assert_eq!(pb.key.ifd, 1);
            assert_eq!(p.p_use, 1.);
            assert_eq!(
                (pb.offset, pb.compressed_len),
                (expected.offset, expected.compressed_len)
            );
        }
        let excluded = predicted[0].block.key;
        let limited =
            predict_future_blocks(&sources, &inputs, &f, |_| 150., |k| k == &excluded, |_| 33);
        assert_eq!(limited.len(), 1);
        assert_ne!(limited[0].block.key, excluded);
    }
    #[test]
    fn native_group_tracks_primary_and_secondary_fixed_bindings_across_ifd_numbers() {
        let base = SourceId(1);
        let other = SourceId(9);
        let level = |n: u32, offset: u64| {
            let scale = 128. / f64::from(n);
            let tiles = n.div_ceil(16).pow(2);
            IfdMetaBuilder::new(n, n)
                .tile_size(16, 16)
                .pixel_to_crs(Affine2D {
                    a: scale,
                    b: 0.,
                    c: 0.,
                    d: 0.,
                    e: -scale,
                    f: 128.,
                })
                .offsets_and_counts(
                    (0..tiles).map(|i| offset + u64::from(i) * 1024).collect(),
                    vec![27; tiles as usize],
                )
                .build()
        };
        let sources = BTreeMap::from([
            (
                base,
                CogIndexBuilder::from_ifds(vec![level(128, 4096), level(64, 100000)])
                    .epsg(3857)
                    .build()
                    .into(),
            ),
            (
                other,
                CogIndexBuilder::from_ifds(vec![
                    level(128, 8192),
                    level(96, 300000),
                    level(64, 700000),
                ])
                .epsg(3857)
                .build()
                .into(),
            ),
        ]);
        let f = CameraForecast {
            intent: Some(([32., 32., 96., 96.], 1.)),
            ..forecast()
        };
        for inputs in [
            [
                InputBinding::fixed(base, 1, 0),
                InputBinding::auto(other, 0),
            ],
            [
                InputBinding::auto(base, 0),
                InputBinding::fixed(other, 2, 0),
            ],
        ] {
            let predicted = predict_native_blocks(
                &sources,
                &inputs,
                &f,
                |_| 150.,
                |_| false,
                |id| if id == base { 0 } else { u64::MAX },
                false,
            );
            let fg = crate::plan_native_view(&sources, &inputs, f.camera_at(150.)).unwrap();
            assert_eq!(fg.resolved_ifd, 1);
            let physical = Plan::build_native_rows(
                &sources,
                &inputs,
                &fg.tiles.iter().map(|m| m.tile).collect::<Vec<_>>(),
                &[],
                16,
                rg_core::PixelFormat::F32,
                usize::MAX,
            )
            .unwrap();
            let expected: std::collections::BTreeSet<_> = physical
                .blocks
                .values()
                .filter(|b| b.key.source == other)
                .map(|b| (b.key, b.offset, b.compressed_len))
                .collect();
            let actual = predicted
                .iter()
                .map(|p| (p.block.key, p.block.offset, p.block.compressed_len))
                .collect();
            assert_eq!(expected, actual);
            assert!(!predicted.is_empty());
            assert!(predicted.iter().all(|p| p.block.key.ifd == 2));
        }
    }
}

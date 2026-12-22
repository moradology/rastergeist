//! Band-owned page tables and immutable arrays. Pool zero is the legacy view.
//! Each active input borrows a pool by physical source and band; its windows
//! name physical IFDs, even when two sources number their overviews differently.
use super::*;
use crate::gpu_layer::{BandKey, Expression, Input};
use crate::manifest_v4::{self as v4, PageCmd};
use crate::page_residency::{PageState, PagedLimits, PagedView};
use crate::residency::{GroupId, Overflow};
use rg_core::SampleType;
use rg_plan::{NativeOutput, NativeRowPlanner, PageCamera, SceneMesh};

#[derive(Clone, Default)]
struct BandPool {
    id: u32,
    last_view: u32,
    stale: bool,
    pages: PageState,
    // The CPU VM reads resident native rows for analytics. Sharing immutable
    // slot bytes keeps the pending manifest snapshot proportional to metadata.
    mirror: BTreeMap<Slot, Mirror>,
}

#[derive(Clone, Debug)]
struct Mirror {
    bytes: std::sync::Arc<[u8]>,
    written: u64,
}

#[derive(Clone)]
struct PageProof {
    page: u32,
    dims: [u32; 2],
    inputs: Vec<(Slot, u64)>,
    opaque: bool,
}

#[derive(Clone, Default)]
struct SceneProofs {
    // Exact manifest words include binding order, physical levels, nodata bits,
    // sampling, calibration and every program/parameter word.
    words: Vec<u32>,
    pages: BTreeMap<(usize, u32, u32), PageProof>,
}

impl BandPool {
    // An offscreen binding reserves an ID before its first POOL command.
    fn release(&self) -> Option<[u32; 5]> {
        self.pages.holds_layer().then(|| free_pool(self.id))
    }
}

#[derive(Clone, Default)]
pub(crate) struct BandPools {
    pools: BTreeMap<(GroupId, BandKey), BandPool>,
    installed: Option<(QueryId, bool, BTreeMap<u32, (GroupId, Expression)>)>,
    mesh_bytes: u64,
    // Pool IDs and slots recycle. This clock survives both until free_all
    // drops the proofs too, and rolls back with the mirrors on abort.
    write_clock: u64,
    proofs: BTreeMap<u32, SceneProofs>,
    #[cfg(test)]
    evaluations: usize,
}

pub(crate) struct BandWork {
    pub scene: usize,
    slot: usize,
    pool: u32,
    sample: SampleType,
    tile: NativeTileSpec,
    rows: u32,
}
impl BandWork {
    pub fn append<'a>(
        &self,
        planner: &mut NativeRowPlanner<'a>,
        bindings: &'a [InputBinding],
    ) -> Result<(), PlanError> {
        let mode = if self.rows == 0 {
            NativeTileMode::Display
        } else {
            NativeTileMode::Resume {
                rows: self.rows,
                histogram_prefix: false,
            }
        };
        planner.push_output(
            &bindings[self.slot..=self.slot],
            self.tile,
            mode,
            NativeOutput::Band {
                slot: u8::try_from(self.slot)
                    .map_err(|_| PlanError::InvalidNativeTile("GPU slot outside program domain"))?,
                pool: self.pool,
                sample_type: self.sample,
            },
            &[],
        )
    }
}

pub(crate) struct BandScene<'a> {
    pub index: u32,
    pub can_occlude: bool,
    pub group: GroupId,
    pub expr: Expression,
    pub mesh: Option<&'a SceneMesh>,
    pub tiles: Vec<PagedTile>,
    pub levels: Vec<LevelGeometry>,
}

pub(crate) struct BandPlan {
    pub manifest: Vec<u8>,
    pub work: Vec<BandWork>,
}
impl BandPools {
    pub fn bytes(&self) -> u64 {
        self.mesh_bytes + self.pools.values().map(|p| p.pages.bytes()).sum::<u64>()
    }
    pub fn check(&self) -> Result<(), String> {
        for p in self.pools.values() {
            p.pages.check()?;
        }
        Ok(())
    }
    pub fn fingerprint(&self) -> String {
        // Include ownership, LRU, windows, ready frontiers and native mirrors.
        format!(
            "{:?}",
            self.pools
                .iter()
                .map(|(key, p)| (key, p.id, p.last_view, p.stale, &p.pages, &p.mirror))
                .collect::<Vec<_>>()
        )
    }
    pub fn stats(&self) -> impl Iterator<Item = PagePoolStats> + '_ {
        self.pools.values().map(|p| p.pages.stats())
    }
    pub(super) fn pin_sources(&self, pins: &mut BTreeSet<SourceId>) {
        for (&(_, (source, _)), pool) in &self.pools {
            if !pool.stale && pool.pages.has_pages() {
                pins.insert(source);
            }
        }
    }

    pub fn invalidate(&mut self, source: SourceId) -> bool {
        let mut changed = false;
        for (&(_, (s, _)), p) in &mut self.pools {
            if s == source {
                p.stale = true;
                changed = true
            }
        }
        if changed {
            if self.installed.as_ref().is_some_and(|(_, _, scenes)| {
                scenes
                    .values()
                    .any(|(_, expr)| expr.inputs.iter().any(|b| b.key.0 == source))
            }) {
                self.installed = None;
            }
            self.proofs.clear();
        }
        changed
    }
    pub fn free_all(&mut self) -> Vec<[u32; 5]> {
        let cmds = self.pools.values().filter_map(BandPool::release).collect();
        *self = Self::default();
        cmds
    }
    pub fn lane(&self, query: QueryId, samples: &[u32]) -> Option<Vec<u32>> {
        let (q, mosaic, scenes) = self.installed.as_ref()?;
        if *q != query {
            return None;
        }
        if !*mosaic {
            return scenes.get(&0)?.1.lane(samples);
        }
        let (&scene, samples) = samples.split_first()?;
        scenes.get(&scene)?.1.lane(samples)
    }

    // Use the delivered scene's physical IFDs, including distinct overview
    // numbering across inputs. Never interpret an unready or recycled slot.
    pub fn resident_lane(
        &self,
        query: QueryId,
        scene: u32,
        level: usize,
        x: u32,
        y: u32,
    ) -> Option<Vec<u32>> {
        let (q, _, scenes) = self.installed.as_ref()?;
        if *q != query {
            return None;
        }
        let (group, expr) = scenes.get(&scene)?;
        let mut samples = Vec::with_capacity(expr.inputs.len());
        for b in &expr.inputs {
            let p = self.pools.get(&(*group, b.key))?;
            let ifd = *b.levels.get(level)?;
            let (slot, index) = p.pages.ready_band_texel(ifd, x, y)?;
            let n = b.sample.bytes_per_sample();
            let offset = index * n;
            let mut word = [0; 4];
            word[..n].copy_from_slice(&p.mirror.get(&slot)?.bytes[offset..offset + n]);
            samples.push(u32::from_le_bytes(word));
        }
        expr.lane(&samples)
    }

    pub fn observe(&mut self, pool: u32, id: u32, y0: u32, y1: u32, data: &[u8]) {
        let p = self
            .pools
            .values_mut()
            .find(|p| p.id == pool)
            .expect("installed band pool");
        self.write_clock = self
            .write_clock
            .checked_add(1)
            .expect("band write clock exhausted");
        let tile = p.pages.band_tile(id).expect("installed band tile");
        let bpp = data.len() / (tile.valid_rect.width() as usize * (y1 - y0) as usize);
        let size = 1u32 << p.pages.page_log2();
        for (dy, row) in data
            .chunks_exact(tile.valid_rect.width() as usize * bpp)
            .enumerate()
        {
            let y = tile.valid_rect.y0 + y0 + dy as u32;
            let mut src = row;
            for (x, n, offset) in page_runs(tile.valid_rect, y, size, bpp) {
                if let Some((slot, true)) = p.pages.band_slot(tile.primary_ifd, x, y) {
                    let page = p.mirror.entry(slot).or_insert_with(|| Mirror {
                        bytes: vec![0; size as usize * size as usize * bpp].into(),
                        written: 0,
                    });
                    page.written = self.write_clock;
                    std::sync::Arc::make_mut(&mut page.bytes)[offset..offset + n]
                        .copy_from_slice(&src[..n]);
                }
                src = &src[n..];
            }
        }
        p.pages.observe_values(tile.tile_id, y0, y1, None);
    }

    fn tile_inputs(
        &self,
        query: QueryId,
        scene: u32,
        tile: NativeTileSpec,
    ) -> Option<impl Iterator<Item = (&Input, &BandPool, u16)>> {
        let (q, _, scenes) = self.installed.as_ref()?;
        if *q != query {
            return None;
        }
        let (group, expr) = scenes.get(&scene)?;
        let group = *group;
        let level = expr.inputs[0]
            .levels
            .iter()
            .position(|&ifd| ifd == tile.primary_ifd)?;
        Some(
            expr.inputs
                .iter()
                .map(move |b| (b, &self.pools[&(group, b.key)], b.levels[level])),
        )
    }

    pub fn declared_inputs(&self, query: QueryId, scene: u32) -> usize {
        self.installed
            .as_ref()
            .filter(|(q, _, _)| *q == query)
            .and_then(|(_, _, scenes)| scenes.get(&scene))
            .map_or(0, |(_, expr)| expr.inputs.len())
    }

    pub fn resident_inputs(&self, query: QueryId, scene: u32, tile: NativeTileSpec) -> Vec<bool> {
        self.tile_inputs(query, scene, tile)
            .into_iter()
            .flatten()
            .map(|(_, p, ifd)| {
                p.pages.tile_rows(GroupId::default(), ifd, tile.valid_rect)
                    == tile.valid_rect.height()
            })
            .collect()
    }
    // Resolve missing inputs once per strip. The physical block rows fill the other slots.
    pub fn analytics_rows(
        &self,
        query: QueryId,
        scene: u32,
        tile: NativeTileSpec,
        deps: &[rg_plan::BlockDep],
    ) -> Vec<AnalyticsRow<'_>> {
        self.tile_inputs(query, scene, tile)
            .into_iter()
            .flatten()
            .enumerate()
            .filter(|(i, _)| !deps.iter().any(|d| usize::from(d.input_idx) == *i))
            .map(|(slot, (input, pool, ifd))| AnalyticsRow {
                slot,
                input,
                pool,
                ifd,
                rect: tile.valid_rect,
                scratch: Vec::new(),
            })
            .collect()
    }

    // A certificate is valid only for the current formula and currently mapped, fully
    // ready pages. For nearest sampling the VM can recertify a whole page from mirrors.
    // Interpolated values require the continuous-domain proof.
    fn opaque_page(
        &mut self,
        scene: u32,
        previous: Option<&mut SceneProofs>,
        group: GroupId,
        expr: &Expression,
        level: usize,
        dims: [u32; 2],
        page: u32,
        px: u32,
        py: u32,
    ) -> bool {
        let rect = Rect::new(
            px * page,
            py * page,
            ((px + 1) * page).min(dims[0]),
            ((py + 1) * page).min(dims[1]),
        );
        let by_domain = expr.opaque_by_domain();
        if !by_domain && !expr.nearest_only() {
            return false;
        }
        let mut sources = Vec::with_capacity(expr.inputs.len());
        for input in &expr.inputs {
            let pool = &self.pools[&(group, input.key)];
            let ifd = input.levels[level];
            let Some((slot, true)) = pool.pages.band_slot(ifd, rect.x0, rect.y0) else {
                return false;
            };
            if pool.pages.tile_rows(GroupId::ZERO, ifd, rect) != rect.height() {
                return false;
            }
            if !by_domain {
                let Some(bytes) = pool.mirror.get(&slot) else {
                    return false;
                };
                sources.push((input.sample.bytes_per_sample(), slot, bytes));
            }
        }
        if by_domain {
            return true;
        }
        // Mapping and completeness are checked even on a hit. A write to
        // any input invalidates the proof, even if readiness never changed.
        let key = (level, px, py);
        let versions = || {
            sources
                .iter()
                .map(|&(_, slot, mirror)| (slot, mirror.written))
        };
        if let Some(proof) = previous.and_then(|p| p.pages.remove(&key))
            && proof.page == page
            && proof.dims == dims
            && versions().eq(proof.inputs.iter().copied())
        {
            let opaque = proof.opaque;
            self.proofs
                .get_mut(&scene)
                .unwrap()
                .pages
                .insert(key, proof);
            return opaque;
        }
        #[cfg(test)]
        {
            self.evaluations += 1;
        }
        let opaque = (0..rect.height()).all(|y| {
            (0..rect.width()).all(|x| {
                let at = (y * page + x) as usize;
                let mut samples = [0u32; 7];
                for (sample, &(bpp, _, mirror)) in samples.iter_mut().zip(&sources) {
                    let mut word = [0; 4];
                    word[..bpp].copy_from_slice(&mirror.bytes[at * bpp..(at + 1) * bpp]);
                    *sample = u32::from_le_bytes(word);
                }
                expr.opaque_sample(&samples)
            })
        });
        self.proofs.get_mut(&scene).unwrap().pages.insert(
            key,
            PageProof {
                page,
                dims,
                inputs: versions().collect(),
                opaque,
            },
        );
        opaque
    }

    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        &mut self,
        seq: u32,
        query: QueryId,
        views: Vec<BandScene>,
        mosaic: bool,
        limits: PagedLimits,
        camera: PageCamera,
        budget: u64,
        row_streaming: bool,
        mut commands: Vec<[u32; 5]>,
        priority: Option<&crate::cache::TilePriority>,
    ) -> Result<BandPlan, Overflow> {
        let limits = PagedLimits {
            band: true,
            mosaic: false,
            ..limits
        };
        let fixed = limits.fixed;
        self.mesh_bytes = views
            .iter()
            .filter_map(|v| v.mesh)
            .map(|m| {
                crate::residency::scene_geometry_bytes(
                    m.vertices.len() as u64,
                    m.indices.len() as u64,
                )
            })
            .sum();
        let mut work = Vec::new();
        let mut records = Vec::new();
        let mut payload = Vec::new();
        // The FREE of every rebuilt pool, and the most bytes the old storage of
        // later POOLs adds to the final total while an earlier one allocates.
        let mut rebuilt = Vec::new();
        let mut overlap: Option<u64> = None;
        let mut installed: BTreeMap<u32, (GroupId, Expression)> = BTreeMap::new();
        let mut upper_scenes: Vec<(u32, GroupId, &SceneMesh, u8)> = Vec::new();
        // Retain only raw proofs consulted by this plan.
        let mut previous = std::mem::take(&mut self.proofs);
        let mut certificate = BTreeMap::new();
        let scene_count = views.len().max(1) as u64;
        self.pools.retain(|_, pool| {
            if pool.stale {
                commands.extend(pool.release());
                false
            } else {
                true
            }
        });
        // Stabilize per-band pool caps against the global budget rather than
        // dividing by instantaneous `scene_count`: in multi-scene mosaics,
        // keeping compatible resident pools avoids destructive OP_POOL regrow/
        // shrink whipsaw across zooms while single-scene / non-mosaic views
        // retain normal regrowth on cap increases.
        let total_pool_cap = limits.cap.saturating_sub(fixed + self.mesh_bytes);
        let pin_existing = mosaic && views.len() > 1;
        const ZOOM_RESERVE_SLOTS: u64 = 32;
        const SPARE_SLOTS: u64 = 4;
        struct ActiveBand {
            desired_bytes: u64,
            regrow_bytes: Option<u64>,
            weight: u64,
            min_bytes: u64,
            existing_bytes: Option<u64>,
        }
        let mut active: BTreeMap<(GroupId, BandKey), ActiveBand> = BTreeMap::new();
        let mut footprints = Vec::with_capacity(views.len());
        for v in &views {
            let log2 = limits.page_log2(&v.levels);
            let table = limits.table_geometry(&v.levels);
            // Measure once before fitting to any existing pool. A fitted
            // footprint can never tell us that the array needs to grow.
            let desired = v
                .mesh
                .map(|m| rg_plan::wanted_pages(m, camera, 1 << log2, table.side(), 0));
            let demand = desired.as_ref().map_or(0, |pages| pages.len() as u64);
            footprints.push(desired);
            let root_pages = v.levels.last().map_or(1, |l| {
                let [x, y] = l.dims.map(|d| d.div_ceil(1 << log2));
                (u64::from(x) * u64::from(y)).max(1)
            });
            let probe = PagedLimits {
                fixed: 0,
                cap: total_pool_cap,
                page_size: 1 << log2,
                ..limits
            };
            for b in &v.expr.inputs {
                active.entry((v.group, b.key)).or_insert_with(|| {
                    // Include atlas rounding, table storage and the 1/16 pool slack.
                    let cap_for = |slots| {
                        let bytes = min_pool_bytes(
                            slots,
                            log2,
                            b.format,
                            limits.max_texture,
                            limits.max_layers,
                        );
                        table.bytes()
                            + if limits.ephemeral {
                                bytes
                            } else {
                                bytes.saturating_mul(16).div_ceil(15)
                            }
                    };
                    let min_bytes = cap_for(root_pages);
                    // Do not pin an existing pool that cannot hold the current root_pages,
                    // so a pool created under a tighter cap can regrow instead of overflowing.
                    let existing = self
                        .pools
                        .get(&(v.group, b.key))
                        .and_then(|p| p.pages.compatible_pool_info(probe, &v.levels, b.format))
                        .filter(|&(_, slots)| slots >= root_pages);
                    // Match PageState::keeps: a starved array needs at least
                    // 1.5x its slots before a destructive replacement pays off.
                    let regrow_bytes = existing
                        .filter(|&(_, slots)| demand > slots)
                        .map(|(_, slots)| cap_for((slots * 3).div_ceil(2)));
                    let target = if limits.ephemeral {
                        demand.max(1)
                    } else {
                        root_pages.max(demand + SPARE_SLOTS).max(ZOOM_RESERVE_SLOTS)
                    };
                    ActiveBand {
                        desired_bytes: cap_for(target).max(regrow_bytes.unwrap_or(0)),
                        regrow_bytes,
                        weight: b.format.bytes_per_texel(),
                        min_bytes,
                        existing_bytes: existing.map(|(bytes, _)| bytes),
                    }
                });
            }
        }
        let total_weight: u64 = active.values().map(|a| a.weight).sum::<u64>().max(1);
        let total_min_bytes: u64 = active.values().map(|a| a.min_bytes).sum();
        let surplus = total_pool_cap.saturating_sub(total_min_bytes);
        // Reserve 20% of the *surplus* above required minimums as warm-scene
        // headroom in multi-scene mosaics, so warm scenes stay resident without
        // ever rejecting an otherwise feasible tight mosaic.
        let active_surplus = if pin_existing && active.len() > 2 {
            surplus.saturating_mul(4) / 5
        } else {
            surplus
        };
        let fair_share = |a: &ActiveBand| {
            a.min_bytes
                .saturating_add(active_surplus.saturating_mul(a.weight) / total_weight)
        };
        let mut kept: BTreeSet<(GroupId, BandKey)> = if pin_existing {
            active
                .iter()
                .filter_map(|(&k, a)| a.existing_bytes.map(|_| k))
                .collect()
        } else {
            BTreeSet::new()
        };
        let mut kept_bytes: u64 = kept.iter().filter_map(|k| active[k].existing_bytes).sum();
        let mut new_min_bytes: u64 = active
            .iter()
            .filter(|(k, _)| !kept.contains(*k))
            .map(|(_, a)| a.min_bytes)
            .sum();
        while kept_bytes.saturating_add(new_min_bytes) > total_pool_cap {
            let Some(victim) = kept.iter().copied().max_by_key(|k| {
                let a = &active[k];
                let cur = a.existing_bytes.unwrap_or(0);
                (cur.saturating_sub(fair_share(a)), cur)
            }) else {
                break;
            };
            kept.remove(&victim);
            let a = &active[&victim];
            kept_bytes -= a.existing_bytes.unwrap_or(0);
            new_min_bytes = new_min_bytes.saturating_add(a.min_bytes);
        }
        let mut new_want_bytes: u64 = active
            .iter()
            .filter(|(k, _)| !kept.contains(*k))
            .map(|(_, a)| a.desired_bytes.min(fair_share(a)).max(a.min_bytes))
            .sum();
        if pin_existing {
            let warm_bytes: u64 = self
                .pools
                .iter()
                .filter(|(k, _)| !active.contains_key(*k))
                .map(|(_, p)| p.pages.bytes())
                .sum();
            let mut free_headroom = total_pool_cap.saturating_sub(
                warm_bytes
                    .saturating_add(kept_bytes)
                    .saturating_add(new_want_bytes),
            );
            // Allow resolution-starved pools to regrow when zooming in strictly
            // within free headroom so warm off-screen pools are never evicted.
            let candidates: Vec<_> = kept.iter().copied().collect();
            for k in candidates {
                let a = &active[&k];
                let Some(rb) = a.regrow_bytes else {
                    continue;
                };
                let want = a.desired_bytes.min(fair_share(a));
                if want < rb {
                    continue;
                }
                let cur = a.existing_bytes.unwrap();
                let delta = want.saturating_sub(cur);
                let next_active = (kept_bytes - cur)
                    .saturating_add(new_want_bytes)
                    .saturating_add(want);
                if next_active > total_pool_cap || delta > free_headroom {
                    continue;
                }
                kept.remove(&k);
                kept_bytes -= cur;
                new_min_bytes = new_min_bytes.saturating_add(a.min_bytes);
                new_want_bytes = new_want_bytes.saturating_add(want);
                free_headroom = free_headroom.saturating_sub(delta);
            }
        }
        let rem_cap = total_pool_cap.saturating_sub(kept_bytes);
        let rem_surplus = rem_cap.saturating_sub(new_min_bytes);
        let rem_weight: u64 = active
            .iter()
            .filter(|(k, _)| !kept.contains(*k))
            .map(|(_, a)| a.weight)
            .sum::<u64>()
            .max(1);
        let band_cap = |id: &(GroupId, BandKey)| -> u64 {
            let a = &active[id];
            if limits.ephemeral {
                a.desired_bytes
            } else if kept.contains(id) {
                a.existing_bytes.unwrap()
            } else if pin_existing && rem_cap >= new_want_bytes {
                a.desired_bytes.min(fair_share(a)).max(a.min_bytes)
            } else if rem_cap >= new_min_bytes {
                let rem_share = a
                    .min_bytes
                    .saturating_add(rem_surplus.saturating_mul(a.weight) / rem_weight);
                if pin_existing {
                    rem_share.min(fair_share(a)).min(a.desired_bytes)
                } else {
                    rem_share
                }
            } else {
                rem_cap.saturating_mul(a.weight) / rem_weight
            }
        };
        for (view, desired) in views.into_iter().zip(footprints) {
            let BandScene {
                index,
                can_occlude,
                group,
                expr,
                mesh,
                tiles,
                levels,
            } = view;
            let unique: BTreeMap<_, _> = expr.inputs.iter().map(|b| (b.key, b.format)).collect();
            let weight: u64 = unique.values().map(|f| f.bytes_per_texel()).sum();
            let layer = &levels;
            let log2 = limits.page_log2(layer);
            let table = limits.table_geometry(layer);
            let geometry_bytes = mesh.map_or(0, |m| {
                crate::residency::scene_geometry_bytes(
                    m.vertices.len() as u64,
                    m.indices.len() as u64,
                )
            });
            let mut windows = BTreeMap::new();
            // Every band uses the same fitted footprint. Planning budgets in #68
            // count four-byte pages, so convert total native texels to that unit.
            let mut shares = BTreeMap::new();
            let mut common_budget = if limits.ephemeral {
                u64::MAX
            } else {
                budget.saturating_mul(4) / weight / scene_count
            };
            for (&key, &format) in &unique {
                let bytes = format.bytes_per_texel();
                let share = PagedLimits {
                    fixed: 0,
                    cap: band_cap(&(group, key)),
                    page_size: 1 << log2,
                    ..limits
                };
                let pool = self.pools.get(&(group, key));
                let cap = pool
                    .map(|p| &p.pages)
                    .unwrap_or(&PageState::default())
                    .capacity(share, layer, format);
                if !limits.ephemeral
                    && let Some(cap) = cap
                {
                    common_budget = common_budget.min(cap * 4 / bytes);
                }
                shares.insert(key, share);
            }
            let mut footprint = mesh
                .zip(desired)
                .map(|(m, desired)| {
                    PageState::default().fit_desired_pages(
                        m,
                        camera,
                        GroupId::ZERO,
                        log2,
                        table.side(),
                        common_budget,
                        desired,
                    )
                })
                .transpose()?;
            if let (Some(lower), Some(wanted)) = (mesh, footprint.as_mut()) {
                let reach = std::cell::OnceCell::new();
                for &(upper_id, upper_group, upper, upper_log2) in &upper_scenes {
                    if log2 != upper_log2 {
                        continue;
                    }
                    let Some(shift) = rg_mosaic::registered_offset(lower, upper) else {
                        continue;
                    };
                    let reach = reach.get_or_init(|| rg_plan::filter_reach(lower, camera));
                    let page = 1 << log2;
                    wanted.retain(|&(level, py, px), _| {
                        !upper.levels.iter().enumerate().all(|(i, l)| {
                            let Some([x0, y0, x1, y1]) = rg_mosaic::witness_box(
                                lower,
                                level,
                                upper,
                                l,
                                shift,
                                [px, py],
                                page,
                                reach[level],
                            ) else {
                                return false;
                            };
                            (y0..=y1).all(|y| {
                                (x0..=x1).all(|x| {
                                    *certificate.entry((upper_id, i, x, y)).or_insert_with(|| {
                                        self.opaque_page(
                                            upper_id,
                                            previous.get_mut(&upper_id),
                                            upper_group,
                                            &installed[&upper_id].1,
                                            i,
                                            l.dims,
                                            page,
                                            x,
                                            y,
                                        )
                                    })
                                })
                            })
                        })
                    });
                }
            }
            let mesh = mesh.filter(|_| footprint.as_ref().is_some_and(|p| !p.is_empty()));
            if mesh.is_none() {
                self.mesh_bytes -= geometry_bytes;
            }
            for (slot, b) in expr.inputs.iter().enumerate() {
                if windows.contains_key(&b.key) {
                    continue;
                }
                let mut id = 1;
                if !self.pools.contains_key(&(group, b.key)) {
                    let used: BTreeSet<_> = self.pools.values().map(|p| p.id).collect();
                    while used.contains(&id) {
                        id += 1;
                    }
                }
                let pool = self
                    .pools
                    .entry((group, b.key))
                    .or_insert_with(|| BandPool {
                        id,
                        ..Default::default()
                    });
                // Only this plan's first use of a pool may free it: the FREE is
                // hoisted ahead of any command an earlier scene gave the pool.
                let held = pool.release().filter(|_| pool.last_view != seq);
                let old_bytes = pool.pages.bytes();
                pool.last_view = seq;
                let mut physical = mesh.cloned();
                let mut ifds = BTreeMap::new();
                if let Some(m) = &mut physical {
                    for (level, &ifd) in m.levels.iter_mut().zip(&b.levels) {
                        ifds.insert(level.ifd, ifd);
                        level.ifd = ifd;
                    }
                }
                let mut band_tiles: Vec<_> = tiles
                    .iter()
                    .filter_map(|t| {
                        let mut t = *t;
                        t.coord.ifd = *ifds.get(&t.coord.ifd)?;
                        Some(t)
                    })
                    .collect();
                let view = PagedView {
                    group: GroupId::ZERO,
                    tiles: &band_tiles,
                    mesh: physical.as_ref(),
                    filter_reach: None,
                    footprint: footprint.as_ref(),
                };
                let rank = priority.map(|score| move |_: GroupId, coord| score(b.key.0, coord));
                let (decisions, extra) = pool.pages.begin_views(
                    &[view],
                    shares[&b.key],
                    layer,
                    b.format,
                    rank.as_ref().map(|f| f as _),
                )?;
                let mut batch: Vec<_> = pool
                    .pages
                    .take_commits()
                    .into_iter()
                    .map(PageCmd::Commit)
                    .collect();
                if matches!(decisions.first(), Some(PageCmd::Pool(..))) {
                    batch.clear();
                    rebuilt.extend(held);
                    overlap = Some(overlap.map_or(0, |later| {
                        (later + old_bytes).saturating_sub(pool.pages.bytes())
                    }));
                }
                for cmd in &decisions {
                    match cmd {
                        PageCmd::Pool(..) => pool.mirror.clear(),
                        PageCmd::Evict(slot) => {
                            pool.mirror.remove(slot);
                        }
                        _ => {}
                    }
                }
                batch.extend(decisions);
                batch.sort_by_key(PageCmd::rank);
                for cmd in batch {
                    let mut w = cmd.words();
                    w[0] |= pool.id << 8;
                    commands.push(w);
                }
                band_tiles.extend(extra);
                let settled: BTreeSet<_> = pool.pages.settled_ids().collect();
                let resumed: BTreeMap<_, _> = pool.pages.resumed().collect();
                for t in band_tiles.into_iter().filter(|t| !settled.contains(&t.id)) {
                    work.push(BandWork {
                        scene: index as usize,
                        slot,
                        pool: pool.id,
                        sample: b.sample,
                        rows: *resumed.get(&t.id).unwrap_or(&0),
                        tile: NativeTileSpec {
                            tile_id: t.id,
                            primary_ifd: t.coord.ifd,
                            tx: t.coord.tx,
                            ty: t.coord.ty,
                            valid_rect: t.rect,
                        },
                    });
                }
                windows.insert(
                    b.key,
                    physical
                        .as_ref()
                        .map_or_else(Vec::new, |m| pool.pages.windows(GroupId::ZERO, m)),
                );
            }
            let words = expr.words(|key| (self.pools[&(group, key)].id, &windows[&key]));
            if mosaic {
                payload.extend([index, words.len() as u32]);
            }
            payload.extend_from_slice(&words);
            if let Some(mesh) = mesh {
                if can_occlude {
                    if scene_count > 1 && expr.nearest_only() && !expr.opaque_by_domain() {
                        if previous.get(&index).is_some_and(|p| p.words != words) {
                            previous.remove(&index);
                        }
                        self.proofs.insert(
                            index,
                            SceneProofs {
                                words,
                                ..Default::default()
                            },
                        );
                    }
                    upper_scenes.push((index, group, mesh, log2));
                }
                records.push(v4::Scene {
                    index,
                    group,
                    mesh,
                    windows: windows[&expr.inputs[0].key].clone(),
                });
            }
            installed.insert(index, (group, expr));
        }
        // Release the oldest unused arrays until the view fits.
        let mut warm: Vec<_> = self
            .pools
            .iter()
            .filter(|(_, p)| p.last_view != seq)
            .map(|(&k, p)| (p.last_view, k))
            .collect();
        warm.sort_unstable();
        let mut needed = fixed + self.bytes();
        for (_, key) in warm {
            if needed <= limits.cap {
                break;
            }
            let p = self.pools.remove(&key).unwrap();
            needed -= p.pages.bytes();
            commands.extend(p.release());
        }
        if needed > limits.cap {
            return Err(Overflow {
                needed,
                cap: limits.cap,
            });
        }
        // POOL deletes only its own old storage. If new arrays would not fit
        // beside old ones still to be replaced, free all of those first. The host
        // has dropped every mesh this view does not reuse by the first POOL, so
        // `needed` already holds all the geometry live beside the arrays.
        if needed + overlap.unwrap_or(0) > limits.cap {
            commands.append(&mut rebuilt);
        }
        commands.sort_by_key(|w| if w[0] & 255 == v4::OP_FREE_POOL { 0 } else { 1 });
        let flags = v4::FLAG_GPU_EXPR
            | if mosaic { v4::FLAG_MOSAIC } else { 0 }
            | if row_streaming {
                v4::FLAG_ROW_STREAMING
            } else {
                0
            };
        self.installed = Some((query, mosaic, installed));
        Ok(BandPlan {
            manifest: v4::encode_view(seq, flags, &commands, &records, &payload),
            work,
        })
    }
}

pub(crate) struct AnalyticsRow<'a> {
    pub slot: usize,
    input: &'a Input,
    pool: &'a BandPool,
    ifd: u16,
    rect: Rect,
    scratch: Vec<u8>,
}

impl AnalyticsRow<'_> {
    pub fn view(&mut self, y: u32) -> RowView<'_> {
        let y = self.rect.y0 + y;
        let bpp = self.input.sample.bytes_per_sample();
        let size = 1 << self.pool.pages.page_log2();
        let runs = page_runs(self.rect, y, size, bpp).map(|(x, n, offset)| {
            let (slot, _) = self
                .pool
                .pages
                .band_slot(self.ifd, x, y)
                .expect("retained analytics input");
            &self.pool.mirror[&slot].bytes[offset..offset + n]
        });
        RowView::Raw {
            bytes: resident_row(runs, &mut self.scratch),
            sample_type: self.input.sample,
            nodata: self.input.nodata,
            byte_order: rg_core::ByteOrder::Little,
            samples_per_pixel: 1,
            band_offset: 0,
        }
    }
}

// Most rows fit one page. Only a seam needs contiguous scratch, reused
// across the strip independently for each simultaneously borrowed input.
fn resident_row<'a>(mut runs: impl Iterator<Item = &'a [u8]>, buf: &'a mut Vec<u8>) -> &'a [u8] {
    let first = runs.next().unwrap_or_default();
    let Some(second) = runs.next() else {
        return first;
    };
    buf.clear();
    buf.extend_from_slice(first);
    buf.extend_from_slice(second);
    for run in runs {
        buf.extend_from_slice(run);
    }
    buf
}

#[test]
fn resident_rows_borrow_one_page_and_reuse_seam_storage() {
    let bytes = [0x80, 0, 0xff, 0x7f, 1, 2, 3, 4];
    let mut scratch = Vec::new();
    let row = resident_row(std::iter::once(bytes.as_slice()), &mut scratch);
    assert_eq!(row.as_ptr(), bytes.as_ptr());
    assert_eq!(scratch.capacity(), 0);
    assert_eq!(resident_row(bytes.chunks(3), &mut scratch), bytes);
    let ptr = scratch.as_ptr();
    assert_eq!(
        resident_row(bytes[2..].chunks(3), &mut scratch),
        &bytes[2..]
    );
    assert_eq!(ptr, scratch.as_ptr());
}

/// Horizontal pieces of a tile row and their byte ranges within individual slots.
fn page_runs(
    rect: Rect,
    y: u32,
    size: u32,
    bpp: usize,
) -> impl Iterator<Item = (u32, usize, usize)> {
    let mut x = rect.x0;
    std::iter::from_fn(move || {
        if x >= rect.x1 {
            return None;
        }
        let start = x;
        let n = (size - x % size).min(rect.x1 - x);
        let offset = ((y % size) * size + x % size) as usize * bpp;
        x += n;
        Some((start, n as usize * bpp, offset))
    })
}

/// Minimum pool storage bytes required to hold `slots` under WebGL2
/// atlas/layer rounding (matching `PoolGeometry::choose`).
pub(crate) fn min_pool_bytes(
    slots: u64,
    page_log2: u8,
    format: crate::page_pool::PoolFormat,
    max_texture: u32,
    max_layers: u32,
) -> u64 {
    let side_limit = u64::from(max_texture.min(4096));
    let max_layers = u64::from(max_layers.clamp(1, u32::from(u16::MAX)));
    let slot_bytes = format.slot_bytes(page_log2);
    for atlas_log2 in 0u8.. {
        if (1u64 << (page_log2 + atlas_log2)) > side_limit {
            break;
        }
        let shift = 2 * u32::from(atlas_log2);
        let layers = slots.div_ceil(1u64 << shift);
        if layers <= max_layers {
            return slot_bytes.saturating_mul(layers << shift);
        }
    }
    slot_bytes.saturating_mul(slots)
}

pub(crate) fn free_pool(id: u32) -> [u32; 5] {
    [v4::OP_FREE_POOL | id << 8, 0, 0, 0, 0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
    use rg_plan::{MeshVertex, SceneLevel};

    fn expression(id: u32, expr: Expr, nodata: f64, mesh: &SceneMesh) -> Expression {
        let mut engine = Engine::new(Config::default());
        let ifd = IfdMetaBuilder::new(8, 8)
            .tile_size(8, 8)
            .bbox([0., 0., 8., 8.])
            .offsets_and_counts(vec![4096], vec![64])
            .build();
        engine.register_source_index(
            SourceId(id),
            CogIndexBuilder::from_ifd(ifd)
                .epsg(3857)
                .nodata(nodata)
                .build(),
        );
        Expression::resolve(
            &engine.sources,
            &[InputBinding::fixed(SourceId(id), 0, 0)],
            &QueryProgram::Scalar(Program::compile(&expr).unwrap()),
            0,
            Some(mesh),
            true,
        )
        .unwrap()
    }

    // Only the upper tile is uploaded. The lower tile remains work exactly
    // when the upper scene cannot prove opacity.
    fn replan(pools: &mut BandPools, seq: u32, formula: Expr, nodata: f64) -> Vec<usize> {
        let vertices = [[0., 0.], [8., 0.], [8., 8.], [0., 8.]].map(|px| MeshVertex {
            off_hi: px,
            off_lo: [0.; 2],
            px,
        });
        let rect = Rect::new(0, 0, 8, 8);
        let mesh = SceneMesh::from_parts(
            [0.; 2],
            rect,
            vec![SceneLevel {
                ifd: 0,
                dims: [8; 2],
                tile: [8; 2],
                anchor: [0; 2],
                phase: [0.; 2],
                scale: [1.; 2],
                octave: 0.,
            }],
            vertices.to_vec(),
            vec![0, 1, 2, 0, 2, 3],
        );
        let mut ledger = crate::residency::ResidencyLedger::default();
        let scenes = [
            expression(1, formula, nodata, &mesh),
            expression(2, Expr::band(0), 0., &mesh),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, expr)| BandScene {
            index: i as u32,
            can_occlude: true,
            group: ledger.group(&[InputBinding::fixed(expr.inputs[0].key.0, 0, 0)]),
            expr,
            mesh: Some(&mesh),
            tiles: vec![PagedTile {
                id: 0,
                coord: rg_core::TileCoord {
                    ifd: 0,
                    tx: 0,
                    ty: 0,
                },
                rect,
                root: false,
            }],
            levels: vec![LevelGeometry {
                dims: [8; 2],
                tile: [8; 2],
            }],
        })
        .collect();
        let limits = PagedLimits {
            ephemeral: false,
            band: true,
            mosaic: false,
            deferred_scenes: None,
            cap: 1 << 20,
            fixed: 0,
            max_texture: 4096,
            max_layers: 2048,
            page_size: 8,
            lut_opaque: true,
        };
        let camera = PageCamera {
            camera: Camera3857 {
                bounds: [0., 0., 8., 8.],
                width: 8,
                height: 8,
            },
            nearest: true,
            projection: None,
        };
        pools
            .plan(
                seq,
                QueryId(seq),
                scenes,
                true,
                limits,
                camera,
                1 << 20,
                false,
                vec![],
                None,
            )
            .unwrap()
            .work
            .into_iter()
            .map(|w| w.scene)
            .collect()
    }

    fn warm() -> BandPools {
        let mut pools = BandPools::default();
        assert_eq!(replan(&mut pools, 1, Expr::band(0), 0.), [0, 1]);
        assert_eq!(pools.evaluations, 0);
        pools.observe(1, 0, 0, 8, &[7; 64]);
        assert!(replan(&mut pools, 2, Expr::band(0), 0.).is_empty());
        assert_eq!(pools.evaluations, 1);
        pools
    }

    #[test]
    fn warm_replan_skips_vm_until_last_texel_changes() {
        let mut pools = warm();
        assert!(replan(&mut pools, 3, Expr::band(0), 0.).is_empty());
        assert_eq!(pools.evaluations, 1);
        pools.observe(1, 0, 7, 8, &[7, 7, 7, 7, 7, 7, 7, 0]);
        assert_eq!(replan(&mut pools, 4, Expr::band(0), 0.), [1]);
        assert_eq!(pools.evaluations, 2);
        pools.observe(1, 0, 7, 8, &[7; 8]);
        assert!(replan(&mut pools, 5, Expr::band(0), 0.).is_empty());
        assert_eq!(pools.evaluations, 3);
    }

    #[test]
    fn changed_nodata_calibration_and_parameter_reprove() {
        let mut pools = warm();
        assert_eq!(replan(&mut pools, 3, Expr::band(0), 7.), [1]);
        let formula = |scale, offset| {
            Expr::sqrt(Expr::sub(
                Expr::band_scaled(0, scale, 0.),
                Expr::constant(offset),
            ))
        };
        assert!(replan(&mut pools, 4, formula(1., 6.), 0.).is_empty());
        assert_eq!(replan(&mut pools, 5, formula(1., 8.), 0.), [1]);
        assert!(replan(&mut pools, 6, formula(2., 8.), 0.).is_empty());
        assert_eq!(pools.evaluations, 5);
    }

    #[test]
    fn evict_and_reuse_slot_in_same_pool() {
        let mut pools = warm();
        let key = (GroupId::ZERO, (SourceId(1), 0));
        let pool = pools.pools.get_mut(&key).unwrap();
        let (slot, true) = pool.pages.band_slot(0, 0, 0).unwrap() else {
            panic!("expected mapped upper page");
        };
        let evicted = pool.pages.invalidate(&BTreeSet::from([GroupId::ZERO]));
        assert_eq!(evicted, [slot]);
        pool.mirror.remove(&slot);
        assert_eq!(replan(&mut pools, 3, Expr::band(0), 0.), [0, 1]);
        assert_eq!(
            pools.pools[&key].pages.band_slot(0, 0, 0),
            Some((slot, true))
        );
        assert_eq!(pools.evaluations, 1);
        pools.observe(1, 0, 0, 8, &[0; 64]);
        assert_eq!(replan(&mut pools, 4, Expr::band(0), 0.), [1]);
        assert_eq!(pools.evaluations, 2);
    }

    #[test]
    fn recycled_pool_and_slot_require_fresh_evidence() {
        let mut pools = warm();
        let key = (GroupId::ZERO, (SourceId(1), 0));
        let old = pools.pools[&key].pages.band_slot(0, 0, 0).unwrap();
        assert!(pools.invalidate(SourceId(1)));
        assert_eq!(replan(&mut pools, 3, Expr::band(0), 0.), [0, 1]);
        assert_eq!(pools.pools[&key].id, 1);
        assert_eq!(pools.pools[&key].pages.band_slot(0, 0, 0), Some(old));
        pools.observe(1, 0, 0, 8, &[0; 64]);
        assert_eq!(replan(&mut pools, 4, Expr::band(0), 0.), [1]);
        assert_eq!(pools.evaluations, 2);
    }
}

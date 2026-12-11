//! Expected avoided microseconds per retained byte. With no moving forecast the
//! common bucket leaves the existing deterministic (touch, key) ordering intact.
use super::*;

impl Engine {
    pub(super) fn install_tile_priority(&mut self, priority: Option<crate::cache::TilePriority>) {
        self.residency.priority = priority.clone();
        self.histogram_cache.priority = priority.clone();
        self.validity.set_priority(priority);
    }

    /// Cache entries and GPU pages are in native tile coordinates. Convert the
    /// physical forecast once per update, including planar sample offsets.
    pub(super) fn refresh_tile_priority(&mut self) {
        let Some(f) = self.prefetch.forecast else {
            self.install_tile_priority(None);
            return;
        };
        let mut scores: BTreeMap<(SourceId, rg_core::TileCoord), i8> = BTreeMap::new();
        let mut anchors = BTreeMap::new();
        for k in self
            .prefetch
            .predicted
            .keys()
            .chain(self.prefetch.previous_view.keys())
        {
            if !self.prefetch_allowed(k.source) {
                continue;
            }
            let Some(cog) = self.sources.index(k.source) else {
                continue;
            };
            let Some(level) = cog.ifds.get(usize::from(k.ifd)) else {
                continue;
            };
            let across = u64::from(level.tiles_across);
            let Some(spatial) =
                u64::from(k.block_idx).checked_rem(across * u64::from(level.tiles_down))
            else {
                continue;
            };
            let coord = rg_core::TileCoord {
                ifd: k.ifd,
                tx: (spatial % across) as u32,
                ty: (spatial / across) as u32,
            };
            let Some(&len) = level.tile_byte_counts.get(k.block_idx as usize) else {
                continue;
            };
            let net = self
                .network
                .estimate(self.network.origin(k.source).unwrap_or(u32::MAX));
            let horizon = self
                .network
                .origin(k.source)
                .and_then(|o| self.prefetch.governor.stats.horizon_ms_by_origin.get(&o))
                .copied()
                .unwrap_or(150.);
            let mut p = self.prefetch.predicted.get(k).copied().unwrap_or(0.);
            if let Some(&seen) = self.prefetch.previous_view.get(k) {
                let anchor = anchors.entry((k.source, k.ifd)).or_insert_with(|| {
                    let [x, y] = f.anchor?;
                    let src = cogzilla_proj::CrsModel::from_geo_keys(&cog.geo_keys).ok()?;
                    let (x, y) = cogzilla_proj::CrsModel::Epsg3857.transform_point(&src, x, y)?;
                    let point = rg_georef::point_block(
                        cog,
                        &src,
                        &InputBinding::fixed(k.source, k.ifd, 0),
                        k.ifd,
                        x,
                        y,
                    )?;
                    Some((
                        point.px / level.tile_width.max(1),
                        point.py / level.tile_height.max(1),
                    ))
                });
                if f.anchor.is_none() || *anchor == Some((coord.tx, coord.ty)) {
                    p = p
                        .max(f.back_probability(self.clock_ms.unwrap_or_default() - seen, horizon));
                }
            }
            if p <= 0.0 {
                continue;
            }
            let decode = self
                .prefetch
                .decode_us
                .get(&level.compression.tiff_code())
                .copied()
                .unwrap_or(0.025);
            let cost = net.rtt_us as f64
                + f64::from(len) * (8e6 / net.throughput_bps.max(1) as f64 + decode);
            let area = f64::from(level.tile_width) * f64::from(level.tile_height);
            let bucket = (p * cost / area.max(1.)).log2().floor().clamp(-24., 24.) as i8;
            scores
                .entry((k.source, coord))
                .and_modify(|s| *s = (*s).max(bucket))
                .or_insert(bucket);
        }
        let priority = (!scores.is_empty()).then(|| {
            std::sync::Arc::new(move |s, c| scores.get(&(s, c)).copied().unwrap_or(i8::MIN))
                as crate::cache::TilePriority
        });
        self.install_tile_priority(priority);
    }

    pub(super) fn score_bucket(&self, key: &BlockKey, size: usize, decoded: bool) -> i8 {
        // Before the first complete viewport there is no verified residency
        // baseline for a return probability. Superseded partial startup views
        // must not displace foreground data to protect a hypothetical return.
        if decoded && !self.prefetch.previous_complete {
            return 0;
        }
        let Some(f) = self
            .prefetch
            .forecast
            .as_ref()
            .filter(|_| self.prefetch_allowed(key.source))
        else {
            return 0;
        };
        let Some(level) = self
            .sources
            .index(key.source)
            .and_then(|i| i.ifds.get(key.ifd as usize))
        else {
            return 0;
        };
        let Some(&len) = level.tile_byte_counts.get(key.block_idx as usize) else {
            return 0;
        };
        let origin = self.network.origin(key.source).unwrap_or(u32::MAX);
        let net = self.network.estimate(origin);
        let horizon = self
            .prefetch
            .governor
            .stats
            .horizon_ms_by_origin
            .get(&origin)
            .copied()
            .unwrap_or(150.0);
        let p_back = self.prefetch.previous_view.get(key).map_or(0.0, |&last| {
            f.back_probability(self.clock_ms.unwrap_or(0.0) - last, horizon) as f64
        });
        // Once this view emitted a block's last unit it has already covered
        // that part of the cone. Its next demand would require a return visit.
        let covered = self.prefetch.recent.contains_key(key) && self.remaining_uses(key) == 0;
        let cone = if covered {
            0.0
        } else {
            self.prefetch.predicted.get(key).copied().unwrap_or(0.0)
        };
        let probability = cone.max(p_back).max(0.005);
        let mut cost = net.rtt_us as f64 + len as f64 * 8e6 / net.throughput_bps.max(1) as f64;
        if decoded {
            if self
                .prefetch
                .store
                .entries
                .get(key)
                .is_some_and(|e| e.bytes.len() == len as usize)
            {
                cost = 0.0;
            }
            cost += len as f64
                * self
                    .prefetch
                    .decode_us
                    .get(&level.compression.tiff_code())
                    .copied()
                    .unwrap_or(0.025);
        }
        (probability * cost / size.max(1) as f64)
            .log2()
            .floor()
            .clamp(-24.0, 24.0) as i8
    }

    pub fn observe_decode_us(&mut self, id: FetchId, bytes: u32, micros: f64) {
        if !self.prefetch.policy.enabled || bytes == 0 || !micros.is_finite() || micros <= 0.0 {
            return;
        }
        let Some(fetch) = self.fetches.get(&id) else {
            return;
        };
        let end = fetch.cursor;
        let start = end.saturating_sub(bytes.into());
        let mut samples = fetch
            .shares()
            .iter()
            .filter(|s| {
                matches!(s.sink, rg_transport::ShareSink::Decoder(_))
                    && s.block.offset < end
                    && s.end() > start
            })
            .filter_map(|s| {
                self.sources
                    .index(s.block.key.source)?
                    .ifds
                    .get(s.block.key.ifd as usize)
                    .map(|l| l.compression.tiff_code())
            });
        let Some(codec) = samples.next() else { return };
        if samples.any(|c| c != codec) {
            return;
        }
        let sample = micros / f64::from(bytes);
        let avg = self.prefetch.decode_us.entry(codec).or_insert(sample);
        *avg += 0.125 * (sample - *avg);
    }
}

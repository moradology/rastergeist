//! Expected avoided microseconds per retained byte. With no moving forecast the
//! common bucket leaves the existing deterministic (touch, key) ordering intact.
use super::*;

impl Engine {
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

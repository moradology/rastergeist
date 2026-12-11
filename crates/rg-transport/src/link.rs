//! How the engine schedules against a link: the manual-vs-adaptive policy and the
//! connection-capacity snapshot every dispatch decision reads.
use std::collections::BTreeMap;

use crate::{FetchTable, Network, Transport};
use rg_core::FetchId;

/// Explicit host-supplied limits that replace cost-based scheduling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedLimits {
    pub max_gap_bytes: u64,
    pub max_span_bytes: u64,
    pub max_inflight: usize,
    pub header_probe_bytes: Option<u64>,
}

/// How a planned span set is produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    /// Merge ranges within a fixed gap.
    Fixed { max_gap_bytes: u64 },
    /// Choose joins by the per-origin cost model.
    CostBased,
}

/// Manual limits or cost-based scheduling. The engine's configured defaults are never
/// overwritten, so returning to `Adaptive` restores them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LinkPolicy {
    Fixed(FixedLimits),
    #[default]
    Adaptive,
}

impl LinkPolicy {
    pub fn is_adaptive(&self) -> bool {
        matches!(self, Self::Adaptive)
    }

    /// Global in-flight GET limit.
    pub fn capacity(&self, default: usize) -> usize {
        match self {
            Self::Fixed(f) => f.max_inflight.max(1),
            Self::Adaptive => default,
        }
    }

    pub fn schedule(&self) -> Schedule {
        match self {
            Self::Fixed(f) => Schedule::Fixed {
                max_gap_bytes: f.max_gap_bytes,
            },
            Self::Adaptive => Schedule::CostBased,
        }
    }

    pub fn max_span_bytes(&self, default: u64) -> u64 {
        match self {
            Self::Fixed(f) => f.max_span_bytes,
            Self::Adaptive => default,
        }
    }

    pub fn header_probe_bytes(&self, default: u64) -> u64 {
        match self {
            Self::Fixed(f) => f.header_probe_bytes.unwrap_or(default),
            Self::Adaptive => default,
        }
    }

    /// Staggered "head start" dispatch and underlay-tail pipelining rely on the
    /// cost model, so they are off under manual limits.
    pub fn allows_head_start(&self) -> bool {
        self.is_adaptive()
    }
}

#[derive(Clone, Copy, Debug)]
struct OriginUse {
    /// `Some(n)` for an HTTP/1.1 pool of `n` connections.
    connections: Option<usize>,
    live: usize,
    foreground: usize,
}

/// One consistent view of connection capacity, taken from the fetch table and
/// network model at a decision point. A speculative drain never reserves a
/// stream: dispatch preempts it, so "live" figures exclude it unless stated.
#[derive(Clone, Debug)]
pub struct ConnectionBudget {
    max_inflight: usize,
    planned: usize,
    live: usize,
    foreground: usize,
    speculative: BTreeMap<FetchId, (Option<u32>, u64)>,
    has_drain: bool,
    drain_origin: Option<u32>,
    origins: BTreeMap<u32, OriginUse>,
    background: BTreeMap<FetchId, Option<u32>>,
}

impl ConnectionBudget {
    /// `planned` is the number of spans already planned but not yet dispatched.
    pub fn snapshot(
        policy: &LinkPolicy,
        default_inflight: usize,
        fetches: &FetchTable,
        network: &Network,
        planned: usize,
    ) -> Self {
        let mut budget = Self {
            max_inflight: policy.capacity(default_inflight),
            planned,
            live: 0,
            foreground: 0,
            speculative: BTreeMap::new(),
            has_drain: false,
            drain_origin: None,
            origins: BTreeMap::new(),
            background: BTreeMap::new(),
        };
        // Even a completely idle HTTP/1 pool has a finite connection reserve.
        if policy.is_adaptive() {
            for (o, transport) in network.transports() {
                if let Transport::Http1 { connections } = transport {
                    budget.origins.insert(
                        o,
                        OriginUse {
                            connections: Some(connections.max(1)),
                            live: 0,
                            foreground: 0,
                        },
                    );
                }
            }
        }
        let draining = fetches.draining();
        for (&id, fetch) in fetches.iter() {
            let origin = network.origin(fetch.source());
            budget.live += 1;
            if fetch.owner() == Some(crate::FetchOwner::Speculative) {
                budget
                    .speculative
                    .insert(id, (origin, fetch.cursor.saturating_sub(fetch.range.start)));
            }
            if !fetch.is_background() {
                budget.foreground += 1;
            } else {
                budget.background.insert(id, origin);
            }
            if Some(id) == draining {
                budget.has_drain = true;
                budget.drain_origin = origin;
            }
            // Manual limits and unregistered origins share only the global limit.
            let Some(origin) = origin.filter(|_| policy.is_adaptive()) else {
                continue;
            };
            let connections = match network.estimate(origin).transport {
                Transport::Multiplexed => None,
                Transport::Http1 { connections } => Some(connections.max(1)),
            };
            let entry = budget.origins.entry(origin).or_insert(OriginUse {
                connections,
                live: 0,
                foreground: 0,
            });
            entry.live += 1;
            entry.foreground += usize::from(!fetch.is_background());
        }
        budget
    }

    /// Streams in use, not counting a speculative drain.
    pub fn used(&self) -> usize {
        self.live - usize::from(self.has_drain) - self.speculative.len()
    }

    /// GETs that may still be planned: global limit minus live and already planned.
    pub fn spare_streams(&self) -> usize {
        self.max_inflight.saturating_sub(self.used() + self.planned)
    }

    fn origin_fits(&self, origin: Option<u32>, count_drain: bool) -> bool {
        let Some(u) = origin.and_then(|o| self.origins.get(&o).map(|u| (o, u))) else {
            return true;
        };
        let (origin, u) = u;
        let Some(connections) = u.connections else {
            return true;
        };
        let drain =
            usize::from(!count_drain && self.has_drain && self.drain_origin == Some(origin));
        u.live - drain < connections
    }

    /// Whether a new GET to `origin` fits the global and per-origin limits,
    /// ignoring the speculative drain (dispatch preempts it).
    pub fn can_dispatch(&self, origin: Option<u32>) -> bool {
        self.used() < self.max_inflight && self.origin_fits(origin, false)
    }

    /// As `can_dispatch`, but the drain still holds its slot: if false, a
    /// dispatch must cancel the drain first.
    pub fn can_dispatch_beside_drain(&self, origin: Option<u32>) -> bool {
        self.live < self.max_inflight && self.origin_fits(origin, true)
    }

    /// The physical H1 occupancy includes every speculative socket. Keep the
    /// observed foreground wave's reserve available even when the link is idle.
    pub fn speculative_fits(&self, origin: Option<u32>, reserve: usize) -> bool {
        self.live.saturating_add(self.planned).saturating_add(1) < self.max_inflight
            && origin.and_then(|o| self.origins.get(&o)).is_none_or(|u| {
                u.connections
                    .is_none_or(|n| u.live + self.planned + reserve < n)
            })
    }

    pub fn preemptible(&self, origin: Option<u32>) -> Option<FetchId> {
        // If an H1 pool is physically full, only freeing one of its own
        // sockets can help. Spare bodies on other pools keep their progress.
        let same_origin = !self.origin_fits(origin, true);
        self.speculative
            .iter()
            .filter(|(_, (pool, _))| !same_origin || *pool == origin)
            .min_by_key(|(id, (_, received))| (*received, **id))
            .map(|(&id, _)| id)
    }

    pub fn foreground_fits(&self, origin: Option<u32>) -> bool {
        self.used() < self.max_inflight
            && (self.origin_fits(origin, false) || self.preemptible(origin).is_some())
    }

    /// Whether a speculative drain may be elected at all: at least one stream
    /// besides the drain must remain for foreground work.
    pub fn allows_any_drain(&self) -> bool {
        self.max_inflight.saturating_sub(self.foreground) > 1
    }

    /// Whether keeping background fetch `id` as the drain still leaves a
    /// connection in its HTTP/1.1 origin pool for foreground GETs.
    pub fn drain_fits(&self, id: FetchId) -> bool {
        let Some(&Some(origin)) = self.background.get(&id) else {
            return true;
        };
        match self
            .origins
            .get(&origin)
            .and_then(|u| u.connections.map(|c| (u, c)))
        {
            Some((u, connections)) => u.foreground + 1 < connections,
            None => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DrainPolicy;
    use crate::{Fetch, FetchOwner};
    use rg_core::SourceId;

    fn table(n: usize, owner: FetchOwner) -> FetchTable {
        let mut t = FetchTable::default();
        for i in 0..n {
            t.insert(
                FetchId(i as u64 + 1),
                Fetch::blocks(
                    SourceId(1),
                    0..10,
                    Vec::new(),
                    owner,
                    DrainPolicy::default(),
                ),
            );
        }
        t
    }

    #[test]
    fn speculative_sockets_are_physically_counted_and_reclaimable() {
        let mut net = Network::default();
        net.configure(SourceId(1), 3, Transport::Http1 { connections: 3 });
        let policy = LinkPolicy::Adaptive;
        let empty = FetchTable::default();
        let cold = ConnectionBudget::snapshot(&policy, 6, &empty, &net, 0);
        assert!(!cold.speculative_fits(Some(3), 3));
        assert!(cold.speculative_fits(Some(3), 2));
        let mut fetches = table(2, FetchOwner::Speculative);
        fetches.get_mut(&FetchId(1)).unwrap().cursor = 5;
        let b = ConnectionBudget::snapshot(&policy, 6, &fetches, &net, 0);
        assert_eq!(b.used(), 0);
        assert!(b.can_dispatch(Some(3)));
        assert!(!b.speculative_fits(Some(3), 1));
        fetches.insert(FetchId(3), Fetch::metadata(SourceId(1), 0..16));
        let b = ConnectionBudget::snapshot(&policy, 6, &fetches, &net, 0);
        assert_eq!(b.used(), 1);
        assert!(!b.can_dispatch(Some(3)));
        assert!(b.foreground_fits(Some(3)));
        assert_eq!(b.preemptible(Some(3)), Some(FetchId(2)));
        let budget = ConnectionBudget::snapshot(&policy, 1, &empty, &net, 0);
        assert!(!budget.speculative_fits(None, 0));
    }

    #[test]
    fn http1_origin_limit_applies_only_to_its_own_pool() {
        let mut net = Network::default();
        net.configure(SourceId(1), 0, Transport::Http1 { connections: 2 });
        let fetches = table(2, FetchOwner::Foreground);
        let b = ConnectionBudget::snapshot(&LinkPolicy::Adaptive, 8, &fetches, &net, 0);
        assert!(!b.can_dispatch(Some(0)));
        assert!(b.can_dispatch(None));
        assert_eq!(b.spare_streams(), 6);
    }

    #[test]
    fn fixed_policy_uses_only_the_global_limit_and_restores_defaults() {
        let mut net = Network::default();
        net.configure(SourceId(1), 0, Transport::Http1 { connections: 1 });
        let fetches = table(2, FetchOwner::Foreground);
        let fixed = LinkPolicy::Fixed(FixedLimits {
            max_gap_bytes: 1,
            max_span_bytes: 2,
            max_inflight: 3,
            header_probe_bytes: None,
        });
        let b = ConnectionBudget::snapshot(&fixed, 8, &fetches, &net, 0);
        assert!(b.can_dispatch(Some(0)));
        assert_eq!((fixed.capacity(8), fixed.allows_head_start()), (3, false));
        assert_eq!(LinkPolicy::Adaptive.capacity(8), 8);
        assert_eq!(fixed.header_probe_bytes(64), 64);
    }
}

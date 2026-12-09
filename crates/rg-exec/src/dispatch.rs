//! In-flight fetch kinds, per-origin capacity, fairness, drains and range dispatch.

use super::{Action, DrainPolicy, Engine, RangeUse};
use rg_core::{FetchId, SourceId};
use rg_plan::{CoalescedBlock, NetworkCost, Transport};

pub(super) enum FetchKind {
    Metadata {
        source: SourceId,
        offset: u64,
        buf: Vec<u8>,
        len: u64,
    },
    /// A single HTTP range covering 1 or more coalesced blocks from the same source.
    /// Incoming chunks are demuxed directly into each block's streaming decoder; gap bytes
    /// are discarded in O(1) without ever being buffered.
    CoalescedBlocks {
        source: SourceId,
        start: u64,
        cursor: u64,
        expected_end: u64,
        blocks: Vec<CoalescedBlock>,
        finished: Vec<bool>,
        usage: RangeUse,
        drain_policy: DrainPolicy,
    },
}

impl FetchKind {
    pub(super) fn source(&self) -> SourceId {
        match self {
            Self::Metadata { source, .. } | Self::CoalescedBlocks { source, .. } => *source,
        }
    }

    pub(super) fn remaining_bytes(&self) -> u64 {
        match self {
            Self::Metadata { len, buf, .. } => len.saturating_sub(buf.len() as u64),
            Self::CoalescedBlocks {
                expected_end,
                cursor,
                ..
            } => expected_end.saturating_sub(*cursor),
        }
    }

    pub(super) fn is_background(&self) -> bool {
        matches!(
            self,
            Self::CoalescedBlocks {
                usage: RangeUse::Detached,
                ..
            }
        )
    }
}

impl Engine {
    /// Associate a source with its host-assigned origin and update that pool's transport.
    /// All sources on the origin share its timing estimates. The current manual or
    /// adaptive coalescing policy is preserved.
    pub fn set_transport(&mut self, source: SourceId, origin: u32, transport: Transport) {
        self.network.configure(source, origin, transport);
    }

    /// Resume cost-based scheduling with the current limits and learned origin estimates.
    pub fn use_adaptive_coalescing(&mut self) {
        self.fixed_coalescing = false;
    }

    pub fn network_estimate(&self, source: SourceId) -> Option<NetworkCost> {
        self.network
            .origin(source)
            .map(|origin| self.network.estimate(origin))
    }

    /// Supply request-to-first-byte RTT and monotonic body start/end timestamps
    /// before fetch_end. Stale fetch IDs and unreliable short samples are ignored.
    pub fn observe_fetch(&mut self, id: FetchId, rtt_ms: u32, start_ms: u64, end_ms: u64) {
        self.network.observe(id, rtt_ms, start_ms, end_ms);
    }

    /// Switch all sources back to explicit gap, span, concurrency, and probe limits.
    pub fn set_coalescing(
        &mut self,
        max_gap_bytes: u64,
        max_span_bytes: u64,
        max_inflight: usize,
        header_probe_bytes: u64,
    ) {
        self.fixed_coalescing = true;
        if let Some(q) = &mut self.query {
            q.awaiting_first_headers = None;
        }
        self.cfg.coalesce_max_gap_bytes = max_gap_bytes;
        self.cfg.coalesce_max_span_bytes = max_span_bytes;
        self.cfg.max_inflight_fetches = max_inflight.max(1);
        if header_probe_bytes >= 16 * 1024 {
            self.cfg.header_probe_bytes = header_probe_bytes;
        }
    }

    pub(super) fn can_pipeline_underlay_tail(&self) -> bool {
        if self.fixed_coalescing || !self.planned_ranges.is_empty() {
            return false;
        }
        // A speculative drain is preempted by the next dispatch, so only the
        // query's own GETs decide whether the coarse tail is the last one.
        let mut foreground = self.fetches.values().filter(|f| !f.is_background());
        let (
            Some(FetchKind::CoalescedBlocks {
                source,
                start,
                cursor,
                expected_end,
                ..
            }),
            None,
        ) = (foreground.next(), foreground.next())
        else {
            return false;
        };
        cursor > start
            && self.can_dispatch(*source)
            && self
                .network
                .underlay_tail_bytes(*source)
                .is_some_and(|limit| expected_end - cursor <= limit)
    }

    /// First dispatchable queued GET, in order. A mosaic instead gives the next
    /// slot to the scene with the fewest live GETs (round-robin on ties),
    /// preserving each scene's own order.
    pub(super) fn fair_position(&mut self, sources: Vec<SourceId>) -> Option<usize> {
        let Some(slots) = self.query.as_ref().and_then(|q| q.mosaic_slots.as_ref()) else {
            return sources.iter().position(|&s| self.can_dispatch(s));
        };
        let candidates: Vec<_> = sources
            .iter()
            .enumerate()
            .filter(|(_, s)| self.can_dispatch(**s))
            .map(|(pos, s)| (pos, slots.owner(*s)))
            .collect();
        let live: Vec<_> = self
            .fetches
            .values()
            .filter(|f| !f.is_background())
            .map(|f| slots.owner(f.source()))
            .collect();
        let slots = self.query.as_mut()?.mosaic_slots.as_mut()?;
        slots.choose(candidates.into_iter(), live.into_iter())
    }

    /// Whether a new GET to `source` fits the global and per-origin limits.
    /// The speculative drain does not count: dispatch preempts it.
    fn can_dispatch(&self, source: SourceId) -> bool {
        self.has_capacity(source, self.drain)
    }

    fn has_capacity(&self, source: SourceId, ignore: Option<FetchId>) -> bool {
        let live = || {
            self.fetches
                .iter()
                .filter(move |(id, _)| Some(**id) != ignore)
        };
        if live().count() >= self.cfg.max_inflight_fetches {
            return false;
        }
        if self.fixed_coalescing {
            return true;
        }
        let Some(origin) = self.network.origin(source) else {
            return true;
        };
        match self.network.estimate(origin).transport {
            Transport::Multiplexed => true,
            Transport::Http1 { connections } => {
                live()
                    .filter(|(_, f)| self.network.origin(f.source()) == Some(origin))
                    .count()
                    < connections.max(1)
            }
        }
    }

    /// Whether keeping `drain` still leaves a connection in its origin's HTTP/1.1
    /// pool for foreground GETs. Multiplexed and unregistered origins share only
    /// the engine-wide limit.
    pub(super) fn origin_has_room_for_drain(&self, drain: FetchId) -> bool {
        if self.fixed_coalescing {
            return true;
        }
        let Some(origin) = self
            .fetches
            .get(&drain)
            .and_then(|f| self.network.origin(f.source()))
        else {
            return true;
        };
        match self.network.estimate(origin).transport {
            Transport::Multiplexed => true,
            Transport::Http1 { connections } => {
                let foreground = self
                    .fetches
                    .values()
                    .filter(|f| !f.is_background())
                    .filter(|f| self.network.origin(f.source()) == Some(origin))
                    .count();
                foreground + 1 < connections.max(1)
            }
        }
    }

    /// Cancel the speculative drain if a foreground GET to `source` needs its slot.
    pub(super) fn preempt_drain_for(&mut self, source: SourceId) {
        if let Some(id) = self.drain
            && !self.has_capacity(source, None)
        {
            self.discard_fetch(id, true);
        }
    }

    /// Initial tail budget for a new GET: the origin's registered transport when
    /// known. The host may still override it per response via `set_fetch_drain_policy`.
    pub(super) fn initial_drain_policy(&self, source: SourceId) -> DrainPolicy {
        match self.network_estimate(source).map(|net| net.transport) {
            Some(Transport::Multiplexed) => DrainPolicy::MULTIPLEXED,
            Some(Transport::Http1 { .. }) => DrainPolicy::default(),
            None => self.cfg.drain_policy,
        }
    }

    pub(super) fn dispatch_range(&mut self) -> Option<Action> {
        let q = self.query.as_ref()?;
        if q.awaiting_first_headers
            .is_some_and(|(_, immediate)| immediate == 0)
        {
            return None;
        }
        let index = self.fair_position(self.planned_ranges.iter().map(|s| s.source).collect())?;
        let q = self.query.as_ref()?;
        let span = self.planned_ranges.remove(index)?;
        let len = span.end - span.start;
        let count = self.planned_ranges.len() + 1;
        let mut head_start = None;
        if !self.fixed_coalescing
            && self.split_block.is_none()
            && q.stats.http_block_fetches == 0
            && q.ready_queue.is_empty()
            && q.inputs.len() == 1
            && count <= self.cfg.max_inflight_fetches
        {
            if let Some(net) = self.network_estimate(span.source) {
                // Keep enough body bytes in the leading group to fill the link
                // while sibling requests wait for their first byte.
                let mut bytes = len;
                for (immediate, sibling) in self.planned_ranges.iter().enumerate() {
                    if net.can_stagger(bytes, count) {
                        head_start = Some(immediate);
                        break;
                    }
                    if net.transport == Transport::Multiplexed {
                        break;
                    }
                    bytes = bytes.saturating_add(sibling.end - sibling.start);
                }
            }
        }
        self.preempt_drain_for(span.source);
        let drain_policy = self.initial_drain_policy(span.source);
        let id = self.alloc_fetch_id();
        let q = self.query.as_mut().unwrap();
        if let Some(immediate) = head_start {
            q.awaiting_first_headers = Some((id, immediate));
        } else if let Some((_, immediate)) = &mut q.awaiting_first_headers {
            *immediate -= 1;
        }
        q.stats.http_block_fetches += 1;
        self.fetches.insert(
            id,
            FetchKind::CoalescedBlocks {
                source: span.source,
                start: span.start,
                cursor: span.start,
                expected_end: span.end,
                finished: vec![false; span.blocks.len()],
                blocks: span.blocks,
                usage: RangeUse::Foreground,
                drain_policy,
            },
        );
        Some(Action::Fetch {
            id,
            source: span.source,
            offset: span.start,
            len,
        })
    }
}

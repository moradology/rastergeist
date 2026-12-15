//! Optimistic manifest delivery: the rollback snapshot of the latest manifest.
//!
//! A manifest the ledger emits changes ledger state before the host has seen
//! it. [`Pending`] keeps what that manifest changed (`S`, the state from
//! before it) through two stages:
//!
//! * **queued** — built, waiting in the engine's action queue. A host event,
//!   a cancel or a newer view takes the snapshot back ([`Pending::take_queued`])
//!   and the manifest is never delivered;
//! * **delivered** — returned by `poll()`. The ledger stays committed, and the
//!   snapshot survives only so that the host can still report the install
//!   failed ([`Pending::take_failed`]). It is retired as soon as the host
//!   proves the install (a strip lands), a newer manifest is emitted, or the
//!   view's query leaves the engine. A planning bailout leaves it alone.
//!
//! A snapshot includes the page pool, window placements and undelivered commands.

/// What one manifest changed, and the manifest it belongs to.
pub(crate) struct Snapshot<S> {
    pub seq: u32,
    /// The ledger's host-event epoch the manifest was planned under.
    pub base_epoch: u64,
    /// The state from before the manifest.
    pub state: S,
}

enum Stage {
    Queued,
    Delivered,
}

/// The latest manifest's rollback snapshot, if it can still be undone.
pub(crate) struct Pending<S>(Option<(Stage, Snapshot<S>)>);

impl<S> Default for Pending<S> {
    fn default() -> Self {
        Self(None)
    }
}

impl<S> Pending<S> {
    /// A manifest was emitted: it replaces whatever was pending.
    pub fn queue(&mut self, snapshot: Snapshot<S>) {
        self.0 = Some((Stage::Queued, snapshot));
    }

    pub fn rollback_state(&self) -> Option<&S> {
        self.0.as_ref().map(|(_, snapshot)| &snapshot.state)
    }

    /// Whether the latest manifest has not reached the host yet.
    pub fn is_queued(&self) -> bool {
        self.queued_state().is_some()
    }

    /// State the host still holds while a replacement is queued.
    pub fn queued_state(&self) -> Option<&S> {
        match &self.0 {
            Some((Stage::Queued, snapshot)) => Some(&snapshot.state),
            _ => None,
        }
    }

    /// The host received the manifest: keep its snapshot for a failure report.
    /// Returns the snapshot's `(seq, base_epoch)` when one was queued.
    pub fn deliver(&mut self) -> Option<(u32, u64)> {
        match &mut self.0 {
            Some((stage @ Stage::Queued, s)) => {
                *stage = Stage::Delivered;
                Some((s.seq, s.base_epoch))
            }
            _ => None,
        }
    }

    /// The manifest never reached the host: take its snapshot back. A
    /// delivered manifest is left alone.
    pub fn take_queued(&mut self) -> Option<Snapshot<S>> {
        if !self.is_queued() {
            return None;
        }
        self.0.take().map(|(_, s)| s)
    }

    /// A newer view replaces the latest manifest: an undelivered one is undone
    /// (its snapshot is returned), a delivered one's snapshot is retired.
    pub fn supersede(&mut self) -> Option<Snapshot<S>> {
        match self.0.take() {
            Some((Stage::Queued, s)) => Some(s),
            Some((Stage::Delivered, _)) | None => None,
        }
    }

    /// The host could not install manifest `seq`: take its snapshot, whether
    /// or not it had been delivered. `None` if `seq` is not the latest manifest.
    pub fn take_failed(&mut self, seq: u32) -> Option<Snapshot<S>> {
        if !matches!(&self.0, Some((_, s)) if s.seq == seq) {
            return None;
        }
        self.0.take().map(|(_, s)| s)
    }

    /// The host proved the delivered manifest installed: it can no longer fail.
    pub fn retire_delivered(&mut self) {
        if matches!(self.0, Some((Stage::Delivered, _))) {
            self.0 = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(seq: u32, state: u8) -> Snapshot<u8> {
        Snapshot {
            seq,
            base_epoch: 0,
            state,
        }
    }

    #[test]
    fn a_queued_manifest_is_undone_by_supersession_and_a_delivered_one_only_by_failure() {
        let mut p = Pending::default();
        assert!(p.take_queued().is_none() && p.supersede().is_none());
        p.queue(snapshot(1, 7));
        assert!(p.is_queued());
        assert_eq!(p.supersede().map(|s| s.state), Some(7));

        p.queue(snapshot(2, 8));
        assert_eq!(p.deliver(), Some((2, 0)));
        assert!(!p.is_queued() && p.take_queued().is_none());
        // Not the latest manifest: nothing to undo, and the snapshot stays.
        assert!(p.take_failed(1).is_none());
        assert_eq!(p.take_failed(2).map(|s| s.state), Some(8));
        assert!(p.take_failed(2).is_none());

        p.queue(snapshot(3, 9));
        p.deliver();
        assert!(
            p.supersede().is_none(),
            "a delivered manifest stays committed"
        );
        p.queue(snapshot(4, 10));
        p.retire_delivered();
        assert!(p.is_queued(), "only a delivered snapshot retires");
        p.deliver();
        p.retire_delivered();
        assert!(p.take_failed(4).is_none());
    }
}

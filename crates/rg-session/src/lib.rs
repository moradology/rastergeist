//! Pure-Rust command/poll session over [`rg_exec::Engine`].
//!
//! `Session` is the single typed boundary a host (the WASM shim, a native driver, a test
//! harness) talks to:
//!
//! * [`Session::command`] applies one [`Cmd`] and returns the [`Event`]s it caused.
//! * [`Session::poll`] advances the engine and returns one tagged [`PollRecord`].
//!
//! A **run table** keyed by [`QueryId`](rg_core::QueryId) tracks every submitted render or
//! probe ([`RunKind`]) and guarantees *exactly one* terminal outcome per run
//! ([`Outcome`]: `Done | Failed | Superseded | Cancelled`), including when a later submit
//! supersedes a running render or probe. Per-query results (stats, histogram, sketch,
//! errors) live in that query's [`RunRecord`]; there are no `last_*` mailboxes to clear.
//!
//! # Fragment ownership (`unreleased_frags`)
//!
//! Every `Emit` / `NativeStrip` poll record hands the host one pooled buffer, identified by
//! its `token`. The session keeps the bytes (`Session::fragment`) until the host sends
//! `Cmd::ReleaseFrag(token)` (wasm: `rg_release_frag`), which returns the buffer to the
//! engine pool. A fragment the host never releases is leaked for the life of the session and
//! counts against the arena, so the host must release **exactly once per record, including
//! on upload errors and for records of already-superseded queries**. A token's bytes stay
//! readable across polls; they are not invalidated by later `command`s or `poll`s. The
//! manifest mailbox ([`Session::view`]) needs no release. A peek can inspect the queued
//! proposal by query ID. Consuming its record replaces the delivered manifest.
//!
//! # Registry and limits
//!
//! `Cmd::ResolveSource` / `ResolveOrigin` own the URL -> `SourceId` and origin -> id maps, so
//! hosts hold no registry of their own. Input-count caps live in [`limits`] (`Cmd::Limits`);
//! a host UX cap may be tighter than these but never looser.
//!
//! No WASM/DOM/JS dependencies: everything here is plain Rust.

mod cmd;
pub mod kinematics;
pub mod limits;
mod prepare;
mod record;
mod registry;
mod session;
mod wire;

pub use cmd::{Cmd, Event, Inspection, Outcome, Reply, RunKind, Submit, SubmitOptions, Terminal};
pub use limits::{
    Limits, MAX_BINDINGS, MAX_INPUTS_PER_SCENE, MAX_MOSAIC_INPUTS, MAX_PROBE_SOURCES, MAX_SCENES,
    MAX_SERIES_SCENES, MOSAIC_MIN_DRAW_FRACTION,
};
pub use record::{DoneSummary, Payload, PollRecord, PollTag, WireError};
pub use registry::Registry;
pub use rg_exec::{CursorExpression, FetchClass, StripId};
pub use session::{
    DecodeAttachment, RunOutcome, RunRecord, RunState, Session, SessionConfig, ramp_lut,
    ramp_lut_by_name,
};
pub use wire::{WireCmdError, decode_cmd, encode_cmd, encode_events};

#[cfg(test)]
mod tests;

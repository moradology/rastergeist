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
//! No WASM/DOM/JS dependencies: everything here is plain Rust.

mod cmd;
mod prepare;
mod record;
mod session;

pub use cmd::{Cmd, Event, Inspection, Outcome, RunKind, Submit, Terminal};
pub use record::{DoneSummary, Payload, PollRecord, PollTag, WireError};
pub use session::{RunRecord, RunState, Session, SessionConfig, ramp_lut};

#[cfg(test)]
mod tests;

// The host's latest submit: what a replay (visibility, context restore, relay resync, filter
// refresh, planner fallback) re-submits, and the timer that re-plans it after a restyle.
//
// `token` is null or an immutable `{ msg, epoch, kind, phase, planned }`, replaced (never
// mutated) by the transitions below. `epoch` numbers the host's submit: a replay or a restyle
// keeps it, so async work compares epochs. `planned` snapshots `{ kind, bilinear, lutOpaque }` at
// the moment Rust plans the query, so a restyle compares against the planned state idempotently.
// A submit is a two-phase commit:
//   "prepared"  recorded, not yet accepted by the engine (also a submit deferred while hidden,
//               lost or relay-suspended: the replay that resumes it is its first attempt);
//   "accepted"  the engine returned its qid.
// A submit that throws before its qid is rejected back to null: a rejected query is never
// replayed by a tab show, context restore or relay resync.

export class Submission {
  #kindOf;
  #token = null;
  #epoch = 0;
  #replanTimer = null;

  /** `kindOf(msg)` classifies a query; the token's `kind` always follows its `msg`. */
  constructor(kindOf) {
    this.#kindOf = kindOf;
  }

  get token() {
    return this.#token;
  }

  #update(patch) {
    this.#token = Object.freeze({ ...this.#token, ...patch });
  }

  /** A new submit by the host: a new epoch, and any pending re-plan is of the old one. */
  prepare(msg) {
    this.cancelReplan();
    this.#token = Object.freeze({ msg, epoch: ++this.#epoch, kind: this.#kindOf(msg), phase: "prepared", planned: null });
  }

  /** A replay of the current submit keeps its epoch, phase and timer (and its token, if nothing
   * changed). */
  resubmit(msg) {
    const kind = this.#kindOf(msg);
    if (this.#token.msg !== msg || this.#token.kind !== kind) this.#update({ msg, kind });
  }

  /** Execution has begun: later replays must not repeat the reload/force flags. */
  consumeOneShot() {
    const msg = this.#token?.msg;
    if (!msg || !(msg.coldReload || msg.forceReplay || msg.force)) return;
    const { coldReload, forceReplay, force, ...rest } = msg;
    this.#update({ msg: rest });
  }

  /** The engine accepted the submit, planned as `planned`. */
  accept(planned) {
    if (this.#token) this.#update({ phase: "accepted", planned });
  }

  /** The accepted query now runs as `planned` (a filter upgrade got its donors). */
  replan(planned) {
    if (this.#token) this.#update({ planned });
  }

  /** Restyle the retained query without a new submit. */
  amend(patch) {
    if (!this.#token) return;
    const msg = { ...this.#token.msg, ...patch };
    this.#update({ msg, kind: this.#kindOf(msg) });
  }

  /** The submit of `epoch` threw before the engine accepted it: forget it, unless the host has
   * submitted since. */
  reject(epoch) {
    if (this.#token?.epoch === epoch) this.forget();
  }

  /** Nothing is left to replay (the host cancelled, or its new query was invalid). */
  forget() {
    this.cancelReplan();
    this.#token = null;
  }

  /** The access scope closed. An armed re-plan is left to expire: it finds no token. */
  closeScope() {
    this.#token = null;
  }

  /** Call `fn(token)` on a later macrotask, unless the submit is replaced or forgotten first.
   * The latest call wins; `fn` gets the token as restyled by then. */
  scheduleReplan(fn) {
    this.cancelReplan();
    const { epoch } = this.#token;
    this.#replanTimer = setTimeout(() => {
      this.#replanTimer = null;
      if (this.#token?.epoch === epoch) fn(this.#token);
    }, 0);
  }

  /** Drop a pending re-plan but keep the query. Returns whether there was one: a job that
   * displaces the display schedules it again when it ends. */
  cancelReplan() {
    if (this.#replanTimer === null) return false;
    clearTimeout(this.#replanTimer);
    this.#replanTimer = null;
    return true;
  }
}

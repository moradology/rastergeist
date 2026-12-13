// Worker responsiveness primitives shared by every Rastergeist host loop.
//
// Invariants (see docs/responsiveness.md):
//  1. No synchronous stretch of engine work (rg_poll, rg_ingest_bytes) plus GL
//     work (strip uploads, manifest geometry) exceeds one frame slice. Work is
//     charged to a `FrameSlice`; once the slice is spent the loop parks on
//     `turn()`, which resolves on a real macrotask, so `camera` messages and
//     requestAnimationFrame callbacks always get the thread.
//  2. Upload backpressure (`PaceGate`) always has a release path. Frames open
//     it, and a watchdog opens it when the worker's rAF is throttled or the
//     draw failed, so ingestion can be slowed but never parked forever.
//  3. Network waits are bounded (`deadline`): a header timeout covers fetch()
//     up to the response, and an idle timeout covers each body read. Time spent
//     parked on our own backpressure is never charged to the network.

export const DEFAULT_SLICE_MS = 6;
export const DEFAULT_WATCHDOG_MS = 100;
export const DEFAULT_HEADER_TIMEOUT_MS = 20_000;
export const DEFAULT_IDLE_TIMEOUT_MS = 30_000;

/**
 * Run `fn` on a fresh macrotask. MessageChannel is not clamped like nested
 * setTimeout(0) (4 ms after five levels), and still lets the event loop run
 * pending messages and rendering before `fn`.
 */
export function macrotask(fn) {
  if (typeof MessageChannel === "function") {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => {
      port1.close();
      fn();
    };
    port2.postMessage(0);
  } else {
    setTimeout(fn, 0);
  }
}

/**
 * Wall-clock work budget for one event-loop turn. Charge every synchronous
 * piece of work; a turn ends at the next macrotask after work was charged.
 */
export class FrameSlice {
  constructor({ budgetMs = DEFAULT_SLICE_MS, now = () => performance.now(), post = macrotask } = {}) {
    this.budgetMs = budgetMs;
    this.now = now;
    this.post = post;
    this.spentMs = 0;
    /** Turns that ended because the budget ran out (telemetry). */
    this.yields = 0;
    /** Largest work charged to a single turn, in ms. */
    this.maxTurnMs = 0;
    this.boundary = null;
  }

  get exhausted() {
    return this.spentMs >= this.budgetMs;
  }

  /**
   * Mark a known turn boundary: the caller is the entry of a fresh macrotask
   * (a message handler or an animation-frame callback), so earlier turns'
   * work no longer counts. Without this, a turn ends only when the posted
   * boundary message is delivered, which may come after other tasks.
   */
  newTurn() {
    this.spentMs = 0;
  }

  /** Add `ms` of synchronous work to the current turn. */
  charge(ms) {
    if (!(ms > 0)) return;
    this.spentMs += ms;
    this.maxTurnMs = Math.max(this.maxTurnMs, this.spentMs);
    this.#arm();
  }

  /** Run `fn` synchronously and charge its wall time, even if it throws. */
  measure(fn) {
    const start = this.now();
    try {
      return fn();
    } finally {
      this.charge(this.now() - start);
    }
  }

  /**
   * Resolves at the start of the next turn (a macrotask), with a fresh budget.
   * Callers that find the slice exhausted share one boundary.
   */
  turn() {
    if (this.exhausted) this.yields++;
    return this.#arm().promise;
  }

  #arm() {
    if (!this.boundary) {
      let resolve;
      const promise = new Promise((r) => { resolve = r; });
      this.boundary = { promise };
      this.post(() => {
        this.boundary = null;
        this.spentMs = 0;
        resolve();
      });
    }
    return this.boundary;
  }
}

const defaultSetTimer = (fn, ms) => setTimeout(fn, ms);
const defaultClearTimer = (id) => clearTimeout(id);

/**
 * Backpressure between strip uploads and display frames. `close()` parks
 * producers until `open()`; a watchdog guarantees progress if no frame comes.
 */
export class PaceGate {
  constructor({
    watchdogMs = DEFAULT_WATCHDOG_MS,
    onWatchdog = () => {},
    setTimer = defaultSetTimer,
    clearTimer = defaultClearTimer,
  } = {}) {
    this.watchdogMs = watchdogMs;
    this.onWatchdog = onWatchdog;
    // Browser worker timers require their global receiver even when stored on the gate.
    this.setTimer = setTimer.bind(globalThis);
    this.clearTimer = clearTimer.bind(globalThis);
    this.waiters = null;
    this.timer = 0;
    /** Releases by cause: "frame", "watchdog" or "retire". */
    this.releases = { frame: 0, watchdog: 0, retire: 0 };
  }

  get closed() {
    return this.waiters !== null;
  }

  close() {
    if (this.waiters) return;
    this.waiters = [];
    this.timer = this.setTimer(() => {
      this.timer = 0;
      if (this.open("watchdog")) this.onWatchdog();
    }, this.watchdogMs);
  }

  /** Open the gate. Returns whether it was closed. */
  open(cause = "frame") {
    if (!this.waiters) return false;
    if (this.timer) this.clearTimer(this.timer);
    this.timer = 0;
    const waiters = this.waiters;
    this.waiters = null;
    this.releases[cause] = (this.releases[cause] ?? 0) + 1;
    for (const wake of waiters) wake();
    return true;
  }

  /** Resolves once the gate is open (immediately if it is). */
  wait() {
    return this.waiters ? new Promise((resolve) => this.waiters.push(resolve)) : Promise.resolve();
  }
}

/** Error raised when a network deadline expires. `phase` is "headers" or "body". */
export class FetchTimeoutError extends Error {
  constructor(phase, ms, url) {
    let where = "";
    try { where = " from " + new URL(url).origin; } catch {}
    super(phase === "headers"
      ? `timed out after ${ms} ms waiting for response headers${where}; the server may be overloaded or unreachable`
      : `stalled: no response bytes for ${ms} ms${where}; the transfer was aborted`);
    this.name = "TimeoutError";
    this.phase = phase;
    this.ms = ms;
  }
}

/**
 * Race `promise` against a timeout. On expiry, calls `onExpire(error)` (for
 * example to abort the request) and rejects with a FetchTimeoutError.
 * `ms <= 0` or non-finite disables the deadline.
 */
export function deadline(promise, ms, phase, url, onExpire = () => {}, setTimer = defaultSetTimer, clearTimer = defaultClearTimer) {
  if (!(ms > 0 && Number.isFinite(ms))) return promise;
  let timer;
  const expiry = new Promise((_, reject) => {
    timer = setTimer(() => {
      const error = new FetchTimeoutError(phase, ms, url);
      onExpire(error);
      reject(error);
    }, ms);
  });
  return Promise.race([promise, expiry]).finally(() => clearTimer(timer));
}

/** A transferred slab is the credit. A waiter only observes availability;
 * it must take again after waking because another reader may have resumed. */
export class CreditPool {
  constructor(slabs = [], slabBytes = slabs[0]?.byteLength ?? 0) {
    if (!Number.isInteger(slabBytes) || slabBytes < 0 || (slabs.length > 0 && slabBytes === 0)) {
      throw new Error("invalid slab size");
    }
    this.slabBytes = slabBytes;
    this.free = [];
    for (const slab of slabs) {
      if (
        !(slab instanceof ArrayBuffer) ||
        !slab.byteLength ||
        slab.byteLength !== this.slabBytes ||
        this.free.includes(slab)
      ) {
        throw new Error("invalid slab");
      }
      this.free.push(slab);
    }
    this.total = this.free.length;
    this.outstanding = 0;
    this.pending = null;
  }
  take() {
    const slab = this.free.pop();
    if (slab) this.outstanding++;
    return slab;
  }
  put(slab) {
    if (
      !(slab instanceof ArrayBuffer) ||
      !slab.byteLength ||
      slab.byteLength !== this.slabBytes ||
      !this.outstanding ||
      this.free.includes(slab)
    ) {
      throw new Error("invalid slab return");
    }
    this.outstanding--;
    this.free.push(slab);
    this.wake();
  }
  wake() {
    this.pending?.resolve();
    this.pending = null;
  }
  wait() {
    if (this.size) return Promise.resolve();
    if (!this.pending) {
      let resolve;
      const promise = new Promise(r => { resolve = r; });
      this.pending = { promise, resolve };
    }
    return this.pending.promise;
  }
  get size() { return this.free.length; }
  conserved(total = this.total) { return this.size + this.outstanding === total; }
}

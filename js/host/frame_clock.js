// The worker's display clock: at most one pending animation frame, the label
// throttle, the idle timer and the timing of the last frame. Globals are looked
// up per call (and are injectable) so tests can drive it with a fake clock.

export const LABEL_PERIOD_MS = 100;
export const IDLE_MS = 500;
// Pan-cache settle: a snapped pan frame shows the camera up to half a pixel off.
// This long after the last camera move, one exact frame re-anchors it.
export const SETTLE_MS = 100;

export class FrameClock {
  #request;
  #cancel;
  #setTimer;
  #clearTimer;
  #now;
  #pending = false;
  #reqSeq = 0;
  #frameId;
  #labelTimer;
  #idleTimer;
  #settleTimer = 0;
  #settleDue = false;
  #labelsDue = 0;
  #panDraw = false;
  /** Start of the last completed draw, and end of the last frame callback. */
  lastStart = -Infinity;
  lastEnd = -Infinity;

  constructor({
    request = (fn) => requestAnimationFrame(fn),
    cancel = (id) => globalThis.cancelAnimationFrame?.(id),
    setTimer = (fn, ms) => setTimeout(fn, ms),
    clearTimer = (id) => clearTimeout(id),
    now = () => performance.now(),
  } = {}) {
    this.#request = request;
    this.#cancel = cancel;
    this.#setTimer = setTimer;
    this.#clearTimer = clearTimer;
    this.#now = now;
  }

  get pending() {
    return this.#pending;
  }

  /**
   * Request a frame unless one is pending. A callback for which `isStale()` is
   * true belongs to a retired clock: `reset()` already dropped its request and a
   * newer one may be pending, so it touches nothing and `run` is not called.
   */
  schedule(isStale, run) {
    if (this.#pending) return;
    this.#pending = true;
    const seq = ++this.#reqSeq;
    const requested = this.#now();
    this.#frameId = this.#request(() => {
      if (seq !== this.#reqSeq || isStale()) return;
      // Clear before running: an early return or a throwing draw must not leave
      // the clock parked, or every later schedule() becomes a no-op.
      this.#pending = false;
      run(requested);
      this.lastEnd = this.#now();
    });
  }

  /** Remember that the next draw answers a camera move, to time it. */
  markPan(pending) {
    this.#panDraw = pending;
  }

  takePan() {
    const pending = this.#panDraw;
    this.#panDraw = false;
    return pending;
  }

  /** True at most once per label period, for a draw that started at `start`. */
  takeLabels(start) {
    if (start < this.#labelsDue) return false;
    this.#labelsDue = start + LABEL_PERIOD_MS;
    return true;
  }

  /** Let the next draw post labels at once. */
  expireLabels() {
    this.#labelsDue = 0;
  }

  /** Call `fn` just after labels held back at `start` become due. */
  deferLabels(start, fn) {
    this.#clearTimer(this.#labelTimer);
    this.#labelTimer = this.#setTimer(fn, this.#labelsDue - start + 1);
  }

  /** Restart the idle timer; without `fn`, only cancel it. */
  armIdle(fn) {
    this.#clearTimer(this.#idleTimer);
    if (fn) this.#idleTimer = this.#setTimer(fn, IDLE_MS);
  }

  /** Arm the settle timer (once); `fn()` returns true if the view still needs settling. */
  armSettle(fn) {
    if (this.#settleTimer) return;
    this.#settleTimer = this.#setTimer(() => {
      this.#settleTimer = 0;
      this.#settleDue = !!fn();
    }, SETTLE_MS);
  }

  /**
   * A camera move cancels a pending settle, including one whose timer already
   * fired but whose frame has not run yet: a resumed drag must not draw exact.
   */
  cancelSettle() {
    this.#clearTimer(this.#settleTimer);
    this.#settleTimer = 0;
    this.#settleDue = false;
  }

  /** True once after the settle timer fired; the next draw is exact. */
  takeSettle() {
    const due = this.#settleDue;
    this.#settleDue = false;
    return due;
  }

  reset() {
    this.cancelSettle();
    this.#reqSeq++;
    if (this.#pending) this.#cancel(this.#frameId);
    this.#pending = false;
    this.#clearTimer(this.#labelTimer);
    this.#clearTimer(this.#idleTimer);
    this.#labelsDue = 0;
    this.#panDraw = false;
    this.lastStart = this.lastEnd = -Infinity;
  }
}

// The worker's display clock: at most one pending animation frame, the label
// throttle, the idle timer and the timing of the last frame. Globals are looked
// up per call (and are injectable) so tests can drive it with a fake clock.

export const LABEL_PERIOD_MS = 100;
export const IDLE_MS = 500;

export class FrameClock {
  #request;
  #cancel;
  #setTimer;
  #clearTimer;
  #now;
  #pending = false;
  #frameId;
  #labelTimer;
  #idleTimer;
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
    const requested = this.#now();
    this.#frameId = this.#request(() => {
      if (isStale()) return;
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

  reset() {
    if (this.#pending) this.#cancel(this.#frameId);
    this.#pending = false;
    this.#clearTimer(this.#labelTimer);
    this.#clearTimer(this.#idleTimer);
    this.#labelsDue = 0;
    this.#panDraw = false;
    this.lastStart = this.lastEnd = -Infinity;
  }
}

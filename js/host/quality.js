// Quality governor: a pure reducer over frame timings. No GL, no timers, no clock.
//
// Quality ladder: shading cost (bilinear taps) drops before backing resolution,
// because every resolution change reallocates the WebGL drawing buffer.

export const TAP_LEVELS = Object.freeze([24, 12, 6, 1]);
export const SCALES = Object.freeze([1, 1, 0.7, 0.55]);

/**
 * `level` indexes the ladder, `vsync` is the measured display period (median of
 * `intervals`), `frameMs` the last observed frame cost, and `changed` is set by a
 * level step until the host reports it.
 */
export function initialQuality() {
  return { level: 0, epoch: 0, fastFrames: 0, slowFrames: 0, intervals: [], vsync: 1000 / 60, frameMs: 16, changed: false };
}

function atLevel(state, level) {
  if (level === state.level) return state;
  return { ...state, level, epoch: state.epoch + 1, slowFrames: 0, fastFrames: 0, changed: true };
}

// `cheap`: a pan-cache frame that shaded only edge strips. It can register a slow
// frame, but never counts toward a quality upgrade: blits would raise quality that
// the next full frame (zoom, settle) then has to shed again.
function observeFrame(state, cost, cheap = false) {
  const { level, vsync } = state;
  const slowFrames = cost > (vsync > 25 ? vsync * 1.25 : Math.max(16.6, vsync + 1)) ? state.slowFrames + 1 : 0;
  const fastFrames = !cheap ? (cost < 12 ? state.fastFrames + 1 : 0) : cost >= 12 ? 0 : state.fastFrames;
  const next = { ...state, frameMs: cost, slowFrames, fastFrames };
  // Hysteresis: a step that shrinks the drawing buffer needs one more slow frame.
  const needed = level + 1 < SCALES.length && SCALES[level + 1] !== SCALES[level] ? 3 : 2;
  if (slowFrames >= needed && level < SCALES.length - 1) return atLevel(next, level + 1);
  if (fastFrames >= 90 && level > 0) return atLevel(next, level - 1);
  return next;
}

// A finished draw. `work` is its CPU draw plus upload cost; `previousStart` and
// `previousEnd` delimit the frame before it; `requested` is when it was scheduled.
function drawn(state, { start, requested, work, previousStart, previousEnd, gpuTimed, cheap = false }) {
  const interval = start - previousStart;
  const backlogged = requested <= previousEnd + state.vsync && interval < 250;
  let next = state;
  if (state.level === 0 && backlogged && interval >= 5 && interval <= 35 && work < 0.9 * interval) {
    const intervals = [...state.intervals.slice(-8), interval];
    next = { ...state, intervals, vsync: intervals.toSorted((a, b) => a - b)[intervals.length >> 1] };
  }
  // With a GPU timer, "gpuSample" events carry the frame cost instead.
  if (gpuTimed) return next;
  // A queued redraw can reveal asynchronous GPU backpressure. Exclude
  // the time before the request and require a missed display interval.
  const wait = Math.min(interval, start - requested);
  const delayed = backlogged && wait > 1.25 * next.vsync && (next.intervals.length >= 3 || wait > 42);
  return observeFrame(next, Math.max(work, delayed ? wait : 0), cheap);
}

/** Returns the next state; never mutates `state`. */
export function reduceQuality(state, event) {
  switch (event.type) {
    case "drawn":
      return drawn(state, event);
    case "gpuSample":
      // A timer result from another level or an earlier quality epoch says nothing about the current one.
      if (event.level !== state.level || (event.epoch !== undefined && event.epoch !== state.epoch) || !(event.ms > 0)) return state;
      return observeFrame(state, Math.max(event.ms, event.cpu) + event.upload, event.cheap);
    case "idle":
      // Restore full quality in one step, so the drawing buffer is reallocated once.
      return atLevel(state, 0);
    case "reported":
      return { ...state, changed: false };
    default:
      throw Error(`Unknown quality event: ${event.type}`);
  }
}

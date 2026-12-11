// A lone notch submits at 110 ms. Extend the quiet period only while notches
// keep arriving, including trackpads that deliver closely spaced packets.
export function wheelSubmitDelay(gapMs) {
  if (gapMs >= 240) return 110;
  return 110 + Math.min(35, (240 - gapMs) / 3);
}

// Detented wheels report equal-amplitude steps, even during a quick burst.
// Smooth devices produce closely spaced, variable deltas (often a decaying tail).
export function wheelMotion(gapMs, deltaHistory = []) {
  if (gapMs > 80) return "notch";
  const recent = deltaHistory.slice(-4).map(Math.abs);
  if (recent.length >= 2 && recent.some(n => n !== recent[0])) return "continuous";
  return gapMs < 32 && (recent.at(-1) ?? 0) < 40 ? "continuous" : "notch";
}

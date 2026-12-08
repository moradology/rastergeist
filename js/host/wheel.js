// A lone notch submits at 110 ms. Extend the quiet period only while notches
// keep arriving, including trackpads that deliver closely spaced packets.
export function wheelSubmitDelay(gapMs) {
  if (gapMs >= 240) return 110;
  return 110 + Math.min(35, (240 - gapMs) / 3);
}

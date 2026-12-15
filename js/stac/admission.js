// Reserve scratch for a first batch before the source page geometry is known.
// 4 MiB covers the ~2.6 MB single-scene batch plus room for page rounding.
// Rust prices the actual pages and selects the batch size after discovery.
const OVERVIEW_SCRATCH_RESERVE = 4 << 20;

export function overviewBytes(width, height, sampled) {
  const pixels = width * height;
  const stats = sampled ? Math.min(pixels, 256 * 256) * 8 : 0;
  return pixels * 8 + stats + OVERVIEW_SCRATCH_RESERVE;
}

export function sceneLimit({ budget, width, height }, ceiling) {
  // The old publication is evictable. Only the drawable and new build must fit.
  const renderer = 256 * 4 + 256 * 16;
  return width * height * 8 + overviewBytes(width, height, true) + renderer <= budget ? ceiling : 0;
}

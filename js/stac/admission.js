// Sentinel-2 L2A demo modes use 10 m bands. Estimate the nearest available
// overview before IFD discovery, correcting Web Mercator scale at view center.
export function overviewScale(res, cy) {
  const ground = res / Math.cosh(cy / 6378137);
  return 2 ** Math.max(0, Math.min(5, Math.floor(Math.log2(ground / 10))));
}

// The GPU ledger enforces the hard byte cap. Estimate demand, not allocated
// capacity (pools intentionally reserve spare slots). Allow a single scene
// to stream progressively even when its fine level exceeds the budget.
export function sceneLimit({ budget, width, height, bands, sampleBytes, scale, measured }, ceiling) {
  const page = budget <= 32 * 2 ** 20 ? 128 : 256;
  const side = Math.ceil(10980 / scale);
  const pages = pixels => Math.ceil(Math.min(side, pixels) / page);
  const root = Math.ceil(10980 / 32 / page) ** 2;
  const demand = Math.max(root, pages(width * 2) * pages(height * 2));
  // Band tables use power-of-two windows covering the largest IFD, with
  // eight windows for the six levels (four columns, two rows).
  const window = 2 ** Math.ceil(Math.log2(10980 / page));
  const table = window ** 2 * 8 * 4;
  const estimate = (demand * page ** 2 * sampleBytes + table) * bands;
  // Reserve drawable + claim surface, scene mesh and the engine's 1/16 slack.
  const available = (budget - width * height * 8 - 2 ** 20) * 15 / 16;
  return Math.max(1, Math.min(ceiling, Math.floor(available / (measured || estimate))));
}

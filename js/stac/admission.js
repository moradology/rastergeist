// Sentinel-2 L2A demo modes use 10 m bands. Estimate the nearest available
// overview before IFD discovery, correcting Web Mercator scale at view center.
export function overviewScale(res, cy) {
  const ground = res / Math.cosh(cy / 6378137);
  return 2 ** Math.max(0, Math.min(5, Math.floor(Math.log2(ground / 10))));
}

// The GPU ledger enforces the hard byte cap. Estimate demand, not allocated
// capacity (pools intentionally reserve spare slots). Allow a single scene
// to stream progressively even when its fine level exceeds the budget.
export function sceneLimit({ budget, width, height, bands, scale, measured }, ceiling) {
  const page = budget <= 32 * 2 ** 20 ? 128 : 256;
  const side = Math.ceil(10980 / scale);
  const pages = pixels => Math.ceil(Math.min(side, pixels) / page);
  const root = Math.ceil(10980 / 32 / page) ** 2;
  const demand = Math.max(root, pages(width * 2) * pages(height * 2));
  // Budget in the four-byte planning units used by fit_desired_pages.
  // Raw integer pools can be cheaper. A sparse or clipped prior view can
  // also map less than a full root, so never learn below that floor.
  const pageBytes = page ** 2 * 4;
  // Conservatively cover the largest IFD in each of eight table windows
  // (four columns, two rows). Device/window limits may shrink the table.
  const window = 2 ** Math.ceil(Math.log2(10980 / page));
  const table = window ** 2 * 8 * 4;
  const sceneBytes = count => (count * pageBytes + table) * bands;
  const cost = Math.max(sceneBytes(root), measured || sceneBytes(demand));
  // Reserve drawable + claim surface, renderer/mesh and 1/16 pool slack.
  const available = Math.max(0, (budget - width * height * 8 - 2 ** 20) * 15 / 16);
  if (available < sceneBytes(root)) return 0;
  return Math.max(1, Math.min(ceiling, Math.floor(available / cost)));
}

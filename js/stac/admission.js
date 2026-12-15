// The drawable and the full-resolution Overview claim each use 8 bytes per
// pixel. A replacement keeps the previous RGBA8 image until publication.
// Allow for the largest sampled stats claim and the renderer's LUT and origins.
// Rust fits source pages and chooses the batch size after discovery.
export function sceneLimit({ budget, width, height }, ceiling) {
  const pixels = width * height;
  const stats = Math.min(pixels, 256 * 256) * 8;
  const renderer = 256 * 4 + 256 * 16;
  return pixels * (8 + 8 + 4) + stats + renderer < budget ? ceiling : 0;
}

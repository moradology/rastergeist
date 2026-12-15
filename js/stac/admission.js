// Catalog coverage is independent of the number of simultaneously resident
// scenes. Only reject a drawable that alone would exhaust the device budget.
// Rust fits the actual source pages and chooses the batch size after discovery.
export function sceneLimit({ budget, width, height }, ceiling) {
  return width * height * 8 < budget ? ceiling : 0;
}

// Four adjoining UTM zones (11N–14N). Each row has a distinct, indispensable
// tile in every column. Uneven columns at 170 scenes exercise T junctions.
export function wideFixture(count) {
  const rows = count === 64 ? 8 : count === 170 ? 10 : 16;
  const items = [];
  for (let row = 0; row < rows; row++) {
    const south = 32 + 12 * row / rows, north = 32 + 12 * (row + 1) / rows;
    for (let zone = 0; zone < 4; zone++) {
      const columns = Math.floor(count / rows / 4) + (count === 170 && zone === row % 4 ? 1 : 0);
      for (let col = 0; col < columns; col++) {
        const west = -120 + zone * 6 + 6 * col / columns;
        const east = -120 + zone * 6 + 6 * (col + 1) / columns;
        const id = `z${zone + 11}-${row}-${col}`;
        const asset = (name) => ({ href: `https://example.org/${id}/${name}.tif`, type: "image/tiff" });
        items.push({
          id, type: "Feature", bbox: [west, south, east, north],
          geometry: { type: "Polygon", coordinates: [[[west, south], [east, south], [east, north], [west, north], [west, south]]] },
          properties: { "proj:epsg": 32611 + zone, "grid:code": id, "eo:cloud_cover": 5, datetime: "2026-10-15T12:00:00Z" },
          assets: { red: asset("red"), nir: asset("nir") },
        });
      }
    }
  }
  return { items, bbox: [-120, 32, -96, 44], options: { filter: { fillViewport: true, maxScenes: count } } };
}

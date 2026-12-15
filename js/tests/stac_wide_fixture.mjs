// Four adjoining UTM zones (11N–14N). Each row has a distinct, indispensable
// tile in every column. Uneven columns at 170 scenes exercise T junctions.
export function wideFixture(count, { seamWidthDegrees } = {}) {
  const rows = count === 16 ? 4 : count === 64 ? 8 : count === 170 ? 10 : count >= 1000 ? 32 : 16;
  const base = Math.floor(count / (4 * rows));
  const extra = count % (4 * rows);
  const items = [];
  for (let row = 0; row < rows; row++) {
    const south = 32 + 12 * row / rows, north = 32 + 12 * (row + 1) / rows;
    for (let zone = 0; zone < 4; zone++) {
      // Distribute the remainder one column at a time across rows and zones.
      const rank = ((zone - row % 4 + 4) % 4) * rows + row;
      const columns = base + Number(rank < extra);
      // Optionally squeeze the first column east of the 12N/13N seam.
      const edge = i => zone === 2 && i === 1 && seamWidthDegrees != null
        ? -108 + seamWidthDegrees : -120 + zone * 6 + 6 * i / columns;
      for (let col = 0; col < columns; col++) {
        const west = edge(col);
        const east = edge(col + 1);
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

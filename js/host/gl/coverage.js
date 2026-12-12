const wordView = new DataView(new ArrayBuffer(4));
export function decodeR32ui(word) {
  if (word === 0) return NaN;
  wordView.setUint32(0, (word ^ 0x7f800000) >>> 0, true);
  return wordView.getFloat32(0, true);
}

// Barycentric inverse of a tile mesh. `mesh` holds [x, y, u, v] per vertex with x/y the
// origin-relative EPSG:3857 position reconstructed from the df64 words (hi + lo) in doubles,
// so the inversion sees the same positions the vertex shader's TwoSum draws.
export function meshPixel(mesh, indices, ni, x, y, forward = false) {
  const v = mesh, source = forward ? 2 : 0, target = forward ? 0 : 2;
  for (let i = 0; i < ni; i += 3) {
    const a = source + 4 * indices[i], b = source + 4 * indices[i + 1], c = source + 4 * indices[i + 2];
    const dx = x - v[c], dy = y - v[c + 1];
    const det = (v[b + 1] - v[c + 1]) * (v[a] - v[c]) + (v[c] - v[b]) * (v[a + 1] - v[c + 1]);
    if (!det) continue;
    const l1 = ((v[b + 1] - v[c + 1]) * dx + (v[c] - v[b]) * dy) / det;
    const l2 = ((v[c + 1] - v[a + 1]) * dx + (v[a] - v[c]) * dy) / det;
    const l3 = 1 - l1 - l2;
    if (l1 >= -1e-9 && l2 >= -1e-9 && l3 >= -1e-9) {
      const offset = target - source;
      return [l1 * v[a + offset] + l2 * v[b + offset] + l3 * v[c + offset],
        l1 * v[a + offset + 1] + l2 * v[b + offset + 1] + l3 * v[c + offset + 1]];
    }
  }
  return null;
}

// 24 B vertices [off_hi.xy, off_lo.xy, px.uv] -> f64 [hi + lo, uv] per vertex.
export function meshFromVertices(verts) {
  const n = verts.length / 6, mesh = new Float64Array(4 * n);
  for (let i = 0; i < n; i++) {
    mesh[4 * i] = verts[6 * i] + verts[6 * i + 2];
    mesh[4 * i + 1] = verts[6 * i + 1] + verts[6 * i + 3];
    mesh[4 * i + 2] = verts[6 * i + 4];
    mesh[4 * i + 3] = verts[6 * i + 5];
  }
  return mesh;
}

// Scan the whole expected rectangle. Row order is immaterial (GL reads bottom up).
// Keep runs separate so a tall, narrow crack reports both its width and height.
export function measureCoverage({ data, width, height }) {
  if (data.length !== width * height * 4) throw Error("Incomplete RGBA readback");
  const columns = new Uint32Array(width);
  let uncovered = 0, maxRowRun = 0, maxColumnRun = 0;
  for (let y = 0; y < height; y++) {
    let run = 0;
    for (let x = 0; x < width; x++) {
      const i = 4 * (y * width + x);
      if (data[i] === 11 && data[i + 1] === 15 && data[i + 2] === 23) {
        uncovered++;
        maxRowRun = Math.max(maxRowRun, ++run);
        maxColumnRun = Math.max(maxColumnRun, ++columns[x]);
      } else {
        run = columns[x] = 0;
      }
    }
  }
  return { uncovered, gap: uncovered / (width * height), maxRowRun, maxColumnRun };
}

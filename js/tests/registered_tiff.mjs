const samples = {
  u8: [1, 1, "setUint8"], u16: [2, 1, "setUint16"], i16: [2, 2, "setInt16"],
  u32: [4, 1, "setUint32"], f32: [4, 3, "setFloat32"],
};

/** An uncompressed tiled 128x128 EPSG:3857 GeoTIFF (64x64 tiles, optional GDAL_NODATA). */
export function buildRegisteredTiff128(pixelFn, sample = "u8", nodata = null) {
  const [bytesPerSample, sampleFormat, writeSample] = samples[sample];
  const W = 128, H = 128, TW = 64, TH = 64;
  const tilesX = W / TW, tilesY = H / TH, nTiles = tilesX * tilesY;
  const tileBytes = TW * TH * bytesPerSample;
  // IFD at offset 8: 15 tags * 12 + 2 + 4 = 186 bytes -> ends at 194, align to 200.
  const sentinel = nodata === null ? null : new TextEncoder().encode(String(nodata) + "\0");
  const ifdOff = 8, nTags = sentinel ? 16 : 15;
  const extraOff = sentinel ? 216 : 200;
  // Extra data: tileOffsets (4*4=16), tileByteCounts (4*4=16), pixelScale (3*8=24), tiepoint (6*8=48), geoKeyDir (16*2=32)
  const offTileOff = extraOff;
  const offTileCnt = offTileOff + 16;
  const offScale = offTileCnt + 16;
  const offTie = offScale + 24;
  const offGeoKey = offTie + 48;
  const offNodata = offGeoKey + 40;
  const dataOff = offNodata + (sentinel?.length > 4 ? Math.ceil(sentinel.length / 8) * 8 : 0);
  const total = dataOff + nTiles * tileBytes;
  const buf = new ArrayBuffer(total);
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);

  // TIFF header (little-endian)
  u8[0] = 0x49; u8[1] = 0x49;
  dv.setUint16(2, 42, true);
  dv.setUint32(4, ifdOff, true);

  let p = ifdOff;
  dv.setUint16(p, nTags, true); p += 2;
  const tag = (id, type, count, val) => {
    dv.setUint16(p, id, true);
    dv.setUint16(p + 2, type, true);
    dv.setUint32(p + 4, count, true);
    dv.setUint32(p + 8, val, true);
    p += 12;
  };
  tag(256, 4, 1, W);          // ImageWidth
  tag(257, 4, 1, H);          // ImageLength
  tag(258, 3, 1, 8 * bytesPerSample); // BitsPerSample
  tag(259, 3, 1, 1);          // Compression = None
  tag(262, 3, 1, 1);          // Photometric = MinIsBlack
  tag(277, 3, 1, 1);          // SamplesPerPixel = 1
  tag(284, 3, 1, 1);          // PlanarConfiguration = Chunky
  tag(322, 4, 1, TW);         // TileWidth
  tag(323, 4, 1, TH);         // TileLength
  tag(324, 4, nTiles, offTileOff); // TileOffsets
  tag(325, 4, nTiles, offTileCnt); // TileByteCounts
  tag(339, 3, 1, sampleFormat); // SampleFormat
  tag(33550, 12, 3, offScale);     // ModelPixelScaleTag
  tag(33922, 12, 6, offTie);       // ModelTiepointTag
  tag(34735, 3, 16, offGeoKey);    // GeoKeyDirectoryTag
  if (sentinel) {
    tag(42113, 2, sentinel.length, offNodata);
    u8.set(sentinel, sentinel.length <= 4 ? p - 4 : offNodata);
  }
  dv.setUint32(p, 0, true);   // next IFD = 0

  for (let ty = 0; ty < tilesY; ty++) {
    for (let tx = 0; tx < tilesX; tx++) {
      const idx = ty * tilesX + tx;
      const off = dataOff + idx * tileBytes;
      dv.setUint32(offTileOff + idx * 4, off, true);
      dv.setUint32(offTileCnt + idx * 4, tileBytes, true);
      for (let y = 0; y < TH; y++) {
        for (let x = 0; x < TW; x++) {
          const value = pixelFn(tx * TW + x, ty * TH + y);
          const at = off + (y * TW + x) * bytesPerSample;
          dv[writeSample](at, value, true);
        }
      }
    }
  }
  // Pixel scale: [1, 1, 0], Tiepoint: [0, 0, 0, 0, 128, 0] -> bounds [0, 0, 128, 128] in EPSG:3857
  dv.setFloat64(offScale, 1, true);
  dv.setFloat64(offScale + 8, 1, true);
  dv.setFloat64(offScale + 16, 0, true);
  dv.setFloat64(offTie + 24, 0, true);
  dv.setFloat64(offTie + 32, 128, true);
  // GeoKeyDirectory: EPSG:3857 (ProjectedCRSGeoKey 3072 = 3857, GTModelType 1024 = 1, GTRasterType 1025 = 1)
  const keys = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857];
  keys.forEach((v, i) => dv.setUint16(offGeoKey + i * 2, v, true));
  return u8;
}

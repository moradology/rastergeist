// Reflected IEEE polynomial. update accepts the finalized previous checksum.
const table = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let x = i;
  for (let j = 0; j < 8; j++) x = (x >>> 1) ^ ((x & 1) ? 0xedb88320 : 0);
  table[i] = x;
}

export function update(crc, bytes) {
  let x = ~crc;
  for (let i = 0; i < bytes.length; i++) x = table[(x ^ bytes[i]) & 255] ^ (x >>> 8);
  return ~x >>> 0;
}

export function crc32(bytes) {
  return update(0, bytes);
}

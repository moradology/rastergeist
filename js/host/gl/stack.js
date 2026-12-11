// WebGL2 has no binary64 arithmetic. Use integer significands with explicit round-to-nearest,
// ties-to-even for each operation in the CPU interpolation. Exponents in this calculation
// are well inside the binary64 normal range, even for binary32 subnormal inputs and q.
export const STACK_LIMIT = 16;

function network(first, count, stride, comparators) {
  const step = stride * 2;
  if (step < count) {
    network(first, count, step, comparators);
    network(first + stride, count, step, comparators);
    for (let i = first + stride; i + stride < first + count; i += step) comparators.push([i, i + stride]);
  } else comparators.push([first, first + stride]);
}

function sortNetwork(first, count, comparators) {
  if (count === 1) return;
  sortNetwork(first, count / 2, comparators);
  sortNetwork(first + count / 2, count / 2, comparators);
  network(first, count, 1, comparators);
}

const pairs = [];
sortNetwork(0, STACK_LIMIT, pairs);

// (floor(h), ceil(h), fraction significand, fraction exponent) indexed by valid count - 1.
// h is a binary32 q multiplied by a small integer, so at most 28 fraction bits are needed.
export function stackRanks(op, q) {
  const ranks = new Int32Array(4 * STACK_LIMIT);
  for (let n = 1; n <= STACK_LIMIT; n++) {
    const h = (n - 1) * (op === 6 ? 0.5 : Math.fround(q)), f = h - Math.floor(h);
    const exp = f === 0 ? 0 : Math.floor(Math.log2(f)) - 27;
    ranks.set([Math.floor(h), Math.ceil(h), f * 2 ** -exp, exp], 4 * (n - 1));
  }
  return ranks;
}

export const STACK_ARITHMETIC = `
uint ordKey(uint word) {
  uint b = word ^ 0x7f800000u;
  return (b >> 31) != 0u ? ~b : b ^ 0x80000000u;
}
uint keyBits(uint key) {
  return (key >> 31) != 0u ? key ^ 0x80000000u : ~key;
}

uvec2 plus64(uvec2 a, uvec2 b) {
  uint l = a.x + b.x;
  return uvec2(l, a.y + b.y + uint(l < a.x));
}
uvec2 minus64(uvec2 a, uvec2 b) {
  return uvec2(a.x - b.x, a.y - b.y - uint(a.x < b.x));
}
uvec2 left64(uvec2 a, int s) {
  if (s == 0) return a;
  if (s >= 32) return uvec2(0u, a.x << (s - 32));
  return uvec2(a.x << s, (a.y << s) | (a.x >> (32 - s)));
}
uvec2 right64(uvec2 a, int s) {
  if (s == 0) return a;
  if (s >= 64) return uvec2(0u);
  if (s >= 32) return uvec2(a.y >> (s - 32), 0u);
  return uvec2((a.x >> s) | (a.y << (32 - s)), a.y >> s);
}
uvec2 jam64(uvec2 a, int s) {
  uvec2 b = right64(a, s);
  if (s >= 64) return uvec2(uint(any(notEqual(a, uvec2(0u)))), 0u);
  b.x |= uint(any(notEqual(left64(b, s), a)));
  return b;
}
int msb32(uint n) {
  int i = 0;
  if (n >= 65536u) {
    n >>= 16;
    i += 16;
  }
  if (n >= 256u) {
    n >>= 8;
    i += 8;
  }
  if (n >= 16u) {
    n >>= 4;
    i += 4;
  }
  if (n >= 4u) {
    n >>= 2;
    i += 2;
  }
  return i + int(n >= 2u);
}
int msb64(uvec2 a) {
  return a.y == 0u ? msb32(a.x) : 32 + msb32(a.y);
}

// Value = (-1)^neg * sig * 2^(exp-52), with normalized 53-bit sig, or signed zero.
struct Binary64 {
  uvec2 sig;
  int exp;
  bool neg;
};
Binary64 from32(uint bits) {
  uint m = bits & 0x7fffffu;
  int e = int((bits >> 23) & 255u);
  if (e != 0) m |= 0x800000u;
  int i = msb32(m);
  return Binary64(left64(uvec2(m, 0u), 52 - i), max(1, e) - 150 + i, (bits >> 31) != 0u);
}
uvec2 round3(uvec2 m) {
  uint rem = m.x & 7u;
  uvec2 s = right64(m, 3);
  return plus64(s, uvec2(uint(rem > 4u || (rem == 4u && (s.x & 1u) != 0u)), 0u));
}
Binary64 rounded(uvec2 m, int exp, bool neg) {
  uvec2 s = round3(m);
  if (s.y >= 0x200000u) {
    s = right64(s, 1);
    ++exp;
  }
  return Binary64(s, exp, neg);
}
Binary64 add64(Binary64 a, Binary64 b) {
  if (a.sig == uvec2(0u)) {
    if (b.sig == uvec2(0u)) b.neg = a.neg && b.neg;
    return b;
  }
  if (b.sig == uvec2(0u)) return a;
  if (a.exp < b.exp ||
      (a.exp == b.exp && (a.sig.y < b.sig.y || (a.sig.y == b.sig.y && a.sig.x < b.sig.x)))) {
    Binary64 tmp = a;
    a = b;
    b = tmp;
  }
  uvec2 x = left64(a.sig, 3), y = jam64(left64(b.sig, 3), a.exp - b.exp);
  uvec2 m = a.neg == b.neg ? plus64(x, y) : minus64(x, y);
  if (m == uvec2(0u)) return Binary64(m, 0, false);
  int adjust = msb64(m) - 55;
  if (adjust > 0) m = jam64(m, adjust);
  if (adjust < 0) m = left64(m, -adjust);
  return rounded(m, a.exp + adjust, a.neg);
}
// Multiply by an exactly represented nonnegative 28-bit significand using base 2^14.
// Every intermediate digit fits one uint, and all discarded low bits feed the sticky bit.
Binary64 weight64(Binary64 a, uint weight, int exp) {
  if (weight == 0u || a.sig == uvec2(0u)) return Binary64(uvec2(0u), 0, a.neg);
  uint low = weight & 16383u, high = weight >> 14, carry = 0u, prev = 0u;
  uint digit[6];
  int top = 0;
  for (int i = 0; i < 6; i++) {
    uint current = i < 4 ? right64(a.sig, 14 * i).x & 16383u : 0u;
    uint sum = carry + current * low + prev * high;
    digit[i] = sum & 16383u;
    carry = sum >> 14;
    prev = current;
    if (digit[i] != 0u) top = i * 14 + msb32(digit[i]);
  }
  int shift = top - 55;
  uvec2 m = uvec2(0u);
  for (int i = 0; i < 6; i++) {
    int s = 14 * i - shift;
    uvec2 d = uvec2(digit[i], 0u);
    if (s < 0)
      m |= jam64(d, -s);
    else if (s < 64)
      m |= left64(d, s);
  }
  return rounded(m, a.exp + exp + top - 52, a.neg);
}
uint to32(Binary64 a) {
  uint sign = a.neg ? 0x80000000u : 0u;
  if (a.sig == uvec2(0u)) return sign;
  int e = max(a.exp, -126);
  uint m = round3(jam64(a.sig, 26 + e - a.exp)).x;
  if (m >= 0x1000000u) {
    m >>= 1;
    ++e;
  }
  return sign | (m < 0x800000u ? m : (uint(e + 127) << 23) | (m & 0x7fffffu));
}
uint interpolateWord(uint lo, uint hi, ivec4 rank, int op) {
  Binary64 a = from32(keyBits(lo)), b = from32(keyBits(hi));
  Binary64 result;
  if (op == 6) {
    if (rank.x == rank.y) return keyBits(lo) ^ 0x7f800000u;
    result = add64(a, b);
    --result.exp;
  } else {
    Binary64 negA = a;
    negA.neg = !a.neg;
    result = add64(a, weight64(add64(b, negA), uint(rank.z), rank.w));
  }
  return to32(result) ^ 0x7f800000u;
}
uint stackWord(in uint words[16], int size, int op, ivec4 ranks[16]) {
  int n = 0;
  uint best = op == 1 ? 0xffffffffu : 0u;
  uint keys[16];
  for (int i = 0; i < 16; i++) {
    uint word = words[i];
    bool valid = i < size && word != 0u;
    keys[i] = valid ? ordKey(word) : 0xffffffffu;
    if (valid) {
      ++n;
      if (op == 1)
        best = min(best, keys[i]);
      else if (op == 2)
        best = max(best, keys[i]);
    }
  }
  if (n == 0) return 0u;
  if (op == 1 || op == 2) return keyBits(best) ^ 0x7f800000u;
  if (op == 4) return floatBitsToUint(float(n)) ^ 0x7f800000u;
  uint tmp;
  ${pairs.map(([a,b])=>`tmp=keys[${a}]; keys[${a}]=min(tmp,keys[${b}]); keys[${b}]=max(tmp,keys[${b}]);`).join("\n")}
  ivec4 rank = ranks[n - 1];
  return interpolateWord(keys[rank.x], keys[rank.y], rank, op);
}`;

// Resolve the same source texel in each scene's ledger-assigned page-table window.
export const STACK_TEXEL_STATE = STACK_ARITHMETIC + `
uniform ivec4 u_stack_window[16], u_stack_rank[16];
uniform int u_stack_size, u_stack_op;
int texelState(int l, ivec2 t, out uint word) {
  word = 0u;
  if (!insideLevel(l, t)) return NODATA;
  ivec2 page = t >> u_pool_geometry.x, local = t & pageMask();
  int side = 1 << u_pool_geometry.z;
  uint words[16];
  for (int i = 0; i < 16; i++) {
    words[i] = 0u;
    if (i >= u_stack_size) continue;
    ivec4 w = u_stack_window[i];
    ivec2 rel = page - w.zw;
    if (w.x < 0 || any(lessThan(rel, ivec2(0))) || any(greaterThanEqual(rel, ivec2(side))))
      return ABSENT;
    uint e = texelFetch(u_pt, w.xy + (page & (side - 1)), 0).r;
    ivec3 at;
    if (!rowReady(e, local.y) || !poolTexel(e, local, at)) return ABSENT;
    words[i] = texelFetch(u_pool, at, 0).r;
  }
  word = stackWord(words, u_stack_size, u_stack_op, u_stack_rank);
  return word == 0u ? NODATA : PRESENT;
}
`;

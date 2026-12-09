/*
 * Reference Blosc1 vector generator for rg-codec-blosc.
 *
 * NOT part of the cargo build. It links the real C-Blosc 1.21.6 encoder (with
 * LZ4/LZ4HC, zlib and Zstd) and writes:
 *
 *   tests/data/vectors.bin   byte-level conformance vectors (raw + compressed)
 *   benches/data/<name>.blosc  microscopy benchmark chunks (+ manifest.tsv with
 *                              FNV-1a-64 of the raw payload for bit-exact checks)
 *
 * and prints single-threaded C-Blosc decode throughput for the bench chunks.
 * Rebuild with tools/gen_vectors.sh.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "blosc.h"

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t next_u64(void) { /* xorshift64* */
  rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
  return rng * 0x2545F4914F6CDD1Dull;
}
static double uniform(void) { return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
static double gauss(void) {
  double u = uniform(), v = uniform();
  if (u < 1e-300) u = 1e-300;
  return sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v);
}

static uint64_t fnv1a(const uint8_t *p, size_t n) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 0x100000001b3ull; }
  return h;
}

static void put_u32(FILE *f, uint32_t v) {
  uint8_t b[4] = {v, v >> 8, v >> 16, v >> 24};
  fwrite(b, 1, 4, f);
}

/* ---- datasets ---------------------------------------------------------- */
typedef struct { const char *name; uint8_t *buf; size_t len; } dataset;

static dataset make_signal(const char *name, size_t len) {
  dataset d = {name, malloc(len ? len : 1), len};
  /* 16-bit-ish smooth signal + noise: compressible but not trivially. */
  for (size_t i = 0; i < len; i++) {
    /* Alternating 512-byte stretches: smooth staircase / noisy sine, so every
       codec compresses with and without shuffling (no silent MEMCPYED fallback). */
    double s = ((i / 512) & 1) ? 900.0 + 400.0 * sin((double)(i / 2) * 0.01) + 6.0 * gauss()
                               : 1000.0 + 37.0 * (double)((i / 2) / 48 % 7);
    uint16_t v = (uint16_t)(s < 0 ? 0 : s);
    d.buf[i] = (i & 1) ? (uint8_t)(v >> 8) : (uint8_t)v;
  }
  return d;
}
static dataset make_random(const char *name, size_t len) {
  dataset d = {name, malloc(len ? len : 1), len};
  for (size_t i = 0; i < len; i++) d.buf[i] = (uint8_t)(next_u64() >> 56);
  return d;
}
static dataset make_zero(const char *name, size_t len) {
  dataset d = {name, calloc(len ? len : 1, 1), len};
  return d;
}

/* Fluorescence microscopy frame: dark offset + read noise + Gaussian cells with shot noise. */
static uint16_t *microscopy(int w, int h, uint64_t seed) {
  rng = seed;
  uint16_t *img = malloc((size_t)w * h * 2);
  int ncells = (w * h) / 6000 + 4;
  double *cx = malloc(sizeof(double) * ncells), *cy = malloc(sizeof(double) * ncells);
  double *cs = malloc(sizeof(double) * ncells), *ca = malloc(sizeof(double) * ncells);
  for (int c = 0; c < ncells; c++) {
    cx[c] = uniform() * w; cy[c] = uniform() * h;
    cs[c] = 4.0 + uniform() * 10.0; ca[c] = 300.0 + uniform() * 2500.0;
  }
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      double sig = 0;
      for (int c = 0; c < ncells; c++) {
        double dx = x - cx[c], dy = y - cy[c], r2 = dx * dx + dy * dy, s2 = cs[c] * cs[c];
        if (r2 < 16 * s2) sig += ca[c] * exp(-r2 / (2 * s2));
      }
      double v = 100.0 + sig + sqrt(sig + 1.0) * gauss() + 2.5 * gauss();
      if (v < 0) v = 0;
      if (v > 4095) v = 4095; /* 12-bit sensor */
      img[(size_t)y * w + x] = (uint16_t)v;
    }
  }
  free(cx); free(cy); free(cs); free(ca);
  return img;
}

/* ---- vectors ----------------------------------------------------------- */
#define MAXCASES 1024
typedef struct { char name[96]; uint32_t ds; uint8_t *comp; int clen; } vcase;
static vcase cases[MAXCASES];
static int ncases = 0;

static void add_case(const dataset *dss, uint32_t ds, const char *comp, int clevel, int shuffle,
                     int typesize, int blocksize, int split, int nthreads) {
  const dataset *d = &dss[ds];
  size_t cap = d->len + BLOSC_MAX_OVERHEAD;
  uint8_t *out = malloc(cap);
  blosc_set_compressor(comp);
  blosc_set_blocksize(blocksize);
  blosc_set_splitmode(split);
  blosc_set_nthreads(nthreads);
  int n = blosc_compress(clevel, shuffle, typesize, d->len, d->buf, out, cap);
  if (n <= 0) { fprintf(stderr, "compress failed %s\n", comp); exit(1); }
  /* Round-trip through the reference decoder too. */
  uint8_t *back = malloc(d->len + 1);
  int m = blosc_decompress(out, back, d->len);
  if (m != (int)d->len || memcmp(back, d->buf, d->len)) { fprintf(stderr, "C roundtrip failed\n"); exit(1); }
  free(back);
  vcase *c = &cases[ncases++];
  snprintf(c->name, sizeof c->name, "%s/%s/c%d/s%d/t%d/b%d/%s/th%d", d->name, comp, clevel, shuffle,
           typesize, blocksize, split == BLOSC_ALWAYS_SPLIT ? "split" : split == BLOSC_NEVER_SPLIT ? "nosplit" : "fwd", nthreads);
  c->ds = ds; c->comp = out; c->clen = n;
}

static double now(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
  const char *root = argc > 1 ? argv[1] : ".";
  char path[1024];
  blosc_init();

  dataset dss[] = {
    make_signal("signal4501", 4501), make_signal("signal4096", 4096), make_signal("signal12000", 12000),
    make_random("random3001", 3001), make_zero("zero10000", 10000), make_signal("tiny7", 7),
    make_signal("empty", 0), make_signal("signal24000", 24000), make_signal("signal140001", 140001),
  };
  const char *codecs[] = {"blosclz", "lz4", "lz4hc", "zlib", "zstd"};
  int typesizes[] = {1, 2, 3, 4, 8};
  int splits[] = {BLOSC_ALWAYS_SPLIT, BLOSC_NEVER_SPLIT};

  /* Full matrix with forced 2 KiB blocks: 2 full blocks + leftover block whose
     element count is not a multiple of 8 (bitshuffle memcpy tail) and whose
     byte count is not a multiple of typesize (unshuffle leftover bytes). */
  for (int c = 0; c < 5; c++)
    for (int s = 0; s < 3; s++)
      for (int t = 0; t < 5; t++)
        for (int p = 0; p < 2; p++)
          add_case(dss, 0, codecs[c], 5, s, typesizes[t], 2048, splits[p], 1);
  /* Exact multiple sizes, default blocksize, forward-compat split. */
  for (int c = 0; c < 5; c++)
    for (int s = 0; s < 3; s++) {
      add_case(dss, 1, codecs[c], 9, s, 2, 0, BLOSC_FORWARD_COMPAT_SPLIT, 1);
      add_case(dss, 2, codecs[c], 5, s, 2, 0, BLOSC_FORWARD_COMPAT_SPLIT, 1);
      add_case(dss, 2, codecs[c], 1, s, 16, 4096, BLOSC_ALWAYS_SPLIT, 1);
      add_case(dss, 4, codecs[c], 5, s, 4, 0, BLOSC_FORWARD_COMPAT_SPLIT, 1);
      add_case(dss, 2, codecs[c], 5, s, 255, 0, BLOSC_FORWARD_COMPAT_SPLIT, 1);
      add_case(dss, 2, codecs[c], 5, s, 7, 1000, BLOSC_FORWARD_COMPAT_SPLIT, 1);
      /* Multi-threaded compression writes blocks out of order (non-monotonic bstarts). */
      add_case(dss, 7, codecs[c], 5, s, 2, 4096, BLOSC_NEVER_SPLIT, 4);
      /* Split blocks are enlarged to >= 64 KiB: 140001 bytes -> 2 split blocks + 1 leftover. */
      add_case(dss, 8, codecs[c], 5, s, 2, 0, BLOSC_ALWAYS_SPLIT, 1);
    }
  /* Incompressible -> MEMCPYED; clevel 0 -> MEMCPYED; tiny/empty edge cases. */
  for (int s = 0; s < 3; s++) {
    add_case(dss, 3, "lz4", 5, s, 1, 0, BLOSC_FORWARD_COMPAT_SPLIT, 1);
    add_case(dss, 0, "zstd", 0, s, 2, 0, BLOSC_FORWARD_COMPAT_SPLIT, 1);
    add_case(dss, 5, "blosclz", 5, s, 4, 0, BLOSC_FORWARD_COMPAT_SPLIT, 1);
    add_case(dss, 5, "lz4", 5, s, 8, 0, BLOSC_FORWARD_COMPAT_SPLIT, 1);
    add_case(dss, 6, "lz4", 5, s, 2, 0, BLOSC_FORWARD_COMPAT_SPLIT, 1);
  }

  snprintf(path, sizeof path, "%s/tests/data/vectors.bin", root);
  FILE *f = fopen(path, "wb");
  if (!f) { perror(path); return 1; }
  fwrite("RGBLOSC1", 1, 8, f);
  int nds = sizeof dss / sizeof dss[0];
  put_u32(f, nds);
  for (int i = 0; i < nds; i++) { put_u32(f, dss[i].len); fwrite(dss[i].buf, 1, dss[i].len, f); }
  put_u32(f, ncases);
  for (int i = 0; i < ncases; i++) {
    uint8_t nl = (uint8_t)strlen(cases[i].name);
    fwrite(&nl, 1, 1, f); fwrite(cases[i].name, 1, nl, f);
    put_u32(f, cases[i].ds); put_u32(f, cases[i].clen); fwrite(cases[i].comp, 1, cases[i].clen, f);
  }
  fclose(f);
  printf("wrote %d vectors\n", ncases);

  /* ---- benchmark chunks ---- */
  struct { const char *name, *comp; int shuffle, clevel; } cfgs[] = {
    {"lz4_shuffle", "lz4", BLOSC_SHUFFLE, 5}, {"lz4_bitshuffle", "lz4", BLOSC_BITSHUFFLE, 5},
    {"zstd_shuffle", "zstd", BLOSC_SHUFFLE, 5}, {"zlib_noshuffle", "zlib", BLOSC_NOSHUFFLE, 5},
    {"memcpy", "lz4", BLOSC_NOSHUFFLE, 0},
  };
  int dims[] = {256, 512};
  snprintf(path, sizeof path, "%s/benches/data/manifest.tsv", root);
  FILE *man = fopen(path, "w");
  if (!man) { perror(path); return 1; }
  fprintf(man, "file\tnbytes\tcbytes\tfnv1a64\n");
  printf("\nC-Blosc 1.21.6 reference decode (1 thread, -O2, best of 7 x 200 iters)\n");
  for (int di = 0; di < 2; di++) {
    int w = dims[di];
    uint16_t *img = microscopy(w, w, 0xC0FFEE + w);
    size_t n = (size_t)w * w * 2;
    for (int k = 0; k < 5; k++) {
      uint8_t *out = malloc(n + BLOSC_MAX_OVERHEAD), *back = malloc(n);
      blosc_set_compressor(cfgs[k].comp); blosc_set_blocksize(0);
      blosc_set_splitmode(BLOSC_FORWARD_COMPAT_SPLIT); blosc_set_nthreads(1);
      int cb = blosc_compress(cfgs[k].clevel, cfgs[k].shuffle, 2, n, img, out, n + BLOSC_MAX_OVERHEAD);
      double best = 1e9;
      for (int r = 0; r < 7; r++) {
        double t0 = now();
        for (int it = 0; it < 200; it++) blosc_decompress(out, back, n);
        double dt = (now() - t0) / 200;
        if (dt < best) best = dt;
      }
      if (memcmp(back, img, n)) { fprintf(stderr, "bench roundtrip\n"); return 1; }
      char fname[64];
      snprintf(fname, sizeof fname, "%s_%dx%d.blosc", cfgs[k].name, w, w);
      snprintf(path, sizeof path, "%s/benches/data/%s", root, fname);
      FILE *bf = fopen(path, "wb"); fwrite(out, 1, cb, bf); fclose(bf);
      fprintf(man, "%s\t%zu\t%d\t%016llx\n", fname, n, cb, (unsigned long long)fnv1a((uint8_t *)img, n));
      printf("  %-28s ratio %5.2fx  %8.1f MB/s\n", fname, (double)n / cb, n / best / 1e6);
      free(out); free(back);
    }
    free(img);
  }
  fclose(man);
  blosc_destroy();
  return 0;
}

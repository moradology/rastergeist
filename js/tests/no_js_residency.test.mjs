// Invariant: Rust's residency ledger is the single source of truth for native tile residency, so
// no JS-side tile eviction, budgeting, resident-set reporting or relay mirroring may come back to
// js/host/ and js/maplibre/. A grep over the shipped (non-test) sources, comments excluded.
// Run: node --test js/tests/no_js_residency.test.mjs
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import test from "node:test";

// Recursive: the renderer's submodules (js/host/gl/*) are scanned too.
const dirs = ["../host", "../maplibre"].map((d) => new URL(d + "/", import.meta.url));
const files = dirs.flatMap((root) => readdirSync(root, { recursive: true })
  .filter((path) => /\.(js|mjs|ts)$/.test(path) && !/\.test\.mjs$/.test(path))
  .map((path) => {
    const url = new URL(path, root), file = path.split("/").at(-1);
    return { name: root.pathname.split("/").at(-2) + "/" + path, dir: new URL("./", url), file };
  }));

const stripComments = (text) => text
  .replace(/\/\*[\s\S]*?\*\//g, (m) => m.replace(/[^\n]/g, " "))
  .replace(/(^|[^:"'`\\])\/\/[^\n]*/g, "$1");

const FORBIDDEN = [
  [/NativeBudgetError/, "the budget-retry error class"],
  [/\*\s*1\.5\b|\b1\.5\s*\*/, "the 1.5x planning-budget fudge factor"],
  [/\bplanBudget\b/, "the budget retry's planning-budget override"],
  [/RelayRenderer|relayRendererClass|headlessGL/, "the headless relay mirror"],
  [/MirrorDriftError|\bfingerprint\b|\bcheck\(\)/, "the mirror fingerprint drift check"],
  [/\.have\(\)|\bhave:\s/, "the host-reported resident-tile list"],
  [/\bfitFramebuffer\b/, "the v2 framebuffer-shrink eviction callback"],
  [/\bsetManifestVersion\b/, "the Manifest version switch"],
  [/\$\{replay\}|\breplay\+\+|\blet replay\b/, "the replay counter hacked into the expression key"],
  [/\.trim\(\s*(?:curBounds|bounds)\b|\btrim\(bounds\)/, "JS-side offscreen-tile trimming"],
  [/\bevictions\b|\boffscreen\.push|\bfits\(\)/, "JS-side budget eviction search"],
  [/_driftStreak/, "the drift streak counter"],
];

test("js/host and js/maplibre are non-empty (the scan reads real files)", () => {
  assert.ok(files.length >= 8, files.map((f) => f.name).join());
  assert.ok(files.some((f) => f.file === "gl_native.js") && files.some((f) => f.file === "worker.js"));
  assert.ok(files.some((f) => f.file === "internals.js") && files.some((f) => f.file === "rastergeist-layer.js"));
  for (const sub of ["programs.js", "pan_cache.js", "coverage.js", "manifest_codec.js", "scene_geometry.js",
    "page_pool.js", "paged_view.js"]) {
    assert.ok(files.some((f) => f.name === "host/gl/" + sub), "scans host/gl/" + sub);
  }
});

// The GPU page pool (Manifest v4) is executed, never decided, in JS: Rust's ledger sizes the pool,
// hands out every slot, places every window and names every page that leaves. The executor may
// therefore hold no allocator, no recency order, no budget and no search of its own.
const PAGE_POOL_FILES = ["host/gl/page_pool.js", "host/gl/paged_view.js"];
const PAGE_POOL_FORBIDDEN = [
  [/\bfree(?:List|Slots?)\b|\b(?:alloc|next|find|pick|take)Slot\b|\.pop\(\)|\.shift\(\)/, "slot allocator"],
  [/\blru\b|\blastUse\b|\buseSerial\b|\btick\b|\bage\b|\.sort\(/i, "recency order or other ranking of pages"],
  [/\bbyteCap\b|\bgpuBudgetBytes\b|\bgpuBytes\b|\bbudget\b|\bcapacity\b/i, "byte budget"],
  [/\bMath\.random\b|\bevictOldest\b|\bwanted\b|\bkeep\b/, "choice of which pages to keep"],
  [/\bpostMessage\b|\bresident(?:Pages|Set|List)\b/, "report of what the pool holds"],
];
for (const [pattern, what] of PAGE_POOL_FORBIDDEN) {
  test(`the page pool executor has no ${what}`, () => {
    const hits = [];
    for (const { name, dir, file } of files.filter((f) => PAGE_POOL_FILES.includes(f.name))) {
      const code = stripComments(readFileSync(new URL(file, dir), "utf8"));
      code.split("\n").forEach((line, i) => { if (pattern.test(line)) hits.push(`${name}:${i + 1}: ${line.trim()}`); });
    }
    assert.deepEqual(hits, []);
  });
}

test("every slot, window and pool size the page pool uses comes from a Manifest v4 command", () => {
  const pool = stripComments(readFileSync(new URL("../host/gl/page_pool.js", import.meta.url), "utf8"));
  // Slots enter only through MAP (`this.slots[slot] = page`) and leave through EVICT or a layer command.
  assert.equal(pool.match(/this\.slots\[\w+\] = (?!null)/g)?.length, 1, "one place stores a page in a slot: MAP");
  assert.match(pool, /map\(a, b, c, d & 0xffff, d >>> 16\)/, "MAP's slot is the command's");
  assert.match(pool, /this\.windows\[win\] = \{ group: b, ifd: a >>> 16, ox: c \| 0, oy: d \| 0 \}/, "WIN's origin is the command's");
  // The only texStorage3D takes its size from the POOL command's geometry.
  assert.equal(pool.match(/texStorage3D\(/g)?.length, 1);
  assert.match(pool, /const format = geometry\.format \?\? \(geometry\.rgba \? "RGBA8" : "R32UI"\)/);
  assert.match(pool, /gl\.texStorage3D\(gl\.TEXTURE_2D_ARRAY, 1, gl\[format\], side, side, geometry\.layers\)/);
  // ...and it runs inside the allocation boundary that rejects every GL error and a lost context.
  assert.match(pool, /checkedAllocation\(gl, \{ operation: "texStorage3D"/);
});

for (const [pattern, what] of FORBIDDEN) {
  test(`no ${what} in js/host or js/maplibre`, () => {
    const hits = [];
    for (const { name, dir, file } of files) {
      const code = stripComments(readFileSync(new URL(file, dir), "utf8"));
      code.split("\n").forEach((line, i) => { if (pattern.test(line)) hits.push(`${name}:${i + 1}: ${line.trim()}`); });
    }
    assert.deepEqual(hits, []);
  });
}

test("native submits carry no resident-tile list", () => {
  const abi = stripComments(readFileSync(new URL("../host/abi.js", import.meta.url), "utf8"));
  assert.ok(!/a\.have\b/.test(abi));
  assert.ok(!/\bkeys\(/.test(abi));
});

test("native rendering accepts only page commands and has no per-tile coverage protocol", () => {
  const forbidden = /\b(?:FallbackCoverage|readV3|V3_ALLOC|u_band|dropMosaicTiles|mosaicDrawFlags)\b/;
  for (const { name, file, dir } of files) {
    assert.doesNotMatch(stripComments(readFileSync(new URL(file, dir), "utf8")), forbidden, name);
  }
});


test("Rust and the native hosts share only the v4 residency protocol", () => {
  const root = new URL("../../", import.meta.url);
  assert.equal(existsSync(new URL("crates/rg-exec/src/manifest_v3.rs", root)), false);
  const retired = /\b(?:DropMosaicTiles|MosaicDrawFlags|FallbackCoverage|u_band|underlayIfd|drawPassTiles|pack_scenes|MOSAIC_VERSION|FineWithUnderlay|PairedOutcome|EMPTY_LEVEL_CELLS|consumer_strip|gutter_band|owner_band|resident_gutters)\b/;
  for (const file of ["rg-mesh/src/lib.rs", "rg-mesh/src/cover.rs", "rg-mesh/src/mesh.rs",
    "rg-mosaic/src/mosaic.rs", "rg-mosaic/src/mosaic/overlap.rs", "rg-session/src/cmd.rs",
    "rg-exec/src/residency.rs", "rg-exec/src/planning.rs"]) {
    assert.doesNotMatch(stripComments(readFileSync(new URL("crates/" + file, root), "utf8")), retired, file);
  }
  for (const { name, file, dir } of files) {
    assert.doesNotMatch(stripComments(readFileSync(new URL(file, dir), "utf8")), retired, name);
  }
});

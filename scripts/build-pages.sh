#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
WASM_DIR=target/wasm32-unknown-unknown/release
# Shipped profiles come from scripts/wasm-profiles.json and are built with exactly their
# features. Clients select one with init({ features }); an ambient RG_WASM_FEATURES would
# silently ship a binary that no longer matches its profile's verified capability masks.
if [[ -n "${RG_WASM_FEATURES:-}" ]]; then
  echo "error: RG_WASM_FEATURES='$RG_WASM_FEATURES' cannot change a shipped profile." >&2
  echo "  Select features at runtime with init(canvas, { features: [...] }), or add a profile" >&2
  echo "  to scripts/wasm-profiles.json and js/host/wasm_profiles.js." >&2
  exit 1
fi
# The runtime lookup must mirror the table (basenames, features, masks, order) and Cargo's
# opt-in features must all be mapped.
node --input-type=module -e '
  import { readFileSync } from "node:fs";
  import { WASM_FEATURES, WASM_PROFILES } from "./js/host/wasm_profiles.js";
  const t = JSON.parse(readFileSync("scripts/wasm-profiles.json", "utf8"));
  const want = JSON.stringify(Object.entries(t.profiles).map(([name, p]) => [name, p.basename, p.features, p.masks]));
  const have = JSON.stringify(WASM_PROFILES.map((p) => [p.name, p.basename, p.features, p.masks]));
  if (want !== have) throw new Error(`js/host/wasm_profiles.js disagrees with scripts/wasm-profiles.json:\n${have}\n${want}`);
  if (JSON.stringify(Object.keys(t.features)) !== JSON.stringify(WASM_FEATURES)) throw new Error("WASM_FEATURES != wasm-profiles.json features");
  const cargo = readFileSync("crates/rg-wasm/Cargo.toml", "utf8").split(/^\[features\]$/m)[1].split(/^\[/m)[0];
  for (const [, f] of cargo.matchAll(/^([a-z0-9-]+)\s*=/gm)) if (f !== "default" && !(f in t.features)) throw new Error(`rg-wasm feature ${f} is not mapped in scripts/wasm-profiles.json`);'
PROFILES=()
while IFS=$'\t' read -r base features; do
  ./scripts/build-wasm.sh "$WASM_DIR/$base" "$features"
  PROFILES+=("$WASM_DIR/$base")
done < <(node -e '
  const t = JSON.parse(require("fs").readFileSync("scripts/wasm-profiles.json", "utf8"));
  for (const p of Object.values(t.profiles)) if (p.shipping) console.log(p.basename + "\t" + p.features.join(","));')

rm -rf dist
mkdir -p dist/host/gl dist/geo dist/stac dist/maplibre dist/wasm dist/fixtures

cp js/stac/admission.js dist/stac/
cp js/demo/map.html dist/index.html
cp js/demo/map.html dist/map.html
cp js/demo/analysis.html dist/analysis.html
cp js/demo/index.html dist/stream.html
cp js/demo/stac-mosaic.html dist/stac-mosaic.html
cp js/demo/maplibre.html dist/maplibre.html
cp js/maplibre/rastergeist-layer.js js/maplibre/rastergeist-layer.d.ts js/maplibre/internals.js js/maplibre/internals.d.ts dist/maplibre/
cp js/host/{worker,decode_worker,decode_pool,jpeg_native}.js dist/host/
cp js/rastergeist.js js/rastergeist.d.ts dist/
cp js/geo/mercator.js js/geo/mercator.d.ts dist/geo/
cp js/host/prefetch.js js/host/wheel.js js/host/expr.js js/host/expr.d.ts js/host/gl_native.js js/host/fetch_timing.js js/host/byte_cache.js js/host/byte_cache_idb.js js/host/byte_cache_opfs.js js/host/byte_cache_crc32.js js/host/redact.js js/host/request_context.js js/host/request_broker.js js/host/wasm_startup.js js/host/wasm_profiles.js js/host/scheduler.js js/host/relay.js js/host/quality.js js/host/frame_clock.js js/host/patches.js js/host/submission.js js/host/abi.js dist/host/
cp js/host/gl/overview.js js/host/gl/viewport_stats.js js/host/gl/stack.js js/host/gl/programs.js js/host/gl/raw_pass.js js/host/gl/shader_cache.js js/host/gl/expr_glsl.js js/host/gl/pan_cache.js js/host/gl/coverage.js js/host/gl/manifest_codec.js js/host/gl/scene_geometry.js js/host/gl/page_pool.js js/host/gl/paged_view.js js/host/gl/pixel_view.js js/host/gl/pass_context.js js/host/gl/gl_scope.js dist/host/gl/
cp js/stac/geoparquet.js js/stac/geoparquet.d.ts js/stac/header-pack.js js/stac/header-pack.d.ts js/stac/mosaic.js js/stac/mosaic.d.ts js/stac/mosaic_limits.js js/stac/mosaic_limits.d.ts js/stac/viewport-controller.js js/stac/viewport-controller.d.ts dist/stac/
cp js/demo/fixtures/svalbard_deflate_3413.tif js/demo/fixtures/landcover_nlcd_5070.tif js/demo/fixtures/seam_3857.tif dist/fixtures/
cp "${PROFILES[@]}" dist/wasm/
cp LICENSE dist/LICENSE
cp THIRD_PARTY_NOTICES.md dist/THIRD_PARTY_NOTICES.md

VER=$(git rev-parse --short HEAD 2>/dev/null || date +%s)
python3 - "$VER" <<'PY'
import sys
from pathlib import Path
v = sys.argv[1]
for p in [Path("dist/analysis.html"), Path("dist/index.html"), Path("dist/map.html"), Path("dist/stream.html"), Path("dist/stac-mosaic.html"), Path("dist/maplibre.html")]:
    s = p.read_text()
    s = s.replace('const buildSha = "local"', f'const buildSha = "{v}"')
    for a in ["./stac/admission.js", "./host/worker.js", "./host/expr.js", "./host/wheel.js", "./rastergeist.js", "./stac/mosaic.js",
              "./stac/viewport-controller.js", "./maplibre/rastergeist-layer.js"]:
        s = s.replace(f'"{a}"', f'"{a}?v={v}"')
    p.write_text(s)
r = Path("dist/rastergeist.js")
rs = r.read_text()
for a in ["./host/worker.js", "./host/expr.js", "./host/wheel.js", "./host/prefetch.js", "./host/decode_pool.js", "./host/wasm_startup.js", "./host/wasm_profiles.js", "./geo/mercator.js",
          "./host/request_context.js", "./host/redact.js"]:
    assert f'"{a}"' in rs, a
    rs = rs.replace(f'"{a}"', f'"{a}?v={v}"')
r.write_text(rs)
assert f'"./rastergeist.js?v={v}"' in Path("dist/index.html").read_text()
sm = Path("dist/stac-mosaic.html").read_text()
assert f'"./rastergeist.js?v={v}"' in sm and f'"./stac/mosaic.js?v={v}"' in sm, "stac-mosaic imports"
assert f'"./stac/viewport-controller.js?v={v}"' in sm, "stac-mosaic controller import"
assert "new Worker(" not in sm, "stac-mosaic must drive the worker through rastergeist.js"
assert "cancel({ clear: true })" in sm and "style.visibility" not in sm, "stac-mosaic clears frames via the worker"
w = Path("dist/host/worker.js")
ws = w.read_text()
for module in ["gl_native.js", "gl/pixel_view.js", "gl/viewport_stats.js", "gl/coverage.js", "fetch_timing.js", "byte_cache.js", "request_context.js", "request_broker.js", "redact.js", "scheduler.js", "prefetch.js", "relay.js",
               "quality.js", "frame_clock.js", "patches.js", "submission.js", "abi.js", "wasm_profiles.js", "wasm_startup.js", "decode_pool.js", "decode_worker.js", "jpeg_native.js"]:
    assert f'"./{module}"' in ws, module
    ws = ws.replace(f'"./{module}"', f'"./{module}?v={v}"')
for asset in ["../wasm/rg_wasm.wasm", "../wasm/rg_analysis.wasm", "../wasm/rg_full.wasm"]:
    assert f'new URL("{asset}", import.meta.url)' in ws, asset
    ws = ws.replace(f'"{asset}"', f'"{asset}?v={v}"')
w.write_text(ws)
# Nested modules: every relative import of the shared Mercator math and the host/gl
# submodules is cache-busted, and must exist (a renamed import fails the build here).
for path, modules in [
    (Path("dist/host/abi.js"), ["../geo/mercator.js"]),
    (Path("dist/host/gl_native.js"), ["./gl/overview.js", "../geo/mercator.js", "./gl/programs.js", "./gl/manifest_codec.js",
                                      "./gl/coverage.js", "./gl/pan_cache.js", "./gl/scene_geometry.js",
                                      "./gl/paged_view.js", "./gl/page_pool.js", "./gl/pass_context.js", "./gl/gl_scope.js"]),
    (Path("dist/host/decode_pool.js"), ["./decode_worker.js"]),
    (Path("dist/host/decode_worker.js"), ["./jpeg_native.js", "./scheduler.js", "./fetch_timing.js", "./byte_cache.js", "./redact.js",
                                          "./request_broker.js"]),
    (Path("dist/host/byte_cache.js"), ["./prefetch.js", "./byte_cache_crc32.js", "./byte_cache_opfs.js", "./byte_cache_idb.js", "./redact.js"]),
    (Path("dist/host/request_context.js"), ["./redact.js", "./fetch_timing.js"]),
    (Path("dist/host/request_broker.js"), ["./request_context.js", "./fetch_timing.js"]),
    (Path("dist/host/fetch_timing.js"), ["./redact.js"]),
    (Path("dist/host/relay.js"), ["./gl_native.js", "./gl/manifest_codec.js"]),
    (Path("dist/host/gl/scene_geometry.js"), ["./programs.js", "./manifest_codec.js"]),
    (Path("dist/host/gl/raw_pass.js"), ["./programs.js", "./expr_glsl.js", "./shader_cache.js"]),
    (Path("dist/host/gl/programs.js"), ["./expr_glsl.js","./stack.js"]),
    (Path("dist/host/gl/overview.js"), ["../../stac/admission.js", "../quality.js", "./coverage.js", "./programs.js", "./viewport_stats.js", "./gl_scope.js"]),
    (Path("dist/host/gl/viewport_stats.js"), ["./gl_scope.js"]),
    (Path("dist/host/gl/page_pool.js"), ["./programs.js", "./manifest_codec.js", "./gl_scope.js"]),
    (Path("dist/host/gl/paged_view.js"), ["../../geo/mercator.js", "./programs.js", "./manifest_codec.js",
                                          "./page_pool.js", "./scene_geometry.js", "./coverage.js", "./raw_pass.js","./stack.js"]),
    (Path("dist/host/gl/pan_cache.js"), ["../../geo/mercator.js", "./programs.js"]),
    (Path("dist/host/gl/coverage.js"), ["../../geo/mercator.js"]),
    (Path("dist/host/gl/pixel_view.js"), ["../gl_native.js", "./programs.js"]),
    (Path("dist/maplibre/internals.js"), ["../geo/mercator.js", "../host/gl/programs.js", "../host/gl_native.js", "../rastergeist.js"]),
    (Path("dist/maplibre/rastergeist-layer.js"), ["../host/worker.js", "../host/decode_pool.js", "../host/abi.js", "../host/gl_native.js", "../host/gl/coverage.js", "../rastergeist.js", "./internals.js"]),
    (Path("dist/stac/geoparquet.js"), ["./mosaic.js", "./header-pack.js", "../host/redact.js"]),
    (Path("dist/stac/viewport-controller.js"), ["./mosaic.js"]),
    (Path("dist/stac/header-pack.js"), ["../host/redact.js"]),
    (Path("dist/stac/mosaic.js"), ["../geo/mercator.js", "./header-pack.js", "./mosaic_limits.js"]),
    (Path("dist/host/worker.js"), ["../stac/mosaic_limits.js"]),
    (Path("dist/rastergeist.js"), ["./stac/mosaic_limits.js"]),
]:
    text = path.read_text()
    for module in modules:
        assert f'"{module}"' in text, (path, module)
        text = text.replace(f'"{module}"', f'"{module}?v={v}"')
    path.write_text(text)
# Default workers and WASM stay static `new Worker(new URL("<literal>", import.meta.url), ...)` /
# `new URL("<literal>", import.meta.url)` expressions after versioning, so bundlers and Pages
# resolve the same files (#259).
for path, needle in [
    ("dist/rastergeist.js", 'new Worker(new URL("./host/worker.js?v={v}", import.meta.url), {{ type: "module" }})'),
    ("dist/maplibre/rastergeist-layer.js", 'new Worker(new URL("../host/worker.js?v={v}", import.meta.url), {{ type: "module" }})'),
    ("dist/host/worker.js", 'new Worker(new URL("./decode_worker.js?v={v}", import.meta.url), {{ type: "module" }})'),
    ("dist/host/decode_pool.js", 'new Worker(new URL("./decode_worker.js?v={v}", import.meta.url), {{ type: "module" }})'),
    ("dist/host/worker.js", 'new URL("../wasm/rg_wasm.wasm?v={v}", import.meta.url)'),
    ("dist/host/worker.js", 'new URL("../wasm/rg_analysis.wasm?v={v}", import.meta.url)'),
]:
    assert needle.format(v=v) in Path(path).read_text(), (path, needle)
# No bundled module may import a sibling without the version: a module left out of the lists
# above would be served from the HTTP cache next to freshly versioned importers.
import re
for path in sorted(Path("dist").rglob("*.js")) + sorted(Path("dist").rglob("*.mjs")):
    for spec in re.findall(r'^\s*(?:import|export)\b[^;]*?\bfrom\s*"(\.{1,2}/[^"]+)"', path.read_text(), re.M):
        assert spec.endswith(f"?v={v}"), f"{path}: unversioned import {spec}"
# Every versioned literal (import, worker, WASM or page script) must name a bundled file, so a
# module missing from the cp lists fails the build instead of the page.
for path in sorted(p for p in Path("dist").rglob("*") if p.suffix in {".js", ".mjs", ".html"}):
    for spec in re.findall(rf'"(\.{{1,2}}/[^"?]+)\?v={re.escape(v)}"', path.read_text()):
        assert (path.parent / spec).is_file(), f"{path}: {spec} is not in the bundle"
PY

echo "Built static GitHub Pages bundle in dist/ (v=${VER}):"
ls -lh dist dist/host dist/host/gl dist/geo dist/stac dist/wasm

#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
./scripts/build-wasm.sh
./scripts/build-codec-wasm.sh

rm -rf dist
mkdir -p dist/host dist/host/gl dist/host/worker dist/geo dist/stac dist/maplibre dist/wasm dist/fixtures

cp js/demo/map.html dist/index.html
cp js/demo/index.html dist/stream.html
cp js/demo/stac-mosaic.html dist/stac-mosaic.html
cp js/demo/maplibre.html dist/maplibre.html
cp js/maplibre/rastergeist-layer.js js/maplibre/rastergeist-layer.d.ts js/maplibre/internals.js js/maplibre/internals.d.ts dist/maplibre/
cp js/host/worker.js dist/host/worker.js
cp js/host/worker/context.js js/host/worker/engine.js js/host/worker/fetcher.js js/host/worker/frame.js js/host/worker/patch_renderer.js js/host/worker/pump.js js/host/worker/quality.js js/host/worker/slowmo.js js/host/worker/submit.js js/host/worker/test_hooks.js dist/host/worker/
cp js/rastergeist.js js/rastergeist.d.ts js/limits.js js/limits.d.ts dist/
cp js/geo/mercator.js js/geo/mercator.d.ts dist/geo/
cp js/host/wheel.js js/host/expr.js js/host/gl_native.js js/host/fetch_timing.mjs js/host/scheduler.js js/host/relay.js js/host/codecs.js js/host/protocol.js js/host/wasm_abi.js dist/host/
cp js/host/gl/programs.js js/host/gl/manifest_codec.js js/host/gl/pan_cache.js js/host/gl/coverage.js dist/host/gl/
cp js/stac/mosaic.js js/stac/mosaic.d.ts js/stac/viewport-controller.js js/stac/viewport-controller.d.ts dist/stac/
cp js/demo/fixtures/svalbard_deflate_3413.tif js/demo/fixtures/landcover_nlcd_5070.tif js/demo/fixtures/seam_3857.tif dist/fixtures/
cp target/wasm32-unknown-unknown/release/rg_wasm.wasm dist/wasm/rg_wasm.wasm
cp target/codecs/blosc.wasm dist/wasm/blosc.wasm

VER=$(git rev-parse --short HEAD 2>/dev/null || date +%s)
python3 - "$VER" <<'PY'
import re
import sys
from pathlib import Path
v = sys.argv[1]
WORKER_MODULES = ['context', 'engine', 'fetcher', 'frame', 'patch_renderer', 'pump', 'quality', 'slowmo', 'submit', 'test_hooks']
for p in [Path("dist/index.html"), Path("dist/stream.html"), Path("dist/stac-mosaic.html")]:
    s = p.read_text()
    for a in ["./host/worker.js", "./host/expr.js", "./host/wheel.js", "./rastergeist.js", "./stac/mosaic.js",
              "./stac/viewport-controller.js"]:
        s = s.replace(f'"{a}"', f'"{a}?v={v}"')
    p.write_text(s)
r = Path("dist/rastergeist.js")
rs = r.read_text()
for a in ["./host/worker.js", "./host/expr.js", "./host/wheel.js", "./limits.js", "./geo/mercator.js"]:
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
for module in ["gl_native.js", "relay.js"]:
    assert f'"./{module}"' in ws, module
    ws = ws.replace(f'"./{module}"', f'"./{module}?v={v}"')
for module in [f"./worker/{m}.js" for m in WORKER_MODULES]:
    assert f'"{module}"' in ws, module
    ws = ws.replace(f'"{module}"', f'"{module}?v={v}"')
w.write_text(ws)
# The worker's modules (dist/host/worker/) must import the same versioned module
# instances as worker.js: tests spy on them, and `instanceof` checks need one copy.
host_versioned = {"gl_native.js", "fetch_timing.mjs", "scheduler.js", "relay.js", "protocol.js", "wasm_abi.js"}
for m in WORKER_MODULES:
    path = Path(f"dist/host/worker/{m}.js")
    text = path.read_text()
    specs = set(re.findall(r'^\s*(?:import|export)\b[^;"\']*?from\s*"(\.{1,2}/[^"?]+)"', text, re.M))
    for spec in sorted(specs):
        name = spec.rsplit("/", 1)[-1]
        ok = (spec.startswith("../") and not spec.startswith("../../") and name in host_versioned) \
            or spec in ("../../limits.js", "../../geo/mercator.js") \
            or (spec.startswith("./") and name[:-3] in WORKER_MODULES)
        assert ok, (path, spec)
        text = text.replace(f'"{spec}"', f'"{spec}?v={v}"')
    if m == "engine":
        assert '"../../wasm/rg_wasm.wasm"' in text, path
        text = text.replace('"../../wasm/rg_wasm.wasm"', f'"../../wasm/rg_wasm.wasm?v={v}"')
    assert re.search(r'from\s*"\.{1,2}/[^"?]+"', text) is None, (path, "unversioned import")
    path.write_text(text)
for path, modules in [
    (Path("dist/host/gl_native.js"), ["../geo/mercator.js", "./gl/programs.js", "./gl/manifest_codec.js",
                                      "./gl/pan_cache.js", "./gl/coverage.js"]),
    (Path("dist/host/gl/programs.js"), []),
    (Path("dist/host/gl/manifest_codec.js"), []),
    (Path("dist/host/gl/pan_cache.js"), ["../../geo/mercator.js", "./programs.js", "./coverage.js"]),
    (Path("dist/host/gl/coverage.js"), ["../../geo/mercator.js"]),
    (Path("dist/stac/mosaic.js"), ["../limits.js", "../geo/mercator.js"]),
]:
    text = path.read_text()
    for module in modules:
        assert f'"{module}"' in text, (path, module)
        text = text.replace(f'"{module}"', f'"{module}?v={v}"')
    # Every relative import must carry the version (no stale module instance).
    for spec in re.findall(r'from\s*"(\.{1,2}/[^"]+)"', text):
        assert "?v=" in spec, (path, spec)
    path.write_text(text)
PY

echo "Built static GitHub Pages bundle in dist/ (v=${VER}):"
ls -lh dist dist/host dist/host/gl dist/host/worker dist/geo dist/stac dist/wasm

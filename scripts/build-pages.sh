#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
./scripts/build-wasm.sh

rm -rf dist
mkdir -p dist/host dist/stac dist/maplibre dist/wasm dist/fixtures

cp js/demo/map.html dist/index.html
cp js/demo/index.html dist/stream.html
cp js/demo/stac-mosaic.html dist/stac-mosaic.html
cp js/demo/maplibre.html dist/maplibre.html
cp js/maplibre/rastergeist-layer.js js/maplibre/rastergeist-layer.d.ts js/maplibre/internals.js js/maplibre/internals.d.ts dist/maplibre/
cp js/host/worker.js dist/host/worker.js
cp js/rastergeist.js js/rastergeist.d.ts dist/
cp js/host/wheel.js js/host/expr.js js/host/gl_native.js js/host/fetch_timing.mjs js/host/scheduler.js js/host/relay.js js/host/quality.js js/host/frame_clock.js js/host/patches.js js/host/abi.js dist/host/
cp js/stac/mosaic.js js/stac/mosaic.d.ts js/stac/viewport-controller.js js/stac/viewport-controller.d.ts dist/stac/
cp js/demo/fixtures/svalbard_deflate_3413.tif js/demo/fixtures/landcover_nlcd_5070.tif js/demo/fixtures/seam_3857.tif dist/fixtures/
cp target/wasm32-unknown-unknown/release/rg_wasm.wasm dist/wasm/rg_wasm.wasm

VER=$(git rev-parse --short HEAD 2>/dev/null || date +%s)
python3 - "$VER" <<'PY'
import sys
from pathlib import Path
v = sys.argv[1]
for p in [Path("dist/index.html"), Path("dist/stream.html"), Path("dist/stac-mosaic.html")]:
    s = p.read_text()
    for a in ["./host/worker.js", "./host/expr.js", "./host/wheel.js", "./rastergeist.js", "./stac/mosaic.js",
              "./stac/viewport-controller.js"]:
        s = s.replace(f'"{a}"', f'"{a}?v={v}"')
    p.write_text(s)
r = Path("dist/rastergeist.js")
rs = r.read_text()
for a in ["./host/worker.js", "./host/expr.js", "./host/wheel.js"]:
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
for module in ["gl_native.js", "fetch_timing.mjs", "scheduler.js", "relay.js",
               "quality.js", "frame_clock.js", "patches.js", "abi.js"]:
    ws = ws.replace(f'"./{module}"', f'"./{module}?v={v}"')
ws = ws.replace('"../wasm/rg_wasm.wasm"', f'"../wasm/rg_wasm.wasm?v={v}"')
w.write_text(ws)
PY

echo "Built static GitHub Pages bundle in dist/ (v=${VER}):"
ls -lh dist dist/host dist/stac dist/wasm

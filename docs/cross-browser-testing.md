# Cross-browser testing

Rastergeist's WebGL2 paths are checked in three engines: Chromium (SwiftShader), Firefox and WebKit,
all driven by Playwright through one launcher, `js/tests/playwright_launcher.mjs`. `RG_BROWSER=chromium|firefox|webkit`
(default `chromium`) picks the engine for every page suite. The SwiftShader flags, and any
Chromium-only switch such as the forced-off `GL_OES_texture_float_linear` in `native_aniso` and
`native_stage3`, go to Chromium only.

## What runs where

| Where | Engines | Suites |
| --- | --- | --- |
| PR / `main` CI, job `browser` | Chromium (Ubuntu) | `native_raster`, `native_aniso`, `deep_zoom_precision`, `native_stage3`, `native_mosaic` |
| PR / `main` CI, job `browser-matrix` | Chromium + Firefox (Ubuntu, Firefox headed under Xvfb), WebKit (macOS) | `cross_browser_smoke.mjs` |
| `cross-browser-nightly.yml` (daily + `workflow_dispatch`) | all three | smoke + the five page suites; JPEG worker + stencil suites on Chromium |

`CI Gate` downloads every engine's JSON record and runs `js/tests/cross_browser_gate.mjs`. It fails
if an engine's record is missing, a case crashed, timed out or made zero assertions, a pixel did not
match its oracle, or a case passed on anything other than verified native rendering
(`renderer === "webgl2"` and `pagedNative === true`). Docs-only PRs skip it.

## The smoke suite

`js/tests/cross_browser_smoke.mjs` serves the built `dist/` bundle itself (`js/demo/server.mjs --dist`:
`application/wasm`, HTTP 206 ranges) on an ephemeral loopback port and drives
`/__rg_test__/smoke.html` (`js/tests/cross_browser/`). Every case runs the shipped module worker in a
transferred `OffscreenCanvas` with the shipped WASM:

| Case | Checks |
| --- | --- |
| `worker-scalar` | `seam_3857.tif`, nearest neighbour, settled readback: every pixel against the CPU oracle (±1 LSB), nodata shows the background |
| `worker-rgb` | three expressions of one band, each channel against its oracle |
| `worker-mosaic` | four overlapping UTM scenes (generated fixtures) against independently rendered single scenes; a fifth, offscreen scene that does not exist must never be fetched |
| `maplibre-host-gl` | `RastergeistLayer` on a host-owned WebGL2 context with a map double: foreign GL state (program, VAO, buffer, texture unit, blend, scissor, unpack, clear colour) preserved across every `render()`, zero GL errors, pixels against the oracle |
| `fault-link-after-probe` | every program link fails after the probe reported `ready`: the worker must report a fallback carrying the injected link error, and the fault wrapper must confirm it fired |
| `fault-gpu-expr-probe` | the GPU expression probe fails to compile (the wrapper must confirm it fired): `gpuExpr` must be off, the display still native and paged, and CPU-evaluated pixels must match the oracle and an unfaulted worker that reports `gpuExpr: true` (±1) |

Each case reports `status`: `native-pass`, `fallback-pass` (the engine reported a fallback and the
fallback completed), `unsupported` (the probe rejected the path) or `failed`, together with `renderer`,
`pagedNative`, `df64Verified`, `gpuExpr`, `glLimits`, the assertion count and the first mismatching
pixel.

When the probe rejects the native path, each case must produce its exact expected outcome: Screen
Patches cases need a device-scope `fallback` with the probe's reason followed by `done`, and the mosaic
case needs exactly the `error` "Native mosaic unavailable: <probe reason>". A timeout, a worker script
error or any other worker error is `failed`, never `unsupported`.

What each case expects (`native`, `fallback` or `native-cpu-expr`) is canonical in
`js/tests/cross_browser/cases.js`. The gate rejects a record whose `expect` is missing or differs from it,
an unknown or duplicate case, and any run with uncaught page errors.

### Known engine fallbacks

`js/tests/cross_browser/expectations.json` lists engines whose probe currently rejects the native path, with
the reason pinned as a regular expression. On such an engine every case must report a fallback with
that reason. Any other reason, a failure, or zero assertions still fail the gate. A native pass prints
a notice to delete the entry.

Firefox is listed today. Gecko on desktop GL reports a hardcoded `HIGH_INT` range of 24 bits from
`getShaderPrecisionFormat`, which is below the probe's 30-bit floor. The worker therefore serves
Screen Patches and the MapLibre layer refuses to start. WebKit and Chromium pass natively.

## Running locally

```sh
./scripts/build-pages.sh
cargo run --release -p rg-sim --example mosaic_bench -- --webgl-fixtures js/demo/fixtures
npm install --no-save --no-package-lock playwright@1.65.2
npx playwright install chromium firefox webkit

for b in chromium firefox webkit; do RG_BROWSER=$b node js/tests/cross_browser_smoke.mjs; done
node js/tests/cross_browser_gate.mjs cross-browser-results     # what CI Gate runs
node --test js/tests/cross_browser_gate.test.mjs                # gate unit tests

# Gate self-test: a planted wrong pixel must fail the run.
RG_CORRUPT_PIXEL=1 RG_CASES=worker-scalar node js/tests/cross_browser_smoke.mjs

# The five page suites in another engine (source-mode server).
node js/demo/server.mjs &
RG_BROWSER=webkit node js/tests/native_mosaic.mjs http://127.0.0.1:8787
```

Other variables: `RG_CASES` (comma list), `RG_REQUIRE_NATIVE=0` (accept reported fallbacks locally),
`RG_HEADED=1`, `RG_VERBOSE=1` (echo page console), `RG_CASE_TIMEOUT_MS`, `RG_RESULTS` (output path).

## Shipping Safari release smoke

Playwright WebKit is not shipping Safari. Before each release, run the smoke page in the Safari that
ships with the current macOS:

1. Build the bundle and fixtures as above. Start `node js/demo/server.mjs --dist`.
2. In Safari, open `http://127.0.0.1:8787/__rg_test__/smoke.html?autorun=1`. Use a private window so
   no extensions or cached modules interfere.
3. Wait for the summary line. It reads `PASS: 6 cases native` only when every native case passed
   natively and the injected link fault was reported as a fallback.
4. Copy the JSON from the page. Record it with the Safari version (Safari > About Safari), the macOS
   version and the hardware in the release notes, next to the commit SHA.

To automate this with `safaridriver`, enable it once (`safaridriver --enable`, which needs an
administrator) and turn on Develop > Allow Remote Automation. Then any WebDriver client can open the
same URL and poll `return window.rgSmokeDone` until it returns the records.

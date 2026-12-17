#!/usr/bin/env bash
# Build, stage, pack and verify the `rastergeist` npm tarball from a clean checkout.
#
#   scripts/pack-npm.sh [--wasm-dir <dir>] [--out <dir>]
#
# --wasm-dir  use prebuilt rg_wasm.wasm + rg_analysis.wasm from <dir> instead of building with Cargo.
# --out       directory that receives the verified .tgz (default: dist-npm/).
#
# The package is staged in a temporary directory; the git checkout is never modified.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$PWD
WASM_DIR=""
OUT="$ROOT/dist-npm"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wasm-dir) WASM_DIR="${2:?--wasm-dir needs a directory}"; shift 2 ;;
    --out) OUT="${2:?--out needs a directory}"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$WASM_DIR" ]]; then
  WASM_DIR="$ROOT/target/wasm32-unknown-unknown/release"
  ./scripts/build-wasm.sh "$WASM_DIR/rg_wasm.wasm" "${RG_WASM_FEATURES:-}"
  ./scripts/build-wasm.sh "$WASM_DIR/rg_analysis.wasm" zonal-stats,contours,stencils
fi
for f in rg_wasm.wasm rg_analysis.wasm; do
  [[ -s "$WASM_DIR/$f" ]] || { echo "missing or empty $WASM_DIR/$f" >&2; exit 1; }
done

STAGE=$(mktemp -d "${TMPDIR:-/tmp}/rastergeist-npm.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
PKG="$STAGE/package"
mkdir -p "$PKG/wasm" "$OUT"

# Pristine `files` entries from js/ (no Pages cache-busting, demos, tests or fixtures).
while IFS= read -r f; do
  mkdir -p "$PKG/$(dirname "$f")"
  cp "js/$f" "$PKG/$f"
done < <(node -e '
  const pkg = JSON.parse(require("fs").readFileSync("js/package.json", "utf8"));
  const staged = new Set(["LICENSE", "THIRD_PARTY_NOTICES.md", "RUZSTD_LICENSE", "wasm/"]);
  for (const f of pkg.files) if (!staged.has(f)) console.log(f);
')
cp js/package.json "$PKG/package.json"
cp LICENSE "$PKG/LICENSE"
cp THIRD_PARTY_NOTICES.md "$PKG/THIRD_PARTY_NOTICES.md"
cp vendor/ruzstd/LICENSE "$PKG/RUZSTD_LICENSE"
cp "$WASM_DIR/rg_wasm.wasm" "$WASM_DIR/rg_analysis.wasm" "$PKG/wasm/"

rm -f "$OUT"/rastergeist-*.tgz
(cd "$PKG" && npm pack --json --pack-destination "$OUT" >"$STAGE/pack.json")
shopt -s nullglob
TGZS=("$OUT"/rastergeist-*.tgz)
[[ ${#TGZS[@]} -eq 1 ]] || { echo "expected exactly one tarball in $OUT, found ${#TGZS[@]}" >&2; exit 1; }
TGZ="${TGZS[0]}"

node scripts/verify-npm-tarball.mjs "$TGZ"
echo "$TGZ"

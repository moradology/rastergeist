#!/usr/bin/env bash
# Build, stage, pack and verify the `rastergeist` npm tarball from a clean checkout.
#
#   scripts/pack-npm.sh [--wasm-dir <dir>] [--out <dir>]
#
# --wasm-dir  use prebuilt shipping profiles (scripts/wasm-profiles.json) from <dir> instead of building.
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

# Resolve to absolute paths against the caller's cwd before anything changes directory.
abspath() { mkdir -p "$1" && (cd "$1" && pwd -P); }
OUT=$(abspath "$OUT")
WASM_DIR_GIVEN="$WASM_DIR"
BUILD_DIR="$ROOT/target/wasm32-unknown-unknown/release"
[[ -z "$WASM_DIR" ]] || WASM_DIR=$(cd "$WASM_DIR" && pwd -P)

# Shipping profiles come from scripts/wasm-profiles.json: "<basename>\t<features>" per line.
PROFILE_ROWS=$(node -e '
  const t = JSON.parse(require("fs").readFileSync("scripts/wasm-profiles.json", "utf8"));
  for (const p of Object.values(t.profiles)) if (p.shipping) console.log(p.basename + "\t" + p.features.join(","));')
BASENAMES=()
while IFS=$'\t' read -r base features; do
  BASENAMES+=("$base")
  if [[ -z "$WASM_DIR_GIVEN" ]]; then
    ./scripts/build-wasm.sh "$BUILD_DIR/$base" "$features"
  fi
done <<<"$PROFILE_ROWS"
[[ ${#BASENAMES[@]} -gt 0 ]] || { echo "no shipping profiles in scripts/wasm-profiles.json" >&2; exit 1; }
[[ -n "$WASM_DIR_GIVEN" ]] || WASM_DIR="$BUILD_DIR"
for f in "${BASENAMES[@]}"; do
  [[ -s "$WASM_DIR/$f" ]] || { echo "missing or empty $WASM_DIR/$f" >&2; exit 1; }
done

STAGE=$(mktemp -d "${TMPDIR:-/tmp}/rastergeist-npm.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
PKG="$STAGE/package"
mkdir -p "$PKG/wasm" "$STAGE/out"

# Pristine `files` entries from js/ (no Pages cache-busting, demos, tests or fixtures).
while IFS= read -r f; do
  mkdir -p "$PKG/$(dirname "$f")"
  cp "js/$f" "$PKG/$f"
done < <(node -e '
  const pkg = JSON.parse(require("fs").readFileSync("js/package.json", "utf8"));
  const staged = new Set(["LICENSE", "THIRD_PARTY_NOTICES.md", "RUZSTD_LICENSE"]);
  for (const f of pkg.files) if (!staged.has(f) && !f.startsWith("wasm/")) console.log(f);
')
cp js/package.json "$PKG/package.json"
cp LICENSE "$PKG/LICENSE"
cp THIRD_PARTY_NOTICES.md "$PKG/THIRD_PARTY_NOTICES.md"
cp vendor/ruzstd/LICENSE "$PKG/RUZSTD_LICENSE"
for f in "${BASENAMES[@]}"; do cp "$WASM_DIR/$f" "$PKG/wasm/$f"; done

# Pack and verify inside the staging dir; only a verified tarball is moved into $OUT.
(cd "$PKG" && npm pack --json --pack-destination "$STAGE/out" >"$STAGE/pack.json")
shopt -s nullglob
TGZS=("$STAGE"/out/rastergeist-*.tgz)
[[ ${#TGZS[@]} -eq 1 ]] || { echo "expected exactly one tarball, found ${#TGZS[@]}" >&2; exit 1; }
STAGED_TGZ="${TGZS[0]}"

node scripts/verify-npm-tarball.mjs "$STAGED_TGZ"
TGZ="$OUT/$(basename "$STAGED_TGZ")"
mv -f "$STAGED_TGZ" "$TGZ"
echo "$TGZ"

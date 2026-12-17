#!/usr/bin/env bash
# Check shipped WASM profiles (size, validity, SIMD, ABI and capability masks) against
# scripts/wasm-profiles.json. See docs/wasm-size.md.
#   check-wasm-size.sh                      build every shipping profile, then check them
#   check-wasm-size.sh --dir dist/wasm      check an existing directory (exact inventory)
#   check-wasm-size.sh --profile display P  check one binary against one profile
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# == 0 )); then
  export RG_REQUIRE_WASM_OPT=1
  export RG_WASM_FEATURES=
  dir=target/wasm32-unknown-unknown/release/shipped
  rm -rf "$dir"; mkdir -p "$dir"
  while IFS=$'\t' read -r base features; do
    ./scripts/build-wasm.sh "$dir/$base" "$features"
  done < <(node -e '
    const t = JSON.parse(require("fs").readFileSync("scripts/wasm-profiles.json", "utf8"));
    for (const p of Object.values(t.profiles)) if (p.shipping) console.log(p.basename + "\t" + p.features.join(","));')
  exec node scripts/check-wasm-size.mjs --dir "$dir"
fi
exec node scripts/check-wasm-size.mjs "$@"

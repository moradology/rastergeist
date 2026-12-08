#!/usr/bin/env python3
"""Fail if wasm-opt stripped the SIMD128 opcodes the fused kernels depend on."""
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "dist/wasm/rg_wasm.wasm"
data = open(path, "rb").read()
assert data.count(b"\xfd\xe7\x01") >= 1, "missing f32x4.div"
assert data.count(b"\xfd\x52") >= 1, "missing v128.bitselect"
print("SIMD128 verified:", len(data), "bytes raw")

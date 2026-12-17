#!/usr/bin/env python3
"""Fail if wasm-opt stripped the SIMD128 opcodes the fused kernels depend on.

Only the Code section (id 10) is searched, so bytes in custom sections
(names, producers, debug info) cannot satisfy the check.
"""
import sys

CODE_SECTION = 10


def leb128_u32(data, pos):
    result = shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("truncated LEB128")
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7
        if shift > 35:
            raise ValueError("LEB128 too long")


def code_sections(data):
    if data[:4] != b"\0asm" or len(data) < 8:
        raise ValueError("not a WASM module")
    pos = 8
    while pos < len(data):
        sec_id = data[pos]
        size, pos = leb128_u32(data, pos + 1)
        end = pos + size
        if end > len(data):
            raise ValueError("section overruns module")
        if sec_id == CODE_SECTION:
            yield data[pos:end]
        pos = end


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "dist/wasm/rg_wasm.wasm"
    data = open(path, "rb").read()
    code = b"".join(code_sections(data))
    assert code.count(b"\xfd\xe7\x01") >= 1, "missing f32x4.div"
    assert code.count(b"\xfd\x52") >= 1, "missing v128.bitselect"
    print("SIMD128 verified:", len(data), "bytes raw")


if __name__ == "__main__":
    main()

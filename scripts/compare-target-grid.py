#!/usr/bin/env python3
"""Compare target-grid performance and oracle reports (Issue #54, PR 1).

Enforces the three-gate zero-regression contract from docs/target-grid-performance.md:
  1. WASM binary size, ceilings, and optional SHA-256 identity
     (raw <= 3,450,000 B, gzip-9 <= 1,280,000 B, delta <= --max-raw-delta).
  2. Deterministic oracle fingerprints and allocation counts (exact match).
  3. Paired timing distributions (exact sign-test CI in log-space with
     family-wise Bonferroni correction + median ratio / p95 checks).

Exit code 0 on pass, 1 on any fingerprint mismatch, size violation, allocation
increase, or timing regression, 2 on usage/schema error.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pathlib
import sys
from typing import Any

DEFAULT_RAW_CEILING = 3_450_000
DEFAULT_GZIP_CEILING = 1_280_000
DEFAULT_ALPHA = 0.05


def median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return (s[mid] + s[n - 1 - mid]) / 2.0


def percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    idx = min(len(s) - 1, int(round((len(s) - 1) * p)))
    return s[idx]


def _log_add_exp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _log_binom_pmf(n: int, j: int) -> float:
    return (
        math.lgamma(n + 1)
        - math.lgamma(j + 1)
        - math.lgamma(n - j + 1)
        - n * math.log(2.0)
    )


def min_samples_for_sign_test(comparisons: int, alpha: float = DEFAULT_ALPHA) -> int:
    """Smallest n such that 2 * 2^(-n) * comparisons <= alpha."""
    if comparisons <= 0:
        return 1
    return max(1, math.ceil(math.log2(2.0 * comparisons / alpha)))


def paired_sign_interval(
    deltas: list[float], comparisons: int = 1, alpha: float = DEFAULT_ALPHA
) -> tuple[list[float] | None, str]:
    """Invert a two-sided exact sign test with Bonferroni correction.

    Computes binomial tail probabilities in log-space (`math.lgamma`) so large
    sample counts (n >= 1075) never underflow. Matches js/tests/paired_ci.mjs.
    """
    n = len(deltas)
    if n == 0 or comparisons <= 0:
        return None, "inconclusive"
    s = sorted(deltas)
    log_limit = math.log(alpha) - math.log(2.0) - math.log(comparisons)
    log_tail = -math.inf
    k = 0
    while k < n:
        cand_log_tail = _log_add_exp(log_tail, _log_binom_pmf(n, k))
        if cand_log_tail <= log_limit + 1e-12:
            log_tail = cand_log_tail
            k += 1
        else:
            break
    if k == 0:
        return None, "inconclusive"
    low = s[k - 1]
    high = s[n - k]
    if high < 0.0:
        verdict = "improved"
    elif low > 0.0:
        verdict = "regressed"
    else:
        verdict = "inconclusive"
    return [low, high], verdict


def wasm_stats_from_file(path: pathlib.Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {
        "path": str(path),
        "raw_bytes": len(data),
        "gzip9_bytes": len(gzip.compress(data, compresslevel=9)),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def validate_wasm_meta(label: str, meta: dict[str, Any]) -> None:
    if not isinstance(meta, dict):
        raise ValueError(f"{label} wasm metadata must be an object")
    for req in ("raw_bytes", "gzip9_bytes", "sha256"):
        if req not in meta or meta[req] is None:
            raise ValueError(f"{label} wasm metadata missing required field {req!r}")
    if not isinstance(meta["raw_bytes"], int) or meta["raw_bytes"] <= 0:
        raise ValueError(f"{label} wasm raw_bytes must be a positive integer")
    if not isinstance(meta["gzip9_bytes"], int) or meta["gzip9_bytes"] <= 0:
        raise ValueError(f"{label} wasm gzip9_bytes must be a positive integer")
    if not isinstance(meta["sha256"], str) or not meta["sha256"]:
        raise ValueError(f"{label} wasm sha256 must be a non-empty string")


def extract_samples(label: str, entry: dict[str, Any]) -> tuple[list[float], str]:
    if not isinstance(entry, dict):
        raise ValueError(f"{label}: timing entry must be an object")
    if "samples_ns" in entry:
        raw, unit = entry["samples_ns"], "ns"
    elif "samples_ms" in entry:
        raw, unit = entry["samples_ms"], "ms"
    else:
        raise ValueError(f"{label}: timing entry missing samples_ns/samples_ms")
    if not isinstance(raw, list) or len(raw) == 0:
        raise ValueError(f"{label}: samples list must be non-empty")
    samples: list[float] = []
    for idx, x in enumerate(raw):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"{label}: sample[{idx}] is not numeric: {x!r}")
        v = float(x)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"{label}: sample[{idx}] is non-finite or negative: {x!r}")
        samples.append(v)
    return samples, unit


def diff_fingerprints(
    case_id: str, base_fp: dict[str, Any], cand_fp: dict[str, Any]
) -> list[str]:
    failures: list[str] = []
    all_keys = sorted(set(base_fp.keys()) | set(cand_fp.keys()))
    for k in all_keys:
        if k not in base_fp:
            failures.append(f"{case_id}.fingerprint.{k}: unexpected key in candidate")
        elif k not in cand_fp:
            failures.append(f"{case_id}.fingerprint.{k}: missing key in candidate")
        elif base_fp[k] != cand_fp[k]:
            failures.append(
                f"{case_id}.fingerprint.{k}: mismatch (baseline={base_fp[k]!r}, candidate={cand_fp[k]!r})"
            )
    return failures


def compare_reports(
    base: dict[str, Any],
    cand: dict[str, Any],
    *,
    base_wasm: dict[str, Any] | None,
    cand_wasm: dict[str, Any] | None,
    aa: bool,
    max_ratio: float,
    max_p95_ratio: float | None,
    max_raw_delta: int,
    raw_ceiling: int,
    gzip_ceiling: int,
    require_identical_wasm: bool = False,
    allow_underpowered: bool = False,
) -> tuple[bool, dict[str, Any]]:
    if base.get("schema") != "rg-target-grid-bench-v1" or cand.get("schema") != "rg-target-grid-bench-v1":
        raise ValueError("Both reports must have schema == 'rg-target-grid-bench-v1'")
    if base.get("suite") != cand.get("suite"):
        raise ValueError(f"Suite mismatch: {base.get('suite')!r} vs {cand.get('suite')!r}")

    failures: list[str] = []
    summary: dict[str, Any] = {
        "suite": base["suite"],
        "mode": "aa" if aa else "strict",
        "wasm": None,
        "cases": {},
        "failures": failures,
    }

    # Gate 1: WASM size and binary identity.
    bw = base_wasm if base_wasm is not None else base.get("wasm")
    cw = cand_wasm if cand_wasm is not None else cand.get("wasm")
    if (bw is None) != (cw is None):
        failures.append(
            "wasm: metadata present on only one side (baseline vs candidate)"
        )
    elif bw is not None and cw is not None:
        validate_wasm_meta("baseline", bw)
        validate_wasm_meta("candidate", cw)
        raw_delta = int(cw["raw_bytes"]) - int(bw["raw_bytes"])
        gzip_delta = int(cw["gzip9_bytes"]) - int(bw["gzip9_bytes"])
        identical = bw["sha256"] == cw["sha256"]
        summary["wasm"] = {
            "binary_identical": identical,
            "baseline_raw": int(bw["raw_bytes"]),
            "candidate_raw": int(cw["raw_bytes"]),
            "raw_delta": raw_delta,
            "baseline_gzip9": int(bw["gzip9_bytes"]),
            "candidate_gzip9": int(cw["gzip9_bytes"]),
            "gzip9_delta": gzip_delta,
        }
        if require_identical_wasm and not identical:
            failures.append(
                f"wasm.sha256: binary mismatch (baseline={bw['sha256']}, candidate={cw['sha256']})"
            )
        if int(cw["raw_bytes"]) > raw_ceiling:
            failures.append(
                f"wasm.raw_bytes: {cw['raw_bytes']} exceeds ceiling {raw_ceiling}"
            )
        if int(cw["gzip9_bytes"]) > gzip_ceiling:
            failures.append(
                f"wasm.gzip9_bytes: {cw['gzip9_bytes']} exceeds ceiling {gzip_ceiling}"
            )
        if raw_delta > max_raw_delta:
            failures.append(
                f"wasm.raw_delta: +{raw_delta} B exceeds max allowed +{max_raw_delta} B"
            )
        if max_raw_delta == 0 and gzip_delta > 0:
            failures.append(
                f"wasm.gzip9_delta: +{gzip_delta} B exceeds 0 B default budget"
            )
    elif require_identical_wasm:
        failures.append("wasm: --require-identical-wasm set but no WASM metadata provided")

    base_cases = base.get("cases")
    cand_cases = cand.get("cases")
    if not isinstance(base_cases, dict) or not isinstance(cand_cases, dict):
        raise ValueError("Both reports must contain a 'cases' object")
    if not base_cases or not cand_cases:
        raise ValueError("Report 'cases' must be non-empty")
    if set(base_cases.keys()) != set(cand_cases.keys()):
        missing = sorted(set(base_cases.keys()) - set(cand_cases.keys()))
        extra = sorted(set(cand_cases.keys()) - set(base_cases.keys()))
        failures.append(f"case set mismatch: missing={missing}, extra={extra}")
        return False, summary

    # Count total timing comparisons for Bonferroni family-wise correction.
    total_comparisons = 0
    for cid, bc in base_cases.items():
        if not isinstance(bc, dict):
            raise ValueError(f"baseline case {cid!r} must be an object")
        bt = bc.get("timings")
        if not isinstance(bt, dict) or not bt:
            raise ValueError(f"baseline case {cid!r} missing non-empty 'timings'")
        total_comparisons += len(bt)

    min_n_required = min_samples_for_sign_test(total_comparisons, DEFAULT_ALPHA)
    summary["total_comparisons"] = total_comparisons
    summary["min_samples_for_sign_test"] = min_n_required

    for cid in sorted(base_cases.keys()):
        bc = base_cases[cid]
        cc = cand_cases[cid]
        if not isinstance(cc, dict):
            raise ValueError(f"candidate case {cid!r} must be an object")

        base_fp = bc.get("fingerprint")
        cand_fp = cc.get("fingerprint")
        if not isinstance(base_fp, dict) or not base_fp:
            raise ValueError(f"baseline case {cid!r} missing non-empty 'fingerprint'")
        if not isinstance(cand_fp, dict) or not cand_fp:
            raise ValueError(f"candidate case {cid!r} missing non-empty 'fingerprint'")

        # Gate 2: Deterministic fingerprints.
        fp_failures = diff_fingerprints(cid, base_fp, cand_fp)
        failures.extend(fp_failures)

        bt = bc.get("timings")
        ct = cc.get("timings")
        if not isinstance(ct, dict) or not ct:
            raise ValueError(f"candidate case {cid!r} missing non-empty 'timings'")
        if set(bt.keys()) != set(ct.keys()):
            failures.append(f"{cid}.timings: metric keys differ")
            continue

        case_timings: dict[str, Any] = {}
        for metric in sorted(bt.keys()):
            b_entry = bt[metric]
            c_entry = ct[metric]

            # Gate 2b: Zero new heap allocations in Rust planners.
            has_b_alloc = "allocs_per_op" in b_entry
            has_c_alloc = "allocs_per_op" in c_entry
            if has_b_alloc != has_c_alloc:
                failures.append(
                    f"{cid}.{metric}.allocs_per_op: present on only one side"
                )
            elif has_b_alloc and has_c_alloc:
                b_alloc = float(b_entry["allocs_per_op"])
                c_alloc = float(c_entry["allocs_per_op"])
                if not (math.isfinite(b_alloc) and math.isfinite(c_alloc)):
                    raise ValueError(f"{cid}.{metric}.allocs_per_op: non-finite value")
                if c_alloc > b_alloc + 1e-6:
                    failures.append(
                        f"{cid}.{metric}.allocs_per_op: regressed from {b_alloc:.2f} to {c_alloc:.2f}"
                    )

            b_samples, unit = extract_samples(f"baseline.{cid}.{metric}", b_entry)
            c_samples, c_unit = extract_samples(f"candidate.{cid}.{metric}", c_entry)
            if unit != c_unit:
                failures.append(f"{cid}.{metric}: unit mismatch ({unit} vs {c_unit})")
                continue
            if len(b_samples) != len(c_samples):
                failures.append(
                    f"{cid}.{metric}: unequal sample counts (baseline={len(b_samples)}, candidate={len(c_samples)})"
                )
                continue

            b_med = median(b_samples)
            c_med = median(c_samples)
            b_p95 = percentile(b_samples, 0.95)
            c_p95 = percentile(c_samples, 0.95)
            ratio = (c_med / b_med) if b_med > 0.0 else (1.0 if c_med == 0.0 else math.inf)
            p95_ratio = (c_p95 / b_p95) if b_p95 > 0.0 else (1.0 if c_p95 == 0.0 else math.inf)

            deltas = [c - b for b, c in zip(b_samples, c_samples)]
            paired_med = median(deltas)
            interval, verdict = paired_sign_interval(deltas, total_comparisons, DEFAULT_ALPHA)
            underpowered = len(b_samples) < min_n_required

            case_timings[metric] = {
                "unit": unit,
                "samples": len(b_samples),
                "baseline_median": round(b_med, 4),
                "candidate_median": round(c_med, 4),
                "ratio": round(ratio, 4) if math.isfinite(ratio) else None,
                "baseline_p95": round(b_p95, 4),
                "candidate_p95": round(c_p95, 4),
                "p95_ratio": round(p95_ratio, 4) if math.isfinite(p95_ratio) else None,
                "paired_median_delta": round(paired_med, 4),
                "sign_ci": [round(x, 4) for x in interval] if interval else None,
                "verdict": verdict,
                "underpowered": underpowered,
            }

            # Gate 3: Paired timing regression checks.
            if underpowered and not aa and not allow_underpowered:
                failures.append(
                    f"{cid}.{metric}: underpowered sign test "
                    f"(samples={len(b_samples)} < {min_n_required} needed for {total_comparisons} comparisons at alpha={DEFAULT_ALPHA})"
                )

            if verdict == "regressed":
                failures.append(
                    f"{cid}.{metric}: statistically significant slowdown "
                    f"(ratio={ratio:.4f}, sign_ci={interval}, unit={unit})"
                )
            elif aa and verdict == "improved":
                failures.append(
                    f"{cid}.{metric}: A/A directional bias detected "
                    f"(ratio={ratio:.4f}, sign_ci={interval}, unit={unit})"
                )
            elif b_med > 0.0 and ratio > max_ratio:
                failures.append(
                    f"{cid}.{metric}: median ratio {ratio:.4f} exceeds max_ratio {max_ratio:.4f} "
                    f"(baseline={b_med:.2f}{unit}, candidate={c_med:.2f}{unit})"
                )
            elif b_med == 0.0 and c_med > 0.0 and not aa:
                failures.append(
                    f"{cid}.{metric}: median regressed from 0{unit} to {c_med:.2f}{unit}"
                )

            # Always enforce p95 even when baseline median is 0.
            if b_p95 == 0.0 and c_p95 > 0.0 and (max_p95_ratio is not None or not aa):
                failures.append(
                    f"{cid}.{metric}: p95 regressed from 0{unit} to {c_p95:.2f}{unit}"
                )
            elif max_p95_ratio is not None and b_p95 > 0.0 and p95_ratio > max_p95_ratio:
                failures.append(
                    f"{cid}.{metric}: p95 ratio {p95_ratio:.4f} exceeds max_p95_ratio {max_p95_ratio:.4f} "
                    f"(baseline={b_p95:.2f}{unit}, candidate={c_p95:.2f}{unit})"
                )

        summary["cases"][cid] = {
            "fingerprint_ok": len(fp_failures) == 0,
            "timings": case_timings,
        }

    return len(failures) == 0, summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, type=pathlib.Path, help="Baseline JSON report")
    ap.add_argument("--candidate", required=True, type=pathlib.Path, help="Candidate JSON report")
    ap.add_argument("--baseline-wasm", type=pathlib.Path, default=None, help="Optional baseline .wasm")
    ap.add_argument("--candidate-wasm", type=pathlib.Path, default=None, help="Optional candidate .wasm")
    ap.add_argument(
        "--aa",
        action="store_true",
        help="A/A control comparison: enforce exact fingerprints/size/allocs and no directional bias",
    )
    ap.add_argument(
        "--max-ratio",
        type=float,
        default=None,
        help="Max allowed candidate/baseline median ratio (default: 1.000 strict, unlimited in --aa mode unless specified)",
    )
    ap.add_argument(
        "--max-p95-ratio",
        type=float,
        default=None,
        help="Optional max allowed candidate/baseline p95 ratio",
    )
    ap.add_argument(
        "--max-raw-delta",
        type=int,
        default=0,
        help="Max allowed raw WASM byte growth over baseline (default: 0)",
    )
    ap.add_argument("--raw-ceiling", type=int, default=DEFAULT_RAW_CEILING)
    ap.add_argument("--gzip-ceiling", type=int, default=DEFAULT_GZIP_CEILING)
    ap.add_argument(
        "--require-identical-wasm",
        action="store_true",
        help="Fail unless baseline and candidate WASM SHA-256 hashes are identical",
    )
    ap.add_argument(
        "--allow-underpowered",
        action="store_true",
        help="Allow strict comparisons with fewer samples than needed for Bonferroni sign-test power",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args()

    try:
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        cand = json.loads(args.candidate.read_text(encoding="utf-8"))
        bw = wasm_stats_from_file(args.baseline_wasm) if args.baseline_wasm else None
        cw = wasm_stats_from_file(args.candidate_wasm) if args.candidate_wasm else None
        max_ratio = args.max_ratio if args.max_ratio is not None else (math.inf if args.aa else 1.0)
        ok, summary = compare_reports(
            base,
            cand,
            base_wasm=bw,
            cand_wasm=cw,
            aa=args.aa,
            max_ratio=max_ratio,
            max_p95_ratio=args.max_p95_ratio,
            max_raw_delta=args.max_raw_delta,
            raw_ceiling=args.raw_ceiling,
            gzip_ceiling=args.gzip_ceiling,
            require_identical_wasm=args.require_identical_wasm,
            allow_underpowered=args.allow_underpowered,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"suite: {summary['suite']}  mode: {summary['mode']}  "
            f"comparisons: {summary.get('total_comparisons', 0)} "
            f"(min_n={summary.get('min_samples_for_sign_test', 1)})  "
            f"status: {'PASS' if ok else 'FAIL'}"
        )
        if summary["wasm"]:
            w = summary["wasm"]
            print(
                f"wasm: raw={w['candidate_raw']} B ({w['raw_delta']:+d} B), "
                f"gzip9={w['candidate_gzip9']} B ({w['gzip9_delta']:+d} B), "
                f"identical={w['binary_identical']}"
            )
        for cid, c in summary["cases"].items():
            fp_tag = "ok" if c["fingerprint_ok"] else "MISMATCH"
            parts = []
            for metric, m in c["timings"].items():
                r = f"{m['ratio']:.3f}x" if m["ratio"] is not None else "n/a"
                parts.append(f"{metric}={r}({m['verdict']})")
            print(f"  {cid:<36} fp={fp_tag:<8} " + " ".join(parts))
        if summary["failures"]:
            print("\nFailures:")
            for f in summary["failures"]:
                print(f"  - {f}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

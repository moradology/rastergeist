#!/usr/bin/env python3
"""Compare Rastergeist composite words to GDAL nearest-neighbor sampling and NumPy.

Run with Python, rasterio (GDAL), NumPy, and the repository's Rust toolchain.
The Rust fixture exporter writes its inputs, destination grids and output words
to a temporary directory. No network access or installed gdalwarp binary is needed.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import warnings

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling


def inputs(directory, shape, transform):
    for source in sorted(directory.glob("scene-*.tif")):
        with rasterio.open(source) as ds:
            if directory.name == "native":
                assert ds.shape == shape and ds.transform.almost_equals(transform)
                yield ds.read(1, masked=True).astype("float64").filled(np.nan)
            else:
                pixels = np.full(shape, np.nan)
                reproject(
                    rasterio.band(ds, 1), pixels,
                    src_nodata=ds.nodata, dst_nodata=np.nan,
                    dst_transform=transform, dst_crs="EPSG:3857",
                    resampling=Resampling.nearest,
                    # Exact coordinate transforms for each target pixel center.
                    ERROR_THRESHOLD=0.0,
                )
                yield pixels


def run_grid(directory):
    grid = json.loads((directory / "grid.json").read_text())
    shape = (grid["height"], grid["width"])
    transform = from_bounds(*grid["bounds"], grid["width"], grid["height"])
    total = np.zeros(shape, dtype="float64")
    count = np.zeros(shape, dtype="uint16")
    lowest = np.full(shape, np.inf)
    highest = np.full(shape, -np.inf)
    last = np.full(shape, np.nan)
    # Keys below 25 are invalid. Clipping deliberately ties distinct source
    # values in both tails; later scenes replace earlier equal-key winners.
    best_max, best_min = np.full(shape, np.nan), np.full(shape, np.nan)
    max_key, min_key = np.full(shape, -np.inf), np.full(shape, np.inf)
    max_scene, min_scene = np.full(shape, -1), np.full(shape, -1)
    stack = np.stack(list(inputs(directory, shape, transform)))
    for t, scene in enumerate(stack):
        valid = np.isfinite(scene)
        np.add(total, scene, where=valid, out=total)
        count += valid
        np.minimum(lowest, scene, where=valid, out=lowest)
        np.maximum(highest, scene, where=valid, out=highest)
        last[valid] = scene[valid]
        key = np.full(shape, np.nan, dtype="float32")
        np.sqrt(scene - 25, out=key, where=valid & (scene >= 25))
        np.clip(key, 1, 3, out=key)
        wins = key >= max_key
        max_scene[wins] = t
        max_key[wins], best_max[wins] = key[wins], scene[wins]
        wins = key <= min_key
        min_scene[wins] = t
        min_key[wins], best_min[wins] = key[wins], scene[wins]
    valid = count > 0
    mean = np.divide(total, count, out=np.full(shape, np.nan), where=valid)
    outputs = {"first_valid": last, "best": last, "min": lowest, "max": highest,
               "count": count, "mean": mean, "best_max": best_max, "best_min": best_min}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        outputs["median"] = np.nanmedian(stack, axis=0)
        for name, q in [("p0", 0), ("p25", 0.25), ("p50", 0.5), ("p75", 0.75),
                        ("p90", 0.9), ("p100", 1)]:
            outputs[name] = np.nanquantile(stack, float(np.float32(q)), axis=0, method="linear")
    for name, values in outputs.items():
        # The "best" fixture uses a constant key, so its ties use canonical last-valid.
        bits = values.astype("<f4").view("<u4")
        expected = np.where(valid & np.isfinite(values), bits ^ np.uint32(0x7f800000), np.uint32(0))
        actual = np.fromfile(directory / f"{name}.r32ui", dtype="<u4").reshape(shape)
        bad = np.argwhere(actual != expected)
        if bad.size:
            y, x = bad[0]
            raise AssertionError(
                f"{directory.name}/{name}: {len(bad)} mismatches, first at ({x},{y}): "
                f"engine={actual[y, x]:#010x} GDAL/NumPy={expected[y, x]:#010x}"
            )
        print(f"{directory.name}/{name}: {actual.size} identical words")
    for name, winners in [("best_max", max_scene), ("best_min", min_scene)]:
        ids, pixels = np.unique(winners[winners >= 0], return_counts=True)
        print(f"{directory.name}/{name}: {len(ids)} distinct winning scenes in block, "
              f"pixel counts {dict(zip(ids.tolist(), pixels.tolist()))}")
    return count.size * len(outputs)


def main():
    repo = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="rastergeist-composite-") as tmp:
        subprocess.run(
            ["cargo", "test", "--locked", "-p", "rg-sim", "--lib",
             "composite_tests::export_composite_oracle", "--", "--ignored", "--exact"],
            cwd=repo, env=dict(os.environ, RASTERGEIST_ORACLE_DIR=tmp), check=True,
        )
        words = sum(run_grid(Path(tmp) / label) for label in ["native", "cross_utm"])
    print(f"{words} exact R32UI words · GDAL {rasterio.__gdal_version__} · NumPy {np.__version__}")


if __name__ == "__main__":
    main()

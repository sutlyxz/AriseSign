#!/usr/bin/env python3
"""Inspect an extracted .npy dataset directory and write a JSON summary report."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def to_posix_rel(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    return rel.as_posix()


def inspect_dataset(dataset_dir: Path, max_files: int = 300) -> dict[str, Any]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset_dir}")

    ext_counts: Counter[str] = Counter()
    npy_per_parent: Counter[str] = Counter()
    all_npy_files: list[Path] = []
    total_files = 0

    for dirpath, _dirnames, filenames in os.walk(dataset_dir):
        dir_path = Path(dirpath)
        rel_dir = to_posix_rel(dir_path, dataset_dir)
        for fname in filenames:
            total_files += 1
            fpath = dir_path / fname
            ext = fpath.suffix.lower() if fpath.suffix else "<no_ext>"
            ext_counts[ext] += 1
            if ext == ".npy":
                npy_per_parent[rel_dir] += 1
                all_npy_files.append(fpath)

    all_npy_files.sort(key=lambda p: to_posix_rel(p, dataset_dir))
    total_npy_found = len(all_npy_files)

    if max_files > 0:
        target_files = all_npy_files[:max_files]
    else:
        target_files = all_npy_files

    dtypes: Counter[str] = Counter()
    shapes: Counter[str] = Counter()
    feature_shapes: Counter[str] = Counter()

    seq_lens: list[int] = []
    global_min: float | None = None
    global_max: float | None = None
    zero_ratios: list[float] = []

    empty_files = 0
    nan_files = 0
    inf_files = 0
    valid_files = 0

    pickle_errors: list[dict[str, str]] = []
    load_errors: list[dict[str, str]] = []
    sample_preview: dict[str, Any] | None = None

    for fpath in target_files:
        rel_path = to_posix_rel(fpath, dataset_dir)
        try:
            arr = np.load(fpath, allow_pickle=False)
        except ValueError as exc:
            msg = str(exc)
            entry = {"file": rel_path, "error": msg}
            if "pickle" in msg.lower():
                pickle_errors.append(entry)
            else:
                load_errors.append(entry)
            continue
        except Exception as exc:
            load_errors.append({"file": rel_path, "error": f"{type(exc).__name__}: {exc}"})
            continue

        valid_files += 1
        dtypes[str(arr.dtype)] += 1
        shapes[str(tuple(arr.shape))] += 1
        feat_shape = tuple(arr.shape[1:]) if arr.ndim >= 1 else ()
        feature_shapes[str(feat_shape)] += 1

        if arr.ndim >= 1:
            seq_lens.append(int(arr.shape[0]))

        if arr.size == 0:
            empty_files += 1
            continue

        is_numeric = np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)
        if is_numeric:
            if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
                has_nan = bool(np.isnan(arr).any())
                has_inf = bool(np.isinf(arr).any())
                if has_nan:
                    nan_files += 1
                if has_inf:
                    inf_files += 1
                finite_vals = arr[np.isfinite(arr)]
            else:
                finite_vals = arr

            if finite_vals.size > 0:
                if np.issubdtype(finite_vals.dtype, np.complexfloating):
                    fmin = float(np.min(np.abs(finite_vals)))
                    fmax = float(np.max(np.abs(finite_vals)))
                else:
                    fmin = float(np.min(finite_vals))
                    fmax = float(np.max(finite_vals))
                global_min = fmin if global_min is None else min(global_min, fmin)
                global_max = fmax if global_max is None else max(global_max, fmax)

            zero_ratios.append(float(np.mean(arr == 0)))

        if sample_preview is None:
            first_frame = arr[0] if arr.ndim >= 1 else arr
            flat_vals = first_frame.reshape(-1)[:12].tolist()
            sample_preview = {
                "file": rel_path,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "first_frame_first_12_values": flat_vals,
            }

    seq_len_summary: dict[str, Any] | None = None
    if seq_lens:
        seq_len_summary = {
            "min": int(min(seq_lens)),
            "avg": round(sum(seq_lens) / len(seq_lens), 4),
            "max": int(max(seq_lens)),
        }

    value_min_max: dict[str, float] | None = None
    if global_min is not None and global_max is not None:
        value_min_max = {
            "min": global_min,
            "max": global_max,
        }

    zero_ratio_avg: float | None = None
    if zero_ratios:
        zero_ratio_avg = round(sum(zero_ratios) / len(zero_ratios), 6)

    sample_relative_paths = [to_posix_rel(p, dataset_dir) for p in target_files[:10]]

    report: dict[str, Any] = {
        "dataset_dir": str(dataset_dir.as_posix()),
        "total_files": total_files,
        "files_by_extension": dict(sorted(ext_counts.items())),
        "total_npy_files": total_npy_found,
        "npy_files_scanned": len(target_files),
        "max_files_limit": max_files,
        "npy_files_per_parent_folder": dict(sorted(npy_per_parent.items())),
        "valid_npy_files": valid_files,
        "pickle_error_count": len(pickle_errors),
        "pickle_errors_sample": pickle_errors[:20],
        "load_error_count": len(load_errors),
        "load_errors_sample": load_errors[:20],
        "dtypes": dict(dtypes.most_common()),
        "shapes_top15": dict(shapes.most_common(15)),
        "feature_shapes_top10": dict(feature_shapes.most_common(10)),
        "seq_len_min_avg_max": seq_len_summary,
        "value_min_max": value_min_max,
        "zero_ratio_avg": zero_ratio_avg,
        "empty_files": empty_files,
        "nan_files": nan_files,
        "inf_files": inf_files,
        "sample_relative_paths": sample_relative_paths,
        "sample_preview": sample_preview,
    }
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect an extracted .npy dataset and output a JSON summary."
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Path to the extracted dataset directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("ml/reports/npy_summary.json"),
        help="Output JSON report path (default: ml/reports/npy_summary.json).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=300,
        help="Maximum number of .npy files to load and inspect (0 = scan all, default: 300).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    args = parse_args(argv)

    report = inspect_dataset(args.dataset_dir, max_files=args.max_files)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Dataset dir       : {report['dataset_dir']}")
    print(f"Total files       : {report['total_files']} | Extensions: {report['files_by_extension']}")
    print(f"Total .npy files  : {report['total_npy_files']} | Scanned: {report['npy_files_scanned']}")
    print(
        f"Valid / PickleErr / LoadErr: "
        f"{report['valid_npy_files']} / {report['pickle_error_count']} / {report['load_error_count']}"
    )
    print(f"Dtypes            : {report['dtypes']}")
    print(f"Feature shapes    : {report['feature_shapes_top10']}")
    print(f"Seq len           : {report['seq_len_min_avg_max']}")
    print(f"Value min/max     : {report['value_min_max']}")
    print(f"Zero ratio avg    : {report['zero_ratio_avg']}")
    print(
        f"Empty / NaN / Inf : "
        f"{report['empty_files']} / {report['nan_files']} / {report['inf_files']}"
    )
    print(f"Report written to : {args.out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

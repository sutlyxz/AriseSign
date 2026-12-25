#!/usr/bin/env python3
"""Inspect a Thai Sign Language (TSL) video dataset directory.

Recursively scans files (UTF-8 safe for Thai directory/file names), summarizes
file extensions, per-folder video counts, CSV/JSON metadata previews, and OpenCV
video statistics (resolution, FPS, duration, corrupted files), then writes a
formatted UTF-8 JSON report.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback when tqdm is unavailable
    def tqdm(iterable: Any, **_kwargs: Any) -> Any:
        return iterable


VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".flv",
    ".wmv",
    ".m4v",
    ".mpg",
    ".mpeg",
}
METADATA_EXTENSIONS = {".csv", ".json"}
MAX_METADATA_PREVIEWS = 10


def configure_utf8_stdio() -> None:
    """Ensure stdout/stderr handle Thai UTF-8 text cleanly on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def to_posix_relpath(path: Path, root: Path) -> str:
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path
    return rel.as_posix()


def preview_csv(file_path: Path, root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": to_posix_relpath(file_path, root),
        "type": "csv",
    }
    try:
        with file_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.reader(f)
            headers = next(reader, None)
            row_count = 0
            sample_rows: list[list[str]] = []
            for row in reader:
                row_count += 1
                if len(sample_rows) < 3:
                    sample_rows.append(row)
        info["headers"] = headers or []
        info["num_columns"] = len(headers) if headers else 0
        info["num_rows"] = row_count
        info["sample_rows"] = sample_rows
    except Exception as exc:
        info["error"] = str(exc)
    return info


def preview_json(file_path: Path, root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": to_posix_relpath(file_path, root),
        "type": "json",
    }
    try:
        with file_path.open("r", encoding="utf-8-sig", errors="replace") as f:
            data = json.load(f)
        if isinstance(data, dict):
            keys = list(data.keys())
            info["structure"] = "object"
            info["num_keys"] = len(keys)
            info["keys_preview"] = keys[:30]
            info["value_counts"] = {
                k: len(data[k])
                for k in keys[:10]
                if isinstance(data[k], (list, dict))
            }
        elif isinstance(data, list):
            info["structure"] = "array"
            info["num_items"] = len(data)
            if data and isinstance(data[0], dict):
                info["first_item_keys"] = list(data[0].keys())[:30]
            elif data:
                info["first_item_type"] = type(data[0]).__name__
        else:
            info["structure"] = type(data).__name__
    except Exception as exc:
        info["error"] = str(exc)
    return info


def inspect_video(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return {"ok": False, "reason": "failed_to_open"}

    try:
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        ret, frame = cap.read()
        if not ret or frame is None:
            return {"ok": False, "reason": "failed_to_read_first_frame"}
        if width <= 0 or height <= 0:
            height, width = frame.shape[:2]
        duration_sec = (frame_count / fps) if (fps > 0 and frame_count > 0) else None
        return {
            "ok": True,
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration_sec": duration_sec,
        }
    except Exception as exc:
        return {"ok": False, "reason": f"exception: {exc}"}
    finally:
        cap.release()


def numeric_summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "mean": round(statistics.fmean(values), 4),
        "median": round(statistics.median(values), 4),
    }


def inspect_dataset(
    dataset_dir: Path, max_videos: int
) -> dict[str, Any]:
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    ext_counts: Counter[str] = Counter()
    videos_per_folder: Counter[str] = Counter()
    video_files: list[Path] = []
    metadata_files: list[Path] = []
    total_files = 0

    for item in sorted(dataset_dir.rglob("*")):
        if not item.is_file():
            continue
        total_files += 1
        ext = item.suffix.lower() if item.suffix else "(no_ext)"
        ext_counts[ext] += 1

        if ext in VIDEO_EXTENSIONS:
            video_files.append(item)
            parent_rel = to_posix_relpath(item.parent, dataset_dir)
            videos_per_folder[parent_rel] += 1
        elif ext in METADATA_EXTENSIONS and len(metadata_files) < MAX_METADATA_PREVIEWS:
            metadata_files.append(item)

    metadata_previews: list[dict[str, Any]] = []
    for meta_path in metadata_files:
        if meta_path.suffix.lower() == ".csv":
            metadata_previews.append(preview_csv(meta_path, dataset_dir))
        else:
            metadata_previews.append(preview_json(meta_path, dataset_dir))

    videos_to_inspect = (
        video_files if max_videos <= 0 else video_files[:max_videos]
    )
    resolution_counts: Counter[str] = Counter()
    fps_values: list[float] = []
    duration_values: list[float] = []
    frame_counts: list[float] = []
    corrupted_videos: list[dict[str, str]] = []
    valid_video_count = 0

    for video_path in tqdm(
        videos_to_inspect,
        desc="Inspecting videos",
        unit="video",
        disable=not sys.stderr.isatty(),
    ):
        result = inspect_video(video_path)
        if not result["ok"]:
            corrupted_videos.append(
                {
                    "path": to_posix_relpath(video_path, dataset_dir),
                    "reason": str(result.get("reason", "unknown")),
                }
            )
            continue

        valid_video_count += 1
        resolution_counts[f"{result['width']}x{result['height']}"] += 1
        if result["fps"] and result["fps"] > 0:
            fps_values.append(float(result["fps"]))
        if result["frame_count"] and result["frame_count"] > 0:
            frame_counts.append(float(result["frame_count"]))
        if result["duration_sec"] is not None:
            duration_values.append(float(result["duration_sec"]))

    summary: dict[str, Any] = {
        "dataset_dir": str(dataset_dir.resolve()),
        "total_files": total_files,
        "extensions": dict(ext_counts.most_common()),
        "total_videos_found": len(video_files),
        "num_video_folders": len(videos_per_folder),
        "videos_per_folder": dict(
            sorted(videos_per_folder.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
        "metadata_previews": metadata_previews,
        "video_inspection": {
            "max_videos_limit": max_videos,
            "inspected_count": len(videos_to_inspect),
            "valid_count": valid_video_count,
            "corrupted_count": len(corrupted_videos),
            "resolutions": dict(resolution_counts.most_common()),
            "fps": numeric_summary(fps_values),
            "frame_count": numeric_summary(frame_counts),
            "duration_sec": numeric_summary(duration_values),
            "total_inspected_duration_sec": round(sum(duration_values), 2)
            if duration_values
            else 0.0,
            "corrupted_files": corrupted_videos,
        },
    }
    return summary


def print_summary(summary: dict[str, Any], out_path: Path) -> None:
    vi = summary["video_inspection"]
    print("=" * 64)
    print("TSL Dataset Inspection Summary")
    print("=" * 64)
    print(f"Dataset dir       : {summary['dataset_dir']}")
    print(f"Total files       : {summary['total_files']}")
    print(f"Extensions        : {summary['extensions']}")
    print(
        f"Videos found      : {summary['total_videos_found']} "
        f"(across {summary['num_video_folders']} folders)"
    )
    print(
        f"Videos inspected  : {vi['inspected_count']} "
        f"(valid={vi['valid_count']}, corrupted={vi['corrupted_count']})"
    )
    print(f"Resolutions       : {vi['resolutions']}")
    if vi["fps"]:
        print(
            f"FPS               : min={vi['fps']['min']} / "
            f"median={vi['fps']['median']} / max={vi['fps']['max']}"
        )
    if vi["duration_sec"]:
        print(
            f"Duration (sec)    : min={vi['duration_sec']['min']} / "
            f"median={vi['duration_sec']['median']} / max={vi['duration_sec']['max']} "
            f"(total={vi['total_inspected_duration_sec']}s)"
        )
    print(f"Metadata previews : {len(summary['metadata_previews'])} file(s)")
    if summary["videos_per_folder"]:
        top_folders = list(summary["videos_per_folder"].items())[:5]
        print(f"Top folders       : {top_folders}")
    print(f"Report written to : {out_path.resolve()}")
    print("=" * 64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect a Thai Sign Language (TSL) video dataset directory."
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Path to the root dataset directory to inspect.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/dataset_summary.json"),
        help="Output JSON summary path (default: reports/dataset_summary.json).",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=300,
        help="Maximum number of videos to inspect via OpenCV (0 = scan all, default: 300).",
    )
    return parser.parse_args()


def main() -> int:
    configure_utf8_stdio()
    args = parse_args()
    summary = inspect_dataset(args.dataset_dir, args.max_videos)

    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print_summary(summary, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

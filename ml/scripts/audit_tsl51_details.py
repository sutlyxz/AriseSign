#!/usr/bin/env python3
"""Deep read-only schema and metadata audit for ml/data/raw/tsl_51/."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def stats_summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "avg": round(float(np.mean(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def infer_class_prefix(stem: str) -> str:
    # Remove trailing _<digits>
    m = re.sub(r"_\d+$", "", stem)
    return m


def audit_metadata_csvs(dataset_dir: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, str]]]]:
    meta_dir = dataset_dir / "metadata"
    results: dict[str, Any] = {}
    loaded_rows: dict[str, list[dict[str, str]]] = {}

    for name in ("expert_metadata.csv", "user_sign_metadata.csv", "sentence_metadata.csv"):
        fpath = meta_dir / name
        if not fpath.exists():
            results[name] = {"exists": False}
            loaded_rows[name] = []
            continue

        cols, rows = read_csv_rows(fpath)
        loaded_rows[name] = rows
        info: dict[str, Any] = {
            "exists": True,
            "path": fpath.relative_to(dataset_dir).as_posix(),
            "columns": cols,
            "num_columns": len(cols),
            "total_rows": len(rows),
            "sample_rows_5": rows[:5],
        }

        if name == "expert_metadata.csv":
            sign_id_counts = Counter(r.get("sign_id", "") for r in rows)
            sign_clean_counts = Counter(r.get("sign_clean", "") for r in rows)
            signer_counts = Counter(r.get("signer_name", "") for r in rows)
            source_counts = Counter(r.get("source", "") for r in rows)
            source_group_counts = Counter(r.get("source_group", "") for r in rows)
            is_aug_counts = Counter(r.get("is_augmented", "") for r in rows)
            aug_type_counts = Counter(r.get("augmentation_type", "") for r in rows)
            status_counts = Counter(r.get("extraction_status", "") for r in rows)
            orig_vid_set = {r.get("original_video_id", "") for r in rows if r.get("original_video_id", "")}

            orig_rows = [r for r in rows if str(r.get("is_augmented", "")).strip().lower() == "false"]
            aug_rows = [r for r in rows if str(r.get("is_augmented", "")).strip().lower() == "true"]

            orig_per_class = Counter(r.get("sign_id", "") for r in orig_rows)
            aug_per_class = Counter(r.get("sign_id", "") for r in aug_rows)

            signer_breakdown: dict[str, dict[str, Any]] = {}
            by_signer: dict[str, list[dict[str, str]]] = defaultdict(list)
            for r in rows:
                s = r.get("signer_name", "") or "<EMPTY>"
                by_signer[s].append(r)

            for s, s_rows in sorted(by_signer.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                s_orig = [r for r in s_rows if str(r.get("is_augmented", "")).strip().lower() == "false"]
                signer_breakdown[s] = {
                    "total_rows": len(s_rows),
                    "original_rows": len(s_orig),
                    "augmented_rows": len(s_rows) - len(s_orig),
                    "unique_sign_ids": len({r.get("sign_id", "") for r in s_rows}),
                    "unique_original_videos": len({r.get("original_video_id", "") for r in s_rows}),
                    "sources": dict(Counter(r.get("source", "") for r in s_rows)),
                    "source_groups": dict(Counter(r.get("source_group", "") for r in s_rows)),
                }

            all_classes = sorted(sign_id_counts.keys())
            per_class_detail: dict[str, dict[str, int]] = {}
            for cls in all_classes:
                cls_rows = [r for r in rows if r.get("sign_id", "") == cls]
                per_class_detail[cls] = {
                    "total": sign_id_counts[cls],
                    "original": orig_per_class.get(cls, 0),
                    "augmented": aug_per_class.get(cls, 0),
                    "unique_original_videos": len({r.get("original_video_id", "") for r in cls_rows}),
                    "unique_non_empty_signers": len({r.get("signer_name", "") for r in cls_rows if r.get("signer_name", "")}),
                }

            info["distributions"] = {
                "unique_sign_id_count": len(sign_id_counts),
                "unique_sign_clean_count": len(sign_clean_counts),
                "unique_original_video_id_count": len(orig_vid_set),
                "is_augmented": dict(is_aug_counts.most_common()),
                "augmentation_type": dict(aug_type_counts.most_common()),
                "source": dict(source_counts.most_common()),
                "source_group": dict(source_group_counts.most_common()),
                "extraction_status": dict(status_counts.most_common()),
                "signer_name_counts": dict(signer_counts.most_common()),
            }
            info["rows_per_class_summary"] = {
                "all_rows": stats_summary([sign_id_counts[c] for c in all_classes]),
                "original_rows": stats_summary([orig_per_class.get(c, 0) for c in all_classes]),
                "augmented_rows": stats_summary([aug_per_class.get(c, 0) for c in all_classes]),
            }
            info["signer_independent_breakdown"] = signer_breakdown
            info["per_class_detail"] = per_class_detail

        elif name == "user_sign_metadata.csv":
            sign_id_counts = Counter(r.get("sign_id", "") for r in rows)
            sign_clean_counts = Counter(r.get("sign_clean", "") for r in rows)
            source_counts = Counter(r.get("source", "") for r in rows)
            subset_counts = Counter(r.get("subset", "") for r in rows)
            rec_var_counts = Counter(r.get("recording_variation", "") for r in rows)
            status_counts = Counter(r.get("extraction_status", "") for r in rows)

            info["distributions"] = {
                "unique_sign_id_count": len(sign_id_counts),
                "unique_sign_clean_count": len(sign_clean_counts),
                "source": dict(source_counts.most_common()),
                "subset": dict(subset_counts.most_common()),
                "recording_variation": dict(rec_var_counts.most_common()),
                "extraction_status": dict(status_counts.most_common()),
            }
            info["rows_per_class_summary"] = stats_summary(list(sign_id_counts.values()))
            info["per_class_counts"] = dict(sorted(sign_id_counts.items()))

        elif name == "sentence_metadata.csv":
            sent_id_counts = Counter(r.get("sentence_id", "") for r in rows)
            rec_var_counts = Counter(r.get("recording_variation", "") for r in rows)
            source_counts = Counter(r.get("source", "") for r in rows)
            status_counts = Counter(r.get("extraction_status", "") for r in rows)

            sign_freq_by_row: Counter[str] = Counter()
            sign_freq_by_pattern: Counter[str] = Counter()

            for r in rows:
                sid = r.get("sentence_id", "")
                if sid:
                    for tok in sid.split("__"):
                        tok = tok.strip()
                        if tok:
                            sign_freq_by_row[tok] += 1

            for sid in sent_id_counts.keys():
                if sid:
                    for tok in sid.split("__"):
                        tok = tok.strip()
                        if tok:
                            sign_freq_by_pattern[tok] += 1

            info["distributions"] = {
                "unique_sentence_id_count": len(sent_id_counts),
                "recording_variation": dict(rec_var_counts.most_common()),
                "source": dict(source_counts.most_common()),
                "extraction_status": dict(status_counts.most_common()),
            }
            info["core_sign_classes_in_sentences"] = {
                "unique_count": len(sign_freq_by_pattern),
                "frequency_across_unique_patterns": dict(sign_freq_by_pattern.most_common()),
                "frequency_across_all_rows": dict(sign_freq_by_row.most_common()),
            }

        results[name] = info

    return results, loaded_rows


def audit_file_vs_metadata(
    dataset_dir: Path,
    loaded_rows: dict[str, list[dict[str, str]]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}

    pairs = [
        ("user_sign", "landmarks/user_sign", "videos/user_sign", "user_sign_metadata.csv"),
        ("user_sentence", "landmarks/user_sentence", "videos/user_sentence", "sentence_metadata.csv"),
    ]

    for key, lm_rel, vid_rel, meta_name in pairs:
        lm_dir = dataset_dir / lm_rel
        vid_dir = dataset_dir / vid_rel
        csv_stems = {p.stem for p in lm_dir.glob("*.csv")} if lm_dir.exists() else set()
        mp4_stems = {p.stem for p in vid_dir.glob("*.mp4")} if vid_dir.exists() else set()

        meta_rows = loaded_rows.get(meta_name, [])
        meta_video_ids = [r.get("video_id", "").strip() for r in meta_rows]
        meta_vid_set = set(meta_video_ids)
        meta_lm_stems = {
            Path(r.get("landmark_path", "").strip()).stem
            for r in meta_rows
            if r.get("landmark_path", "").strip()
        }

        matched_csv = csv_stems & meta_vid_set
        only_on_disk_csv = sorted(csv_stems - meta_vid_set)
        only_in_meta = sorted(meta_vid_set - csv_stems)

        disk_only_prefix_counts = Counter(infer_class_prefix(s) for s in only_on_disk_csv)

        out[key] = {
            "disk_csv_count": len(csv_stems),
            "disk_mp4_count": len(mp4_stems),
            "disk_csv_equals_mp4_stems": csv_stems == mp4_stems,
            "disk_csv_minus_mp4_count": len(csv_stems - mp4_stems),
            "disk_mp4_minus_csv_count": len(mp4_stems - csv_stems),
            "metadata_row_count": len(meta_rows),
            "metadata_unique_video_id_count": len(meta_vid_set),
            "metadata_unique_landmark_stem_count": len(meta_lm_stems),
            "matched_count": len(matched_csv),
            "only_on_disk_count": len(only_on_disk_csv),
            "only_on_disk_sample_15": [f"{s}.csv" for s in only_on_disk_csv[:15]],
            "only_on_disk_inferred_prefix_counts": dict(disk_only_prefix_counts.most_common()),
            "only_in_metadata_count": len(only_in_meta),
            "only_in_metadata_sample_15": only_in_meta[:15],
        }

    return out


def classify_landmark_column(col: str) -> str:
    if col in ("frame", "t_ms"):
        return "meta"
    if col.startswith("lh_"):
        return "left_hand"
    if col.startswith("rh_"):
        return "right_hand"
    if any(col.startswith(p) for p in ("l_shoulder_", "r_shoulder_", "l_elbow_", "r_elbow_", "l_wrist_", "r_wrist_")):
        return "pose"
    if any(col.startswith(p) for p in ("lbrow_", "rbrow_", "mouth_")):
        return "face"
    return "other"


def audit_landmarks_and_zips(dataset_dir: Path) -> dict[str, Any]:
    us_dir = dataset_dir / "landmarks" / "user_sign"
    sent_dir = dataset_dir / "landmarks" / "user_sentence"

    us_files = sorted(us_dir.glob("*.csv"))
    sent_files = sorted(sent_dir.glob("*.csv"))

    # Pick 3 samples from user_sign (include null_act if present) + 1 from user_sentence
    sample_us: list[Path] = []
    null_candidates = [p for p in us_files if "null_act" in p.name]
    if null_candidates:
        sample_us.append(null_candidates[0])
    for p in us_files:
        if p not in sample_us:
            sample_us.append(p)
        if len(sample_us) >= 3:
            break

    sample_files = sample_us + (sent_files[:1] if sent_files else [])
    sample_previews: list[dict[str, Any]] = []
    reference_header: list[str] = []

    for sp in sample_files:
        with sp.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            hdr = next(reader, [])
            rows_sample = []
            row_count = 0
            for r in reader:
                row_count += 1
                if len(rows_sample) < 2:
                    rows_sample.append(r[:12])
        if not reference_header:
            reference_header = hdr
        sample_previews.append(
            {
                "path": sp.relative_to(dataset_dir).as_posix(),
                "num_columns": len(hdr),
                "num_rows": row_count,
                "first_2_rows_first_12_cols": rows_sample,
            }
        )

    grouped_columns: dict[str, list[str]] = defaultdict(list)
    for col in reference_header:
        grouped_columns[classify_landmark_column(col)].append(col)

    # Scan all 638 user_sign CSVs for row counts, empty/NaN/zero ratios, value ranges, and mirroring
    col_indices_by_group: dict[str, list[int]] = defaultdict(list)
    for idx, col in enumerate(reference_header):
        grp = classify_landmark_column(col)
        if grp != "meta":
            col_indices_by_group[grp].append(idx)

    # Specific coordinate columns for mirroring check
    col_to_idx = {c: i for i, c in enumerate(reference_header)}
    mirror_pairs = [
        ("l_shoulder_x", "r_shoulder_x"),
        ("l_elbow_x", "r_elbow_x"),
        ("l_wrist_x", "r_wrist_x"),
        ("lbrow_outer_x", "rbrow_outer_x"),
        ("lbrow_inner_x", "rbrow_inner_x"),
        ("mouth_left_x", "mouth_right_x"),
    ]
    mirror_stats: dict[str, dict[str, Any]] = {
        f"{a}_vs_{b}": {"a_vals": [], "b_vals": [], "a_gt_b": 0, "total_valid": 0}
        for a, b in mirror_pairs
    }

    group_accum: dict[str, dict[str, Any]] = {}
    for grp in col_indices_by_group:
        group_accum[grp] = {
            "total_cells": 0,
            "missing_or_nan_cells": 0,
            "zero_cells": 0,
            "min": None,
            "max": None,
        }

    row_counts: list[int] = []
    empty_files: list[str] = []
    header_mismatch_files: list[str] = []
    files_with_missing_values = 0
    files_with_literal_nan = 0

    for fp in us_files:
        with fp.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            hdr = next(reader, [])
            if hdr != reference_header:
                header_mismatch_files.append(fp.name)
                continue
            rows_raw = list(reader)

        row_counts.append(len(rows_raw))
        if not rows_raw:
            empty_files.append(fp.name)
            continue

        file_has_missing = False
        file_has_nan = False

        # Parse numeric values cleanly per group
        for r in rows_raw:
            if len(r) != len(reference_header):
                continue
            for grp, indices in col_indices_by_group.items():
                acc = group_accum[grp]
                for idx in indices:
                    acc["total_cells"] += 1
                    cell = r[idx].strip()
                    if cell == "":
                        acc["missing_or_nan_cells"] += 1
                        file_has_missing = True
                        continue
                    try:
                        val = float(cell)
                    except ValueError:
                        acc["missing_or_nan_cells"] += 1
                        file_has_missing = True
                        continue
                    if np.isnan(val) or np.isinf(val):
                        acc["missing_or_nan_cells"] += 1
                        file_has_nan = True
                        continue
                    if val == 0.0:
                        acc["zero_cells"] += 1
                    if acc["min"] is None or val < acc["min"]:
                        acc["min"] = val
                    if acc["max"] is None or val > acc["max"]:
                        acc["max"] = val

            for a, b in mirror_pairs:
                ia, ib = col_to_idx.get(a), col_to_idx.get(b)
                if ia is None or ib is None:
                    continue
                sa, sb = r[ia].strip(), r[ib].strip()
                if sa and sb:
                    try:
                        va, vb = float(sa), float(sb)
                        if not (np.isnan(va) or np.isnan(vb)):
                            st = mirror_stats[f"{a}_vs_{b}"]
                            st["a_vals"].append(va)
                            st["b_vals"].append(vb)
                            st["total_valid"] += 1
                            if va > vb:
                                st["a_gt_b"] += 1
                    except ValueError:
                        pass

        if file_has_missing:
            files_with_missing_values += 1
        if file_has_nan:
            files_with_literal_nan += 1

    group_summary: dict[str, Any] = {}
    for grp, acc in group_accum.items():
        tot = acc["total_cells"]
        valid = tot - acc["missing_or_nan_cells"]
        group_summary[grp] = {
            "num_columns": len(col_indices_by_group[grp]),
            "total_cells": tot,
            "missing_or_nan_ratio": round(acc["missing_or_nan_cells"] / tot, 6) if tot else None,
            "zero_ratio_over_all_cells": round(acc["zero_cells"] / tot, 6) if tot else None,
            "zero_ratio_over_valid_cells": round(acc["zero_cells"] / valid, 6) if valid else None,
            "min": round(acc["min"], 6) if acc["min"] is not None else None,
            "max": round(acc["max"], 6) if acc["max"] is not None else None,
        }

    mirror_summary: dict[str, Any] = {}
    for pair_key, st in mirror_stats.items():
        tot = st["total_valid"]
        if tot > 0:
            a_arr = np.asarray(st["a_vals"], dtype=np.float64)
            b_arr = np.asarray(st["b_vals"], dtype=np.float64)
            mirror_summary[pair_key] = {
                "valid_frames": tot,
                "left_mean": round(float(np.mean(a_arr)), 5),
                "right_mean": round(float(np.mean(b_arr)), 5),
                "left_median": round(float(np.median(a_arr)), 5),
                "right_median": round(float(np.median(b_arr)), 5),
                "pct_left_gt_right": round(100.0 * st["a_gt_b"] / tot, 2),
            }

    # In-memory inspection of the 3 expert_*.zip archives
    zip_reports: dict[str, Any] = {}
    lm_root = dataset_dir / "landmarks"
    for zpath in sorted(lm_root.glob("expert_*.zip")):
        with zipfile.ZipFile(zpath, "r") as zf:
            infos = zf.infolist()
            file_infos = [zi for zi in infos if not zi.is_dir()]
            dir_infos = [zi for zi in infos if zi.is_dir()]

            ext_counts: Counter[str] = Counter()
            top_folders: Counter[str] = Counter()
            sample_csv_entry = None

            for zi in file_infos:
                parts = zi.filename.split("/")
                top_key = parts[0] if len(parts) > 1 else "<root_file>"
                top_folders[top_key] += 1
                ext = Path(zi.filename).suffix.lower() or "<no_ext>"
                ext_counts[ext] += 1
                if sample_csv_entry is None and ext == ".csv":
                    sample_csv_entry = zi.filename

            sample_csv_info: dict[str, Any] | None = None
            if sample_csv_entry is not None:
                with zf.open(sample_csv_entry, "r") as raw_fh:
                    text_fh = io.TextIOWrapper(raw_fh, encoding="utf-8-sig", newline="")
                    reader = csv.reader(text_fh)
                    zhdr = next(reader, [])
                    zrow1 = next(reader, [])
                    sample_csv_info = {
                        "entry": sample_csv_entry,
                        "num_columns": len(zhdr),
                        "matches_user_sign_176_schema": zhdr == reference_header,
                        "header_first_10": zhdr[:10],
                        "header_last_10": zhdr[-10:],
                        "first_data_row_first_12": zrow1[:12],
                    }
                    # Check shoulder x on first non-empty frame
                    if zhdr == reference_header and len(zrow1) == len(zhdr):
                        lsx = zrow1[col_to_idx["l_shoulder_x"]].strip()
                        rsx = zrow1[col_to_idx["r_shoulder_x"]].strip()
                        sample_csv_info["first_row_shoulders_x"] = {
                            "l_shoulder_x": float(lsx) if lsx else None,
                            "r_shoulder_x": float(rsx) if rsx else None,
                        }

            zip_reports[zpath.name] = {
                "archive_size_mb": round(zpath.stat().st_size / (1024**2), 2),
                "total_entries": len(infos),
                "file_entries": len(file_infos),
                "dir_entries": len(dir_infos),
                "extensions": dict(ext_counts.most_common()),
                "top_folder_counts": dict(top_folders.most_common(15)),
                "sample_csv_check": sample_csv_info,
            }

    return {
        "schema_num_columns": len(reference_header),
        "schema_columns_exact_order": reference_header,
        "schema_columns_grouped": {k: {"count": len(v), "columns": v} for k, v in grouped_columns.items()},
        "sample_files": sample_previews,
        "user_sign_all_csv_audit": {
            "total_csv_files": len(us_files),
            "empty_files_count": len(empty_files),
            "empty_files": empty_files[:20],
            "header_mismatch_count": len(header_mismatch_files),
            "header_mismatch_files": header_mismatch_files[:20],
            "files_with_empty_cells": files_with_missing_values,
            "files_with_literal_nan_or_inf": files_with_literal_nan,
            "row_counts_summary": stats_summary([float(x) for x in row_counts]),
            "landmark_group_stats": group_summary,
            "mirroring_check": mirror_summary,
        },
        "expert_zip_archives": zip_reports,
    }


def audit_isolated_videos(dataset_dir: Path, sample_size: int = 100) -> dict[str, Any]:
    vid_dir = dataset_dir / "videos" / "user_sign"
    all_vids = sorted(vid_dir.glob("*.mp4"))
    total = len(all_vids)

    if total <= sample_size:
        sampled = all_vids
    else:
        indices = np.linspace(0, total - 1, sample_size, dtype=int)
        sampled = [all_vids[i] for i in indices]

    durations: list[float] = []
    fps_list: list[float] = []
    frame_counts: list[float] = []
    resolutions: Counter[str] = Counter()
    corrupted: list[str] = []

    for vp in sampled:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            corrupted.append(vp.name)
            cap.release()
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fc = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()

        if fc <= 0 or fps <= 0:
            corrupted.append(vp.name)
            continue

        resolutions[f"{w}x{h}"] += 1
        fps_list.append(fps)
        frame_counts.append(fc)
        durations.append(fc / fps)

    return {
        "total_user_sign_videos": total,
        "sampled_count": len(sampled),
        "valid_count": len(durations),
        "corrupted_count": len(corrupted),
        "corrupted_files": corrupted,
        "resolutions": dict(resolutions.most_common()),
        "fps_summary": stats_summary(fps_list),
        "frame_count_summary": stats_summary(frame_counts),
        "duration_sec_summary": stats_summary(durations),
    }


def main() -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Deep read-only audit of tsl_51 dataset.")
    parser.add_argument(
        "dataset_dir",
        nargs="?",
        type=Path,
        default=Path("ml/data/raw/tsl_51"),
        help="Path to tsl_51 dataset directory (default: ml/data/raw/tsl_51).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("ml/reports/tsl51_deep_audit.json"),
        help="Output JSON report path (default: ml/reports/tsl51_deep_audit.json).",
    )
    args = parser.parse_args()

    meta_report, loaded_rows = audit_metadata_csvs(args.dataset_dir)
    discrepancy_report = audit_file_vs_metadata(args.dataset_dir, loaded_rows)
    landmark_report = audit_landmarks_and_zips(args.dataset_dir)
    video_report = audit_isolated_videos(args.dataset_dir, sample_size=100)

    report = {
        "dataset_dir": args.dataset_dir.as_posix(),
        "metadata_audit": meta_report,
        "file_vs_metadata_discrepancies": discrepancy_report,
        "landmark_and_zip_audit": landmark_report,
        "isolated_user_sign_video_audit": video_report,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print("=== TSL-51 DEEP AUDIT COMPLETE ===")
    print(f"Report written to: {args.out.as_posix()}")
    print("expert_metadata rows:", meta_report["expert_metadata.csv"]["total_rows"])
    print("user_sign_metadata rows:", meta_report["user_sign_metadata.csv"]["total_rows"])
    print("sentence_metadata rows:", meta_report["sentence_metadata.csv"]["total_rows"])
    print("user_sign disk vs meta:", discrepancy_report["user_sign"]["disk_csv_count"], "vs", discrepancy_report["user_sign"]["metadata_row_count"])
    print("user_sentence disk vs meta:", discrepancy_report["user_sentence"]["disk_csv_count"], "vs", discrepancy_report["user_sentence"]["metadata_row_count"])
    print("Landmark schema cols:", landmark_report["schema_num_columns"])
    print("Isolated video duration (sec):", video_report["duration_sec_summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

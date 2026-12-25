#!/usr/bin/env python3
"""Part B: Extract normalized 110-dim landmark features and build leakage-free Phase 2 splits."""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

EXCLUDED_FROM_SENTENCE_CORE = {"พรุ่งนี้_var_1", "ยาย_var_1", "อะไร_var_1"}

POSE_POINTS = [
    "l_shoulder",
    "r_shoulder",
    "l_elbow",
    "r_elbow",
    "l_wrist",
    "r_wrist",
]
FACE_POINTS = [
    "lbrow_outer",
    "lbrow_inner",
    "rbrow_inner",
    "rbrow_outer",
    "mouth_right",
    "mouth_left",
]


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def get_target_29_classes(sentence_rows: list[dict[str, str]]) -> list[str]:
    core_31: set[str] = set()
    for r in sentence_rows:
        sid = r.get("sentence_id", "").strip()
        if sid:
            for tok in sid.split("__"):
                tok = tok.strip()
                if tok:
                    core_31.add(tok)
    target = (core_31 - EXCLUDED_FROM_SENTENCE_CORE) | {"null_act"}
    return sorted(target)


def build_feature_spec() -> dict[str, Any]:
    pose_cols = [f"{p}_{ax}" for p in POSE_POINTS for ax in ("x", "y")]
    lh_cols = [f"lh_{ax}{i}" for i in range(21) for ax in ("x", "y")]
    rh_cols = [f"rh_{ax}{i}" for i in range(21) for ax in ("x", "y")]
    face_cols = [f"{p}_{ax}" for p in FACE_POINTS for ax in ("x", "y")]
    flag_cols = ["lh_present", "rh_present"]

    all_cols = pose_cols + lh_cols + rh_cols + face_cols + flag_cols
    assert len(all_cols) == 110

    return {
        "total_features": 110,
        "dtype": "float32",
        "unmirrored": True,
        "webcam_note": (
            "Dataset coordinates are unmirrored (anatomical l_shoulder_x > r_shoulder_x in 100% of frames). "
            "Frontend webcam frames must be fed unmirrored into MediaPipe before applying this normalization."
        ),
        "slices": {
            "pose_xy": [0, 12],
            "lh_xy": [12, 54],
            "rh_xy": [54, 96],
            "face_xy": [96, 108],
            "hand_present_flags": [108, 110],
        },
        "ablation_indices": {
            "no_face_98": list(range(0, 96)) + [108, 109],
            "with_face_110": list(range(0, 110)),
        },
        "normalization": {
            "anchor_center": "0.5 * (l_shoulder_xy + r_shoulder_xy)",
            "scale": "norm(l_shoulder_xy - r_shoulder_xy)",
            "scale_min_threshold": 1e-4,
            "scale_fallback": "clip_median_shoulder_dist -> 1.0",
            "center_fallback": "clip_median_center -> [0.5, 0.5]",
            "formula": "(pt_xy - anchor_center) / scale",
            "missing_value_fill": 0.0,
        },
        "feature_names": all_cols,
    }


def build_display_labels(
    target_29: list[str],
    expert_rows: list[dict[str, str]],
    user_rows: list[dict[str, str]],
) -> dict[str, str]:
    clean_map: dict[str, str] = {}
    for r in expert_rows + user_rows:
        sid = r.get("sign_id", "").strip()
        sc = r.get("sign_clean", "").strip()
        if sid in target_29 and sc and sid not in clean_map:
            clean_map[sid] = sc

    display: dict[str, str] = {}
    for sid in target_29:
        if sid == "ฉัน_var_1":
            display[sid] = "ฉัน (ทั่วไป)"
        elif sid == "ฉัน_var_2":
            display[sid] = "ฉัน (คนสนิท)"
        elif sid == "null_act":
            display[sid] = "ว่าง / ไม่ใช่ท่าภาษามือ"
        elif sid in clean_map:
            display[sid] = clean_map[sid]
        else:
            display[sid] = re.sub(r"_var_\d+$", "", sid)
    return display


def parse_float_or_none(cell: str) -> float | None:
    s = cell.strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if not np.isfinite(v):
        return None
    return v


def extract_110_features(
    header: list[str],
    rows: list[list[str]],
) -> tuple[np.ndarray, dict[str, Any]]:
    c2i = {c: i for i, c in enumerate(header)}

    pose_pairs = [(c2i[f"{p}_x"], c2i[f"{p}_y"]) for p in POSE_POINTS]
    lh_pairs = [(c2i[f"lh_x{i}"], c2i[f"lh_y{i}"]) for i in range(21)]
    rh_pairs = [(c2i[f"rh_x{i}"], c2i[f"rh_y{i}"]) for i in range(21)]
    face_pairs = [(c2i[f"{p}_x"], c2i[f"{p}_y"]) for p in FACE_POINTS]

    ls_x_i, ls_y_i = c2i["l_shoulder_x"], c2i["l_shoulder_y"]
    rs_x_i, rs_y_i = c2i["r_shoulder_x"], c2i["r_shoulder_y"]

    n_frames = len(rows)
    if n_frames == 0:
        return np.zeros((0, 110), dtype=np.float32), {
            "shoulder_scale_fallback_frames": 0,
            "shoulder_center_fallback_frames": 0,
            "face_missing_frames": 0,
            "nan_inf_fixed": False,
            "lh_present_ratio": 0.0,
            "rh_present_ratio": 0.0,
        }

    # Pass 1: collect valid shoulder centers and distances for clip-level fallback
    valid_centers: list[tuple[float, float]] = []
    valid_scales: list[float] = []
    frame_shoulders: list[tuple[tuple[float, float] | None, float | None]] = []

    for r in rows:
        lsx = parse_float_or_none(r[ls_x_i])
        lsy = parse_float_or_none(r[ls_y_i])
        rsx = parse_float_or_none(r[rs_x_i])
        rsy = parse_float_or_none(r[rs_y_i])
        if lsx is not None and lsy is not None and rsx is not None and rsy is not None:
            cx = 0.5 * (lsx + rsx)
            cy = 0.5 * (lsy + rsy)
            dist = float(np.hypot(lsx - rsx, lsy - rsy))
            valid_centers.append((cx, cy))
            if dist >= 1e-4:
                valid_scales.append(dist)
                frame_shoulders.append(((cx, cy), dist))
            else:
                frame_shoulders.append(((cx, cy), None))
        else:
            frame_shoulders.append((None, None))

    clip_median_scale = float(np.median(valid_scales)) if valid_scales else 1.0
    if valid_centers:
        clip_median_center = (
            float(np.median([c[0] for c in valid_centers])),
            float(np.median([c[1] for c in valid_centers])),
        )
    else:
        clip_median_center = (0.5, 0.5)

    out = np.zeros((n_frames, 110), dtype=np.float32)
    scale_fallbacks = 0
    center_fallbacks = 0
    face_missing_frames = 0
    lh_present_frames = 0
    rh_present_frames = 0

    for t, r in enumerate(rows):
        center, scale = frame_shoulders[t]
        if center is None:
            center = clip_median_center
            center_fallbacks += 1
        if scale is None:
            scale = clip_median_scale
            scale_fallbacks += 1
        cx, cy = center
        inv_scale = 1.0 / scale

        # Pose (0..11)
        for j, (ix, iy) in enumerate(pose_pairs):
            vx = parse_float_or_none(r[ix])
            vy = parse_float_or_none(r[iy])
            if vx is not None and vy is not None:
                out[t, 2 * j] = (vx - cx) * inv_scale
                out[t, 2 * j + 1] = (vy - cy) * inv_scale

        # Left hand (12..53)
        lh_any = False
        for j, (ix, iy) in enumerate(lh_pairs):
            vx = parse_float_or_none(r[ix])
            vy = parse_float_or_none(r[iy])
            if vx is not None and vy is not None:
                out[t, 12 + 2 * j] = (vx - cx) * inv_scale
                out[t, 12 + 2 * j + 1] = (vy - cy) * inv_scale
                lh_any = True
        if lh_any:
            out[t, 108] = 1.0
            lh_present_frames += 1

        # Right hand (54..95)
        rh_any = False
        for j, (ix, iy) in enumerate(rh_pairs):
            vx = parse_float_or_none(r[ix])
            vy = parse_float_or_none(r[iy])
            if vx is not None and vy is not None:
                out[t, 54 + 2 * j] = (vx - cx) * inv_scale
                out[t, 54 + 2 * j + 1] = (vy - cy) * inv_scale
                rh_any = True
        if rh_any:
            out[t, 109] = 1.0
            rh_present_frames += 1

        # Face (96..107)
        face_missing_this_frame = False
        for j, (ix, iy) in enumerate(face_pairs):
            vx = parse_float_or_none(r[ix])
            vy = parse_float_or_none(r[iy])
            if vx is not None and vy is not None:
                out[t, 96 + 2 * j] = (vx - cx) * inv_scale
                out[t, 96 + 2 * j + 1] = (vy - cy) * inv_scale
            else:
                face_missing_this_frame = True
        if face_missing_this_frame:
            face_missing_frames += 1

    nan_inf_fixed = False
    if not np.isfinite(out).all():
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        nan_inf_fixed = True

    stats = {
        "shoulder_scale_fallback_frames": scale_fallbacks,
        "shoulder_center_fallback_frames": center_fallbacks,
        "face_missing_frames": face_missing_frames,
        "nan_inf_fixed": nan_inf_fixed,
        "lh_present_ratio": round(lh_present_frames / n_frames, 4),
        "rh_present_ratio": round(rh_present_frames / n_frames, 4),
    }
    return out, stats


def safe_filename_part(text: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", text.strip())


def source_prefix(row: dict[str, str], is_user: bool) -> str:
    if is_user:
        return "user"
    sn = row.get("signer_name", "").strip()
    if sn == "expert_02":
        return "exp02"
    if sn == "expert_01":
        return "exp01"
    return "scraped"


def main() -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Part B: Prepare Phase 2 TSL-51 processed dataset.")
    parser.add_argument(
        "dataset_dir",
        nargs="?",
        type=Path,
        default=Path("ml/data/raw/tsl_51"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("ml/data/processed"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    args = parser.parse_args()

    meta_dir = args.dataset_dir / "metadata"
    expert_rows = read_csv_dicts(meta_dir / "expert_metadata.csv")
    user_rows = read_csv_dicts(meta_dir / "user_sign_metadata.csv")
    sentence_rows = read_csv_dicts(meta_dir / "sentence_metadata.csv")

    target_29 = get_target_29_classes(sentence_rows)
    target_set = set(target_29)
    assert len(target_29) == 29

    class_to_index = {cls: idx for idx, cls in enumerate(target_29)}
    index_to_class = {str(idx): cls for idx, cls in enumerate(target_29)}
    display_labels = build_display_labels(target_29, expert_rows, user_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    landmarks_out_dir = args.out_dir / "landmarks"
    landmarks_out_dir.mkdir(parents=True, exist_ok=True)

    # Save labels.json and feature_spec.json
    labels_doc = {
        "num_classes": len(target_29),
        "classes": target_29,
        "index_to_class": index_to_class,
        "class_to_index": class_to_index,
        "class_to_display_th": display_labels,
    }
    with (args.out_dir / "labels.json").open("w", encoding="utf-8") as fh:
        json.dump(labels_doc, fh, ensure_ascii=False, indent=2)

    feature_spec = build_feature_spec()
    with (args.out_dir / "feature_spec.json").open("w", encoding="utf-8") as fh:
        json.dump(feature_spec, fh, ensure_ascii=False, indent=2)

    # Filter expert original rows (is_augmented == False, extraction_status == ok, label in target_29)
    expert_selected = [
        r
        for r in expert_rows
        if str(r.get("is_augmented", "")).strip().lower() == "false"
        and r.get("extraction_status", "").strip().lower() == "ok"
        and r.get("sign_id", "").strip() in target_set
    ]

    # Filter user_sign rows (extraction_status == ok, label in target_29)
    user_selected = [
        r
        for r in user_rows
        if r.get("extraction_status", "").strip().lower() == "ok"
        and r.get("sign_id", "").strip() in target_set
    ]

    # Stratified split for expert originals grouped by original_video_id (per class)
    rng = random.Random(args.seed)
    expert_by_class_orig: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for r in expert_selected:
        cls = r["sign_id"].strip()
        oid = r["original_video_id"].strip()
        expert_by_class_orig[cls][oid].append(r)

    orig_id_to_split: dict[str, str] = {}
    for cls in target_29:
        orig_ids = sorted(expert_by_class_orig[cls].keys())
        rng.shuffle(orig_ids)
        n_val = max(1, int(round(len(orig_ids) * args.val_ratio)))
        if n_val >= len(orig_ids):
            n_val = max(1, len(orig_ids) - 1)
        val_ids = set(orig_ids[:n_val])
        for oid in orig_ids:
            orig_id_to_split[oid] = "val" if oid in val_ids else "train"

    # Open the 3 expert zips once in-memory
    lm_root = args.dataset_dir / "landmarks"
    zip_handles = {
        "primary_collection_02": zipfile.ZipFile(lm_root / "expert_primary_02.zip", "r"),
        "primary_collection_03": zipfile.ZipFile(lm_root / "expert_primary_03.zip", "r"),
        "web-scraped": zipfile.ZipFile(lm_root / "expert_scraped.zip", "r"),
    }
    zip_name_sets = {k: set(zf.namelist()) for k, zf in zip_handles.items()}

    def read_expert_csv(row: dict[str, str]) -> tuple[list[str], list[list[str]]]:
        src = row.get("source", "").strip()
        sg = row.get("source_group", "").strip()
        lp = row.get("landmark_path", "").strip()
        base = f"landmarks/{Path(lp).name}"

        preferred_key = src if src in zip_handles else ("web-scraped" if sg == "web-scraped" else None)
        search_order = ([preferred_key] if preferred_key else []) + [
            k for k in zip_handles if k != preferred_key
        ]
        for k in search_order:
            names = zip_name_sets[k]
            entry = lp if lp in names else (base if base in names else None)
            if entry is not None:
                with zip_handles[k].open(entry, "r") as raw_fh:
                    text_fh = io.TextIOWrapper(raw_fh, encoding="utf-8-sig", newline="")
                    reader = csv.reader(text_fh)
                    hdr = next(reader, [])
                    rows_data = list(reader)
                return hdr, rows_data
        raise FileNotFoundError(f"Landmark CSV not found in any expert zip: {lp}")

    split_records: list[dict[str, Any]] = []
    seen_out_paths: set[str] = set()

    total_scale_fallbacks = 0
    total_center_fallbacks = 0
    files_with_scale_fallback = 0
    files_with_center_fallback = 0
    files_with_face_missing = 0
    files_with_nan_inf_fixed = 0
    total_frames_all = 0

    try:
        # Process expert originals
        for r in expert_selected:
            cls = r["sign_id"].strip()
            oid = r["original_video_id"].strip()
            vid = r["video_id"].strip()
            split_name = orig_id_to_split[oid]
            prefix = source_prefix(r, is_user=False)
            out_rel = f"landmarks/{cls}/{prefix}_{safe_filename_part(vid)}.npy"
            assert out_rel not in seen_out_paths, f"Filename collision: {out_rel}"
            seen_out_paths.add(out_rel)

            hdr, rows_data = read_expert_csv(r)
            arr, st = extract_110_features(hdr, rows_data)
            assert arr.shape[0] > 0, f"Empty extracted array for {vid}"

            out_abs = args.out_dir / out_rel
            out_abs.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_abs, arr)

            total_frames_all += int(arr.shape[0])
            total_scale_fallbacks += st["shoulder_scale_fallback_frames"]
            total_center_fallbacks += st["shoulder_center_fallback_frames"]
            if st["shoulder_scale_fallback_frames"] > 0:
                files_with_scale_fallback += 1
            if st["shoulder_center_fallback_frames"] > 0:
                files_with_center_fallback += 1
            if st["face_missing_frames"] > 0:
                files_with_face_missing += 1
            if st["nan_inf_fixed"]:
                files_with_nan_inf_fixed += 1

            sn = r.get("signer_name", "").strip() or "web-scraped"
            sg = r.get("source_group", "").strip()
            fps_val = r.get("fps_extracted", "").strip()

            split_records.append(
                {
                    "path": f"ml/data/processed/{out_rel}",
                    "label": cls,
                    "label_idx": class_to_index[cls],
                    "signer_name": sn,
                    "source_group": sg,
                    "original_video_id": oid,
                    "num_frames": int(arr.shape[0]),
                    "fps": fps_val,
                    "lh_present_ratio": st["lh_present_ratio"],
                    "rh_present_ratio": st["rh_present_ratio"],
                    "split": split_name,
                }
            )

        # Process user_sign rows
        for r in user_selected:
            cls = r["sign_id"].strip()
            vid = r["video_id"].strip()
            subset = r.get("subset", "").strip()
            assert subset in ("test", "calib"), f"Unexpected user_sign subset: {subset}"
            prefix = source_prefix(r, is_user=True)
            out_rel = f"landmarks/{cls}/{prefix}_{safe_filename_part(vid)}.npy"
            assert out_rel not in seen_out_paths, f"Filename collision: {out_rel}"
            seen_out_paths.add(out_rel)

            csv_path = args.dataset_dir / r["landmark_path"].strip()
            with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.reader(fh)
                hdr = next(reader, [])
                rows_data = list(reader)

            arr, st = extract_110_features(hdr, rows_data)
            assert arr.shape[0] > 0, f"Empty extracted array for {vid}"

            out_abs = args.out_dir / out_rel
            out_abs.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_abs, arr)

            total_frames_all += int(arr.shape[0])
            total_scale_fallbacks += st["shoulder_scale_fallback_frames"]
            total_center_fallbacks += st["shoulder_center_fallback_frames"]
            if st["shoulder_scale_fallback_frames"] > 0:
                files_with_scale_fallback += 1
            if st["shoulder_center_fallback_frames"] > 0:
                files_with_center_fallback += 1
            if st["face_missing_frames"] > 0:
                files_with_face_missing += 1
            if st["nan_inf_fixed"]:
                files_with_nan_inf_fixed += 1

            split_records.append(
                {
                    "path": f"ml/data/processed/{out_rel}",
                    "label": cls,
                    "label_idx": class_to_index[cls],
                    "signer_name": "user_01",
                    "source_group": "user-primary",
                    "original_video_id": vid,
                    "num_frames": int(arr.shape[0]),
                    "fps": r.get("fps_extracted", "").strip(),
                    "lh_present_ratio": st["lh_present_ratio"],
                    "rh_present_ratio": st["rh_present_ratio"],
                    "split": subset,
                }
            )
    finally:
        for zf in zip_handles.values():
            zf.close()

    # Leakage assertions
    train_oids = {rec["original_video_id"] for rec in split_records if rec["split"] == "train"}
    val_oids = {rec["original_video_id"] for rec in split_records if rec["split"] == "val"}
    assert len(train_oids & val_oids) == 0, "LEAKAGE: original_video_id overlap between train and val!"

    # Coverage assertions across all 4 splits
    crosstab: dict[str, Counter[str]] = {cls: Counter() for cls in target_29}
    split_totals: Counter[str] = Counter()
    for rec in split_records:
        crosstab[rec["label"]][rec["split"]] += 1
        split_totals[rec["split"]] += 1

    for sp in ("train", "val", "calib", "test"):
        missing = [cls for cls in target_29 if crosstab[cls][sp] == 0]
        assert not missing, f"Split '{sp}' is missing classes: {missing}"

    # Write splits.csv (UTF-8-sig)
    split_cols = [
        "path",
        "label",
        "label_idx",
        "signer_name",
        "source_group",
        "original_video_id",
        "num_frames",
        "fps",
        "lh_present_ratio",
        "rh_present_ratio",
        "split",
    ]
    with (args.out_dir / "splits.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=split_cols)
        writer.writeheader()
        writer.writerows(split_records)

    # Calculate disk size of ml/data/processed
    processed_bytes = sum(p.stat().st_size for p in args.out_dir.rglob("*") if p.is_file())

    summary = {
        "total_npy_extracted": len(split_records),
        "total_frames_extracted": total_frames_all,
        "processed_disk_size_mb": round(processed_bytes / (1024**2), 2),
        "split_totals": dict(split_totals),
        "train_val_original_video_id_overlap": 0,
        "all_29_classes_present_in_all_4_splits": True,
        "shoulder_scale_fallback_frames": total_scale_fallbacks,
        "shoulder_center_fallback_frames": total_center_fallbacks,
        "files_with_scale_fallback": files_with_scale_fallback,
        "files_with_center_fallback": files_with_center_fallback,
        "files_with_face_missing": files_with_face_missing,
        "files_with_nan_inf_fixed": files_with_nan_inf_fixed,
        "crosstab": {
            cls: {sp: crosstab[cls][sp] for sp in ("train", "val", "calib", "test")}
            for cls in target_29
        },
    }
    summary_path = Path("ml/reports/tsl51_phase2_prep_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("=== PART B: PHASE 2 FEATURE EXTRACTION & SPLITS COMPLETE ===")
    print(f"Total .npy extracted : {len(split_records)} ({summary['processed_disk_size_mb']} MB)")
    print(f"Split totals         : {dict(split_totals)}")
    print(f"Train/Val overlap    : 0 (verified)")
    print(
        f"Fallbacks            : scale_frames={total_scale_fallbacks} ({files_with_scale_fallback} files), "
        f"center_frames={total_center_fallbacks} ({files_with_center_fallback} files), "
        f"face_missing_files={files_with_face_missing}, nan_inf_fixed={files_with_nan_inf_fixed}"
    )
    print("\nCrosstab (label -> train / val / calib / test):")
    for cls in target_29:
        c = crosstab[cls]
        print(f"  {cls:32s} | {c['train']:3d} | {c['val']:3d} | {c['calib']:3d} | {c['test']:3d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

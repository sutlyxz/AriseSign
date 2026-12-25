#!/usr/bin/env python3
"""Part A: Check expert/user metadata gaps, frame/FPS distributions, and hflip correctness."""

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

import numpy as np

EXCLUDED_FROM_SENTENCE_CORE = {"พรุ่งนี้_var_1", "ยาย_var_1", "อะไร_var_1"}


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def quantiles_summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(np.max(arr)), 4),
    }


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


def signer_bucket(row: dict[str, str]) -> str:
    sn = row.get("signer_name", "").strip()
    if sn:
        return sn
    return row.get("source_group", "").strip() or "web-scraped"


def parse_csv_from_zip(zf: zipfile.ZipFile, entry_name: str) -> tuple[list[str], list[list[str]]]:
    with zf.open(entry_name, "r") as raw_fh:
        text_fh = io.TextIOWrapper(raw_fh, encoding="utf-8-sig", newline="")
        reader = csv.reader(text_fh)
        header = next(reader, [])
        rows = list(reader)
    return header, rows


def summarize_landmark_csv_for_hflip(header: list[str], rows: list[list[str]]) -> dict[str, Any]:
    c2i = {c: i for i, c in enumerate(header)}
    ls_idx = c2i["l_shoulder_x"]
    rs_idx = c2i["r_shoulder_x"]
    lh_indices = [i for i, c in enumerate(header) if c.startswith("lh_")]
    rh_indices = [i for i, c in enumerate(header) if c.startswith("rh_")]

    ls_vals: list[float] = []
    rs_vals: list[float] = []
    ls_gt_rs = 0
    valid_shoulder_frames = 0

    lh_missing_frames = 0
    rh_missing_frames = 0

    for r in rows:
        if len(r) != len(header):
            continue
        ls_s = r[ls_idx].strip()
        rs_s = r[rs_idx].strip()
        if ls_s and rs_s:
            ls_v, rs_v = float(ls_s), float(rs_s)
            ls_vals.append(ls_v)
            rs_vals.append(rs_v)
            valid_shoulder_frames += 1
            if ls_v > rs_v:
                ls_gt_rs += 1

        if all(r[i].strip() == "" for i in lh_indices):
            lh_missing_frames += 1
        if all(r[i].strip() == "" for i in rh_indices):
            rh_missing_frames += 1

    n_rows = len(rows)
    return {
        "num_frames": n_rows,
        "valid_shoulder_frames": valid_shoulder_frames,
        "l_shoulder_x_mean": round(float(np.mean(ls_vals)), 5) if ls_vals else None,
        "r_shoulder_x_mean": round(float(np.mean(rs_vals)), 5) if rs_vals else None,
        "l_shoulder_x_median": round(float(np.median(ls_vals)), 5) if ls_vals else None,
        "r_shoulder_x_median": round(float(np.median(rs_vals)), 5) if rs_vals else None,
        "pct_l_shoulder_gt_r_shoulder": round(100.0 * ls_gt_rs / valid_shoulder_frames, 2)
        if valid_shoulder_frames
        else None,
        "lh_missing_frame_ratio": round(lh_missing_frames / n_rows, 4) if n_rows else None,
        "rh_missing_frame_ratio": round(rh_missing_frames / n_rows, 4) if n_rows else None,
    }


def check_hflip_sample(dataset_dir: Path, expert_rows: list[dict[str, str]]) -> dict[str, Any]:
    scraped_zip = dataset_dir / "landmarks" / "expert_scraped.zip"
    if not scraped_zip.exists():
        return {"error": f"Zip not found: {scraped_zip}"}

    orig_by_id = {
        r["original_video_id"]: r
        for r in expert_rows
        if r.get("source_group") == "web-scraped"
        and str(r.get("is_augmented", "")).strip().lower() == "false"
    }

    hflip_candidates = [
        r
        for r in expert_rows
        if r.get("source_group") == "web-scraped"
        and (
            r.get("augmentation_type", "").strip() == "hflip"
            or r.get("augmentation_type", "").strip().endswith("_hflip")
        )
        and r.get("original_video_id") in orig_by_id
    ]

    with zipfile.ZipFile(scraped_zip, "r") as zf:
        zip_names = set(zf.namelist())

        def resolve_entry(row: dict[str, str]) -> str | None:
            lp = row.get("landmark_path", "").strip()
            if lp in zip_names:
                return lp
            alt = f"landmarks/{Path(lp).name}"
            if alt in zip_names:
                return alt
            return None

        chosen_pair = None
        for hrow in hflip_candidates:
            orow = orig_by_id[hrow["original_video_id"]]
            h_entry = resolve_entry(hrow)
            o_entry = resolve_entry(orow)
            if h_entry and o_entry:
                # Prefer one where lh and rh missing ratios differ so swap is clearly observable
                o_hdr, o_rows = parse_csv_from_zip(zf, o_entry)
                o_stats = summarize_landmark_csv_for_hflip(o_hdr, o_rows)
                if chosen_pair is None:
                    chosen_pair = (orow, hrow, o_entry, h_entry, o_hdr, o_rows, o_stats)
                if (
                    o_stats["lh_missing_frame_ratio"] is not None
                    and o_stats["rh_missing_frame_ratio"] is not None
                    and abs(o_stats["lh_missing_frame_ratio"] - o_stats["rh_missing_frame_ratio"]) >= 0.25
                ):
                    chosen_pair = (orow, hrow, o_entry, h_entry, o_hdr, o_rows, o_stats)
                    break

        if chosen_pair is None:
            return {"error": "No matching hflip + original pair found in expert_scraped.zip"}

        orow, hrow, o_entry, h_entry, o_hdr, o_rows, o_stats = chosen_pair
        h_hdr, h_rows = parse_csv_from_zip(zf, h_entry)
        h_stats = summarize_landmark_csv_for_hflip(h_hdr, h_rows)

    # Check if l_shoulder_x in hflip is still > r_shoulder_x (meaning MediaPipe re-extracted on flipped video
    # OR indices were swapped properly so anatomical left is still on right side of image!)
    o_ls = o_stats["l_shoulder_x_mean"]
    o_rs = o_stats["r_shoulder_x_mean"]
    h_ls = h_stats["l_shoulder_x_mean"]
    h_rs = h_stats["r_shoulder_x_mean"]

    # If image was horizontally flipped and MediaPipe ran on the flipped video:
    # anatomical left/right in MediaPipe still detects person's left shoulder on right side of image (l_shoulder_x > r_shoulder_x),
    # AND the dominant signing hand switches (lh_missing <-> rh_missing swaps!).
    lh_rh_swapped = False
    if (
        o_stats["lh_missing_frame_ratio"] is not None
        and o_stats["rh_missing_frame_ratio"] is not None
        and h_stats["lh_missing_frame_ratio"] is not None
        and h_stats["rh_missing_frame_ratio"] is not None
    ):
        orig_diff = o_stats["lh_missing_frame_ratio"] - o_stats["rh_missing_frame_ratio"]
        hflip_diff = h_stats["lh_missing_frame_ratio"] - h_stats["rh_missing_frame_ratio"]
        lh_rh_swapped = (orig_diff * hflip_diff) < 0

    return {
        "sign_id": orow.get("sign_id"),
        "original_video_id": orow.get("original_video_id"),
        "original_entry": o_entry,
        "hflip_entry": h_entry,
        "hflip_augmentation_type": hrow.get("augmentation_type"),
        "original_stats": o_stats,
        "hflip_stats": h_stats,
        "comparison": {
            "orig_l_gt_r_pct": o_stats["pct_l_shoulder_gt_r_shoulder"],
            "hflip_l_gt_r_pct": h_stats["pct_l_shoulder_gt_r_shoulder"],
            "hflip_ls_vs_1_minus_orig_rs": round(abs(h_ls - (1.0 - o_rs)), 5) if (h_ls and o_rs) else None,
            "hflip_ls_vs_1_minus_orig_ls": round(abs(h_ls - (1.0 - o_ls)), 5) if (h_ls and o_ls) else None,
            "lh_rh_missingness_swapped": lh_rh_swapped,
            "interpretation": (
                "hflip video was re-extracted with MediaPipe (shoulders remain anatomical l_shoulder_x > r_shoulder_x, "
                "and left/right hand activity swaps between lh and rh — valid left-handed signer mirror)"
                if (h_stats["pct_l_shoulder_gt_r_shoulder"] or 0) > 90 and lh_rh_swapped
                else "check stats manually"
            ),
        },
    }


def main() -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Part A: Check TSL-51 expert/user metadata gaps.")
    parser.add_argument(
        "dataset_dir",
        nargs="?",
        type=Path,
        default=Path("ml/data/raw/tsl_51"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("ml/reports/tsl51_gap_check.json"),
    )
    args = parser.parse_args()

    meta_dir = args.dataset_dir / "metadata"
    expert_rows = read_csv(meta_dir / "expert_metadata.csv")
    user_sign_rows = read_csv(meta_dir / "user_sign_metadata.csv")
    sentence_rows = read_csv(meta_dir / "sentence_metadata.csv")

    all_52_classes = sorted({r["sign_id"] for r in expert_rows})
    target_29 = get_target_29_classes(sentence_rows)
    assert len(target_29) == 29, f"Expected 29 target classes, got {len(target_29)}"

    # 1. Missing classes in web-scraped, expert_01, expert_02, user_sign
    classes_by_group: dict[str, set[str]] = defaultdict(set)
    for r in expert_rows:
        classes_by_group[signer_bucket(r)].add(r["sign_id"])
    user_sign_classes = {r["sign_id"] for r in user_sign_rows}

    web_scraped_missing_from_52 = sorted(set(all_52_classes) - classes_by_group["web-scraped"])
    expert01_missing_from_52 = sorted(set(all_52_classes) - classes_by_group["expert_01"])
    expert02_missing_from_52 = sorted(set(all_52_classes) - classes_by_group["expert_02"])

    target_29_set = set(target_29)
    target_29_missing_check = {
        "expert_01": sorted(target_29_set - classes_by_group["expert_01"]),
        "expert_02": sorted(target_29_set - classes_by_group["expert_02"]),
        "web-scraped": sorted(target_29_set - classes_by_group["web-scraped"]),
        "user_sign": sorted(target_29_set - user_sign_classes),
    }

    # 2. Original (is_augmented == False) counts per target class + frames/fps per group
    orig_expert_rows = [
        r for r in expert_rows if str(r.get("is_augmented", "")).strip().lower() == "false"
    ]
    orig_counts_per_target: dict[str, dict[str, int]] = {}
    for cls in target_29:
        c_rows = [r for r in orig_expert_rows if r["sign_id"] == cls]
        c_buckets = Counter(signer_bucket(r) for r in c_rows)
        orig_counts_per_target[cls] = {
            "expert_01": c_buckets.get("expert_01", 0),
            "expert_02": c_buckets.get("expert_02", 0),
            "web-scraped": c_buckets.get("web-scraped", 0),
            "total_expert_orig": len(c_rows),
        }

    frames_by_group: dict[str, list[float]] = defaultdict(list)
    fps_by_group: dict[str, Counter[str]] = defaultdict(Counter)
    for r in orig_expert_rows:
        grp = signer_bucket(r)
        fe = r.get("frames_extracted", "").strip()
        fps = r.get("fps_extracted", "").strip()
        if fe:
            frames_by_group[grp].append(float(fe))
        if fps:
            fps_by_group[grp][fps] += 1

    for r in user_sign_rows:
        fe = r.get("frames_extracted", "").strip()
        fps = r.get("fps_extracted", "").strip()
        if fe:
            frames_by_group["user_sign"].append(float(fe))
        if fps:
            fps_by_group["user_sign"][fps] += 1

    orig_frame_fps_stats = {
        grp: {
            "frames_extracted": quantiles_summary(frames_by_group[grp]),
            "fps_extracted_counts": dict(fps_by_group[grp].most_common()),
        }
        for grp in ("expert_01", "expert_02", "web-scraped", "user_sign")
    }

    # 3. Augmentation types + hflip check
    aug_type_counts = Counter(r.get("augmentation_type", "").strip() for r in expert_rows)
    base_aug_counts: Counter[str] = Counter()
    for aug_name, cnt in aug_type_counts.items():
        # Strip numeric prefixes like "01_", "01_1_", "0357_"
        base = re.sub(r"^(?:\d+_)+", "", aug_name)
        base_aug_counts[base] += cnt

    hflip_check = check_hflip_sample(args.dataset_dir, expert_rows)

    # 4. user_sign calib vs test counts + null_act breakdown
    user_calib_vs_test_all: dict[str, dict[str, int]] = {}
    for cls in sorted(user_sign_classes):
        c_rows = [r for r in user_sign_rows if r["sign_id"] == cls]
        sc = Counter(r.get("subset", "").strip() for r in c_rows)
        user_calib_vs_test_all[cls] = {
            "calib": sc.get("calib", 0),
            "test": sc.get("test", 0),
            "total": len(c_rows),
        }

    null_act_rows = [r for r in user_sign_rows if r["sign_id"] == "null_act"]
    null_act_breakdown: dict[str, dict[str, int]] = defaultdict(lambda: {"calib": 0, "test": 0, "total": 0})
    for r in null_act_rows:
        var = r.get("recording_variation", "").strip()
        if not var:
            vid = r.get("video_id", "").lower()
            for k in ("statue", "fidgeter", "transition"):
                if k in vid:
                    var = k
                    break
            if not var:
                var = "unknown"
        sub = r.get("subset", "").strip()
        null_act_breakdown[var]["total"] += 1
        if sub in ("calib", "test"):
            null_act_breakdown[var][sub] += 1

    report = {
        "target_29_classes": target_29,
        "missing_from_52_classes": {
            "web-scraped": web_scraped_missing_from_52,
            "expert_01": expert01_missing_from_52,
            "expert_02": expert02_missing_from_52,
        },
        "target_29_missing_check": target_29_missing_check,
        "expert_original_counts_per_target_29": orig_counts_per_target,
        "original_frames_and_fps_by_group": orig_frame_fps_stats,
        "augmentation_summary": {
            "total_unique_raw_augmentation_types": len(aug_type_counts),
            "total_unique_base_augmentation_types": len(base_aug_counts),
            "base_augmentation_type_counts": dict(base_aug_counts.most_common()),
            "raw_augmentation_type_counts": dict(aug_type_counts.most_common()),
        },
        "hflip_verification": hflip_check,
        "user_sign_calib_vs_test": {
            "totals": dict(Counter(r.get("subset", "").strip() for r in user_sign_rows)),
            "target_29_per_class": {cls: user_calib_vs_test_all[cls] for cls in target_29},
            "all_52_per_class": user_calib_vs_test_all,
            "null_act_variation_breakdown": dict(null_act_breakdown),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print("=== PART A: GAP CHECK COMPLETE ===")
    print("web-scraped missing (from 52):", web_scraped_missing_from_52)
    print("target 29 missing check:", target_29_missing_check)
    print("hflip check:", json.dumps(hflip_check, ensure_ascii=False))
    print("null_act user_sign breakdown:", dict(null_act_breakdown))
    print(f"Saved: {args.out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

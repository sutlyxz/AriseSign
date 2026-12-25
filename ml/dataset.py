#!/usr/bin/env python3
"""Dataset, safe temporal resampling, on-the-fly augmentation, and feature builder for TSL-51."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

SEQ_LEN = 60

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
DEFAULT_PROCESSED_DIR = ML_DIR / "data" / "processed"
DEFAULT_SPLITS_CSV = DEFAULT_PROCESSED_DIR / "splits.csv"
DEFAULT_LABELS_JSON = DEFAULT_PROCESSED_DIR / "labels.json"
DEFAULT_FEATURE_SPEC_JSON = DEFAULT_PROCESSED_DIR / "feature_spec.json"

POSE_SLICE = slice(0, 12)     # 6 points * 2
LH_SLICE = slice(12, 54)      # 21 points * 2
RH_SLICE = slice(54, 96)      # 21 points * 2
FACE_SLICE = slice(96, 108)   # 6 points * 2
LH_FLAG_IDX = 108
RH_FLAG_IDX = 109


def get_in_dim(use_face: bool, add_velocity: bool) -> int:
    coord_dim = 108 if use_face else 96
    return (coord_dim * 2 if add_velocity else coord_dim) + 2


def load_labels(labels_path: Path | str = DEFAULT_LABELS_JSON) -> dict[str, Any]:
    with Path(labels_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_filtered_splits(
    splits_csv: Path | str = DEFAULT_SPLITS_CSV,
    verify_expected_counts: bool = True,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    with Path(splits_csv).open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    kept: list[dict[str, str]] = []
    dropped: list[dict[str, str]] = []

    for r in rows:
        n_frames = int(r["num_frames"])
        label = r["label"].strip()
        lh_ratio = float(r["lh_present_ratio"])
        rh_ratio = float(r["rh_present_ratio"])

        is_defective = (n_frames < 15) or (
            label != "null_act" and lh_ratio == 0.0 and rh_ratio == 0.0
        )
        if is_defective:
            dropped.append(r)
        else:
            kept.append(r)

    if verify_expected_counts:
        counts = Counter(r["split"] for r in kept)
        expected = {"train": 543, "val": 137, "calib": 87, "test": 223}
        assert dict(counts) == expected, f"Unexpected split counts: {dict(counts)} != {expected}"
        assert len(kept) == 990, f"Expected 990 kept clips, got {len(kept)}"
        assert any(
            r["path"].endswith("user_null_statue_8.npy") and r["split"] == "test"
            for r in kept
        ), "user_null_statue_8.npy must be kept in test split!"

    return kept, dropped


def _interp_points_no_zero_blend(
    pts: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """pts: (T, P, 2). Interpolate between lo/hi without ever blending with (0, 0) missing points."""
    valid = (np.abs(pts[..., 0]) + np.abs(pts[..., 1])) > 0.0  # (T, P)
    v_lo = valid[lo]  # (S, P)
    v_hi = valid[hi]  # (S, P)
    p_lo = pts[lo]    # (S, P, 2)
    p_hi = pts[hi]    # (S, P, 2)
    a = alpha[:, None, None]  # (S, 1, 1)

    out = np.zeros_like(p_lo, dtype=np.float32)
    both = v_lo & v_hi
    only_lo = v_lo & (~v_hi)
    only_hi = (~v_lo) & v_hi

    out = np.where(both[..., None], (1.0 - a) * p_lo + a * p_hi, out)
    out = np.where(only_lo[..., None], p_lo, out)
    out = np.where(only_hi[..., None], p_hi, out)
    return out


def _interp_hand_no_zero_blend(
    hand_xy: np.ndarray,
    src_present: np.ndarray,
    res_present: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """hand_xy: (T, 42), src_present: (T,) bool, res_present: (S,) bool."""
    v_lo = src_present[lo]
    v_hi = src_present[hi]
    h_lo = hand_xy[lo]
    h_hi = hand_xy[hi]
    a = alpha[:, None]

    out = np.zeros_like(h_lo, dtype=np.float32)
    both = res_present & v_lo & v_hi
    only_lo = res_present & v_lo & (~v_hi)
    only_hi = res_present & (~v_lo) & v_hi

    out = np.where(both[:, None], (1.0 - a) * h_lo + a * h_hi, out)
    out = np.where(only_lo[:, None], h_lo, out)
    out = np.where(only_hi[:, None], h_hi, out)
    return out


def resample_sequence_safe(arr: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Uniformly resample (T, 110) -> (seq_len, 110) without blending valid coords with 0.0."""
    t_len = arr.shape[0]
    if t_len == seq_len:
        return arr.astype(np.float32, copy=True)

    pos = np.linspace(0.0, float(t_len - 1), seq_len, dtype=np.float32)
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    alpha = (pos - lo.astype(np.float32)).astype(np.float32)
    nearest = np.round(pos).astype(np.int64)

    out = np.zeros((seq_len, 110), dtype=np.float32)

    # Nearest-neighbor for hand presence flags
    src_lh_p = arr[:, LH_FLAG_IDX] > 0.5
    src_rh_p = arr[:, RH_FLAG_IDX] > 0.5
    res_lh_p = src_lh_p[nearest]
    res_rh_p = src_rh_p[nearest]
    out[:, LH_FLAG_IDX] = res_lh_p.astype(np.float32)
    out[:, RH_FLAG_IDX] = res_rh_p.astype(np.float32)

    # Hands (no-blend-with-zero)
    out[:, LH_SLICE] = _interp_hand_no_zero_blend(
        arr[:, LH_SLICE], src_lh_p, res_lh_p, lo, hi, alpha
    )
    out[:, RH_SLICE] = _interp_hand_no_zero_blend(
        arr[:, RH_SLICE], src_rh_p, res_rh_p, lo, hi, alpha
    )

    # Pose & Face (per-point no-blend-with-zero)
    pose_pts = arr[:, POSE_SLICE].reshape(t_len, 6, 2)
    face_pts = arr[:, FACE_SLICE].reshape(t_len, 6, 2)
    out[:, POSE_SLICE] = _interp_points_no_zero_blend(pose_pts, lo, hi, alpha).reshape(seq_len, 12)
    out[:, FACE_SLICE] = _interp_points_no_zero_blend(face_pts, lo, hi, alpha).reshape(seq_len, 12)

    return out


def random_temporal_crop(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Keep 85%-100% contiguous temporal span BEFORE resampling."""
    t_len = arr.shape[0]
    if t_len <= 2:
        return arr
    keep_ratio = float(rng.uniform(0.85, 1.0))
    keep_len = max(2, int(round(t_len * keep_ratio)))
    if keep_len >= t_len:
        return arr
    start = int(rng.integers(0, t_len - keep_len + 1))
    return arr[start : start + keep_len]


def _hand_mean_displacement(hand_xy: np.ndarray, present: np.ndarray) -> float:
    valid_pairs = present[1:] & present[:-1]
    if not np.any(valid_pairs):
        return 0.0
    pts = hand_xy.reshape(hand_xy.shape[0], 21, 2)
    diffs = pts[1:] - pts[:-1]  # (T-1, 21, 2)
    l2 = np.linalg.norm(diffs, axis=-1).mean(axis=-1)  # (T-1,)
    return float(l2[valid_pairs].mean())


def augment_spatial_and_hand_dropout(
    arr60: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Apply scale, rotation, Gaussian noise on valid points only + motion-aware non-dominant hand dropout."""
    out = arr60.astype(np.float32, copy=True)
    seq_len = out.shape[0]

    # Build validity mask for all 54 (x, y) points (pose 6 + lh 21 + rh 21 + face 6)
    coords = out[:, :108].reshape(seq_len, 54, 2)
    lh_p = out[:, LH_FLAG_IDX] > 0.5
    rh_p = out[:, RH_FLAG_IDX] > 0.5

    valid = np.zeros((seq_len, 54), dtype=bool)
    pose_pts = coords[:, 0:6, :]
    face_pts = coords[:, 48:54, :]
    valid[:, 0:6] = (np.abs(pose_pts[..., 0]) + np.abs(pose_pts[..., 1])) > 0.0
    valid[:, 6:27] = lh_p[:, None]
    valid[:, 27:48] = rh_p[:, None]
    valid[:, 48:54] = (np.abs(face_pts[..., 0]) + np.abs(face_pts[..., 1])) > 0.0

    # Scale jitter (0.90 - 1.10) & Rotation (-8 to +8 deg) around (0, 0)
    scale = float(rng.uniform(0.90, 1.10))
    angle_rad = float(np.deg2rad(rng.uniform(-8.0, 8.0)))
    cos_a = float(np.cos(angle_rad))
    sin_a = float(np.sin(angle_rad))

    x = coords[..., 0]
    y = coords[..., 1]
    x_new = (x * cos_a - y * sin_a) * scale
    y_new = (x * sin_a + y * cos_a) * scale
    coords_aug = np.stack([x_new, y_new], axis=-1).astype(np.float32)

    # Small Gaussian noise (std=0.01) on valid points only
    noise = rng.normal(0.0, 0.01, size=coords_aug.shape).astype(np.float32)
    coords_aug = np.where(valid[..., None], coords_aug + noise, 0.0)
    out[:, :108] = coords_aug.reshape(seq_len, 108)

    # Motion-aware non-dominant hand dropout (p=0.20)
    if float(lh_p.mean()) > 0.5 and float(rh_p.mean()) > 0.5 and float(rng.random()) < 0.20:
        lh_disp = _hand_mean_displacement(out[:, LH_SLICE], lh_p)
        rh_disp = _hand_mean_displacement(out[:, RH_SLICE], rh_p)
        if lh_disp <= rh_disp:
            out[:, LH_SLICE] = 0.0
            out[:, LH_FLAG_IDX] = 0.0
        else:
            out[:, RH_SLICE] = 0.0
            out[:, RH_FLAG_IDX] = 0.0

    return out


def extract_features(arr60: np.ndarray, use_face: bool, add_velocity: bool) -> np.ndarray:
    """Convert (60, 110) -> (60, in_dim) with [coords, (velocity), lh_p, rh_p]."""
    seq_len = arr60.shape[0]
    flags = arr60[:, 108:110].astype(np.float32)
    lh_p = flags[:, 0] > 0.5
    rh_p = flags[:, 1] > 0.5

    if use_face:
        coords = arr60[:, :108].astype(np.float32)
    else:
        coords = arr60[:, :96].astype(np.float32)

    if not add_velocity:
        return np.concatenate([coords, flags], axis=-1).astype(np.float32)

    delta = np.zeros_like(coords, dtype=np.float32)
    delta[1:] = coords[1:] - coords[:-1]

    # Zero out pose point deltas wherever current or previous point is (0, 0)
    pose_pts = coords[:, 0:12].reshape(seq_len, 6, 2)
    pose_valid = (np.abs(pose_pts[..., 0]) + np.abs(pose_pts[..., 1])) > 0.0
    pose_pair_valid = pose_valid[1:] & pose_valid[:-1]
    pose_delta = delta[1:, 0:12].reshape(seq_len - 1, 6, 2)
    pose_delta = np.where(pose_pair_valid[..., None], pose_delta, 0.0)
    delta[1:, 0:12] = pose_delta.reshape(seq_len - 1, 12)

    # Zero out lh / rh deltas wherever current or previous hand flag is 0.0
    lh_pair_valid = lh_p[1:] & lh_p[:-1]
    rh_pair_valid = rh_p[1:] & rh_p[:-1]
    delta[1:, 12:54] = np.where(lh_pair_valid[:, None], delta[1:, 12:54], 0.0)
    delta[1:, 54:96] = np.where(rh_pair_valid[:, None], delta[1:, 54:96], 0.0)

    # Zero out face point deltas if use_face
    if use_face:
        face_pts = coords[:, 96:108].reshape(seq_len, 6, 2)
        face_valid = (np.abs(face_pts[..., 0]) + np.abs(face_pts[..., 1])) > 0.0
        face_pair_valid = face_valid[1:] & face_valid[:-1]
        face_delta = delta[1:, 96:108].reshape(seq_len - 1, 6, 2)
        face_delta = np.where(face_pair_valid[..., None], face_delta, 0.0)
        delta[1:, 96:108] = face_delta.reshape(seq_len - 1, 12)

    return np.concatenate([coords, delta, flags], axis=-1).astype(np.float32)


class TSL51Dataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, str]],
        use_face: bool = False,
        add_velocity: bool = False,
        train_mode: bool = False,
        seq_len: int = SEQ_LEN,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.use_face = use_face
        self.add_velocity = add_velocity
        self.train_mode = train_mode
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

        # Preload all .npy clips into RAM (~33 MB total)
        self.arrays: list[np.ndarray] = []
        for r in records:
            p = Path(r["path"])
            if not p.exists():
                p = PROJECT_ROOT / r["path"]
            self.arrays.append(np.load(p, allow_pickle=False).astype(np.float32))
        self.labels: list[int] = [int(r["label_idx"]) for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        arr = self.arrays[idx]
        if self.train_mode:
            arr = random_temporal_crop(arr, self.rng)
        arr60 = resample_sequence_safe(arr, seq_len=self.seq_len)
        if self.train_mode:
            arr60 = augment_spatial_and_hand_dropout(arr60, self.rng)
        feats = extract_features(arr60, use_face=self.use_face, add_velocity=self.add_velocity)
        return torch.from_numpy(feats), self.labels[idx]

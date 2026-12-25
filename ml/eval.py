#!/usr/bin/env python3
"""Evaluate the real production ONNX TSL model on an Unseen Signer video folder.

Parity-safe implementation matching `public/models/tsl/inference_config.json` and
`src/tsl/preprocess.ts` (exp12g: 60 frames x 347 features, unmirrored).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"

DEFAULT_TEST_DIR = ML_DIR / "data" / "test_unseen"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "public" / "models" / "tsl" / "tsl_model.onnx"
DEFAULT_LABELS_PATH = PROJECT_ROOT / "public" / "models" / "tsl" / "labels.json"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "public" / "models" / "tsl" / "inference_config.json"
DEFAULT_TASKS_DIR = ML_DIR / ".cache" / "mediapipe_tasks"
DEFAULT_OUT_DIR = ML_DIR / "reports"

SUPPORTED_EXTS = {".mov", ".mp4", ".webm"}
POSE_UPPER_INDICES = (11, 12, 13, 14, 15, 16)
FACE_DEFAULT_INDICES = (105, 70, 300, 334, 61, 291)
SCALE_MIN_THRESHOLD = 1e-4

# Production guardrail defaults from src/tsl/types.ts (used when absent in inference_config.json)
DEFAULT_CONF_THRESHOLD = 0.70
DEFAULT_MARGIN_THRESHOLD = 0.25
DEFAULT_MAX_NULL_PROB = 0.20


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def pick_thai_font() -> str | None:
    preferred = [
        "Leelawadee UI",
        "Tahoma",
        "Noto Sans Thai",
        "TH Sarabun New",
        "Angsana New",
        "Cordia New",
        "DejaVu Sans",
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in preferred:
        if name in installed and name != "DejaVu Sans":
            return name
    return None


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve_guardrails(cfg: dict[str, Any]) -> tuple[dict[str, float], str]:
    """Read guardrail thresholds from inference_config.json if present, else src/tsl/types.ts defaults."""
    g = cfg.get("guardrails") if isinstance(cfg.get("guardrails"), dict) else {}

    conf = g.get("conf_threshold", cfg.get("conf_threshold", cfg.get("confThreshold")))
    margin = g.get("margin_threshold", cfg.get("margin_threshold", cfg.get("marginThreshold")))
    p_null = g.get("max_null_prob", cfg.get("max_null_prob", cfg.get("maxNullProb")))

    has_any = any(v is not None for v in (conf, margin, p_null))
    source = (
        "public/models/tsl/inference_config.json"
        if has_any and all(v is not None for v in (conf, margin, p_null))
        else "src/tsl/types.ts defaults (fallback; thresholds not present in inference_config.json)"
    )
    thresholds = {
        "conf_threshold": float(conf if conf is not None else DEFAULT_CONF_THRESHOLD),
        "margin_threshold": float(margin if margin is not None else DEFAULT_MARGIN_THRESHOLD),
        "max_null_prob": float(p_null if p_null is not None else DEFAULT_MAX_NULL_PROB),
    }
    return thresholds, source


def probe_ffprobe_rotation(video_path: Path) -> int | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream_tags=rotate:stream_side_data=rotation",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        if not streams:
            return None
        s0 = streams[0]
        tags = s0.get("tags") or {}
        if "rotate" in tags:
            return int(float(tags["rotate"])) % 360
        for sd in s0.get("side_data_list") or []:
            if "rotation" in sd:
                return int(float(sd["rotation"])) % 360
    except Exception:
        return None
    return None


def rotate_frame_if_needed(frame_bgr: np.ndarray, rotation_deg: int) -> np.ndarray:
    rot = int(round(rotation_deg)) % 360
    if rot == 90:
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(frame_bgr, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame_bgr


def _is_finite_lm(lm: Any) -> bool:
    return lm is not None and math.isfinite(lm.x) and math.isfinite(lm.y)


def _dist2d(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def extract_raw_frame(
    timestamp_ms: float,
    pose_lms: list[Any] | None,
    hand_lms_list: list[list[Any]],
    handedness_list: list[list[Any]] | None,
    face_lms: list[Any] | None,
    face_indices: tuple[int, ...] = FACE_DEFAULT_INDICES,
) -> dict[str, Any]:
    """Parity-safe port of extractRawFrame() from src/tsl/preprocess.ts."""
    pose_xy = np.zeros(12, dtype=np.float32)
    pose_z = np.zeros(6, dtype=np.float32)
    pose_valid = np.zeros(6, dtype=np.uint8)
    pose_z_valid = np.zeros(6, dtype=np.uint8)

    l_shoulder = r_shoulder = l_wrist = r_wrist = None
    l_shoulder_z = r_shoulder_z = None

    if pose_lms and len(pose_lms) > 16:
        for i, idx in enumerate(POSE_UPPER_INDICES):
            lm = pose_lms[idx]
            if _is_finite_lm(lm):
                pose_xy[2 * i] = float(lm.x)
                pose_xy[2 * i + 1] = float(lm.y)
                pose_valid[i] = 1
                if hasattr(lm, "z") and math.isfinite(lm.z):
                    pose_z[i] = float(lm.z)
                    pose_z_valid[i] = 1
        if pose_valid[0]:
            l_shoulder = (float(pose_xy[0]), float(pose_xy[1]))
        if pose_valid[1]:
            r_shoulder = (float(pose_xy[2]), float(pose_xy[3]))
        if pose_z_valid[0]:
            l_shoulder_z = float(pose_z[0])
        if pose_z_valid[1]:
            r_shoulder_z = float(pose_z[1])
        if pose_valid[4]:
            l_wrist = (float(pose_xy[8]), float(pose_xy[9]))
        if pose_valid[5]:
            r_wrist = (float(pose_xy[10]), float(pose_xy[11]))

    shoulder_center = None
    shoulder_dist = None
    if l_shoulder is not None and r_shoulder is not None:
        shoulder_center = (
            0.5 * (l_shoulder[0] + r_shoulder[0]),
            0.5 * (l_shoulder[1] + r_shoulder[1]),
        )
        d = _dist2d(l_shoulder[0], l_shoulder[1], r_shoulder[0], r_shoulder[1])
        if d >= SCALE_MIN_THRESHOLD:
            shoulder_dist = d
    shoulder_mid_z = (
        0.5 * (l_shoulder_z + r_shoulder_z)
        if (l_shoulder_z is not None and r_shoulder_z is not None)
        else None
    )

    valid_hands = [h for h in hand_lms_list if h and len(h) >= 21]
    lh_src = rh_src = None
    if len(valid_hands) == 1:
        h = valid_hands[0]
        w = h[0]
        if l_wrist is not None and r_wrist is not None:
            d_l = _dist2d(w.x, w.y, l_wrist[0], l_wrist[1])
            d_r = _dist2d(w.x, w.y, r_wrist[0], r_wrist[1])
            if d_l < d_r:
                lh_src = h
            else:
                rh_src = h
        else:
            cat = ""
            if handedness_list and handedness_list[0]:
                cat = str(getattr(handedness_list[0][0], "category_name", "") or "").lower()
            if cat == "right":
                lh_src = h
            else:
                rh_src = h
    elif len(valid_hands) >= 2:
        h0, h1 = valid_hands[0], valid_hands[1]
        if l_wrist is not None and r_wrist is not None:
            cost_0l_1r = _dist2d(h0[0].x, h0[0].y, l_wrist[0], l_wrist[1]) + _dist2d(
                h1[0].x, h1[0].y, r_wrist[0], r_wrist[1]
            )
            cost_0r_1l = _dist2d(h0[0].x, h0[0].y, r_wrist[0], r_wrist[1]) + _dist2d(
                h1[0].x, h1[0].y, l_wrist[0], l_wrist[1]
            )
            if cost_0l_1r <= cost_0r_1l:
                lh_src, rh_src = h0, h1
            else:
                rh_src, lh_src = h0, h1
        else:
            if h0[0].x >= h1[0].x:
                lh_src, rh_src = h0, h1
            else:
                rh_src, lh_src = h0, h1

    lh_xy = np.zeros(42, dtype=np.float32)
    lh_z = np.zeros(21, dtype=np.float32)
    lh_z_valid = np.zeros(21, dtype=np.uint8)
    lh_present = False
    if lh_src is not None:
        for i in range(21):
            lm = lh_src[i]
            if _is_finite_lm(lm):
                lh_xy[2 * i] = float(lm.x)
                lh_xy[2 * i + 1] = float(lm.y)
                lh_present = True
                if hasattr(lm, "z") and math.isfinite(lm.z):
                    lh_z[i] = float(lm.z)
                    lh_z_valid[i] = 1

    rh_xy = np.zeros(42, dtype=np.float32)
    rh_z = np.zeros(21, dtype=np.float32)
    rh_z_valid = np.zeros(21, dtype=np.uint8)
    rh_present = False
    if rh_src is not None:
        for i in range(21):
            lm = rh_src[i]
            if _is_finite_lm(lm):
                rh_xy[2 * i] = float(lm.x)
                rh_xy[2 * i + 1] = float(lm.y)
                rh_present = True
                if hasattr(lm, "z") and math.isfinite(lm.z):
                    rh_z[i] = float(lm.z)
                    rh_z_valid[i] = 1

    face_xy = np.zeros(12, dtype=np.float32)
    face_valid = np.zeros(6, dtype=np.uint8)
    face_present = False
    if face_lms:
        for i, idx in enumerate(face_indices[:6]):
            if idx < len(face_lms):
                lm = face_lms[idx]
                if _is_finite_lm(lm):
                    face_xy[2 * i] = float(lm.x)
                    face_xy[2 * i + 1] = float(lm.y)
                    face_valid[i] = 1
                    face_present = True

    return {
        "timestamp_ms": timestamp_ms,
        "pose_xy": pose_xy,
        "pose_z": pose_z,
        "pose_valid": pose_valid,
        "pose_z_valid": pose_z_valid,
        "lh_xy": lh_xy,
        "lh_z": lh_z,
        "lh_z_valid": lh_z_valid,
        "rh_xy": rh_xy,
        "rh_z": rh_z,
        "rh_z_valid": rh_z_valid,
        "face_xy": face_xy,
        "face_valid": face_valid,
        "lh_present": lh_present,
        "rh_present": rh_present,
        "face_present": face_present,
        "shoulder_center": shoulder_center,
        "shoulder_dist": shoulder_dist,
        "shoulder_mid_z": shoulder_mid_z,
    }


def _append_velocity_194(base98: np.ndarray, seq_len: int) -> np.ndarray:
    out = np.zeros((seq_len, 194), dtype=np.float32)
    out[:, :96] = base98[:, :96]
    out[:, 192:194] = base98[:, 96:98]
    if seq_len > 1:
        # Pose deltas (0..11)
        for j in range(6):
            p = 2 * j
            prev_v = (np.abs(base98[:-1, p]) + np.abs(base98[:-1, p + 1])) > 0.0
            curr_v = (np.abs(base98[1:, p]) + np.abs(base98[1:, p + 1])) > 0.0
            both = prev_v & curr_v
            out[1:, 96 + p] = np.where(both, base98[1:, p] - base98[:-1, p], 0.0)
            out[1:, 96 + p + 1] = np.where(both, base98[1:, p + 1] - base98[:-1, p + 1], 0.0)
        # LH deltas (12..53)
        lh_both = (base98[:-1, 96] > 0.5) & (base98[1:, 96] > 0.5)
        out[1:, 108:150] = np.where(lh_both[:, None], base98[1:, 12:54] - base98[:-1, 12:54], 0.0)
        # RH deltas (54..95)
        rh_both = (base98[:-1, 97] > 0.5) & (base98[1:, 97] > 0.5)
        out[1:, 150:192] = np.where(rh_both[:, None], base98[1:, 54:96] - base98[:-1, 54:96], 0.0)
    out[~np.isfinite(out)] = 0.0
    return out


def build_resampled_tensor(frames: list[dict[str, Any]], cfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, float]]:
    """Parity-safe port of buildResampledTensor() from src/tsl/preprocess.ts -> (60, 347)."""
    seq_len = int(cfg.get("seq_len", 60))
    use_velocity = bool(cfg.get("use_velocity", cfg.get("add_velocity", True)))
    use_face_xy = bool(cfg.get("use_face_xy", cfg.get("use_face", True)))
    use_head_center = bool(cfg.get("use_head_center", False))
    face_delta_after_hc = bool(cfg.get("face_delta_after_head_center", False))
    use_z = bool(cfg.get("use_z", True))
    use_handshape = bool(cfg.get("use_handshape", True))
    handshape_eps = float(cfg.get("handshape_eps", 1e-3))

    base_dim = 194 if use_velocity else 98
    feat_dim = base_dim + (25 if use_face_xy else 0) + (48 if use_z else 0) + (80 if use_handshape else 0)

    n = len(frames)
    if n == 0:
        return np.zeros((seq_len, feat_dim), dtype=np.float32), {
            "hand_present_ratio": 0.0,
            "face_present_ratio": 0.0,
        }

    valid_scales = [f["shoulder_dist"] for f in frames if f["shoulder_dist"] is not None]
    valid_cx = [f["shoulder_center"][0] for f in frames if f["shoulder_center"] is not None]
    valid_cy = [f["shoulder_center"][1] for f in frames if f["shoulder_center"] is not None]
    valid_shz = [f["shoulder_mid_z"] for f in frames if f["shoulder_mid_z"] is not None]

    fallback_scale = float(np.median(valid_scales)) if valid_scales else 1.0
    fallback_center = (
        (float(np.median(valid_cx)), float(np.median(valid_cy))) if valid_cx else (0.5, 0.5)
    )
    fallback_shz = float(np.median(valid_shz)) if valid_shz else 0.0

    # Normalize each source frame
    norm_base = np.zeros((n, 98), dtype=np.float32)
    norm_face = np.zeros((n, 12), dtype=np.float32)
    norm_z = np.zeros((n, 48), dtype=np.float32)

    for i, f in enumerate(frames):
        cx, cy = f["shoulder_center"] if f["shoulder_center"] is not None else fallback_center
        scale = f["shoulder_dist"] if f["shoulder_dist"] is not None else fallback_scale
        sh_z = f["shoulder_mid_z"] if f["shoulder_mid_z"] is not None else fallback_shz
        inv_s = 1.0 / scale

        for j in range(6):
            if f["pose_valid"][j]:
                norm_base[i, 2 * j] = (f["pose_xy"][2 * j] - cx) * inv_s
                norm_base[i, 2 * j + 1] = (f["pose_xy"][2 * j + 1] - cy) * inv_s
                if use_z and f["pose_z_valid"][j]:
                    norm_z[i, j] = (f["pose_z"][j] - sh_z) * inv_s

        if f["lh_present"]:
            for j in range(21):
                norm_base[i, 12 + 2 * j] = (f["lh_xy"][2 * j] - cx) * inv_s
                norm_base[i, 12 + 2 * j + 1] = (f["lh_xy"][2 * j + 1] - cy) * inv_s
                if use_z and f["lh_z_valid"][j]:
                    norm_z[i, 6 + j] = f["lh_z"][j] * inv_s
            norm_base[i, 96] = 1.0

        if f["rh_present"]:
            for j in range(21):
                norm_base[i, 54 + 2 * j] = (f["rh_xy"][2 * j] - cx) * inv_s
                norm_base[i, 54 + 2 * j + 1] = (f["rh_xy"][2 * j + 1] - cy) * inv_s
                if use_z and f["rh_z_valid"][j]:
                    norm_z[i, 27 + j] = f["rh_z"][j] * inv_s
            norm_base[i, 97] = 1.0

        if use_face_xy and f["face_present"]:
            for j in range(6):
                if f["face_valid"][j]:
                    norm_face[i, 2 * j] = (f["face_xy"][2 * j] - cx) * inv_s
                    norm_face[i, 2 * j + 1] = (f["face_xy"][2 * j + 1] - cy) * inv_s

    # Pass 2: timestamp-based uniform resampling (no-blend-with-zero)
    out_base = np.zeros((seq_len, 98), dtype=np.float32)
    res_face = np.zeros((seq_len, 12), dtype=np.float32)
    res_face_pres = np.zeros(seq_len, dtype=np.uint8)
    res_z = np.zeros((seq_len, 48), dtype=np.float32)

    t_start = float(frames[0]["timestamp_ms"])
    t_end = float(frames[-1]["timestamp_ms"])
    span = t_end - t_start
    src_ptr = 0

    for k in range(seq_len):
        if n == 1 or span <= 0.0:
            pos = 0.0 if n == 1 else (k * (n - 1)) / max(1, seq_len - 1)
            lo = int(math.floor(pos))
            hi = int(math.ceil(pos))
            alpha = pos - lo
        else:
            target_t = t_start + (k / max(1, seq_len - 1)) * span
            while src_ptr < n - 2 and frames[src_ptr + 1]["timestamp_ms"] < target_t:
                src_ptr += 1
            lo = src_ptr
            hi = min(n - 1, src_ptr + 1)
            dt = float(frames[hi]["timestamp_ms"] - frames[lo]["timestamp_ms"])
            alpha = min(1.0, max(0.0, (target_t - frames[lo]["timestamp_ms"]) / dt)) if dt > 0 else 0.0

        nearest = lo if alpha < 0.5 else hi
        res_lh_p = norm_base[nearest, 96] > 0.5
        res_rh_p = norm_base[nearest, 97] > 0.5
        out_base[k, 96] = 1.0 if res_lh_p else 0.0
        out_base[k, 97] = 1.0 if res_rh_p else 0.0

        # Pose XY & Z
        for j in range(6):
            p = 2 * j
            v_lo = abs(norm_base[lo, p]) + abs(norm_base[lo, p + 1]) > 0.0
            v_hi = abs(norm_base[hi, p]) + abs(norm_base[hi, p + 1]) > 0.0
            if v_lo and v_hi:
                out_base[k, p] = (1.0 - alpha) * norm_base[lo, p] + alpha * norm_base[hi, p]
                out_base[k, p + 1] = (1.0 - alpha) * norm_base[lo, p + 1] + alpha * norm_base[hi, p + 1]
                if use_z:
                    res_z[k, j] = (1.0 - alpha) * norm_z[lo, j] + alpha * norm_z[hi, j]
            elif v_lo:
                out_base[k, p : p + 2] = norm_base[lo, p : p + 2]
                if use_z:
                    res_z[k, j] = norm_z[lo, j]
            elif v_hi:
                out_base[k, p : p + 2] = norm_base[hi, p : p + 2]
                if use_z:
                    res_z[k, j] = norm_z[hi, j]

        # LH XY & Z
        if res_lh_p:
            v_lo = norm_base[lo, 96] > 0.5
            v_hi = norm_base[hi, 96] > 0.5
            if v_lo and v_hi:
                out_base[k, 12:54] = (1.0 - alpha) * norm_base[lo, 12:54] + alpha * norm_base[hi, 12:54]
                if use_z:
                    res_z[k, 6:27] = (1.0 - alpha) * norm_z[lo, 6:27] + alpha * norm_z[hi, 6:27]
            elif v_lo:
                out_base[k, 12:54] = norm_base[lo, 12:54]
                if use_z:
                    res_z[k, 6:27] = norm_z[lo, 6:27]
            elif v_hi:
                out_base[k, 12:54] = norm_base[hi, 12:54]
                if use_z:
                    res_z[k, 6:27] = norm_z[hi, 6:27]

        # RH XY & Z
        if res_rh_p:
            v_lo = norm_base[lo, 97] > 0.5
            v_hi = norm_base[hi, 97] > 0.5
            if v_lo and v_hi:
                out_base[k, 54:96] = (1.0 - alpha) * norm_base[lo, 54:96] + alpha * norm_base[hi, 54:96]
                if use_z:
                    res_z[k, 27:48] = (1.0 - alpha) * norm_z[lo, 27:48] + alpha * norm_z[hi, 27:48]
            elif v_lo:
                out_base[k, 54:96] = norm_base[lo, 54:96]
                if use_z:
                    res_z[k, 27:48] = norm_z[lo, 27:48]
            elif v_hi:
                out_base[k, 54:96] = norm_base[hi, 54:96]
                if use_z:
                    res_z[k, 27:48] = norm_z[hi, 27:48]

        # Face XY
        if use_face_xy:
            any_face = False
            for j in range(6):
                p = 2 * j
                v_lo = abs(norm_face[lo, p]) + abs(norm_face[lo, p + 1]) > 0.0
                v_hi = abs(norm_face[hi, p]) + abs(norm_face[hi, p + 1]) > 0.0
                if v_lo and v_hi:
                    res_face[k, p] = (1.0 - alpha) * norm_face[lo, p] + alpha * norm_face[hi, p]
                    res_face[k, p + 1] = (1.0 - alpha) * norm_face[lo, p + 1] + alpha * norm_face[hi, p + 1]
                    any_face = True
                elif v_lo:
                    res_face[k, p : p + 2] = norm_face[lo, p : p + 2]
                    any_face = True
                elif v_hi:
                    res_face[k, p : p + 2] = norm_face[hi, p : p + 2]
                    any_face = True
            if any_face:
                res_face_pres[k] = 1

    out_base[~np.isfinite(out_base)] = 0.0
    base_tensor = _append_velocity_194(out_base, seq_len) if use_velocity else out_base

    # Assemble full feature tensor
    tensor = np.zeros((seq_len, feat_dim), dtype=np.float32)
    off = 0
    tensor[:, off : off + base_dim] = base_tensor
    off += base_dim

    if use_face_xy:
        face_mean_x = np.zeros(seq_len, dtype=np.float32)
        face_mean_y = np.zeros(seq_len, dtype=np.float32)
        if use_head_center:
            for k in range(seq_len):
                if res_face_pres[k] == 1:
                    face_mean_x[k] = float(np.mean(res_face[k, 0::2]))
                    face_mean_y[k] = float(np.mean(res_face[k, 1::2]))

        for k in range(seq_len):
            if res_face_pres[k] == 1:
                if use_head_center:
                    for j in range(6):
                        tensor[k, off + 2 * j] = res_face[k, 2 * j] - face_mean_x[k]
                        tensor[k, off + 2 * j + 1] = res_face[k, 2 * j + 1] - face_mean_y[k]
                else:
                    tensor[k, off : off + 12] = res_face[k]
            if k > 0 and res_face_pres[k] == 1 and res_face_pres[k - 1] == 1:
                if use_head_center and face_delta_after_hc:
                    dmx = face_mean_x[k] - face_mean_x[k - 1]
                    dmy = face_mean_y[k] - face_mean_y[k - 1]
                    for j in range(6):
                        tensor[k, off + 12 + 2 * j] = res_face[k, 2 * j] - res_face[k - 1, 2 * j] - dmx
                        tensor[k, off + 12 + 2 * j + 1] = res_face[k, 2 * j + 1] - res_face[k - 1, 2 * j + 1] - dmy
                else:
                    tensor[k, off + 12 : off + 24] = res_face[k] - res_face[k - 1]
            tensor[k, off + 24] = 1.0 if res_face_pres[k] == 1 else 0.0
        off += 25

    if use_z:
        tensor[:, off : off + 48] = res_z
        off += 48

    if use_handshape:
        for k in range(seq_len):
            # LH (267..306)
            if out_base[k, 96] > 0.5:
                wx, wy = float(out_base[k, 12]), float(out_base[k, 13])
                s = max(math.hypot(float(out_base[k, 30]) - wx, float(out_base[k, 31]) - wy), handshape_eps)
                inv_s = 1.0 / s
                for j in range(1, 21):
                    tensor[k, off + 2 * (j - 1)] = (out_base[k, 12 + 2 * j] - wx) * inv_s
                    tensor[k, off + 2 * (j - 1) + 1] = (out_base[k, 12 + 2 * j + 1] - wy) * inv_s
            # RH (307..346)
            if out_base[k, 97] > 0.5:
                wx, wy = float(out_base[k, 54]), float(out_base[k, 55])
                s = max(math.hypot(float(out_base[k, 72]) - wx, float(out_base[k, 73]) - wy), handshape_eps)
                inv_s = 1.0 / s
                for j in range(1, 21):
                    tensor[k, off + 40 + 2 * (j - 1)] = (out_base[k, 54 + 2 * j] - wx) * inv_s
                    tensor[k, off + 40 + 2 * (j - 1) + 1] = (out_base[k, 54 + 2 * j + 1] - wy) * inv_s
        off += 80

    tensor[~np.isfinite(tensor)] = 0.0
    hand_ratio = float(np.mean((out_base[:, 96] > 0.5) | (out_base[:, 97] > 0.5)))
    face_ratio = float(np.mean(res_face_pres == 1)) if use_face_xy else 0.0
    return tensor, {"hand_present_ratio": hand_ratio, "face_present_ratio": face_ratio}


def create_landmarkers(tasks_dir: Path) -> tuple[Any, Any, Any]:
    hand_task = tasks_dir / "hand_landmarker.task"
    pose_task = tasks_dir / "pose_landmarker_full.task"
    if not pose_task.exists():
        pose_task = tasks_dir / "pose_landmarker_lite.task"
    face_task = tasks_dir / "face_landmarker.task"

    for p in (hand_task, pose_task, face_task):
        if not p.exists():
            raise FileNotFoundError(f"Missing MediaPipe task model: {p}")

    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_task)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
    )
    pose_opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_task)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.4,
        min_pose_presence_confidence=0.4,
    )
    face_opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(face_task)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
    )
    return (
        mp_vision.HandLandmarker.create_from_options(hand_opts),
        mp_vision.PoseLandmarker.create_from_options(pose_opts),
        mp_vision.FaceLandmarker.create_from_options(face_opts),
    )


def extract_video_frames_features(
    video_path: Path,
    hand_lm: Any,
    pose_lm: Any,
    face_lm: Any,
    face_indices: tuple[int, ...],
    max_sample_frames: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    auto_orient = 0.0
    meta_rot = 0.0
    try:
        auto_orient = float(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO))
        meta_rot = float(cap.get(cv2.CAP_PROP_ORIENTATION_META))
    except Exception:
        pass

    ffprobe_rot = probe_ffprobe_rotation(video_path)
    manual_rot = 0
    if auto_orient < 0.5:
        if ffprobe_rot is not None and ffprobe_rot in (90, 180, 270):
            manual_rot = ffprobe_rot
        elif int(round(meta_rot)) % 360 in (90, 180, 270):
            manual_rot = int(round(meta_rot)) % 360

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.0 or not math.isfinite(fps):
        fps = 30.0

    raw_bgr_frames: list[tuple[float, np.ndarray]] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if manual_rot:
            frame = rotate_frame_if_needed(frame, manual_rot)
        ts_ms = (idx / fps) * 1000.0
        raw_bgr_frames.append((ts_ms, frame))
        idx += 1
    cap.release()

    total_frames = len(raw_bgr_frames)
    if max_sample_frames and total_frames > max_sample_frames:
        indices = np.linspace(0, total_frames - 1, max_sample_frames, dtype=int)
        selected = [raw_bgr_frames[i] for i in indices]
    else:
        selected = raw_bgr_frames

    extracted: list[dict[str, Any]] = []
    frame_hw = (0, 0)
    for ts_ms, frame_bgr in selected:
        frame_hw = (int(frame_bgr.shape[0]), int(frame_bgr.shape[1]))
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        h_res = hand_lm.detect(mp_img)
        p_res = pose_lm.detect(mp_img)
        f_res = face_lm.detect(mp_img)

        pose_lms = p_res.pose_landmarks[0] if p_res.pose_landmarks else None
        face_lms = f_res.face_landmarks[0] if f_res.face_landmarks else None
        hand_lms_list = h_res.hand_landmarks or []
        handedness_list = h_res.handedness or []

        extracted.append(
            extract_raw_frame(
                timestamp_ms=ts_ms,
                pose_lms=pose_lms,
                hand_lms_list=hand_lms_list,
                handedness_list=handedness_list,
                face_lms=face_lms,
                face_indices=face_indices,
            )
        )

    meta = {
        "total_frames": total_frames,
        "processed_frames": len(selected),
        "fps": round(fps, 3),
        "height": frame_hw[0],
        "width": frame_hw[1],
        "cv2_orientation_auto": auto_orient,
        "cv2_orientation_meta": meta_rot,
        "ffprobe_rotation": ffprobe_rot,
        "manual_rotation_applied": manual_rot,
    }
    return extracted, meta


def softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - np.max(x)
    exps = np.exp(x)
    s = np.sum(exps)
    return (exps / s).astype(np.float32) if s > 0 else np.full_like(logits, 1.0 / len(logits))


def save_confusion_matrix_png(
    y_true_ids: list[str],
    y_pred_ids: list[str],
    eval_classes: list[str],
    display_map: dict[str, str],
    title: str,
    out_path: Path,
) -> str | None:
    thai_font = pick_thai_font()
    if thai_font:
        plt.rcParams["font.family"] = thai_font
        labels_for_plot = [display_map.get(c, c) for c in eval_classes]
    else:
        labels_for_plot = [f"C{i}" for i in range(len(eval_classes))]
    plt.rcParams["axes.unicode_minus"] = False

    # Include any extra predicted classes that aren't in eval_classes
    extra_preds = sorted(set(y_pred_ids) - set(eval_classes))
    col_classes = eval_classes + extra_preds
    if thai_font:
        col_labels = [display_map.get(c, c) for c in col_classes]
    else:
        col_labels = [f"C{i}" if i < len(eval_classes) else f"X{i-len(eval_classes)}" for i in range(len(col_classes))]

    row_to_idx = {c: i for i, c in enumerate(eval_classes)}
    col_to_idx = {c: i for i, c in enumerate(col_classes)}
    cm = np.zeros((len(eval_classes), len(col_classes)), dtype=int)
    for t, p in zip(y_true_ids, y_pred_ids):
        cm[row_to_idx[t], col_to_idx[p]] += 1

    fig_w = max(10, len(col_classes) * 0.72 + 2.5)
    fig_h = max(8, len(eval_classes) * 0.62 + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)

    ax.set_xticks(np.arange(len(col_classes)))
    ax.set_yticks(np.arange(len(eval_classes)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels_for_plot, fontsize=9)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title, fontsize=12, pad=12)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=9,
                    fontweight="bold",
                )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return thai_font


def main() -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Unified AriseSign TSL evaluation script (defaults to Unseen Signer ONNX eval)."
    )
    parser.add_argument(
        "--mode",
        choices=["unseen", "val"],
        default="unseen",
        help="Evaluation mode: 'unseen' (default ONNX video eval) or 'val' (PyTorch checkpoint eval).",
    )
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-sample-frames", type=int, default=120, help="Uniformly cap decoded frames per clip for speed (0 = use all).")
    parser.add_argument("--ckpt", type=Path, default=None, help="Optional PyTorch checkpoint path for --mode val.")
    args = parser.parse_args()

    if args.mode == "val":
        import torch
        from dataset import SEQ_LEN, TSL51Dataset, load_filtered_splits, load_labels as load_ds_labels
        from model import SignRNN
        from torch.utils.data import DataLoader

        if args.ckpt is None or not args.ckpt.exists():
            print("[ERROR] --mode val requires a valid --ckpt <path/to/model.pt>")
            return 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        ck_cfg = ckpt["config"]
        ds_labels = load_ds_labels()
        classes_val: list[str] = ds_labels["classes"]
        kept_rows, _ = load_filtered_splits()
        val_rows = [r for r in kept_rows if r["split"] == "val"]
        val_ds = TSL51Dataset(
            val_rows,
            use_face=bool(ck_cfg.get("use_face", False)),
            add_velocity=bool(ck_cfg.get("add_velocity", False)),
            train_mode=False,
            seq_len=SEQ_LEN,
        )
        loader = DataLoader(val_ds, batch_size=32, shuffle=False)
        pt_model = SignRNN(
            in_dim=int(ck_cfg["in_dim"]),
            num_classes=int(ck_cfg["num_classes"]),
            rnn_type=str(ck_cfg.get("rnn_type", "gru")),
            hidden_size=int(ck_cfg.get("hidden_size", 128)),
        ).to(device)
        pt_model.load_state_dict(ckpt["model_state_dict"])
        pt_model.eval()
        y_true_list, y_pred_list = [], []
        with torch.no_grad():
            for xb, yb in loader:
                logits = pt_model(xb.to(device)).cpu().numpy()
                y_pred_list.append(np.argmax(logits, axis=1))
                y_true_list.append(yb.numpy())
        y_t = np.concatenate(y_true_list)
        y_p = np.concatenate(y_pred_list)
        acc_v = float(accuracy_score(y_t, y_p))
        f1_v = float(f1_score(y_t, y_p, average="macro", zero_division=0))
        print(f"[VAL] ckpt={args.ckpt} | n={len(y_t)} | classes={len(classes_val)} | acc={acc_v:.4f} | macro_f1={f1_v:.4f}")
        return 0

    labels_doc = load_json(args.labels)
    cfg = load_json(args.config)
    classes: list[str] = labels_doc["classes"]
    class_to_idx: dict[str, int] = labels_doc["class_to_index"]
    display_map: dict[str, str] = labels_doc.get("class_to_display_th", {})
    null_idx = int(class_to_idx.get("null_act", 0))
    face_indices = tuple(int(x) for x in cfg.get("face_indices", FACE_DEFAULT_INDICES))

    guardrails, guardrail_source = resolve_guardrails(cfg)
    conf_th = guardrails["conf_threshold"]
    margin_th = guardrails["margin_threshold"]
    max_null_p = guardrails["max_null_prob"]

    if not args.test_dir.exists():
        print(f"[ERROR] Test directory not found: {args.test_dir}")
        return 1

    # Discover class folders & validate against labels.json
    videos: list[tuple[str, Path]] = []
    skipped_folders: list[str] = []
    for entry in sorted(args.test_dir.iterdir()):
        if not entry.is_dir():
            continue
        class_id = entry.name
        if class_id not in class_to_idx:
            print(f"[WARN] Folder '{class_id}' is not in labels.json — skipping.")
            skipped_folders.append(class_id)
            continue
        clips = sorted(
            p for p in entry.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        )
        for clip in clips:
            videos.append((class_id, clip))

    if not videos:
        print(f"[ERROR] No valid videos found under {args.test_dir}")
        return 1

    eval_classes = sorted({c for c, _ in videos})
    print(f"Found {len(videos)} videos across {len(eval_classes)} valid classes.")
    print(
        f"Guardrails ({guardrail_source}): conf >= {conf_th:.2f}, margin >= {margin_th:.2f}, p_null <= {max_null_p:.2f}"
    )

    # Load ONNX session & MediaPipe landmarkers
    sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    input_name = str(cfg.get("input_name", sess.get_inputs()[0].name))
    output_name = str(cfg.get("output_name", sess.get_outputs()[0].name))

    hand_lm, pose_lm, face_lm = create_landmarkers(args.tasks_dir)
    max_frames = args.max_sample_frames if args.max_sample_frames > 0 else None

    clip_results: list[dict[str, Any]] = []
    try:
        for i, (true_label, clip_path) in enumerate(videos, start=1):
            rel_path = clip_path.relative_to(PROJECT_ROOT).as_posix()
            raw_frames, vmeta = extract_video_frames_features(
                clip_path, hand_lm, pose_lm, face_lm, face_indices, max_sample_frames=max_frames
            )
            tensor, feat_stats = build_resampled_tensor(raw_frames, cfg)
            inp = tensor[None, :, :].astype(np.float32)
            expected_shape = (1, int(cfg.get("seq_len", 60)), int(cfg.get("in_dim", 347)))
            assert inp.shape == expected_shape, f"Shape mismatch: {inp.shape} != {expected_shape}"

            logits = sess.run([output_name], {input_name: inp})[0][0]
            probs = softmax(logits)
            ranked_idx = np.argsort(probs)[::-1]
            top1_idx = int(ranked_idx[0])
            top2_idx = int(ranked_idx[1])
            pred_label = classes[top1_idx]
            top1_conf = float(probs[top1_idx])
            margin = float(probs[top1_idx] - probs[top2_idx])
            p_null = float(probs[null_idx])
            top3 = [
                {
                    "label": classes[int(k)],
                    "display_th": display_map.get(classes[int(k)], classes[int(k)]),
                    "prob": round(float(probs[int(k)]), 4),
                }
                for k in ranked_idx[:3]
            ]

            correct_raw = pred_label == true_label
            in_top3 = any(item["label"] == true_label for item in top3)

            reject_reasons: list[str] = []
            if pred_label == "null_act":
                reject_reasons.append("pred_null")
            if top1_conf < conf_th:
                reject_reasons.append("low_conf")
            if margin < margin_th:
                reject_reasons.append("low_margin")
            if p_null > max_null_p:
                reject_reasons.append("high_p_null")
            accepted = len(reject_reasons) == 0

            status = "OK" if correct_raw else "MISS"
            g_tag = "ACC" if accepted else f"REJ({','.join(reject_reasons)})"
            print(
                f"[{i:02d}/{len(videos):02d}] {status:4s} | {true_label} -> {pred_label} "
                f"| conf={top1_conf:.3f} margin={margin:.3f} p_null={p_null:.3f} | {g_tag} | {clip_path.name}"
            )

            clip_results.append(
                {
                    "path": rel_path,
                    "filename": clip_path.name,
                    "true_label": true_label,
                    "true_display_th": display_map.get(true_label, true_label),
                    "pred_label": pred_label,
                    "pred_display_th": display_map.get(pred_label, pred_label),
                    "top1_conf": round(top1_conf, 4),
                    "margin": round(margin, 4),
                    "p_null": round(p_null, 4),
                    "top3": top3,
                    "correct_raw": bool(correct_raw),
                    "in_top3": bool(in_top3),
                    "accepted": bool(accepted),
                    "reject_reasons": reject_reasons,
                    "feature_stats": {
                        "hand_present_ratio": round(feat_stats["hand_present_ratio"], 4),
                        "face_present_ratio": round(feat_stats["face_present_ratio"], 4),
                    },
                    "video_meta": vmeta,
                }
            )
    finally:
        hand_lm.close()
        pose_lm.close()
        face_lm.close()

    # Aggregate metrics — View A: Raw Top-1
    y_true_ids = [r["true_label"] for r in clip_results]
    y_pred_ids = [r["pred_label"] for r in clip_results]
    raw_acc = float(accuracy_score(y_true_ids, y_pred_ids))
    raw_macro_f1 = float(f1_score(y_true_ids, y_pred_ids, labels=eval_classes, average="macro", zero_division=0))
    raw_top3_acc = float(np.mean([r["in_top3"] for r in clip_results]))
    correct_raw_count = sum(1 for r in clip_results if r["correct_raw"])

    # Aggregate metrics — View B: Production Guardrails
    accepted_clips = [r for r in clip_results if r["accepted"]]
    rejected_clips = [r for r in clip_results if not r["accepted"]]
    accepted_correct = sum(1 for r in accepted_clips if r["correct_raw"])
    false_positives = sum(1 for r in accepted_clips if not r["correct_raw"])
    accepted_acc = (accepted_correct / len(accepted_clips)) if accepted_clips else 0.0
    end_to_end_acc = accepted_correct / len(clip_results)
    reject_reason_counts = Counter(reason for r in rejected_clips for reason in r["reject_reasons"])

    # Per-class metrics across evaluated classes
    per_class_rows: list[dict[str, Any]] = []
    for cls in eval_classes:
        cls_clips = [r for r in clip_results if r["true_label"] == cls]
        n_cls = len(cls_clips)
        n_correct = sum(1 for r in cls_clips if r["correct_raw"])
        n_acc = sum(1 for r in cls_clips if r["accepted"])
        n_acc_ok = sum(1 for r in cls_clips if r["accepted"] and r["correct_raw"])
        prec = float(precision_score(y_true_ids, y_pred_ids, labels=[cls], average="macro", zero_division=0))
        rec = float(recall_score(y_true_ids, y_pred_ids, labels=[cls], average="macro", zero_division=0))
        f1 = float(f1_score(y_true_ids, y_pred_ids, labels=[cls], average="macro", zero_division=0))
        per_class_rows.append(
            {
                "class_id": cls,
                "display_th": display_map.get(cls, cls),
                "support": n_cls,
                "correct_raw": n_correct,
                "accuracy_raw": round(n_correct / n_cls, 4),
                "precision_raw": round(prec, 4),
                "recall_raw": round(rec, 4),
                "f1_raw": round(f1, 4),
                "accepted": n_acc,
                "accepted_correct": n_acc_ok,
                "rejected": n_cls - n_acc,
            }
        )

    misclassified = [r for r in clip_results if not r["correct_raw"]]

    # Save artifacts
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cm_path = args.out_dir / "unseen_confusion_matrix.png"
    thai_font_used = save_confusion_matrix_png(
        y_true_ids,
        y_pred_ids,
        eval_classes,
        display_map,
        title=f"Unseen Signer Confusion Matrix — {len(eval_classes)} classes, {len(clip_results)} clips (Acc={raw_acc*100:.1f}%, Macro F1={raw_macro_f1:.3f})",
        out_path=cm_path,
    )

    results_doc = {
        "model_path": args.model.relative_to(PROJECT_ROOT).as_posix() if args.model.is_relative_to(PROJECT_ROOT) else str(args.model),
        "model_version": cfg.get("model_version", cfg.get("primary_source_experiment", "unknown")),
        "input_shape": [1, int(cfg.get("seq_len", 60)), int(cfg.get("in_dim", 347))],
        "num_eval_classes": len(eval_classes),
        "total_clips": len(clip_results),
        "skipped_folders": skipped_folders,
        "thai_font_used": thai_font_used,
        "raw_metrics": {
            "correct": correct_raw_count,
            "total": len(clip_results),
            "top1_accuracy": round(raw_acc, 4),
            "macro_f1": round(raw_macro_f1, 4),
            "top3_accuracy": round(raw_top3_acc, 4),
        },
        "guardrail_metrics": {
            "source": guardrail_source,
            "thresholds": guardrails,
            "accepted": len(accepted_clips),
            "rejected": len(rejected_clips),
            "accepted_correct": accepted_correct,
            "false_positives": false_positives,
            "accepted_accuracy": round(accepted_acc, 4),
            "end_to_end_accuracy": round(end_to_end_acc, 4),
            "reject_reason_counts": dict(reject_reason_counts),
        },
        "per_class": per_class_rows,
        "misclassified": misclassified,
        "clips": clip_results,
    }

    json_path = args.out_dir / "unseen_eval_results.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(results_doc, fh, ensure_ascii=False, indent=2)

    # Write markdown summary
    md_lines = [
        "# Unseen-Signer Evaluation Summary",
        "",
        f"- **Model**: `{results_doc['model_path']}` (`{results_doc['model_version']}`)",
        f"- **Input Shape**: `{results_doc['input_shape']}` (parity-safe `exp12g` 347-dim)",
        f"- **Dataset**: `{args.test_dir.relative_to(PROJECT_ROOT).as_posix()}` — **{len(eval_classes)} classes**, **{len(clip_results)} clips**",
        f"- **Confusion Matrix**: `unseen_confusion_matrix.png` (font: `{thai_font_used or 'fallback ASCII'}`)",
        "",
        "## 1. Overall Results",
        "",
        "### a) Raw Top-1 Model (No Guardrails)",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Correct / Total | {correct_raw_count} / {len(clip_results)} |",
        f"| Top-1 Accuracy | **{raw_acc * 100:.2f}%** |",
        f"| Macro F1 (eval classes) | **{raw_macro_f1:.4f}** |",
        f"| Top-3 Accuracy | **{raw_top3_acc * 100:.2f}%** |",
        "",
        "### b) With Production Guardrails",
        f"Thresholds (`{guardrail_source}`): `conf >= {conf_th:.2f}`, `margin >= {margin_th:.2f}`, `p_null <= {max_null_p:.2f}`",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Accepted Clips | {len(accepted_clips)} / {len(clip_results)} ({len(accepted_clips)/len(clip_results)*100:.1f}%) |",
        f"| Rejected Clips | {len(rejected_clips)} / {len(clip_results)} ({len(rejected_clips)/len(clip_results)*100:.1f}%) |",
        f"| Accepted Correct | {accepted_correct} |",
        f"| False Positives (Accepted Wrong) | {false_positives} |",
        f"| Precision on Accepted | **{accepted_acc * 100:.2f}%** |",
        f"| End-to-End Accepted Correct Rate | **{end_to_end_acc * 100:.2f}%** |",
        "",
        "## 2. Per-Class Results",
        "",
        "| Class ID | Thai | Support | Correct | Raw Acc | Precision | Recall | F1 | Accepted | Rejected |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in per_class_rows:
        md_lines.append(
            f"| `{r['class_id']}` | {r['display_th']} | {r['support']} | {r['correct_raw']} | "
            f"{r['accuracy_raw']*100:.1f}% | {r['precision_raw']:.3f} | {r['recall_raw']:.3f} | "
            f"{r['f1_raw']:.3f} | {r['accepted']} | {r['rejected']} |"
        )

    md_lines.extend(["", "## 3. Misclassified Clips (Raw Top-1)", ""])
    if not misclassified:
        md_lines.append("None! All clips were classified correctly.")
    else:
        md_lines.extend(
            [
                "| File | True | Pred | Conf | Margin | p_null | Guardrail | Top-3 |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
            ]
        )
        for m in misclassified:
            top3_str = ", ".join(f"{t['label']} ({t['prob']:.2f})" for t in m["top3"])
            g_str = "ACCEPTED (FP)" if m["accepted"] else f"REJECTED ({', '.join(m['reject_reasons'])})"
            md_lines.append(
                f"| `{m['true_label']}/{m['filename']}` | `{m['true_label']}` | `{m['pred_label']}` | "
                f"{m['top1_conf']:.3f} | {m['margin']:.3f} | {m['p_null']:.3f} | {g_str} | {top3_str} |"
            )

    md_path = args.out_dir / "unseen_eval_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(f"Classes: {len(eval_classes)} | Clips: {len(clip_results)}")
    print(
        f"Raw Top-1 Acc: {raw_acc*100:.2f}% ({correct_raw_count}/{len(clip_results)}) | "
        f"Macro F1: {raw_macro_f1:.4f} | Top-3 Acc: {raw_top3_acc*100:.2f}%"
    )
    print(
        f"Guardrails: accepted={len(accepted_clips)}, rejected={len(rejected_clips)}, "
        f"false_positives={false_positives}, accepted_acc={accepted_acc*100:.2f}%"
    )
    print(f"Misclassified: {len(misclassified)}")
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")
    print(f"Saved: {cm_path} (font={thai_font_used})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

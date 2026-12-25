#!/usr/bin/env python3
"""Export best Zero-shot and Exp5 TSL-51 models to ONNX and verify with ONNX Runtime."""

from __future__ import annotations

import argparse
import inspect
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset import (
    DEFAULT_FEATURE_SPEC_JSON,
    DEFAULT_LABELS_JSON,
    SEQ_LEN,
    TSL51Dataset,
    load_filtered_splits,
)
from model import SignRNN


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_feature_order(use_face: bool, add_velocity: bool) -> list[str]:
    with DEFAULT_FEATURE_SPEC_JSON.open("r", encoding="utf-8") as fh:
        spec = json.load(fh)
    base_names: list[str] = spec["feature_names"]  # 110 names
    coord_names = base_names[:108] if use_face else base_names[:96]
    flag_names = base_names[108:110]
    if not add_velocity:
        return coord_names + flag_names
    vel_names = [f"d_{n}" for n in coord_names]
    return coord_names + vel_names + flag_names


def export_and_verify_one(
    exp_dir: Path,
    onnx_out: Path,
    test_rows: list[dict[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    ckpt = torch.load(exp_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    model = SignRNN(
        in_dim=int(cfg["in_dim"]),
        num_classes=int(cfg["num_classes"]),
        rnn_type=str(cfg["rnn_type"]),
        hidden_size=int(cfg["hidden_size"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    in_dim = int(cfg["in_dim"])
    dummy = torch.zeros((1, SEQ_LEN, in_dim), dtype=torch.float32)

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "input_names": ["landmarks"],
        "output_names": ["logits"],
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, (dummy,), str(onnx_out), **export_kwargs)

    # Validate ONNX graph
    onnx_model = onnx.load(str(onnx_out))
    onnx.checker.check_model(onnx_model)

    # Verify with onnxruntime on 5 test samples
    test_ds = TSL51Dataset(
        test_rows[:5],
        use_face=bool(cfg["use_face"]),
        add_velocity=bool(cfg["add_velocity"]),
        train_mode=False,
        seq_len=SEQ_LEN,
    )
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])

    max_abs_diff = 0.0
    sample_input = None
    with torch.no_grad():
        for i in range(5):
            x, _ = test_ds[i]
            x_np = x.unsqueeze(0).numpy().astype(np.float32)
            if sample_input is None:
                sample_input = x_np
            pt_out = model(torch.from_numpy(x_np)).numpy()
            ort_out = sess.run(["logits"], {"landmarks": x_np})[0]
            diff = float(np.max(np.abs(pt_out - ort_out)))
            max_abs_diff = max(max_abs_diff, diff)

    assert max_abs_diff < 1e-4, f"ONNX diff too large for {onnx_out}: {max_abs_diff}"

    # Latency benchmark: 10 warmup + 50 timed runs
    for _ in range(10):
        sess.run(["logits"], {"landmarks": sample_input})
    t0 = time.perf_counter()
    for _ in range(50):
        sess.run(["logits"], {"landmarks": sample_input})
    mean_latency_ms = ((time.perf_counter() - t0) / 50.0) * 1000.0

    size_mb = onnx_out.stat().st_size / (1024**2)

    verify_info = {
        "exp_name": cfg["exp_name"],
        "onnx_path": onnx_out.as_posix(),
        "in_dim": in_dim,
        "seq_len": SEQ_LEN,
        "file_size_mb": round(size_mb, 3),
        "max_abs_diff_vs_pytorch_5_samples": float(f"{max_abs_diff:.2e}"),
        "mean_cpu_latency_ms": round(mean_latency_ms, 3),
    }
    return cfg, verify_info


def main() -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Export TSL-51 best Zero-shot and Exp5 models to ONNX.")
    parser.add_argument(
        "--comparison-json",
        type=Path,
        default=ML_DIR / "reports" / "phase3_comparison.json",
    )
    args = parser.parse_args()

    with args.comparison_json.open("r", encoding="utf-8") as fh:
        comp = json.load(fh)

    def resolve_dir(raw: str) -> Path:
        p = Path(raw)
        return p if p.exists() else PROJECT_ROOT / raw

    zs_dir = resolve_dir(comp["best_zero_shot_dir"])
    exp5_dir = resolve_dir(comp["exp5_fewshot_dir"])

    kept_rows, _ = load_filtered_splits()
    test_rows = [r for r in kept_rows if r["split"] == "test"]

    zs_out = ML_DIR / "models" / "tsl_model_zs.onnx"
    exp5_out = ML_DIR / "models" / "tsl_model.onnx"

    zs_cfg, zs_verify = export_and_verify_one(zs_dir, zs_out, test_rows)
    exp5_cfg, exp5_verify = export_and_verify_one(exp5_dir, exp5_out, test_rows)

    # Copy labels.json
    labels_dst = ML_DIR / "models" / "labels.json"
    shutil.copy2(DEFAULT_LABELS_JSON, labels_dst)

    # Save inference_config.json (for primary ml/models/tsl_model.onnx, plus ZS reference)
    with DEFAULT_FEATURE_SPEC_JSON.open("r", encoding="utf-8") as fh:
        fspec = json.load(fh)

    primary_cfg = exp5_cfg
    inference_config = {
        "primary_model_path": exp5_out.relative_to(PROJECT_ROOT).as_posix(),
        "primary_source_experiment": primary_cfg["exp_name"],
        "zero_shot_model_path": zs_out.relative_to(PROJECT_ROOT).as_posix(),
        "zero_shot_source_experiment": zs_cfg["exp_name"],
        "labels_path": labels_dst.relative_to(PROJECT_ROOT).as_posix(),
        "input_name": "landmarks",
        "output_name": "logits",
        "input_shape": [1, SEQ_LEN, int(primary_cfg["in_dim"])],
        "dtype": "float32",
        "seq_len": SEQ_LEN,
        "in_dim": int(primary_cfg["in_dim"]),
        "rnn_type": primary_cfg["rnn_type"],
        "use_face": bool(primary_cfg["use_face"]),
        "add_velocity": bool(primary_cfg["add_velocity"]),
        "unmirrored": True,
        "normalization": fspec["normalization"],
        "feature_order": build_feature_order(
            use_face=bool(primary_cfg["use_face"]),
            add_velocity=bool(primary_cfg["add_velocity"]),
        ),
    }
    inf_cfg_path = ML_DIR / "models" / "inference_config.json"
    with inf_cfg_path.open("w", encoding="utf-8") as fh:
        json.dump(inference_config, fh, ensure_ascii=False, indent=2)

    verify_doc = {
        "zero_shot_onnx": zs_verify,
        "primary_exp5_onnx": exp5_verify,
        "labels_path": labels_dst.relative_to(PROJECT_ROOT).as_posix(),
        "inference_config_path": inf_cfg_path.relative_to(PROJECT_ROOT).as_posix(),
    }
    with (ML_DIR / "reports" / "onnx_export_verify.json").open("w", encoding="utf-8") as fh:
        json.dump(verify_doc, fh, ensure_ascii=False, indent=2)

    print("=== ONNX EXPORT & VERIFICATION COMPLETE ===")
    print("ZS   :", zs_verify)
    print("Exp5 :", exp5_verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

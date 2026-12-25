#!/usr/bin/env python3
"""Unified training & ONNX export script for AriseSign TSL models.

Defaults to the active production `exp12g` 3-seed probability ensemble recipe:
- 70 classes, 347-dim feature schema (`head_center=True`, `face_delta_after_head_center=False`,
  `use_handshape=True`, `handshape_eps=0.001`, unmirrored)
- SignRNN(in_dim=347, num_classes=70, rnn_type="gru", hidden_size=128)
- 3-seed probability ensemble [42, 101, 202] fused into a single ONNX model
  outputting `log(clamp(mean_prob, min=1e-7))`
- Mild weighted sampler, AdamW(lr=1e-3, wd=1e-2), CosineAnnealingLR -> 0.0,
  label_smoothing=0.05, hflip_p=0.15, face_drop_p=0.05, epochs=80.

By default, artifacts are written to `ml/models/deploy_seeds/` and `ml/models/`
WITHOUT overwriting `public/models/tsl/` unless `--deploy` is explicitly passed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import random
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
DEFAULT_DATA_DIR = ML_DIR / "data" / "processed_70"
DEFAULT_MODELS_DIR = ML_DIR / "models"
DEFAULT_SEEDS_DIR = DEFAULT_MODELS_DIR / "deploy_seeds"
PUBLIC_TSL_DIR = PROJECT_ROOT / "public" / "models" / "tsl"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset import SEQ_LEN
from model import SignRNN

DEFAULT_SEEDS = [42, 101, 202]
DEFAULT_EPOCHS = 80
DEFAULT_HIDDEN_SIZE = 128
DEFAULT_HFLIP_P = 0.15
DEFAULT_FACE_DROP_P = 0.05
IN_DIM = 347
NUM_CLASSES = 70
HANDSHAPE_EPS = 1e-3
RECIPE_NAME = "exp12g_mild128_hflip15_facedrop05"


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    exps = np.exp(x)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_splits_70(data_dir: Path = DEFAULT_DATA_DIR) -> list[dict[str, str]]:
    splits_csv = data_dir / "splits.csv"
    if not splits_csv.exists():
        raise FileNotFoundError(
            f"Missing splits file: {splits_csv}. Ensure processed_70 data is present locally."
        )
    with splits_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    kept: list[dict[str, str]] = []
    for r in rows:
        n_frames = int(r["num_frames"])
        label = r["label"].strip()
        lh_ratio = float(r.get("lh_present_ratio", 0.0))
        rh_ratio = float(r.get("rh_present_ratio", 0.0))
        is_defective = (n_frames < 15) or (
            label != "null_act" and lh_ratio == 0.0 and rh_ratio == 0.0
        )
        if not is_defective:
            kept.append(r)
    return kept


def _build_handshape_80(xy_seq: np.ndarray, eps: float = HANDSHAPE_EPS) -> np.ndarray:
    """Compute wrist-centered normalized 2D handshape (80-dim: lh 40 + rh 40, j=1..20)."""
    seq_len = xy_seq.shape[0]
    hs = np.zeros((seq_len, 80), dtype=np.float32)
    for k in range(seq_len):
        if xy_seq[k, 192] > 0.5:
            wx, wy = float(xy_seq[k, 12]), float(xy_seq[k, 13])
            s = max(math.hypot(float(xy_seq[k, 30]) - wx, float(xy_seq[k, 31]) - wy), eps)
            inv_s = 1.0 / s
            for j in range(1, 21):
                hs[k, 2 * (j - 1)] = (xy_seq[k, 12 + 2 * j] - wx) * inv_s
                hs[k, 2 * (j - 1) + 1] = (xy_seq[k, 12 + 2 * j + 1] - wy) * inv_s
        if xy_seq[k, 193] > 0.5:
            wx, wy = float(xy_seq[k, 54]), float(xy_seq[k, 55])
            s = max(math.hypot(float(xy_seq[k, 72]) - wx, float(xy_seq[k, 73]) - wy), eps)
            inv_s = 1.0 / s
            for j in range(1, 21):
                hs[k, 40 + 2 * (j - 1)] = (xy_seq[k, 54 + 2 * j] - wx) * inv_s
                hs[k, 40 + 2 * (j - 1) + 1] = (xy_seq[k, 54 + 2 * j + 1] - wy) * inv_s
    hs[~np.isfinite(hs)] = 0.0
    return hs


def apply_hflip_267(f267: np.ndarray) -> np.ndarray:
    """Anatomically exact horizontal flip on a normalized (T, 267) sequence."""
    out = f267.copy()
    # Pose xy (0..11): negate x and swap L/R pairs (0<->1, 2<->3, 4<->5)
    for base in (0, 96):
        pts = out[:, base : base + 12].reshape(-1, 6, 2).copy()
        pts[..., 0] = -pts[..., 0]
        pts = pts[:, [1, 0, 3, 2, 5, 4], :]
        out[:, base : base + 12] = pts.reshape(-1, 12)
    # Hands xy (12..53 <-> 54..95) and deltas (108..149 <-> 150..191)
    for lh_s, rh_s in ((12, 54), (108, 150)):
        lh = out[:, lh_s : lh_s + 42].copy()
        rh = out[:, rh_s : rh_s + 42].copy()
        lh[:, 0::2] = -lh[:, 0::2]
        rh[:, 0::2] = -rh[:, 0::2]
        out[:, lh_s : lh_s + 42] = rh
        out[:, rh_s : rh_s + 42] = lh
    # Hand presence flags (192 <-> 193)
    out[:, [192, 193]] = out[:, [193, 192]]
    # Face xy (194..205) and deltas (206..217): negate x and swap [0<->3, 1<->2, 4<->5]
    for base in (194, 206):
        pts = out[:, base : base + 12].reshape(-1, 6, 2).copy()
        pts[..., 0] = -pts[..., 0]
        pts = pts[:, [3, 2, 1, 0, 5, 4], :]
        out[:, base : base + 12] = pts.reshape(-1, 12)
    # Pose z (219..224): swap L/R pairs
    out[:, 219:225] = out[:, 219:225][:, [1, 0, 3, 2, 5, 4]]
    # Hand z (225..245 <-> 246..266)
    lh_z = out[:, 225:246].copy()
    rh_z = out[:, 246:267].copy()
    out[:, 225:246] = rh_z
    out[:, 246:267] = lh_z
    return out


def transform_exp12g_347(f267: np.ndarray, head_center: bool = True) -> np.ndarray:
    """Convert (60, 267) -> (60, 347) with head-centered face XY and wrist-centered handshape."""
    out = f267.astype(np.float32, copy=True)
    if head_center:
        for k in range(out.shape[0]):
            if out[k, 218] > 0.5:
                mx = float(np.mean(out[k, 194:206:2]))
                my = float(np.mean(out[k, 195:206:2]))
                out[k, 194:206:2] -= mx
                out[k, 195:206:2] -= my
    hs80 = _build_handshape_80(out)
    return np.concatenate([out, hs80], axis=-1).astype(np.float32)


def _resample_pair(arr: np.ndarray, z_arr: np.ndarray, seq_len: int = SEQ_LEN) -> tuple[np.ndarray, np.ndarray]:
    t_len = arr.shape[0]
    if t_len == seq_len:
        return arr.astype(np.float32, copy=True), z_arr.astype(np.float32, copy=True)
    pos = np.linspace(0.0, float(t_len - 1), seq_len, dtype=np.float32)
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    alpha = (pos - lo.astype(np.float32)).astype(np.float32)
    nearest = np.round(pos).astype(np.int64)

    out_xy = ((1.0 - alpha[:, None]) * arr[lo] + alpha[:, None] * arr[hi]).astype(np.float32)
    out_xy[:, 108:110] = arr[nearest, 108:110]
    out_z = ((1.0 - alpha[:, None]) * z_arr[lo] + alpha[:, None] * z_arr[hi]).astype(np.float32)
    return out_xy, out_z


def _build_f267_from_xy_z(a60: np.ndarray, z60: np.ndarray) -> np.ndarray:
    seq_len = a60.shape[0]
    out = np.zeros((seq_len, 267), dtype=np.float32)
    coords = a60[:, :96]
    out[:, :96] = coords
    out[:, 192:194] = a60[:, 108:110]
    if seq_len > 1:
        out[1:, 96:192] = coords[1:] - coords[:-1]
    face_xy = a60[:, 96:108]
    out[:, 194:206] = face_xy
    face_pres = (np.sum(np.abs(face_xy), axis=1) > 0.0).astype(np.float32)
    if seq_len > 1:
        both_f = (face_pres[1:] > 0.5) & (face_pres[:-1] > 0.5)
        out[1:, 206:218] = np.where(both_f[:, None], face_xy[1:] - face_xy[:-1], 0.0)
    out[:, 218] = face_pres
    out[:, 219:267] = z60[:, :48]
    out[~np.isfinite(out)] = 0.0
    return out


class TSL347Dataset(Dataset):
    """Dataset implementing the production exp12g 347-dim augmentation recipe."""

    def __init__(
        self,
        records: list[dict[str, str]],
        class_to_index: dict[str, int],
        z_map: dict[str, np.ndarray],
        is_train: bool = True,
        hflip_p: float = DEFAULT_HFLIP_P,
        face_drop_p: float = DEFAULT_FACE_DROP_P,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.is_train = is_train
        self.hflip_p = hflip_p
        self.face_drop_p = face_drop_p
        self.rng = np.random.default_rng(seed)

        self.xy_arrays: list[np.ndarray] = []
        self.z_arrays: list[np.ndarray] = []
        self.labels: list[int] = []
        for r in records:
            p = Path(r["path"])
            if not p.exists():
                p = PROJECT_ROOT / r["path"]
            self.xy_arrays.append(np.load(p, allow_pickle=False).astype(np.float32))
            self.z_arrays.append(z_map[r["path"]].astype(np.float32))
            self.labels.append(int(class_to_index[r["label"].strip()]))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        a60, z60 = _resample_pair(self.xy_arrays[idx], self.z_arrays[idx], seq_len=SEQ_LEN)
        f267 = _build_f267_from_xy_z(a60, z60)
        if self.is_train:
            if self.hflip_p > 0.0 and float(self.rng.random()) < self.hflip_p:
                f267 = apply_hflip_267(f267)
            if self.face_drop_p > 0.0 and float(self.rng.random()) < self.face_drop_p:
                f267[:, 194:219] = 0.0
        f347 = transform_exp12g_347(f267, head_center=True)
        return torch.from_numpy(f347), self.labels[idx]


class Ensemble3BiGRU(nn.Module):
    """Fused multi-seed probability ensemble outputting log(clamp(mean_prob, min=1e-7))."""

    def __init__(self, models: list[nn.Module]) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = [F.softmax(m(x), dim=-1) for m in self.models]
        mean_p = torch.stack(probs, dim=0).mean(dim=0)
        return torch.log(torch.clamp(mean_p, min=1e-7))


def export_onnx_model(model: nn.Module, out_path: Path, in_dim: int = IN_DIM) -> None:
    model.eval()
    dummy = torch.zeros((1, SEQ_LEN, in_dim), dtype=torch.float32)
    export_kwargs: dict[str, Any] = {
        "input_names": ["landmarks"],
        "output_names": ["logits"],
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, (dummy,), str(out_path), **export_kwargs)
    onnx.checker.check_model(onnx.load(str(out_path)))


def train_one_seed(
    seed: int,
    data_dir: Path,
    seeds_dir: Path,
    epochs: int,
    hidden_size: int,
    hflip_p: float,
    face_drop_p: float,
    batch_size: int,
    lr: float,
) -> dict[str, Any]:
    torch.set_num_threads(3)
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels_path = DEFAULT_MODELS_DIR / "labels.json"
    labels_doc = json.loads(labels_path.read_text(encoding="utf-8"))
    classes: list[str] = labels_doc["classes"]
    c2i: dict[str, int] = labels_doc["class_to_index"]
    num_classes = len(classes)

    kept_rows = load_splits_70(data_dir)
    z_npz = np.load(data_dir / "z_features_70.npz")
    z_map = {k: z_npz[k] for k in z_npz.files}

    train_ds = TSL347Dataset(
        kept_rows,
        c2i,
        z_map,
        is_train=True,
        hflip_p=hflip_p,
        face_drop_p=face_drop_p,
        seed=seed,
    )

    cls_counts = Counter(r["label"].strip() for r in kept_rows)
    sign_counts = [cnt for c, cnt in cls_counts.items() if c != "null_act"]
    median_sign_n = float(np.median(sign_counts))
    class_weights = {
        c: (1.0 if c == "null_act" else min(math.sqrt(median_sign_n / max(1, cls_counts[c])), 2.0))
        for c in classes
    }
    sample_weights = torch.tensor(
        [class_weights[r["label"].strip()] for r in kept_rows], dtype=torch.double
    )

    g = torch.Generator()
    g.manual_seed(seed)
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(kept_rows), replacement=True, generator=g
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, drop_last=False)

    model = SignRNN(
        in_dim=IN_DIM, num_classes=num_classes, rnn_type="gru", hidden_size=hidden_size
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    t0 = time.perf_counter()
    final_loss = 0.0
    for _epoch in range(1, epochs + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item()) * y.size(0)
            n += y.size(0)
        scheduler.step()
        final_loss = loss_sum / max(1, n)

    elapsed = round(time.perf_counter() - t0, 2)
    seeds_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = seeds_dir / f"deploy_70_exp12g_seed_{seed}.pt"
    onnx_path = seeds_dir / f"deploy_70_exp12g_seed_{seed}.onnx"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "epochs": epochs,
            "hidden_size": hidden_size,
            "in_dim": IN_DIM,
            "num_classes": num_classes,
            "aug_recipe": RECIPE_NAME,
            "hflip_p": hflip_p,
            "face_drop_p": face_drop_p,
            "final_train_loss": round(final_loss, 5),
            "elapsed_sec": elapsed,
        },
        ckpt_path,
    )
    export_onnx_model(model.cpu(), onnx_path, in_dim=IN_DIM)
    return {
        "seed": seed,
        "ckpt_path": str(ckpt_path),
        "onnx_path": str(onnx_path),
        "final_train_loss": round(final_loss, 5),
        "elapsed_sec": elapsed,
    }


def main() -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Unified AriseSign TSL trainer (defaults to production exp12g 3-seed ensemble)."
    )
    parser.add_argument("--mode", choices=["ensemble", "single"], default="ensemble")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hflip-p", type=float, default=DEFAULT_HFLIP_P)
    parser.add_argument("--face-drop-p", type=float, default=DEFAULT_FACE_DROP_P)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="Copy exported ONNX/config into public/models/tsl/ (OFF by default for safety).",
    )
    args = parser.parse_args()

    seeds = [args.seeds[0]] if args.mode == "single" else list(args.seeds)
    seeds_dir = args.out_dir / "deploy_seeds"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Training mode={args.mode} | recipe={RECIPE_NAME} | seeds={seeds} | "
        f"epochs={args.epochs} | hidden={args.hidden_size} | hflip={args.hflip_p} | "
        f"face_drop={args.face_drop_p}",
        flush=True,
    )

    t_all = time.perf_counter()
    seed_results: dict[int, dict[str, Any]] = {}
    if len(seeds) == 1:
        res = train_one_seed(
            seeds[0],
            args.data_dir,
            seeds_dir,
            args.epochs,
            args.hidden_size,
            args.hflip_p,
            args.face_drop_p,
            args.batch_size,
            args.lr,
        )
        seed_results[res["seed"]] = res
    else:
        with ProcessPoolExecutor(max_workers=min(3, len(seeds))) as ex:
            futs = {
                ex.submit(
                    train_one_seed,
                    s,
                    args.data_dir,
                    seeds_dir,
                    args.epochs,
                    args.hidden_size,
                    args.hflip_p,
                    args.face_drop_p,
                    args.batch_size,
                    args.lr,
                ): s
                for s in seeds
            }
            for fut in as_completed(futs):
                res = fut.result()
                seed_results[res["seed"]] = res
                print(
                    f"  [DONE] seed={res['seed']} ({res['elapsed_sec']}s) | "
                    f"loss={res['final_train_loss']:.4f}",
                    flush=True,
                )

    # Fuse into ONNX model
    models = []
    for s in seeds:
        ckpt = torch.load(seed_results[s]["ckpt_path"], map_location="cpu", weights_only=False)
        m = SignRNN(
            in_dim=IN_DIM,
            num_classes=int(ckpt["num_classes"]),
            rnn_type="gru",
            hidden_size=args.hidden_size,
        )
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        models.append(m)

    fused: nn.Module = models[0] if len(models) == 1 else Ensemble3BiGRU(models)
    onnx_out = args.out_dir / "tsl_model.onnx"
    export_onnx_model(fused, onnx_out, in_dim=IN_DIM)

    # Quick ORT sanity check
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    dummy_out = sess.run(["logits"], {"landmarks": np.zeros((1, SEQ_LEN, IN_DIM), dtype=np.float32)})[0]
    assert np.all(np.isfinite(dummy_out)), "ONNX output contains NaN/Inf"

    if args.deploy:
        PUBLIC_TSL_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_out, PUBLIC_TSL_DIR / "tsl_model.onnx")
        print(f"Deployed {onnx_out} -> {PUBLIC_TSL_DIR / 'tsl_model.onnx'}")

    print(
        f"Done in {round(time.perf_counter() - t_all, 1)}s | "
        f"onnx={onnx_out} ({round(onnx_out.stat().st_size / (1024 * 1024), 2)} MB, "
        f"sha256={sha256_file(onnx_out)[:12]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

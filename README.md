# AriseSign

*Real-Time Thai Sign Language Translator (Client-Side, ~30 FPS)*

AriseSign runs Thai Sign Language (TSL) recognition completely in the browser using **MediaPipe Tasks** + **ONNX Runtime Web (WASM)**, with an optional **Hyper Mode** for interactive anime gesture VFX.

## Features

- **Real-Time Client-Side Translation**: Extracts upper-body pose, both hands, and 6 facial landmarks into a `[1, 60, 347]` feature tensor for `public/models/tsl/tsl_model.onnx`.
- **Production Guardrails**: Filters low-confidence, low-margin, and `null_act` frames before committing words to the sentence bar.
- **Manual Text-to-Speech (TTS)**: Click the speaker button (**อ่านทั้งประโยค**) in the sentence box to read the accumulated Thai sentence aloud.
- **Global Sound Toggle**: The **Sound** button in the control panel mutes/unmutes both SFX and TTS across Translator mode and Hyper Mode (persisted in `localStorage`).
- **Hyper Mode**: Optional gesture-triggered Anime VFX overlay sharing the same webcam feed.

## Project Structure

```text
.
├── index.html
├── package.json
├── requirements.txt            # Python ML dependencies
├── public/
│   ├── favicon.svg
│   ├── models/tsl/             # Active production ONNX model, labels, inference config
│   ├── ort/                    # ONNX Runtime Web WASM binary
│   └── sounds/                 # Hyper Mode SFX
├── src/
│   ├── components/             # Header, CameraStage, ControlPanel, EffectSelector
│   ├── core/                   # audioManager, particleSystem, useVisionEngine
│   ├── effects/                # Hyper Mode VFX effects
│   └── tsl/                    # preprocess, inference, gating, TslSidebarCard, useTslTranslator
└── ml/
    ├── dataset.py
    ├── model.py
    ├── train.py                # Unified trainer (defaults to exp12g 3-seed ensemble)
    ├── eval.py                 # Unified evaluator (defaults to unseen-signer ONNX eval)
    ├── export_onnx.py
    ├── models/                 # Production model mirror + gitignored seed weights
    ├── reports/                # Active unseen-signer evaluation reports
    └── data/                   # Local datasets (gitignored)
```

## Setup & Commands

### Web App

```bash
npm install
npm run dev      # Local development server
npm run build    # Type-check (tsc -b) + production bundle (dist/)
```

### Python / ML Pipeline

```bash
python -m venv ml/.venv
pip install -r requirements.txt

# Train (defaults to production exp12g 3-seed ensemble; writes to ml/models/)
python ml/train.py

# Train and deploy directly to public/models/tsl/tsl_model.onnx
python ml/train.py --deploy

# Evaluate unseen-signer video test set (default mode -> outputs to ml/reports/)
python ml/eval.py

# Evaluate a PyTorch checkpoint on the val split
python ml/eval.py --mode val --ckpt ml/models/deploy_seeds/deploy_70_exp12g_seed_42.pt
```

## Unseen-Signer Evaluation

Evaluated the production ONNX model (`public/models/tsl/tsl_model.onnx`, `exp12g_mild128_hflip15_facedrop05_70_347_ens3`, input `[1, 60, 347]`) on an unseen signer test set in `ml/data/test_unseen/` using [ml/eval.py](ml/eval.py).

- **Dataset**: **15 classes**, **45 clips** (`.mov` / `.MOV`)
- **Raw Top-1 Accuracy**: **86.67%** (39 / 45)
- **Macro F1 (eval classes)**: **0.8648**
- **Top-3 Accuracy**: **97.78%**
- **With Production Guardrails** (`conf >= 0.70`, `margin >= 0.25`, `p_null <= 0.20`, fallback from `src/tsl/types.ts` since thresholds are not in `inference_config.json`):
  - **Accepted**: 29 / 45 (64.4%)
  - **Rejected**: 16 / 45 (35.6%)
  - **Accepted Correct**: 27
  - **False Positives (Accepted Wrong)**: 2
  - **Precision on Accepted**: **93.10%**
  - **End-to-End Accepted Correct Rate**: **60.00%**

### Confusion Matrix

![Unseen Signer Confusion Matrix](ml/reports/unseen_confusion_matrix.png)

Full reports:
- [ml/reports/unseen_eval_summary.md](ml/reports/unseen_eval_summary.md)
- [ml/reports/unseen_eval_results.json](ml/reports/unseen_eval_results.json)
- [ml/reports/unseen_confusion_matrix.png](ml/reports/unseen_confusion_matrix.png)

## Dataset & Attribution

- **TSL-51 (Namonpas Viriyaroj, CC BY-NC-SA 4.0)**
- Raw and processed datasets (as well as personal unseen-signer test videos) are excluded from GitHub via `.gitignore`.
- To re-run training or evaluation locally, place your downloaded data under `ml/data/`:
  - `ml/data/raw/` — original dataset clips
  - `ml/data/processed_70/` — preprocessed 70-class sequences (`splits.csv`, `z_features_70.npz`)
  - `ml/data/test_unseen/<class_id>/*.mov` — unseen-signer test videos organized by folder name matching `public/models/tsl/labels.json`

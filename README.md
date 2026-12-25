# AriseSign — ระบบแปลภาษามือไทยแบบเรียลไทม์ (Real-Time Thai Sign Language Translator)

**AriseSign** คือเว็บแอปพลิเคชันสำหรับแปลภาษามือไทย (Thai Sign Language: TSL) แบบเรียลไทม์ที่ทำงานบนฝั่งเบราว์เซอร์แบบ Client-Side ด้วย **MediaPipe Tasks** และ **ONNX Runtime Web (WASM)** พร้อมชุดสคริปต์ Python สำหรับฝึกสอน ส่งออกโมเดล และประเมินผล

---

## 📌 ขอบเขตของโปรเจกต์ (Project Scope)

### 1. การดึงลักษณะเด่นและการจัดการข้อมูล (Feature Extraction & Dataset)
- รองรับ **70 คลาส** (69 ท่าภาษามือไทย + คลาส `null_act` สำหรับช่วงพัก/ไม่ใช่ท่าภาษามือ) ตามรายการใน [public/models/tsl/labels.json](public/models/tsl/labels.json)
- สกัดจุดสำคัญแบบไม่กลับซ้าย-ขวา (unmirrored) ด้วย MediaPipe 3 ตัว ได้แก่ `PoseLandmarker` (ไหล่-ศอก-ข้อมือ 6 จุด), `HandLandmarker` (มือซ้าย-ขวาข้างละ 21 จุด), และ `FaceLandmarker` (คิ้วและมุมปาก 6 จุด: `[105, 70, 300, 334, 61, 291]`)
- ปรับสเกลและจุดอ้างอิงด้วยจุดกึ่งกลางและระยะห่างหัวไหล่ จากนั้น resample เป็นลำดับความยาวคงที่ **60 เฟรม** รวม **347 ฟีเจอร์ต่อเฟรม** (`[1, 60, 347]`, `float32`) ตามข้อกำหนดใน [public/models/tsl/inference_config.json](public/models/tsl/inference_config.json):
  - ตำแหน่ง 2D (`pose_xy` 12 + `lh_xy` 42 + `rh_xy` 42) และความเร็ว (`delta` 96) + flag การพบมือ (`lh_present`, `rh_present` 2) = **194**
  - ใบหน้า 6 จุดแบบ head-centered (`face_xy` 12) + `delta_face_xy` ก่อน head-center (12) + `face_present` (1) = **25**
  - ความลึกแกน Z ที่ normalize แล้ว (`pose_z` 6 + `lh_z` 21 + `rh_z` 21) = **48**
  - รูปทรงมือแบบอ้างอิงข้อมือ (`lh_handshape` 40 + `rh_handshape` 40, scale ด้วยระยะข้อมือถึงข้อนิ้วกลาง) = **80**
- ข้อมูลชุดฝึกและวิดีโอทดสอบ (`ml/data/`) ถูกกันออกจาก GitHub ผ่าน [.gitignore](.gitignore)

### 2. การสร้างและฝึกสอนโมเดล (Model Training)
- สถาปัตยกรรมหลักใน [ml/model.py](ml/model.py) คือ **`SignRNN`** (2-layer **BiGRU**, `hidden_size=128`):
  - Input projection: `LayerNorm -> Linear(347, 128) -> GELU -> Dropout(0.2)`
  - Sequence encoder: 2-layer Bidirectional GRU (`dropout=0.3`)
  - Pooling & head: ต่อผล `mean_pool` และ `max_pool` (`512` มิติ) ผ่าน `LayerNorm -> Dropout(0.35) -> Linear(512, 70)`
- ใช้สูตร **`exp12g_mild128_hflip15_facedrop05`** ใน [ml/train.py](ml/train.py) โดยค่าเริ่มต้น:
  - ฝึกแบบ **3-seed Probability Ensemble** (`seeds = [42, 101, 202]`, `epochs = 80`)
  - Optimizer: `AdamW(lr=1e-3, weight_decay=1e-2)`, Scheduler: `CosineAnnealingLR -> 0.0`, Loss: `CrossEntropyLoss(label_smoothing=0.05)`
  - Augmentation & Sampling: `mild_weighted` sampler (`null_act=1.0`, `min(sqrt(median / count), 2.0)`), horizontal flip แบบสลับมือ/ใบหน้า/แกน Z ครบถ้วน (`hflip_p=0.15`), และ face dropout (`face_drop_p=0.05`)
- รวมโมเดลทั้ง 3 seed ด้วยคลาส `Ensemble3BiGRU` ที่คำนวณ `log(clamp(mean_prob, min=1e-7))` แล้วส่งออกเป็นไฟล์ ONNX เดี่ยว (`opset 17`) เพื่อใช้งานในเว็บเบราว์เซอร์ (สามารถส่งออกโมเดลเดี่ยวเพิ่มเติมผ่าน [ml/export_onnx.py](ml/export_onnx.py))

### 3. การประเมินผลโมเดล (Model Evaluation)
- สคริปต์ [ml/eval.py](ml/eval.py) รองรับการวัดผลโมเดล ONNX จริงบนชุดวิดีโอ **Unseen Signer** (`--mode unseen`, ค่าเริ่มต้น) ด้วย pipeline ที่ตรงกับฝั่งเว็บ (รวมการอ่าน rotation metadata ของไฟล์ `.mov`/`.mp4`/`.webm`) และรองรับการวัดผล PyTorch checkpoint บน `val` split (`--mode val --ckpt <path>`)
- **ผลประเมิน Unseen-Signer ล่าสุด** (`exp12g_mild128_hflip15_facedrop05_70_347_ens3`, **15 คลาส**, **45 คลิป**):

| มุมมองการวัดผล | ตัวชี้วัด | ผลลัพธ์ |
| :--- | :--- | ---: |
| **Raw Top-1 Model** | Correct / Total | 39 / 45 |
| **Raw Top-1 Model** | Top-1 Accuracy | **86.67%** |
| **Raw Top-1 Model** | Macro F1 (eval classes) | **0.8648** |
| **Raw Top-1 Model** | Top-3 Accuracy | **97.78%** |
| **With Production Guardrails** (`conf >= 0.70`, `margin >= 0.25`, `p_null <= 0.20`) | Accepted / Rejected | 29 (64.4%) / 16 (35.6%) |
| **With Production Guardrails** | Accepted Correct / False Positives | 27 / 2 |
| **With Production Guardrails** | Precision on Accepted | **93.10%** |
| **With Production Guardrails** | End-to-End Accepted Correct Rate | **60.00%** |

ไฟล์รายงานข้อความและข้อมูลผลลัพธ์:
- [ml/reports/unseen_eval_summary.md](ml/reports/unseen_eval_summary.md) — สรุปผลรายคลาสและรายการคลิปที่ทายผิด
- [ml/reports/unseen_eval_results.json](ml/reports/unseen_eval_results.json) — ผลลัพธ์ดิบรายคลิปพร้อม `top3`, `conf`, `margin`, `p_null`

### 4. การทำนายผลสดผ่านเว็บเบราว์เซอร์ (Real-Time Web Inference)
- โหลดโมเดล `public/models/tsl/tsl_model.onnx` ผ่าน `onnxruntime-web` (WASM, ไฟล์ `/ort/ort-wasm-simd-threaded.wasm`) โดยประมวลผลบนเครื่องผู้ใช้
- ใช้ค่า Guardrails เริ่มต้นจาก [src/tsl/types.ts](src/tsl/types.ts) ร่วมกับการรวมความน่าจะเป็นของคำที่มีหลายท่า (`mergeVariants: true`):
  - `windowMs`: `2600 ms`
  - `confThreshold`: `0.70`
  - `marginThreshold`: `0.25`
  - `maxNullProb`: `0.20`
  - `stabilityVotes`: `2`, `cooldownMs`: `1200 ms`
  - `minMotion`: `0.015`, `minHandPresentRatio`: `0.20`
- รองรับการสะสมคำเป็นประโยค (`Sentence Buffer`) พร้อมการยืนยันคำแบบ Hands-Free (พยักหน้า/ส่ายหน้า) หรือกดปุ่มยืนยันด้วยตนเอง
- **การอ่านออกเสียง (Manual TTS)**: เมื่อเพิ่มคำใหม่เข้าประโยคระบบจะทำงานเงียบ (ไม่อ่านอัตโนมัติ) ผู้ใช้สามารถกดปุ่ม **อ่านทั้งประโยค** เพื่อสั่งให้ Web Speech API (`th-TH`) อ่านประโยคที่สะสมไว้ และควบคุมการปิด/เปิดเสียงทั้งแอปได้ผ่านปุ่ม **Sound** (บันทึกค่าใน `localStorage`)

---

## 🛠 โครงสร้างของโปรเจกต์ (Project Directory Structure)

```text
.
├── .gitignore                  # กำหนดไฟล์/โฟลเดอร์ที่กันออกจาก Git (เช่น ml/data/, วิดีโอ, weights)
├── index.html                  # หน้า HTML หลัก, ชื่อหน้าเว็บ AriseSign และ favicon
├── package.json                # Dependencies และสคริปต์ฝั่งเว็บแอป
├── requirements.txt            # Python dependencies สำหรับการฝึกสอนและประเมินผล ML
├── README.md                   # เอกสารประกอบโปรเจกต์ฉบับนี้
├── vite.config.ts              # การตั้งค่า Vite build
├── public/
│   ├── favicon.svg             # ไอคอน AriseSign สำหรับแท็บเบราว์เซอร์
│   ├── models/
│   │   └── tsl/
│   │       ├── tsl_model.onnx          # โมเดล ONNX (exp12g 3-seed ensemble)
│   │       ├── labels.json             # รายการ 70 คลาสและคำแปลภาษาไทย
│   │       └── inference_config.json   # สเปกฟีเจอร์ [1, 60, 347] และค่าตั้งค่า inference
│   └── ort/
│       └── ort-wasm-simd-threaded.wasm # ไบนารี WASM สำหรับ onnxruntime-web
├── src/
│   ├── App.tsx                 # คอมโพเนนต์หลักและสถานะเสียงรวม (Global Sound toggle)
│   ├── components/             # Header, CameraStage, ControlPanel
│   ├── core/                   # audioManager (SFX/TTS/localStorage), useVisionEngine
│   └── tsl/
│       ├── preprocess.ts       # ดึง landmark และสร้างเทนเซอร์ [1, 60, 347] ให้ตรงกับฝั่งเทรน
│       ├── inference.ts        # โหลดและรัน ONNX Runtime Web
│       ├── gating.ts           # ตรรกะ guardrail, voting และ cooldown
│       ├── types.ts            # TypeScript types และค่าเริ่มต้นของ Guardrails
│       ├── useTslTranslator.ts # Hook หลักสำหรับ pipeline แปลภาษามือสดและ TTS
│       └── TslSidebarCard.tsx  # UI แสดงผลการแปล ประโยคสะสม และ Debug & Guardrails
└── ml/
    ├── dataset.py              # ตัวจัดการ dataset, resampling และ feature extraction พื้นฐาน
    ├── model.py                # สถาปัตยกรรม SignRNN (BiGRU / BiLSTM)
    ├── train.py                # สคริปต์เทรนหลัก (ค่าเริ่มต้น: exp12g 3-seed ensemble)
    ├── eval.py                 # สคริปต์ประเมินผลหลัก (ค่าเริ่มต้น: Unseen Signer ONNX eval)
    ├── export_onnx.py          # สคริปต์ช่วยส่งออกโมเดลเป็น ONNX
    ├── scripts/                # สคริปต์ช่วยเตรียมและตรวจสอบข้อมูลชุดฝึก
    ├── models/                 # สำเนาโมเดลหลักและโฟลเดอร์ weights ชั่วคราว (gitignored)
    ├── reports/
    │   ├── unseen_eval_summary.md      # สรุปผลการประเมิน Unseen Signer
    │   └── unseen_eval_results.json    # ผลลัพธ์ละเอียดรายคลิป
    └── data/                   # ข้อมูลชุดฝึกและวิดีโอทดสอบในเครื่อง (gitignored)
```

---

## 💻 เทคโนโลยีที่เลือกใช้ (Tech Stack)

| หมวดหมู่ | เทคโนโลยี / ไลบรารี |
| :--- | :--- |
| **Web Frontend** | React `19.3.1`, TypeScript `~7.0.2`, Vite `8.4.3`, `lucide-react`, Oxlint |
| **Client-Side AI / Vision** | `@mediapipe/tasks-vision` (`^1.4.0`), `onnxruntime-web` (`^1.31.1`, WASM), Web Speech API (`speechSynthesis`) |
| **ML Training & Evaluation (Python)** | PyTorch (`>=2.2`), ONNX (`>=1.16`), ONNX Runtime (`>=1.17`), OpenCV (`>=4.9`), MediaPipe (`>=0.10.14`), NumPy, scikit-learn, Matplotlib, tqdm |

---

## 🚀 ขั้นตอนการเริ่มใช้งาน (Usage Instructions)

### 1. ติดตั้ง Dependencies

**ฝั่งเว็บแอปพลิเคชัน:**
```bash
npm install
```

**ฝั่ง Python / ML (ทางเลือก หากต้องการเทรนหรือประเมินผลโมเดลเอง):**
```bash
python -m venv ml/.venv
pip install -r requirements.txt
```

### 2. การเปิดใช้งานเว็บแอปพลิเคชัน

```bash
# รันเซิร์ฟเวอร์พัฒนาในเครื่อง
npm run dev

# ตรวจสอบ TypeScript (tsc -b) และสร้างชุดไฟล์ build ในโฟลเดอร์ dist/
npm run build

# ตรวจสอบโค้ดด้วย linter
npm run lint
```

### 3. การเตรียมข้อมูลสำหรับเทรน/ประเมินผล (Optional)

ดาวน์โหลดชุดข้อมูล TSL-51 แล้วจัดวางไว้ในเครื่องใต้โฟลเดอร์ `ml/data/` (ถูก ignore ใน `.gitignore`):
- `ml/data/raw/` — ไฟล์วิดีโอ/ข้อมูลต้นฉบับ
- `ml/data/processed_70/` — ข้อมูลที่สกัด landmark แล้ว (`splits.csv`, `z_features_70.npz`)
- `ml/data/test_unseen/<class_id>/*.mov` — วิดีโอทดสอบ Unseen Signer โดยใช้ชื่อโฟลเดอร์ให้ตรงกับ `class_id` ใน [public/models/tsl/labels.json](public/models/tsl/labels.json)

### 4. การฝึกสอนและ Export โมเดล

```bash
# เทรนโมเดล exp12g แบบ 3-seed ensemble (บันทึกที่ ml/models/ โดยไม่ทับ public/)
python ml/train.py

# เทรนแบบ single seed
python ml/train.py --mode single --seeds 42
```

หากต้องการส่งออก checkpoint เดี่ยวเป็น ONNX แยกต่างหาก สามารถใช้งาน [ml/export_onnx.py](ml/export_onnx.py) ได้โดยตรง

### 5. การประเมินผลโมเดล

```bash
# ประเมินผลโมเดล ONNX บนชุดวิดีโอ Unseen Signer (ค่าเริ่มต้น -> บันทึกที่ ml/reports/)
python ml/eval.py

# ประเมินผล PyTorch checkpoint บน val split
python ml/eval.py --mode val --ckpt ml/models/deploy_seeds/deploy_70_exp12g_seed_42.pt
```

---

## 📚 แหล่งข้อมูลและการอ้างอิง (Dataset & Attribution)

- **ชุดข้อมูลอ้างอิง**: **TSL-51** โดย **Namonpas Viriyaroj** (สัญญาอนุญาต **CC BY-NC-SA 4.0**)
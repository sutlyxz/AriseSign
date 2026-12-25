# Unseen-Signer Evaluation Summary

- **Model**: `public/models/tsl/tsl_model.onnx` (`exp12g_mild128_hflip15_facedrop05_70_347_ens3`)
- **Input Shape**: `[1, 60, 347]` (parity-safe `exp12g` 347-dim)
- **Dataset**: `ml/data/test_unseen` — **15 classes**, **45 clips**
- **Confusion Matrix**: `unseen_confusion_matrix.png` (font: `Leelawadee UI`)

## 1. Overall Results

### a) Raw Top-1 Model (No Guardrails)
| Metric | Value |
| :--- | ---: |
| Correct / Total | 39 / 45 |
| Top-1 Accuracy | **86.67%** |
| Macro F1 (eval classes) | **0.8648** |
| Top-3 Accuracy | **97.78%** |

### b) With Production Guardrails
Thresholds (`src/tsl/types.ts defaults (fallback; thresholds not present in inference_config.json)`): `conf >= 0.70`, `margin >= 0.25`, `p_null <= 0.20`

| Metric | Value |
| :--- | ---: |
| Accepted Clips | 29 / 45 (64.4%) |
| Rejected Clips | 16 / 45 (35.6%) |
| Accepted Correct | 27 |
| False Positives (Accepted Wrong) | 2 |
| Precision on Accepted | **93.10%** |
| End-to-End Accepted Correct Rate | **60.00%** |

## 2. Per-Class Results

| Class ID | Thai | Support | Correct | Raw Acc | Precision | Recall | F1 | Accepted | Rejected |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `กิน_var_1` | กิน | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 3 | 0 |
| `ขนมปัง_var_1` | ขนมปัง | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 3 | 0 |
| `ขอบคุณ_เปิดมือสองข้าง` | ขอบคุณ | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 3 | 0 |
| `ขอโทษ_อายุเท่ากันหรือน้อยกว่า` | ขอโทษ | 3 | 1 | 33.3% | 0.500 | 0.333 | 0.400 | 3 | 0 |
| `คุณ_var_1` | คุณ | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 1 | 2 |
| `ฉัน_var_1` | ฉัน (ทั่วไป) | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 3 | 0 |
| `ชอบ_var_1` | ชอบ | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 3 | 0 |
| `ตลาด_var_4` | ตลาด | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 0 | 3 |
| `ทำไม_var_1` | ทำไม | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 3 | 0 |
| `น้ำ_var_1` | น้ำ | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 0 | 3 |
| `อะไร_var_1` | อะไร | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 1 | 2 |
| `เธอ_บุลคคลที่สาม` | เธอ | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 3 | 0 |
| `เหนื่อย_var_1` | เหนื่อย | 3 | 0 | 0.0% | 0.000 | 0.000 | 0.000 | 0 | 3 |
| `โรงเรียน_var_1` | โรงเรียน | 3 | 2 | 66.7% | 0.500 | 0.667 | 0.571 | 0 | 3 |
| `ไป_var_2` | ไป | 3 | 3 | 100.0% | 1.000 | 1.000 | 1.000 | 3 | 0 |

## 3. Misclassified Clips (Raw Top-1)

| File | True | Pred | Conf | Margin | p_null | Guardrail | Top-3 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `ขอโทษ_อายุเท่ากันหรือน้อยกว่า/02.MOV` | `ขอโทษ_อายุเท่ากันหรือน้อยกว่า` | `โรงเรียน_var_1` | 0.712 | 0.529 | 0.001 | ACCEPTED (FP) | โรงเรียน_var_1 (0.71), ขอโทษ_อายุเท่ากันหรือน้อยกว่า (0.18), มะม่วง_var_1 (0.01) |
| `ขอโทษ_อายุเท่ากันหรือน้อยกว่า/03.MOV` | `ขอโทษ_อายุเท่ากันหรือน้อยกว่า` | `โรงเรียน_var_1` | 0.787 | 0.697 | 0.001 | ACCEPTED (FP) | โรงเรียน_var_1 (0.79), ขอโทษ_อายุเท่ากันหรือน้อยกว่า (0.09), มะม่วง_var_1 (0.01) |
| `เหนื่อย_var_1/01.MOV` | `เหนื่อย_var_1` | `null_act` | 0.185 | 0.056 | 0.185 | REJECTED (pred_null, low_conf, low_margin) | null_act (0.18), เหนื่อย_var_1 (0.13), ร้อน_สองมือ (0.09) |
| `เหนื่อย_var_1/02.MOV` | `เหนื่อย_var_1` | `null_act` | 0.194 | 0.071 | 0.194 | REJECTED (pred_null, low_conf, low_margin) | null_act (0.19), ร้อน_สองมือ (0.12), เหนื่อย_var_1 (0.11) |
| `เหนื่อย_var_1/03.MOV` | `เหนื่อย_var_1` | `ร้อน_สองมือ` | 0.124 | 0.005 | 0.102 | REJECTED (low_conf, low_margin) | ร้อน_สองมือ (0.12), เรียน_var_1 (0.12), null_act (0.10) |
| `โรงเรียน_var_1/02.MOV` | `โรงเรียน_var_1` | `ขอโทษ_อายุเท่ากันหรือน้อยกว่า` | 0.525 | 0.428 | 0.001 | REJECTED (low_conf) | ขอโทษ_อายุเท่ากันหรือน้อยกว่า (0.52), โรงเรียน_var_1 (0.10), แต่งงาน_var_1 (0.04) |

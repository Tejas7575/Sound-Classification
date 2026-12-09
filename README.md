<div align="center">

# 🎙️ Environmental Sound Intelligence
### Audio-Pretrained Multi-Label Sound Event Detection with Offline Edge Fallback, Realistic Noise Benchmarking & Long-Audio Scanning

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue?style=for-the-badge&logo=python)
![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)
![Fold 5 Acc](https://img.shields.io/badge/51--Class%20Fold%205%20Acc-84.31%25-brightgreen?style=for-the-badge)
![PANNs Ceiling](https://img.shields.io/badge/PANNs%20CNN14%20Fold%205-90.20%25-0F766E?style=for-the-badge)

</div>

---

## 1. System Overview & Model Evolution

**Environmental Sound Intelligence** is a **51-class multi-label acoustic recognition and sound-in-noise localization platform** covering all **50 ESC-50 environmental sound classes plus speaker-disjoint `human_talking`** across 5 acoustic domains.

### Active Model & Fallback Architecture
- **Active Primary Model (`YAMNet-SED Frozen`, `models/model.onnx`, `13.35 MB`):** AudioSet-pretrained 16 kHz YAMNet backbone (`yamnet.h5`) paired with a Temporal Attention + Max-Pool Sound Event Detection (SED) head. Feature extraction uses a pure NumPy/SciPy STFT & 64-bin Log-Mel patch extractor (`10 × 96 × 64`) matching official AudioSet YAMNet with **zero TensorFlow or PyTorch runtime dependency** during ONNX inference (`4.37 ms` batch-averaged CPU latency).
- **Preserved Edge Fallback (`MobileNetV2-SED Lite`, `models/mobilenet_sed.onnx`, `3.76 MB` ONNX / `1.14 MB` TFLite):** 22.05 kHz 3-channel (`Log-Mel + PCEN + Delta`) inverted-residual CNN selectable directly via UI (`Fallback MobileNetV2-SED`) or API (`model_arch="mobilenet"`).
- **Offline Heavyweight Benchmark (`PANNs CNN14 Frozen`, `models/panns_cnn14_head.keras` + 312 MB `Cnn14`):** 32 kHz AudioSet Cnn14 evaluated under identical leak-free Folds 1–4 CV and untouched Fold 5 conditions as the accuracy ceiling benchmark (`90.20%` Fold 5 accuracy).
- **Long-Recording Full Coverage (`> 5.0s`):** Recordings longer than 5.0 seconds are partitioned into overlapping 5.0-second windows spanning the full audio duration (up to 24 windows), aggregating probabilities and per-window timestamps so events occurring after the first 5 seconds are preserved.
- **Calibrated Unknown/Uncertain Rejection:** Threshold `0.660` calibrated on held-out Fold 4 + unseen `unknown_val` negatives flags unfamiliar out-of-domain sounds as **`Uncertain / Unknown Sound`**, cutting unseen test False Accept Rate (FAR) from `60.42%` (default `0.35`) down to **`22.92%`** (`77.08%` rejection rate at `14.22%` known missed detection rate).

> **Historical Baseline Note (Superseded):** Earlier project documentation described an initial **16-class single-label** prototype (`640` ESC-50 clips, `64×216×1` Log-Mel MobileNetV2, `2.52 MB` Keras) that scored **79.69%** clean accuracy (`79.30%` macro F1) on a 128-clip 16-class Fold 5 subset. That historical 16-class prototype has been superseded by the **51-class multi-label SED system** below.

---

## 2. Measured Evaluation Results

All model comparisons were run under a strict, leak-free split protocol (`Max folds per (category, src_file) = 1`; `Max folds per speaker = 1` for `human_talking`):
- **Training Split:** ESC-50 + LibriSpeech Folds 1–3 (`1,236` core clips), augmented within folds with Stage B realistic background noises (`MS-SNSD noise_train`), within-fold 2-sound mixtures, pure-noise negatives (`y = 0`), and `Folds 1–3` weak-class external clips from `FSD50K` & `MS-SNSD` (excluding all ESC-50 Freesound IDs and Fold 4/5 uploaders).
- **Validation & Calibration Split:** Core Fold 4 (`408` clips) + held-out `unknown_val` negatives (`45` clips: non-target FSD50K classes & `MS-SNSD val_noise`).
- **Final Held-Out Test Split (Untouched During Development):** Core Fold 5 (`408` clips: `400` ESC-50 + `8` `human_talking`) + `200` within-Fold-5 2-sound overlaps + synthetic white/pink noise + `12` unseen `MS-SNSD noise_test` backgrounds + `48` completely unseen `unknown_test` negatives (`0` uploader/source overlap with `unknown_val` or training).

### A. 4-Fold Cross-Validation on Folds 1–4 (`Mean ± Std`, Fold 5 Untouched)

#### Stage A — Core Dataset Only (`1,644` Core Clips across Folds 1–4)
| Architecture | Input Pipeline | Clean Acc (%) | Macro F1 (%) | 2-Sound Overlap Micro-F1 | MS-SNSD Real 10 dB | Synth 0 dB | Unknown Rej / FAR |
|---|---|---:|---:|---:|---:|---:|---:|
| **MobileNetV2-SED Lite** *(18-ep CV budget)* | 22.05 kHz 3-ch (`96×216×3`) | `60.96 ± 2.84` | `59.62 ± 2.62` | `35.13%` | `41.18%` | `28.68%` | `47.73%` / `52.27%` |
| **YAMNet-SED Frozen** | 16 kHz AudioSet (`10×96×64`) | `85.52 ± 0.33` | `84.67 ± 0.38` | `59.62%` | `64.46%` | `49.02%` | **`80.68%` / `19.32%`** |
| **YAMNet-SED Fine-Tuned** *(top blocks)* | 16 kHz AudioSet (`10×96×64`) | `85.34 ± 0.94` | `84.31 ± 1.19` | `58.89%` | `67.89%` | `53.43%` | `69.32%` / `30.68%` |
| **PANNs CNN14 Frozen** | 32 kHz AudioSet (`15×2048`) | **`92.28 ± 0.94`** | **`92.01 ± 0.92`** | **`73.77%`** | **`82.35%`** | **`72.30%`** | `79.55%` / `20.45%` |

#### Stage B — Weak-Class External Data + Realistic `MS-SNSD` Background Noise
| Architecture | Clean Acc (%) | Macro F1 (%) | 2-Sound Overlap Micro-F1 | MS-SNSD Real 10 dB | MS-SNSD Real 5 dB | Unknown Rej / FAR / MDR |
|---|---:|---:|---:|---:|---:|---:|
| **MobileNetV2-SED Lite** *(18-ep CV budget)* | `60.96 ± 1.60` | `59.59%` | `32.68%` | `43.14%` (+1.96) | `34.80%` (+7.84) | `42.05%` / `57.95%` / `20.32%` |
| **YAMNet-SED Frozen** | `84.61 ± 1.11` | `83.75%` | `59.67%` | `66.91%` (+2.45) | `54.41%` (+2.20) | `77.27%` / `22.73%` / `12.78%` |
| **YAMNet-SED Fine-Tuned** | `83.09 ± 0.53` | `82.06%` | `57.81%` | `66.18%` | `52.70%` | `84.09%` / `15.91%` / `15.35%` |
| **PANNs CNN14 Frozen** | **`92.46 ± 0.52`** | **`92.27%`** | **`72.65%`** | **`86.03%`** (+3.68) | **`79.66%`** (+5.40) | `75.00%` / `25.00%` / `7.67%` |

### B. Final Untouched Fold 5 Evaluation (Trained Folds 1–3, Calibrated Fold 4)

| Metric (408 Core Fold 5 + 48 Unseen Negatives) | MobileNetV2-SED Fallback (`3.76 MB` ONNX) | **YAMNet-SED Primary (`13.35 MB` ONNX)** | PANNs CNN14 Benchmark (`318.66 MB` total) |
|---|---:|---:|---:|
| **Fold 5 Clean Accuracy** | `74.26%` | **`84.31%`** (+10.05 pts) | **`90.20%`** (+15.94 pts) |
| **Macro F1-Score** | `72.71%` | **`83.75%`** (+11.04 pts) | **`89.88%`** (+17.17 pts) |
| **2-Sound Overlap Micro-F1** | `49.07%` | **`60.52%`** (+11.45 pts) | **`71.49%`** (+22.42 pts) |
| **Unseen MS-SNSD Real Noise (20 / 10 / 5 / 0 dB)** | `67.89 / 61.52 / 54.41 / 41.67%` | **`78.92 / 74.26 / 64.95 / 48.53%`** | **`87.50 / 83.58 / 79.66 / 70.83%`** |
| **Synthetic White Noise (20 / 10 / 5 / 0 dB)** | `68.14 / 68.14 / 60.29 / 51.72%` | `79.90 / 67.16 / 57.60 / 41.18%` | `88.48 / 81.13 / 73.77 / 63.97%` |
| **Calibrated Unknown Rejection (`unknown_test`)** | `56.25%` (`thr=0.530`) | **`77.08%`** (`thr=0.660`) | **`91.67%`** (`thr=0.700`) |
| **Unknown False Accept Rate (FAR)** | `43.75%` | **`22.92%`** *(vs 60.42% uncal.)* | **`8.33%`** |
| **Known Missed Detection Rate (MDR)** | `18.63%` | **`14.22%`** | `16.67%` |
| **Batch Avg CPU Latency** | `0.59 ms` | **`4.37 ms`** | `79.27 ms` |

- **`human_talking` Fold 5 Score (YAMNet-SED):** Precision `1.000`, Recall `1.000`, F1 `1.000` (`support = 8` unseen speakers).
- **Strongest Fold 5 Classes (`1.000` F1):** `clock_alarm`, `crow`, `glass_breaking`, `human_talking`, `rooster`, `sheep`, `siren`, `toilet_flush`.
- **Weakest Fold 5 Classes (`YAMNet-SED`):** `airplane` (`0.4286`), `washing_machine` (`0.4615`), `door_wood_creaks` (`0.5714`), `drinking_sipping` (`0.5714`), `helicopter` (`0.5714`), `can_opening` (`0.6667`), `pig` (`0.6667`), `water_drops` (`0.6667`).
- **Observed Trade-off on Synthetic vs Realistic Noise:** Realistic MS-SNSD noise is consistently harder than stationary white Gaussian noise for the visual baseline (`61.52%` vs `68.14%` at 10 dB). Meanwhile, `YAMNet-SED` trained with MS-SNSD `noise_train` improves MS-SNSD 10 dB accuracy by `+12.74` percentage points (`74.26%` vs `61.52%`) while maintaining stronger clean accuracy (`84.31%`), though synthetic stationary white noise at 0 dB remains challenging (`41.18%`).

<p align="center">
  <img src="results/performance_comparison.png" width="48%" alt="51-Class Fold 5 Architecture Comparison"/>
  <img src="results/noise_robustness.png" width="48%" alt="Synthetic vs MS-SNSD Realistic Noise Robustness"/>
</p>

---

## 3. Repository Architecture

```text
Sound Classification/
├── app.py                              # 7-page interactive Streamlit dashboard & live mic/upload UI
├── config.py                           # 51-class taxonomy, paths, and threshold settings
├── requirements.txt                    # Lean Cloud/CPU inference runtime deps (no TF/PyTorch required)
├── requirements-train.txt              # Optional offline training dependencies (TensorFlow, PyTorch, tf2onnx)
├── packages.txt                        # System apt deps for Streamlit Cloud (libsndfile1, ffmpeg)
├── src/
│   ├── audio_pretrained.py             # Pure-NumPy 16 kHz YAMNet patch extractor + YAMNet/PANNs builders
│   ├── audio_enhancement.py            # Mic cleanup, PCEN prep, 2s localization, & >5s overlapping windows
│   ├── model.py                        # Preserved MobileNetV2-SED builders + WeightedMultilabelBCE
│   ├── feature_extraction.py           # 3-channel Log-Mel + PCEN + Delta extractor (MobileNet fallback + visuals)
│   ├── external_data.py                # Leak-free MS-SNSD + FSD50K weak-class & unknown negative curation
│   ├── cv_benchmark.py                 # 4-Fold CV comparison on Folds 1–4 across all 4 architectures
│   ├── final_pipeline.py               # Folds 1–3 final training, Fold 4+neg calibration & Fold 5 comparison
│   ├── predict.py                      # Unified ONNX/TFLite/Keras inference (YAMNet + MobileNet fallback + >5s)
│   ├── evaluation.py / noise_testing.py# Standalone Fold 5 evaluation & noise testing utilities
│   ├── explainability.py               # Analytical Grad-CAM (MobileNet ONNX) & temporal-spectral saliency
│   └── gpu_utils.py / preprocessing.py # DirectML/CPU ONNX session caching & audio decoding
├── models/
│   ├── model.onnx / best_model.keras   # Active promoted primary model (YAMNet-SED 13.35 MB ONNX)
│   ├── yamnet_sed.onnx / .keras        # Explicit YAMNet-SED artifacts
│   ├── mobilenet_sed.onnx / .keras / .tflite # Preserved 22.05 kHz fallback artifacts
│   ├── panns_cnn14_head.keras          # Trained PANNs CNN14 SED head
│   ├── class_mapping.json              # Canonical 51-class index mapping
│   ├── class_thresholds.json           # Per-class + negative-calibrated unknown thresholds
│   └── preprocessing_config.json       # Active & fallback preprocessing metadata
├── results/
│   ├── cv_comparison.json              # Full Stage A & Stage B Folds 1–4 CV results
│   ├── metrics.json                    # Untouched Fold 5 3-architecture benchmark & per-class P/R/F1
│   ├── noise_robustness.json           # Synthetic white, pink mid-burst, & unseen MS-SNSD test results
│   ├── classification_report.txt       # Full 51-class precision/recall/F1 table
│   └── *.png                           # Generated confusion matrix, noise curves, CV & Fold 5 bar charts
└── tests/test_project.py               # Automated unit, pipeline, long-audio, unknown, & AppTest checks
```

---

## 4. Setup, Deployment & Reproducibility

### Run Locally or on Streamlit Cloud (Offline CPU ONNX Runtime)
```bash
pip install -r requirements.txt
streamlit run app.py
```
No TensorFlow or PyTorch installation is required at runtime; inference runs from committed `models/*.onnx` files via ONNX Runtime (`CPUExecutionProvider` on Linux/Cloud or `DmlExecutionProvider` on Windows GPU).

### Re-Run Full Evaluation & Tests (Offline Training Environment)
```bash
pip install -r requirements-train.txt
python -m unittest tests/test_project.py -v
python src/cv_benchmark.py --stages core augmented
python src/final_pipeline.py
```

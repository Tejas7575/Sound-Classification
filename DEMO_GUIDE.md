# 🎓 Interactive Walkthrough & Demonstration Guide — 51-Class Environmental Sound Intelligence

This guide walks through the current **51-class multi-label Environmental Sound Intelligence** system, its measured cross-validation and untouched **ESC-50 Fold 5** benchmarks, and practical steps for demonstrating live microphone, long-recording (`>5s`), overlapping multi-sound, unknown-sound rejection, and fallback model capabilities.

---

## 1. Pre-Demo Setup & Startup
1. Open PowerShell or Terminal in `D:\Projects\Sound Classification`.
2. Activate the virtual environment (or use any environment with `requirements.txt` installed):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   streamlit run app.py
   ```
3. Verify the sidebar indicates:
   - **`51-Class yamnet_sed`** (`13.35 MB` active ONNX, `83.75%` Fold 5 Macro F1)
   - **`Fallback ONNX: mobilenet_sed (3.76 MB)`**
   - **`Auto (Best Validated Model)`** selected under **Model Architecture**.

> **Historical Reference:** Previous versions of this guide covered an earlier 16-class single-label prototype (`640` clips, `79.69%` Fold 5 test accuracy). The current production system expands taxonomy to **51 classes**, switches primary inference to audio-pretrained **YAMNet-SED** (`84.31%` Fold 5 accuracy), preserves **MobileNetV2-SED** as fallback (`74.26%` Fold 5), and benchmarks against **PANNs CNN14** (`90.20%` Fold 5).

---

## 2. Live 5-Part Demonstration Flow

### Part 1: Home Dashboard & Verified Benchmarks
1. Start on **🏠 Home Dashboard** and inspect the top KPI cards:
   - **`51` Sound Categories** (`50 ESC-50 + Human Talking`)
   - **`84.31%` Fold 5 Clean Accuracy** (`+10.05` percentage points over `MobileNetV2-SED` fallback `74.26%`)
   - **`83.75%` Macro F1-Score** (`Core-16 subset: 89.84%`)
   - **`60.52%` 2-Sound Overlap Micro-F1**, **`74.26%` MS-SNSD Real Noise (10 dB)**, and **`77.08%` Held-Out Unknown Rejection** (`22.92%` False Accept Rate vs `60.42%` uncalibrated default)
2. Scroll to the **Measured Untouched Fold 5 Model Comparison** table comparing `MobileNetV2-SED Fallback` (`74.26%`), `YAMNet-SED Primary` (`84.31%`), and `PANNs CNN14 Benchmark` (`90.20%`) evaluated on the identical 408-clip Fold 5 and 48 unseen negative clips.

### Part 2: Live Speech (`Human Talking`) vs Environmental Sounds
1. Navigate to **🎙️ Live Sound Detection**.
2. Speak normally for 3–5 seconds into your microphone and click **Detect Sound**.
3. The **YAMNet-SED** primary model achieves **`100.0%` Fold 5 F1 (`1.000` precision/recall)** on `human_talking`, separating normal spoken voice from `laughing` and `coughing`.
4. Switch the sidebar **Inference Backbone** selector from `YAMNet-SED` to **`Fallback MobileNetV2-SED (22kHz)`** and re-classify to compare the 22.05 kHz 3-channel fallback directly in the UI.

### Part 3: Full-Duration Long Audio (`> 5.0s`) & Sound-in-Noise Testing
1. Open **📁 Upload Audio**.
2. Upload an audio recording **longer than 5 seconds** (for instance, a 10–15 second WAV containing quiet background noise in the first 5 seconds and an acoustic event after 6 seconds).
   - Confirm the blue **`Full Scan: N windows (0.0s – T.Ts)`** pill appears and the **2s / Window Acoustic Timeline** charts detections beyond 5.0 seconds.
3. Open the **🎵 Fold 5 Benchmark & Noise Simulator** tab to synthesize **Simultaneous 2-Sound Overlaps** (e.g., `dog` + `rain` or `siren` + `car_horn`) and verify multi-label detection pills (`Match Score`, `Class F1`, and `Active Time Window`).

### Part 4: Calibrated Unknown / Out-of-Domain Rejection
1. Upload a recording from an unmodeled acoustic class (e.g., solo piano, acoustic guitar, trumpet, or printer hum).
2. Because peak confidence falls below the Fold 4 + `unknown_val` calibrated cutoff (**`66.0%`** for `YAMNet-SED`), the interface displays **`⚠️ Uncertain / Unknown Sound`** alongside top-5 closest acoustic candidates rather than fabricating a confident wrong match.

### Part 5: Explainability & Acoustic Attribution (`📊 Prediction Results`)
1. Open **📊 Prediction Results** to inspect synchronized 3-channel `Log-Mel`, foreground-enhancing `PCEN`, and time-frequency saliency visualizations aligned with detected frame activations.

---

## 3. Concise Review Q&A Reference

- **Why keep ESC-50 Folds 1–4 for CV and Fold 5 strictly for final testing?**
  Canonical ESC-50 assigns all takes of a `(category, src_file)` clip to a single fold (and LibriSpeech `human_talking` assigns each speaker ID to a single fold). Tuning models and thresholds strictly on Folds 1–4 while leaving Fold 5 untouched prevents hyperparameter overfitting and source/speaker leakage.
- **Why promote `13.35 MB` YAMNet-SED over `318.7 MB` PANNs CNN14?**
  While `PANNs CNN14` reaches `90.20%` Fold 5 accuracy (`83.58%` @ 10 dB MS-SNSD real noise, `8.33%` unknown FAR), its `312 MB` backbone exceeds lightweight CPU/Streamlit Cloud deployment budgets (`~79 ms/clip`). `YAMNet-SED` gains `+10.05` percentage points in Fold 5 accuracy (`84.31%` vs `74.26%`) and `+12.74` points in MS-SNSD real noise (`74.26%` vs `61.52%`) at only `13.35 MB` ONNX and `4.37 ms` batch-averaged CPU latency, while preserving `MobileNetV2-SED` as fallback.
- **How does `Predict` run without TensorFlow or PyTorch on Cloud?**
  Feature extraction for `YAMNet-SED` (`16 kHz` STFT + 64-bin Log-Mel patches in `src/audio_pretrained.py`) and `MobileNetV2-SED` (`librosa` Log-Mel + PCEN + Delta in `src/feature_extraction.py`) runs in pure NumPy/SciPy/soxr and feeds directly into `onnxruntime` on `models/*.onnx`.

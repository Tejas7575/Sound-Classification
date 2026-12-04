# Environmental Sound Intelligence
### Lightweight and Explainable Environmental Sound Classification Using Deep Learning for Edge & GPU Devices

*A College Mini-Project for 5th Semester Computer Science & Engineering (Artificial Intelligence & Machine Learning).*

---

## 1. Abstract
Environmental Sound Classification (ESC) enables intelligent surveillance and automation systems to perceive acoustic events (such as animal distress, intruder glass breaking, emergency vehicle sirens, vehicle horns, footsteps, and severe weather) without invasive optical cameras. However, standard deep learning architectures (such as Audio Spectrogram Transformers, ResNet-50, and heavy ensembles) require billions of floating-point operations (FLOPs) and hundreds of megabytes of memory, rendering them impractical for resource-constrained edge hardware.

This project presents **Environmental Sound Intelligence**, an end-to-end, lightweight, and explainable deep learning system designed for edge execution and GPU-accelerated real-time classification. Built upon a 16-class deep learning architecture with inverted residual blocks operating on logarithmic Mel-spectrograms, the model classifies **16 distinct environmental sound categories** spanning animal vocalizations and urban/ambient acoustic events. Evaluated on the benchmark **ESC-50** dataset with strictly isolated folds (Folds 1–3 for training, Fold 4 for validation, and Fold 5 for testing), the system achieves **79.69% test accuracy** and **79.30% macro F1-score** on unseen test data.

The project features dual compute backends:
1. **GPU Acceleration:** DirectML on Windows DirectX 12 Compute targeting the laptop's dedicated **NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM)**, achieving an average inference latency of **~3.4 ms** (an **89× speedup** over CPU).
2. **Offline CPU Edge Execution:** Lightweight **TensorFlow Lite (`model.tflite`, 819.8 KB)** and **ONNX (`model.onnx`, 839.3 KB)** runtimes consuming under 4 MB of RAM.

The system integrates **Grad-CAM (Gradient-weighted Class Activation Mapping)** to provide visual and temporal attribution heatmaps, explaining the acoustic cues driving predictions. The application features a streamlined, professional dark-themed **Streamlit dashboard** supporting live laptop microphone recording with an instant **🔄 Retry** reset button, audio file uploads, top alternative candidate rankings, uncertainty detection, hardware device telemetry, and prediction audit logging.

---

## 2. Supported Sound Categories (16 Classes)

The system classifies 16 verified classes from the official ESC-50 dataset divided into two distinct groups:

| Group | Category Name | ESC-50 Label | Acoustic Profile & Characteristics |
| :--- | :--- | :--- | :--- |
| **Animal Sounds** | 🐕 Dog Bark | `dog` | Low-to-mid frequency transient bursts, repetitive barking impulses |
| **Animal Sounds** | 🐱 Cat Meow | `cat` | Mid-frequency vocalic sweeps (500 Hz – 2.5 kHz), harmonic glissando |
| **Animal Sounds** | 🐄 Cow Moo | `cow` | Low-frequency sustained resonant formant, fundamental ~100–300 Hz |
| **Animal Sounds** | 🐷 Pig Oink / Grunt | `pig` | Low-frequency raspy grunting, broad harmonic modulation |
| **Animal Sounds** | 🐓 Rooster Crow | `rooster` | Sharp high-frequency ascending acoustic signature with sustained hold |
| **Animal Sounds** | 🐸 Frog Croak | `frog` | Pulsed repetitive low-frequency bursts with rhythmic periodic clicks |
| **Animal Sounds** | 🐑 Sheep Bleat | `sheep` | Vibrato-like trembling mid-frequency formant modulation |
| **Animal Sounds** | 🦅 Crow Caw | `crow` | Harsh, broadband discordant vocal bursts with rapid attenuation |
| **Environmental Sounds** | 🚗 Car Horn | `car_horn` | Dual-tone resonant horn honk, stable continuous frequency band |
| **Environmental Sounds** | 🚨 Emergency Siren | `siren` | Periodic frequency-modulated sweeping pitch (wail / yelp) |
| **Environmental Sounds** | 🔨 Glass Breaking | `glass_breaking` | High-frequency transient impact (> 4 kHz) followed by shattering resonance |
| **Environmental Sounds** | 🌧️ Rain Falling | `rain` | Continuous diffuse broadband pink/white noise texture |
| **Environmental Sounds** | ⚡ Thunderstorm | `thunderstorm` | Deep subsonic low-frequency rumble accompanied by sudden high-energy claps |
| **Environmental Sounds** | 🌊 Sea Waves | `sea_waves` | Cyclic low-to-mid frequency swashing waves with smooth crescendos |
| **Environmental Sounds** | 👣 Footsteps | `footsteps` | Rhythmic impulsive transients spaced at walking tempo |
| **Environmental Sounds** | 🚁 Helicopter | `helicopter` | Low-frequency periodic blade-slap rhythm with strong mechanical throb |

---

## 3. Key Achievements & Empirical Performance

| Metric | Measured Value | Benchmark Context |
| :--- | :--- | :--- |
| **Test Accuracy (Fold 5)** | **79.69%** | Random Guess Baseline: 6.25% (1/16) |
| **Macro Precision** | **84.26%** | High precision across all 16 classes |
| **Macro Recall** | **79.69%** | Zero bias towards dominant classes |
| **Macro F1-Score** | **79.30%** | Harmonic mean of precision and recall |
| **GPU Inference Latency** | **3.4 ms** | NVIDIA GeForce RTX 3050 Laptop GPU (DirectML) |
| **CPU Inference Latency** | **~305 ms** | Standard laptop CPU (oneDNN Optimized) |
| **Speedup (GPU vs CPU)** | **~89× Faster** | Sub-5 millisecond real-time acoustic inference |
| **Keras Model Size** | **2.52 MB** | Inverted residual MobileNetV2 Spectrogram Adapter |
| **ONNX GPU Model Size** | **839.3 KB** | Compact DirectML engine format |
| **TFLite Edge Model Size**| **819.8 KB** | Sub-1MB flash storage footprint for embedded IoT |
| **Total Model Parameters** | **204,496** | 99% smaller than standard architectures like ResNet-50 |

---

## 4. Hardware Acceleration (MSI Thin 15 RTX 3050 Laptop)

- **Laptop Specifications:** MSI Thin 15, Intel Core i5 13th Gen CPU, NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM), Driver 621.01.
- **Why Upstream TensorFlow Runs on CPU on Windows:** Starting with TensorFlow 2.11+, native Windows TensorFlow dropped CUDA support and defaulted strictly to CPU execution (`WARNING:tensorflow:TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11`).
- **Our Hardware Acceleration Solution:** We deployed Microsoft DirectML via ONNX Runtime (`onnxruntime-directml`). DirectML interfaces directly with DirectX 12 Compute Shaders on the NVIDIA RTX 3050 Laptop GPU.
- **Latency Comparison:**
  - **NVIDIA GeForce RTX 3050 Laptop GPU (DirectML):** `3.44 ms`
  - **Intel Core i5 13th Gen CPU (oneDNN):** `305.94 ms`
  - **Result:** **89× real-world speedup**, enabling instant acoustic classification with live telemetry displayed directly in the dashboard sidebar.

---

## 5. Dataset & Strict Fold Partitioning

The system utilizes the genuine **ESC-50 (Dataset for Environmental Sound Classification)**:
- **Official Repository:** [https://github.com/karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50)
- **Audio Specification:** 5.0-second recordings, 44.1 kHz raw audio, WAV format.
- **Data Selection:** 40 recordings per class × 16 classes = **640 total recordings**.
- **Strict Fold Separation (Zero Data Leakage):**
  - **Training Split (Folds 1, 2, 3):** 384 recordings (expanded to 1,536 samples via dual-domain data augmentation: waveform pitch/gain/shift and SpecAugment frequency/time masking).
  - **Validation Split (Fold 4):** 128 recordings (used for multi-architecture selection and early stopping).
  - **Independent Test Split (Fold 5):** 128 recordings (strictly withheld until final evaluation).

---

## 6. End-to-End System Pipeline

```
+-------------------------------------------------------------+
|                        AUDIO INPUT                          |
|  [Option A: Laptop Microphone]   [Option B: Audio File (.wav/.mp3)]
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|                  AUDIO PREPROCESSING PIPELINE               |
|  - Resample to 22,050 Hz; Mono; 5.0s (110,250 samples)      |
|  - Safe Amplitude Normalization [-1.0, 1.0]; Silence Check  |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|                 FEATURE EXTRACTION ENGINE                   |
|  - Log Mel-Spectrogram (64 bins, n_fft=1024, hop=512)       |
|  - Tensor Shape: (64, 216, 1)                               |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|               NEURAL NETWORK INFERENCE ENGINE               |
|  - Primary: NVIDIA GeForce RTX 3050 Laptop GPU (DirectML)   |
|  - Fallback: Intel Core i5 CPU (oneDNN / TFLite)            |
+------------------------------+------------------------------+
                               |
         +---------------------+---------------------+
         |                                           |
         v                                           v
+-----------------------------+     +-----------------------------+
|    CLASSIFICATION HEAD      |     |  EXPLAINABLE AI (Grad-CAM)  |
| - Top Predicted Category    |     | - Gradient of class score   |
| - Confidence Percentage     |     |   w.r.t. convolutional layer|
| - Top Alternative Rankings  |     | - Saliency overlay & bounds |
| - Working 🔄 Retry Button   |     | - Diagnostic region analysis|
+--------------+--------------+     +--------------+--------------+
               |                                   |
               +-----------------+-----------------+
                                 |
                                 v
+-------------------------------------------------------------+
|                   STREAMLIT DASHBOARD                       |
|  - Live Microphone with 🔄 Retry Reset                      |
|  - File Upload & ESC-50 Test Bench                          |
|  - Mel-Spectrogram & Grad-CAM Heatmap                       |
|  - Hardware Device Telemetry & Prediction Audit History     |
+-------------------------------------------------------------+
```

---

## 7. Project Directory Structure

```
d:\Projects\Sound Classification\
├── app.py                      # Professional Streamlit Dashboard Application
├── config.py                   # Global 16-class configuration & hyperparameter constants
├── requirements.txt            # Locked Python dependencies
├── README.md                   # Full academic report & documentation
├── DEMO_GUIDE.md               # Examiner walkthrough & viva defense script
├── run_dashboard.bat           # 1-click Windows launcher (starts server & opens browser)
├── run_dashboard.ps1           # 1-click PowerShell launcher
│
├── data/                       # Dataset Storage
│   ├── ESC-50/                 # Master ESC-50 audio recordings and official metadata
│   ├── target_esc50.csv        # Filtered 16-class metadata (640 recordings)
│   └── dataset_summary.json    # Summary statistics of class distributions
│
├── models/                     # Saved Model Artifacts
│   ├── best_model.keras        # Best trained 16-class Keras model (2.52 MB)
│   ├── model.onnx              # Exported ONNX GPU model for DirectML (839.3 KB)
│   ├── model.tflite            # Exported edge TensorFlow Lite model (819.8 KB)
│   ├── class_mapping.json      # Class index to category mapping
│   └── preprocessing_config.json # Stored audio preprocessing parameters
│
├── src/                        # Modular Source Code
│   ├── __init__.py
│   ├── gpu_utils.py            # NVIDIA GPU telemetry & DirectML acceleration utilities
│   ├── download_data.py        # Automatic dataset downloading & verification
│   ├── preprocessing.py        # Resampling, mono, pad/crop, normalization
│   ├── feature_extraction.py   # Log Mel-spectrogram computation & scaling
│   ├── model.py                # 5 benchmarked neural network architectures
│   ├── tflite_utils.py         # Keras to TFLite converter & edge benchmarker
│   ├── train.py                # Multi-architecture training & comparison pipeline
│   ├── predict.py              # Inference, top alternative rankings & history storage
│   ├── explainability.py       # Grad-CAM heatmap & region analysis
│   ├── evaluation.py           # Test set evaluation & confusion matrix
│   └── noise_testing.py        # Synthetic SNR background noise experiment
│
├── results/                    # Generated Metrics and Plots
│   ├── metrics.json            # Final test evaluation metrics
│   ├── classification_report.txt # Text classification report
│   ├── confusion_matrix.png    # 16x16 Confusion matrix heatmap
│   ├── performance_comparison.png # Per-class Precision, Recall, F1 chart
│   ├── training_curves.png     # Accuracy & Loss curves over epochs
│   ├── model_comparison.json   # Multi-architecture benchmark metrics
│   └── prediction_history.json # Saved prediction audit log
│
└── tests/                      # Automated Unit Test Suite
    ├── __init__.py
    └── test_project.py         # 24 automated tests covering all modules & GPU
```

---

## 8. Quickstart & Running from GitHub

### Option A: Deploy Live on Streamlit Community Cloud (from GitHub)
1. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account (`Tejas7575`).
2. Click **Create app** → **Deploy a public app from GitHub** (or choose your repository if authorized for private repos).
3. Set:
   - **Repository:** `Tejas7575/Sound-Classification`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy** — Streamlit Cloud automatically installs system audio libraries from `packages.txt` and cross-platform runtime dependencies from `requirements.txt` (running ONNX Runtime CPU inference with `models/model.onnx`). Fold 5 benchmark audio clips in the simulator are fetched on-demand from ESC-50 when selected.

### Option B: Clone & Run Locally
```bash
git clone https://github.com/Tejas7575/Sound-Classification.git
cd Sound-Classification
python -m venv .venv
```
Install inference dependencies (or `requirements-train.txt` if you also want TensorFlow/Keras training & TFLite tools):
```powershell
.\.venv\Scripts\pip install -r requirements.txt
```
*(Optional)* Download the full ESC-50 dataset locally for offline training or bulk evaluation:
```powershell
.\.venv\Scripts\python.exe src/download_data.py
```

### Run Automated Test Suite
Verify that automated tests pass:
```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_project.py
```

### Launch the Streamlit Dashboard Locally
Launch using the 1-click batch launcher (Windows):
```cmd
.\run_dashboard.bat
```
Or directly via Streamlit:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
The application will launch and open automatically in your browser at `http://localhost:8501`.

---

## 9. Academic Conclusion
**Environmental Sound Intelligence** demonstrates that lightweight, explainable, and noise-robust deep learning can be deployed on standard laptop hardware using both dedicated GPU acceleration (NVIDIA RTX 3050 Laptop GPU via DirectML) and ultra-lightweight CPU edge execution (TFLite/ONNX). By pairing an optimized neural architecture with Grad-CAM gradient attribution, the system provides transparent, trustworthy acoustic intelligence suitable for real-world smart city and home security applications.

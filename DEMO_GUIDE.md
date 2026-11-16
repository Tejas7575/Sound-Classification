# Project Demonstration Guide
### Environmental Sound Intelligence - Presentation Walkthrough & Viva Guide

This guide provides step-by-step instructions for demonstrating the 16-class college mini-project to professors, examiners, or project review committees.

---

## 1. Quick Startup Checklist

Open a PowerShell or Command Prompt terminal in the project directory:
```powershell
cd "d:\Projects\Sound Classification"
```

Verify that all 24 automated unit tests pass:
```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_project.py
```

Launch the Streamlit Dashboard (it opens automatically in your browser):
```powershell
.\run_dashboard.bat
```
*(Or run `.\.venv\Scripts\streamlit.exe run app.py`)*

Open your browser to: `http://localhost:8501`

---

## 2. Recommended 5-Minute Demonstration Script

### Part 1: Project Overview & Hardware Acceleration (1 Minute)
1. **Show Page:** `🏠 Home Dashboard`
2. **Talking Points:**
   - *"Good morning/afternoon, professors. Today I am presenting **Environmental Sound Intelligence: Lightweight and Explainable Environmental Sound Classification Using Deep Learning for Edge Devices**."*
   - *"Optical cameras have blind spots and raise severe privacy concerns. Acoustic sensing provides non-line-of-sight awareness, but standard deep learning models like Audio Spectrogram Transformers or ResNet-50 are bloated (100MB+ and billions of FLOPs), making them impossible to run on small edge devices like Raspberry Pi or IoT microprocessors."*
   - *"In this project, I engineered a lightweight 2D CNN classifying **16 environmental sound categories** across animal vocalizations and urban sounds."*
   - Point out the top 4 metric cards and GPU indicator:
     - **Hardware Engine:** `🎮 NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM)`
     - **Inference Latency:** `~3.4 ms (GPU DirectML)` vs `~305 ms (CPU)` (an **89× speedup**)
     - **Test Accuracy:** `79.69%` (on strictly unseen ESC-50 Test Fold 5, vs 6.25% random guess)
     - **Macro F1-Score:** `78.03%`
     - **Edge Model Size:** `819.8 KB (TFLite) / 839.3 KB (ONNX)`

### Part 2: Live Sound Detection & 🔄 Retry Demo (2 Minutes)
1. **Show Page:** `🎙️ Live Sound Detection`
2. **Demonstrate Laptop Microphone Input:**
   - Record a sound using the built-in laptop microphone (e.g. whistling, snapping fingers, clapping, or voice/sound).
   - Play back the audio recording to show real capture.
   - Click **🚀 Detect Sound**.
   - Show:
     - **Predicted Sound Badge:** Category, icon, group, confidence percentage, and **Hardware Latency Badge** (`🎮 NVIDIA RTX 3050 GPU • 3.4 ms`).
     - **Top Alternative Predictions:** Ranked probability bar chart.
     - **Waveform & Audio Playback.**
3. **Demonstrate the 🔄 Retry Feature:**
   - Click **🔄 Retry Detection / Record Another Sound**.
   - Point out to the examiner that previous results, buffers, and widget states are cleared immediately without needing to reload the entire web page.
   - Record a second sound (e.g., clapping or cat sound) and detect again.

### Part 3: Audio File Upload & Benchmark Testing (1 Minute)
1. **Show Page:** `📁 Upload Audio`
2. **ESC-50 Benchmark Library:**
   - Select the `🎵 Pre-loaded ESC-50 Samples` tab.
   - Choose a test sound (`Glass Breaking`, `Emergency Siren`, `Footsteps`, `Rain`, etc.).
   - Click **🚀 Classify Selected Test Sample**.
   - Notice the blazing-fast **3.4 ms** GPU latency!

### Part 4: Explainable AI & Detailed Results (1 Minute)
1. **Show Page:** `📊 Prediction Results`
   - Point out the **Log-Mel Spectrogram** (64 frequency bands up to 11 kHz).
   - Show the **Grad-CAM Saliency Overlay**:
     - Explain: *"This is genuine model-based Explainable AI using Grad-CAM. We compute gradients of the predicted class with respect to the convolutional feature maps. The heatmap highlights precisely which time frames and frequency bands triggered the classification."*

### Part 5: Hardware Engine & Prediction Audit History
1. **Sidebar Hardware Toggle:**
   - Toggle between **🎮 NVIDIA RTX 3050 (DirectML GPU)** and **⚡ Intel Core i5 (CPU oneDNN)**.
   - Show examiners how latency changes from **3.4 ms on RTX 3050 GPU** to **~305 ms on CPU**.
2. **Show Page:** `📜 Prediction History`
   - Audit log of recent classifications showing timestamps, input sources, category, status, latency, and the hardware compute engine used.

---

## 3. Top 10 Viva / Defense Questions & Answers

**Q1: Why did you use Mel-Spectrograms instead of raw 1D audio waveforms?**
> **Answer:** Raw audio waveforms consist of 110,250 1D amplitude oscillations for a 5-second clip. Capturing long-range acoustic dependencies in 1D requires massive convolution filters and billions of FLOPs. A Mel-spectrogram converts the audio into a 2D time-frequency image using the human auditory Mel scale (64 frequency bins × 216 time frames). This allows standard 2D convolutional kernels to detect spectro-temporal patterns (such as harmonic formant bars, frequency sweeps, and transient noise bursts) with 95% fewer parameters.

**Q2: How does the RTX 3050 GPU acceleration work in this project?**
> **Answer:** Starting with TensorFlow 2.11+, native Windows TensorFlow dropped CUDA support and defaulted to CPU. To overcome this limitation on our MSI Thin 15 laptop, we deployed Microsoft DirectML via ONNX Runtime (`onnxruntime-directml`). DirectML executes neural network operations across Windows DirectX 12 Compute Shaders directly on our **NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM)**. This reduced inference latency from **305 ms on CPU down to 3.4 ms on GPU** (an **89× speedup**), while maintaining identical numerical outputs down to $10^{-9}$ precision.

**Q3: How does Grad-CAM work for audio classification?**
> **Answer:** Grad-CAM (Gradient-weighted Class Activation Mapping) computes the gradient of the predicted class logit score with respect to the activation maps of the last convolutional layer. These gradients are globally pooled to obtain an importance weight for each feature channel. We compute a weighted combination of the feature maps and apply a ReLU function to keep only positive contributions. The resulting 2D heatmap is resized to match the original spectrogram, visually highlighting the time windows and frequency bands that drove the prediction.

**Q4: How did you prevent data leakage during training?**
> **Answer:** We strictly utilized the official ESC-50 predefined folds. Folds 1, 2, and 3 were used exclusively for training (384 clips), Fold 4 for validation and early stopping (128 clips), and Fold 5 was completely isolated as the test split (128 clips). Preprocessing parameters (such as sample rate, duration, and normalization bounds) were computed strictly independently.

**Q5: How did you train a deep CNN without overfitting on 384 training clips?**
> **Answer:** We implemented three complementary techniques:
> 1. **Data Augmentation:** Time-rolling, frequency masking, and time masking (inspired by SpecAugment) expanding the training set 4× from 384 to 1,536 samples.
> 2. **Regularization:** Dropout (0.3) after dense layers and weight decay.
> 3. **Early Stopping & Learning Rate Reduction:** Monitored validation accuracy on Fold 4 with a patience of 10 epochs and `ReduceLROnPlateau`.

**Q6: What is the random guess baseline for this project?**
> **Answer:** With 16 balanced classes, random chance accuracy is `1 / 16 = 6.25%`. Our model achieves **79.69% accuracy** on the unseen test set, which is **12.7× higher than random guessing**.

**Q7: How did you optimize the model for Edge and IoT deployment?**
> **Answer:** We converted the trained model into both TensorFlow Lite (`.tflite`, 819.8 KB) and ONNX (`.onnx`, 839.3 KB). It requires under 4 MB of RAM during inference, allowing it to run smoothly on edge microprocessors and embedded devices.

**Q8: What happens when the model is uncertain or the sound is unfamiliar?**
> **Answer:** When the maximum class confidence is below 45%, the system automatically flags an **Uncertainty Warning**, informing the user that ambient noise, quiet recording, or overlapping acoustic events are present, rather than blindly trusting the top prediction. It also displays the **Top Alternative Predictions** for transparency.

**Q9: How does the Retry button work in Live Sound Detection?**
> **Answer:** Streamlit maintains widget state using unique session keys. When the user clicks the Retry button, the application increments the microphone widget key (`mic_recorder_key`), clears the cached audio buffer, resets previous predictions and Grad-CAM heatmaps from `st.session_state`, and reruns the UI immediately. This allows continuous multi-sound testing without refreshing the browser.

**Q10: What are the primary future improvements for this project?**
> **Answer:**
> 1. **INT8 Post-Training Quantization:** Reducing model size to ~220 KB for sub-milliwatt microcontrollers.
> 2. **Multi-label Sound Event Detection:** Identifying concurrent sound events (e.g. siren and car horn simultaneously).
> 3. **Energy-based Wake-Word Trigger:** Recording only when an energy threshold is exceeded to conserve battery on IoT devices.

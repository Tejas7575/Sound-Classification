"""Configuration settings for Environmental Sound Intelligence (16-Class System)."""

from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ESC50_DIR = DATA_DIR / "ESC-50"
ESC50_AUDIO_DIR = ESC50_DIR / "audio"
ESC50_META_FILE = ESC50_DIR / "meta" / "esc50.csv"
TARGET_CSV_PATH = DATA_DIR / "target_esc50.csv"
DATASET_SUMMARY_PATH = DATA_DIR / "dataset_summary.json"

MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.keras"
TFLITE_MODEL_PATH = MODELS_DIR / "model.tflite"
ONNX_MODEL_PATH = MODELS_DIR / "model.onnx"
CLASS_MAPPING_PATH = MODELS_DIR / "class_mapping.json"
PREPROCESSING_CONFIG_PATH = MODELS_DIR / "preprocessing_config.json"

RESULTS_DIR = BASE_DIR / "results"
METRICS_PATH = RESULTS_DIR / "metrics.json"
CLASSIFICATION_REPORT_PATH = RESULTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
NOISE_COMPARISON_PATH = RESULTS_DIR / "noise_robustness.png"
NOISE_METRICS_PATH = RESULTS_DIR / "noise_robustness.json"
PERFORMANCE_CHART_PATH = RESULTS_DIR / "performance_comparison.png"
TRAINING_CURVES_PATH = RESULTS_DIR / "training_curves.png"
PREDICTION_HISTORY_PATH = RESULTS_DIR / "prediction_history.json"

# 16 Target Categories (8 Animal Sounds + 8 Environmental Sounds)
ANIMAL_CATEGORIES = [
    "dog",
    "cat",
    "cow",
    "pig",
    "rooster",
    "frog",
    "sheep",
    "crow",
]

ENVIRONMENTAL_CATEGORIES = [
    "car_horn",
    "siren",
    "glass_breaking",
    "rain",
    "thunderstorm",
    "sea_waves",
    "footsteps",
    "helicopter",
]

TARGET_CATEGORIES = sorted(ANIMAL_CATEGORIES + ENVIRONMENTAL_CATEGORIES)

# Detailed Category Metadata
CATEGORY_METADATA = {
    # Animal Sounds
    "dog": {
        "label": "Dog Bark",
        "group": "Animal Sounds",
        "icon": "🐕",
        "color": "#FF9F43",
        "desc": "Short, repetitive acoustic bursts with harmonic resonance in the mid-frequency range (~500 Hz - 2.5 kHz).",
        "acoustic_profile": "Mid-frequency transient bursts with pitch variation",
    },
    "cat": {
        "label": "Cat Meow",
        "group": "Animal Sounds",
        "icon": "🐱",
        "color": "#FECA57",
        "desc": "High-pitched tonal vocalizations with distinct rising or falling formant trajectories (~700 Hz - 4 kHz).",
        "acoustic_profile": "Harmonic tonal contours with gradual pitch inflection",
    },
    "cow": {
        "label": "Cow Moo",
        "group": "Animal Sounds",
        "icon": "🐄",
        "color": "#8395A7",
        "desc": "Low-frequency, sustained resonant moos with rich sub-harmonics (~100 Hz - 800 Hz).",
        "acoustic_profile": "Deep low-frequency sustained vowel-like formants",
    },
    "pig": {
        "label": "Pig Oink / Grunt",
        "group": "Animal Sounds",
        "icon": "🐖",
        "color": "#FF6B81",
        "desc": "Short guttural grunts or high-pitched squeals with irregular harmonic spacing (~200 Hz - 3 kHz).",
        "acoustic_profile": "Broadband guttural bursts and nasal formants",
    },
    "rooster": {
        "label": "Rooster Crow",
        "group": "Animal Sounds",
        "icon": "🐓",
        "color": "#FF4757",
        "desc": "High-energy, multi-syllabic crowing with prominent sharp harmonics (~1 kHz - 5 kHz).",
        "acoustic_profile": "Multi-phase high-amplitude harmonic lines",
    },
    "frog": {
        "label": "Frog Croak",
        "group": "Animal Sounds",
        "icon": "🐸",
        "color": "#2ED573",
        "desc": "Pulsed, rhythmic clicking or low croaking tones with repeated temporal signatures (~300 Hz - 2 kHz).",
        "acoustic_profile": "Rhythmic low-rate acoustic pulses / chirps",
    },
    "sheep": {
        "label": "Sheep Bleat",
        "group": "Animal Sounds",
        "icon": "🐑",
        "color": "#F1F2F6",
        "desc": "Tremulous, vibrato-like vocalizations with modulated mid frequencies (~400 Hz - 2.5 kHz).",
        "acoustic_profile": "Amplitude-modulated vibrato formants",
    },
    "crow": {
        "label": "Crow Caw",
        "group": "Animal Sounds",
        "icon": "🦅",
        "color": "#57606F",
        "desc": "Harsh, raspy vocalizations with dense harmonic sidebands and rapid onset (~800 Hz - 4 kHz).",
        "acoustic_profile": "Harsh broadband nasal harmonics with steep decay",
    },
    # Environmental Sounds
    "car_horn": {
        "label": "Car Horn",
        "group": "Environmental Sounds",
        "icon": "🚗",
        "color": "#0ABDE3",
        "desc": "Dual-tone harmonic acoustic blast designed for alert signaling (~1 kHz - 4 kHz).",
        "acoustic_profile": "Stationary dual-frequency tone with sharp onset",
    },
    "siren": {
        "label": "Emergency Siren",
        "group": "Environmental Sounds",
        "icon": "🚨",
        "color": "#EE5253",
        "desc": "Periodic wailing frequency modulation characteristic of police or ambulance sirens (~600 Hz - 1.8 kHz).",
        "acoustic_profile": "Sinusoidal frequency modulation over time",
    },
    "glass_breaking": {
        "label": "Glass Breaking",
        "group": "Environmental Sounds",
        "icon": "🔨",
        "color": "#10AC84",
        "desc": "Extremely sharp, high-frequency impact transient followed by a cascade of brittle shards (~3.5 kHz - 11 kHz).",
        "acoustic_profile": "Broadband impulse transient with high-frequency scatter",
    },
    "rain": {
        "label": "Rain Falling",
        "group": "Environmental Sounds",
        "icon": "🌧️",
        "color": "#54A0FF",
        "desc": "Continuous broadband noise resembling colored/pink noise with subtle droplet impacts (~200 Hz - 8 kHz).",
        "acoustic_profile": "Continuous stationary diffuse noise with low crest factor",
    },
    "thunderstorm": {
        "label": "Thunderstorm",
        "group": "Environmental Sounds",
        "icon": "⚡",
        "color": "#5F27CD",
        "desc": "Deep, low-frequency rumble accompanied by explosive claps with extended acoustic decay (~20 Hz - 500 Hz).",
        "acoustic_profile": "High-energy low-frequency boom with reverberant tail",
    },
    "sea_waves": {
        "label": "Sea Waves",
        "group": "Environmental Sounds",
        "icon": "🌊",
        "color": "#00D2D3",
        "desc": "Periodic swell and wash of ocean water with surging energy and cyclical envelopment (~50 Hz - 4 kHz).",
        "acoustic_profile": "Low-frequency periodic swells with turbulent crests",
    },
    "footsteps": {
        "label": "Footsteps",
        "group": "Environmental Sounds",
        "icon": "👣",
        "color": "#C8D6E5",
        "desc": "Rhythmic, low-to-mid frequency transient thumps with regular pacing (~80 Hz - 1.5 kHz).",
        "acoustic_profile": "Periodic low-frequency impact spikes with short decay",
    },
    "helicopter": {
        "label": "Helicopter",
        "group": "Environmental Sounds",
        "icon": "🚁",
        "color": "#FF9F1A",
        "desc": "Low-frequency 'blade slap' rotor beat with distinct fundamental repetition rate (~10 Hz - 600 Hz).",
        "acoustic_profile": "Highly regular low-frequency acoustic blade pulsations",
    },
}

# Fold partitioning as specified in ESC-50 benchmark guidelines
TRAIN_FOLDS = [1, 2, 3]
VAL_FOLDS = [4]
TEST_FOLDS = [5]

# Audio Processing Parameters
SAMPLE_RATE = 22050
DURATION = 5.0  # seconds
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)  # 110,250 samples

# Mel-Spectrogram Parameters
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512
F_MIN = 20.0
F_MAX = 11025.0

# Expected Spectrogram time steps: ceil(110250 / 512) = 216
TIME_STEPS = 216
INPUT_SHAPE = (N_MELS, TIME_STEPS, 1)

# Training Hyperparameters
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.001
RANDOM_SEED = 42

# Confidence & Thresholds
LOW_CONFIDENCE_THRESHOLD = 45.0  # Percentage below which an uncertainty warning is shown

# Noise Robustness Parameters
NOISE_SNRS = [20.0, 10.0, 5.0]  # dB levels for noise testing as specified in prompt

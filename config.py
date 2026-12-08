"""Configuration settings for Environmental Sound Intelligence (51-Class Noise-Robust System)."""

from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ESC50_DIR = DATA_DIR / "ESC-50"
ESC50_AUDIO_DIR = ESC50_DIR / "audio"
ESC50_META_FILE = ESC50_DIR / "meta" / "esc50.csv"
SPEECH_AUDIO_DIR = DATA_DIR / "human_talking"
SPEECH_META_FILE = SPEECH_AUDIO_DIR / "metadata.csv"
TARGET_CSV_PATH = DATA_DIR / "target_esc50.csv"
DATASET_SUMMARY_PATH = DATA_DIR / "dataset_summary.json"

MODELS_DIR = BASE_DIR / "models"
PRETRAINED_DIR = MODELS_DIR / "pretrained"
BEST_MODEL_PATH = MODELS_DIR / "best_model.keras"
SED_EXPORT_MODEL_PATH = MODELS_DIR / "best_sed_model.keras"
TFLITE_MODEL_PATH = MODELS_DIR / "model.tflite"
ONNX_MODEL_PATH = MODELS_DIR / "model.onnx"
CLASS_MAPPING_PATH = MODELS_DIR / "class_mapping.json"
CLASS_THRESHOLDS_PATH = MODELS_DIR / "class_thresholds.json"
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

# Original 16-Class Core Benchmark Subset (preserved for before/after comparison)
CORE_16_CATEGORIES = sorted([
    "dog", "cat", "cow", "pig", "rooster", "frog", "sheep", "crow",
    "car_horn", "siren", "glass_breaking", "rain", "thunderstorm",
    "sea_waves", "footsteps", "helicopter",
])

# Extended 51-Class Acoustic Taxonomy (50 Official ESC-50 Categories + Human Talking)
CATEGORY_GROUPS = {
    "Animals": [
        "dog", "rooster", "pig", "cow", "frog",
        "cat", "hen", "insects", "sheep", "crow",
    ],
    "Natural & Water": [
        "rain", "sea_waves", "crackling_fire", "crickets", "chirping_birds",
        "water_drops", "wind", "pouring_water", "toilet_flush", "thunderstorm",
    ],
    "Human Sounds & Speech": [
        "human_talking", "crying_baby", "sneezing", "clapping", "breathing",
        "coughing", "footsteps", "laughing", "brushing_teeth", "snoring",
        "drinking_sipping",
    ],
    "Interior & Domestic": [
        "door_wood_knock", "mouse_click", "keyboard_typing", "door_wood_creaks", "can_opening",
        "washing_machine", "vacuum_cleaner", "clock_alarm", "clock_tick", "glass_breaking",
    ],
    "Exterior & Urban": [
        "helicopter", "chainsaw", "siren", "car_horn", "engine",
        "train", "church_bells", "airplane", "fireworks", "hand_saw",
    ],
}

ANIMAL_CATEGORIES = list(CATEGORY_GROUPS["Animals"])
ENVIRONMENTAL_CATEGORIES = [
    cat
    for grp, cats in CATEGORY_GROUPS.items()
    if grp != "Animals"
    for cat in cats
]

TARGET_CATEGORIES = sorted(ANIMAL_CATEGORIES + ENVIRONMENTAL_CATEGORIES)

# Detailed 51-Class Category Metadata
CATEGORY_METADATA = {
    # Animals (10)
    "dog": {
        "label": "Dog Bark", "group": "Animals", "icon": "🐕", "color": "#FF9F43",
        "desc": "Short, repetitive acoustic bursts with harmonic resonance (~500 Hz - 2.5 kHz).",
        "acoustic_profile": "Mid-frequency transient bursts with pitch variation",
    },
    "rooster": {
        "label": "Rooster Crow", "group": "Animals", "icon": "🐓", "color": "#FF4757",
        "desc": "High-energy multi-syllabic crowing with sharp harmonics (~1 kHz - 5 kHz).",
        "acoustic_profile": "Multi-phase high-amplitude harmonic lines",
    },
    "pig": {
        "label": "Pig Oink / Grunt", "group": "Animals", "icon": "🐖", "color": "#FF6B81",
        "desc": "Short guttural grunts or squeals with irregular harmonics (~200 Hz - 3 kHz).",
        "acoustic_profile": "Broadband guttural bursts and nasal formants",
    },
    "cow": {
        "label": "Cow Moo", "group": "Animals", "icon": "🐄", "color": "#8395A7",
        "desc": "Low-frequency sustained resonant moos with rich sub-harmonics (~100 Hz - 800 Hz).",
        "acoustic_profile": "Deep low-frequency sustained vowel-like formants",
    },
    "frog": {
        "label": "Frog Croak", "group": "Animals", "icon": "🐸", "color": "#2ED573",
        "desc": "Pulsed rhythmic clicking or low croaking tones (~300 Hz - 2 kHz).",
        "acoustic_profile": "Rhythmic low-rate acoustic pulses / chirps",
    },
    "cat": {
        "label": "Cat Meow", "group": "Animals", "icon": "🐱", "color": "#FECA57",
        "desc": "High-pitched tonal vocalizations with rising/falling formant contours (~700 Hz - 4 kHz).",
        "acoustic_profile": "Harmonic tonal contours with gradual pitch inflection",
    },
    "hen": {
        "label": "Chicken / Hen Cluck", "group": "Animals", "icon": "🐔", "color": "#FFA502",
        "desc": "Rapid staccato clucking pulses with nasal mid-band resonances (~500 Hz - 3.5 kHz).",
        "acoustic_profile": "Rapid pulsed vocal transients with mid harmonics",
    },
    "insects": {
        "label": "Insects Buzz", "group": "Animals", "icon": "🐝", "color": "#ECCC68",
        "desc": "Continuous high-frequency wing buzz or stridulation (~200 Hz - 6 kHz).",
        "acoustic_profile": "Sustained harmonic buzz with amplitude tremor",
    },
    "sheep": {
        "label": "Sheep Bleat", "group": "Animals", "icon": "🐑", "color": "#F1F2F6",
        "desc": "Tremulous vibrato-like bleating with modulated mid frequencies (~400 Hz - 2.5 kHz).",
        "acoustic_profile": "Amplitude-modulated vibrato formants",
    },
    "crow": {
        "label": "Crow Caw", "group": "Animals", "icon": "🦅", "color": "#57606F",
        "desc": "Harsh raspy cawing with dense harmonic sidebands (~800 Hz - 4 kHz).",
        "acoustic_profile": "Harsh broadband nasal harmonics with steep decay",
    },
    # Natural & Water (10)
    "rain": {
        "label": "Rain Falling", "group": "Natural & Water", "icon": "🌧️", "color": "#54A0FF",
        "desc": "Continuous broadband droplet texture resembling colored noise (~200 Hz - 8 kHz).",
        "acoustic_profile": "Continuous stationary diffuse noise with low crest factor",
    },
    "sea_waves": {
        "label": "Sea Waves", "group": "Natural & Water", "icon": "🌊", "color": "#00D2D3",
        "desc": "Cyclic swell and wash of ocean water with surging energy (~50 Hz - 4 kHz).",
        "acoustic_profile": "Low-frequency periodic swells with turbulent crests",
    },
    "crackling_fire": {
        "label": "Crackling Fire", "group": "Natural & Water", "icon": "🔥", "color": "#FF6348",
        "desc": "Warm low roar punctuated by sharp random high-frequency pops (~100 Hz - 9 kHz).",
        "acoustic_profile": "Sparse impulsive crackles over low turbulent roar",
    },
    "crickets": {
        "label": "Crickets Chirp", "group": "Natural & Water", "icon": "🦗", "color": "#7BED9F",
        "desc": "Periodic narrow-band high-frequency chirping pulses (~3.5 kHz - 6 kHz).",
        "acoustic_profile": "Rhythmic high-frequency tonal chirp trains",
    },
    "chirping_birds": {
        "label": "Chirping Birds", "group": "Natural & Water", "icon": "🐦", "color": "#1E90FF",
        "desc": "Melodic high-frequency bird whistles and rapid trills (~2 kHz - 8 kHz).",
        "acoustic_profile": "Fast frequency-modulated high-band whistles",
    },
    "water_drops": {
        "label": "Water Drops", "group": "Natural & Water", "icon": "💧", "color": "#70A1FF",
        "desc": "Isolated resonant plink impulses with rapid upward pitch sweep (~800 Hz - 4 kHz).",
        "acoustic_profile": "Sparse short resonant droplet pings",
    },
    "wind": {
        "label": "Wind Blowing", "group": "Natural & Water", "icon": "💨", "color": "#A4B0BE",
        "desc": "Smoothly fluctuating sub-bass and mid-band turbulent gusts (~40 Hz - 1.5 kHz).",
        "acoustic_profile": "Slowly modulated low-frequency broadband whoosh",
    },
    "pouring_water": {
        "label": "Pouring Water", "group": "Natural & Water", "icon": "🚰", "color": "#3742FA",
        "desc": "Continuous turbulent liquid stream with rising resonant cavity pitch (~300 Hz - 6 kHz).",
        "acoustic_profile": "Continuous broadband splash with shifting resonances",
    },
    "toilet_flush": {
        "label": "Toilet Flush", "group": "Natural & Water", "icon": "🚽", "color": "#5352ED",
        "desc": "Sudden high-energy rushing water surge tapering into refill hiss (~100 Hz - 7 kHz).",
        "acoustic_profile": "Broadband hydraulic surge with decaying tail",
    },
    "thunderstorm": {
        "label": "Thunderstorm", "group": "Natural & Water", "icon": "⚡", "color": "#5F27CD",
        "desc": "Deep low-frequency rumble accompanied by explosive claps (~20 Hz - 500 Hz).",
        "acoustic_profile": "High-energy low-frequency boom with reverberant tail",
    },
    # Human Sounds & Speech (11)
    "human_talking": {
        "label": "Human Talking", "group": "Human Sounds & Speech", "icon": "🗣️", "color": "#A29BFE",
        "desc": "Spoken human voice and conversational speech with voiced formants, vowels, and consonants (~85 Hz - 4 kHz).",
        "acoustic_profile": "Continuous harmonic vocal formants with syllabic speech cadence",
    },
    "crying_baby": {
        "label": "Crying Baby", "group": "Human Sounds & Speech", "icon": "👶", "color": "#FF6B81",
        "desc": "Emotional sustained harmonic wails with strong formants (~400 Hz - 4 kHz).",
        "acoustic_profile": "Sustained harmonic vocal cries with vibrato",
    },
    "sneezing": {
        "label": "Sneezing", "group": "Human Sounds & Speech", "icon": "🤧", "color": "#FF9FF3",
        "desc": "Sharp explosive broadband air burst following a brief intake (~200 Hz - 8 kHz).",
        "acoustic_profile": "Sudden broadband vocal-fricative burst",
    },
    "clapping": {
        "label": "Clapping", "group": "Human Sounds & Speech", "icon": "👏", "color": "#FECA57",
        "desc": "Crisp rhythmic broadband hand-impact impulses (~500 Hz - 8 kHz).",
        "acoustic_profile": "Repeated broadband percussive transients",
    },
    "breathing": {
        "label": "Breathing", "group": "Human Sounds & Speech", "icon": "😮‍💨", "color": "#48DBFB",
        "desc": "Soft cyclic airflow noise alternating inhale/exhale cycles (~150 Hz - 3 kHz).",
        "acoustic_profile": "Gentle periodic filtered airflow bursts",
    },
    "coughing": {
        "label": "Coughing", "group": "Human Sounds & Speech", "icon": "😷", "color": "#FF6348",
        "desc": "Short double/triple explosive throat-clearing bursts (~150 Hz - 4 kHz).",
        "acoustic_profile": "Short impulsive low-mid glottal bursts",
    },
    "footsteps": {
        "label": "Footsteps", "group": "Human Sounds & Speech", "icon": "👣", "color": "#C8D6E5",
        "desc": "Rhythmic low-to-mid frequency transient thumps at walking pace (~80 Hz - 1.5 kHz).",
        "acoustic_profile": "Periodic low-frequency impact spikes with short decay",
    },
    "laughing": {
        "label": "Laughing", "group": "Human Sounds & Speech", "icon": "😂", "color": "#F368E0",
        "desc": "Rhythmic voiced syllabic bursts with falling pitch contours (~250 Hz - 3.5 kHz).",
        "acoustic_profile": "Pulsed harmonic vocal bursts in rapid sequence",
    },
    "brushing_teeth": {
        "label": "Brushing Teeth", "group": "Human Sounds & Speech", "icon": "🪥", "color": "#00D2D3",
        "desc": "Rapid back-and-forth high-frequency scrubbing friction (~1 kHz - 8 kHz).",
        "acoustic_profile": "Periodic rhythmic high-band abrasive strokes",
    },
    "snoring": {
        "label": "Snoring", "group": "Human Sounds & Speech", "icon": "😴", "color": "#8395A7",
        "desc": "Slow cyclic low-frequency raspy palatal vibration (~80 Hz - 800 Hz).",
        "acoustic_profile": "Periodic low-frequency rattling inhalations",
    },
    "drinking_sipping": {
        "label": "Drinking / Sipping", "group": "Human Sounds & Speech", "icon": "🥤", "color": "#54A0FF",
        "desc": "Brief suction slurps and swallowing transients (~300 Hz - 5 kHz).",
        "acoustic_profile": "Short irregular suction and liquid transients",
    },
    # Interior & Domestic (10)
    "door_wood_knock": {
        "label": "Door Knock", "group": "Interior & Domestic", "icon": "🚪", "color": "#D980FA",
        "desc": "Short resonant wooden impact knocks in groups of 2-4 (~100 Hz - 2 kHz).",
        "acoustic_profile": "Crisp low-mid resonant wooden impulses",
    },
    "mouse_click": {
        "label": "Mouse Click", "group": "Interior & Domestic", "icon": "🖱️", "color": "#12CBC4",
        "desc": "Ultra-short sharp micro-switch click transients (~1.5 kHz - 9 kHz).",
        "acoustic_profile": "Sub-50ms high-frequency double-click impulses",
    },
    "keyboard_typing": {
        "label": "Keyboard Typing", "group": "Interior & Domestic", "icon": "⌨️", "color": "#747D8C",
        "desc": "Rapid irregular cluster of mechanical keystroke clicks (~500 Hz - 7 kHz).",
        "acoustic_profile": "Dense staccato mid-high percussive clicks",
    },
    "door_wood_creaks": {
        "label": "Door Creak", "group": "Interior & Domestic", "icon": "🏚️", "color": "#A3CB38",
        "desc": "Slow harmonic stick-slip squeak with shifting pitch (~300 Hz - 3 kHz).",
        "acoustic_profile": "Irregular harmonic friction squeal",
    },
    "can_opening": {
        "label": "Can Opening", "group": "Interior & Domestic", "icon": "🥫", "color": "#FDA7DF",
        "desc": "Sharp metallic tab snap followed by brief pressurized fizz (~1 kHz - 10 kHz).",
        "acoustic_profile": "Metallic snap impulse + short high-freq hiss",
    },
    "washing_machine": {
        "label": "Washing Machine", "group": "Interior & Domestic", "icon": "🧺", "color": "#1B9CFC",
        "desc": "Cyclic low-frequency drum sloshing and motor hum (~60 Hz - 2 kHz).",
        "acoustic_profile": "Periodic churning mechanical rhythm",
    },
    "vacuum_cleaner": {
        "label": "Vacuum Cleaner", "group": "Interior & Domestic", "icon": "🧹", "color": "#9AECDB",
        "desc": "Continuous high-energy motor whine and airflow broadband roar (~150 Hz - 6 kHz).",
        "acoustic_profile": "Stationary harmonic turbine whine + noise",
    },
    "clock_alarm": {
        "label": "Clock Alarm", "group": "Interior & Domestic", "icon": "⏰", "color": "#ED4C67",
        "desc": "Sharp periodic electronic beeps or ringing bells (~1.5 kHz - 5 kHz).",
        "acoustic_profile": "Regular high-pitch square/bell pulses",
    },
    "clock_tick": {
        "label": "Clock Tick", "group": "Interior & Domestic", "icon": "🕰️", "color": "#BDC581",
        "desc": "Exact 1-Hz or 2-Hz crisp mechanical escapement ticks (~1 kHz - 6 kHz).",
        "acoustic_profile": "Uniformly spaced tiny percussive ticks",
    },
    "glass_breaking": {
        "label": "Glass Breaking", "group": "Interior & Domestic", "icon": "🔨", "color": "#10AC84",
        "desc": "Sharp high-frequency impact followed by brittle shard scatter (~3.5 kHz - 11 kHz).",
        "acoustic_profile": "Broadband impulse transient with high-frequency scatter",
    },
    # Exterior & Urban (10)
    "helicopter": {
        "label": "Helicopter", "group": "Exterior & Urban", "icon": "🚁", "color": "#FF9F1A",
        "desc": "Low-frequency rotor blade-slap pulse train (~10 Hz - 600 Hz).",
        "acoustic_profile": "Highly regular low-frequency blade pulsations",
    },
    "chainsaw": {
        "label": "Chainsaw", "group": "Exterior & Urban", "icon": "🪚", "color": "#EE5A24",
        "desc": "Aggressive two-stroke revving buzz with rich harmonic overtones (~150 Hz - 5 kHz).",
        "acoustic_profile": "Revving buzzsaw harmonic comb spectrum",
    },
    "siren": {
        "label": "Emergency Siren", "group": "Exterior & Urban", "icon": "🚨", "color": "#EE5253",
        "desc": "Periodic wailing frequency sweep of police/ambulance sirens (~600 Hz - 2 kHz).",
        "acoustic_profile": "Sinusoidal frequency modulation over time",
    },
    "car_horn": {
        "label": "Car Horn", "group": "Exterior & Urban", "icon": "🚗", "color": "#0ABDE3",
        "desc": "Dual-tone harmonic acoustic blast for alert signaling (~500 Hz - 4 kHz).",
        "acoustic_profile": "Stationary dual-frequency tone with sharp onset",
    },
    "engine": {
        "label": "Vehicle Engine", "group": "Exterior & Urban", "icon": "🏎️", "color": "#576574",
        "desc": "Sustained low-frequency combustion rumble and mechanical harmonics (~50 Hz - 1 kHz).",
        "acoustic_profile": "Continuous low-band harmonic engine throb",
    },
    "train": {
        "label": "Train", "group": "Exterior & Urban", "icon": "🚆", "color": "#222F3E",
        "desc": "Heavy rolling rail rumble with periodic track clack or horn (~40 Hz - 2.5 kHz).",
        "acoustic_profile": "Sustained low-frequency rumble with rail cadence",
    },
    "church_bells": {
        "label": "Church Bells", "group": "Exterior & Urban", "icon": "🔔", "color": "#F79F1F",
        "desc": "Rich metallic harmonic tolls with long reverberant decay (~300 Hz - 4 kHz).",
        "acoustic_profile": "Inharmonic metallic strike + long tonal ring",
    },
    "airplane": {
        "label": "Airplane", "group": "Exterior & Urban", "icon": "✈️", "color": "#48DBFB",
        "desc": "Slowly rising and fading broadband jet/propeller roar (~60 Hz - 3 kHz).",
        "acoustic_profile": "Smooth Doppler broadband turbine swell",
    },
    "fireworks": {
        "label": "Fireworks", "group": "Exterior & Urban", "icon": "🎆", "color": "#FF3838",
        "desc": "Ascending whistle followed by deep boom and high crackles (~50 Hz - 9 kHz).",
        "acoustic_profile": "Explosive low boom + scattered high crackles",
    },
    "hand_saw": {
        "label": "Hand Saw", "group": "Exterior & Urban", "icon": "🛠️", "color": "#B33771",
        "desc": "Rhythmic back-and-forth metallic scraping teeth strokes (~500 Hz - 6 kHz).",
        "acoustic_profile": "Periodic broadband metallic rasp strokes",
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

# 3-Channel Noise-Robust Acoustic Feature Parameters (Log-Mel + PCEN + Temporal Delta)
N_MELS = 96
N_FFT = 1024
HOP_LENGTH = 512
F_MIN = 20.0
F_MAX = 11025.0
N_CHANNELS = 3

# Expected Spectrogram time steps: ceil(110250 / 512) = 216
TIME_STEPS = 216
INPUT_SHAPE = (N_MELS, TIME_STEPS, N_CHANNELS)
SED_TIME_FRAMES = 7  # Temporal frame resolution output by MobileNetV2-SED

# Training Hyperparameters
BATCH_SIZE = 48
EPOCHS = 30
LEARNING_RATE = 1e-3
RANDOM_SEED = 42

# Confidence, Multi-Label & Out-of-Domain Rejection Thresholds
DETECTION_THRESHOLD = 0.35       # Default multi-label detection threshold
LOW_CONFIDENCE_THRESHOLD = 40.0  # Percentage below which unmatched / background-noise advisory triggers
BACKGROUND_CONFIDENCE_CAP = 28.0 # Percentage below which input is flagged as pure background noise / unmatched

# Noise Robustness Parameters
NOISE_SNRS = [20.0, 10.0, 5.0, 0.0]  # dB levels for noise testing

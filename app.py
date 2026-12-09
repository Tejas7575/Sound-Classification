"""Environmental Sound Intelligence - Noise-Robust 51-Class Multi-Label Dashboard.

Offline-ready Streamlit application supporting GPU DirectML acceleration with
automatic CPU fallback (ONNX Runtime / TFLite / Keras), multi-label sound detection,
sound-in-the-middle-of-noise localization, closest-match F1 scoring, and Grad-CAM XAI.
"""

import csv
import html
import io
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

import config
from src.download_data import ensure_esc50_audio_file, resolve_audio_path
from src.explainability import overlay_heatmap_on_spectrogram
from src.gpu_utils import get_gpu_telemetry, is_directml_available
from src.noise_testing import add_gaussian_noise
from src.predict import (
    clear_prediction_history,
    get_model_size_mb,
    get_prediction_history,
    load_thresholds_and_f1,
    predict_sound,
)
from src.preprocessing import normalize_audio, preprocess_audio

st.set_page_config(
    page_title="Environmental Sound Intelligence",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

THEME = {
    "bg_base": "#09070B",
    "bg_surface": "#110D16",
    "bg_card": "#17121E",
    "border": "#2A2233",
    "primary": "#8B628A",
    "accent": "#C9A7C7",
    "accent_bright": "#DFC5DD",
    "accent_muted": "#7D5D7E",
    "text": "#F4F1F6",
    "text_secondary": "#D7D0DC",
    "muted": "#A8A0AE",
    "success": "#52D18A",
    "warning": "#EAB37E",
    "error": "#F28B82",
}

CUSTOM_CSS = """
<style>
    :root {
        --esi-bg: #09070b;
        --esi-glass: rgba(24, 19, 32, 0.62);
        --esi-glass-strong: rgba(31, 24, 41, 0.76);
        --esi-border: rgba(255, 255, 255, 0.09);
        --esi-border-glow: rgba(201, 167, 199, 0.36);
        --esi-accent: #c9a7c7;
        --esi-accent-bright: #dfc5dd;
        --esi-primary: #8b628a;
        --esi-text: #f4f1f6;
        --esi-muted: #a8a0ae;
        --esi-success: #52d18a;
        --esi-warning: #eab37e;
        --esi-ease: cubic-bezier(0.22, 1, 0.36, 1);
    }

    @keyframes esiFadeSlide {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes esiAmbientFloat {
        0%, 100% {
            background-position: 0% 0%, 100% 100%, 50% 45%;
        }
        50% {
            background-position: 4% 6%, 96% 94%, 48% 50%;
        }
    }

    .stApp {
        background-color: var(--esi-bg);
        background-image:
            radial-gradient(circle at 14% 16%, rgba(169, 131, 167, 0.16) 0%, transparent 42%),
            radial-gradient(circle at 86% 82%, rgba(139, 98, 138, 0.18) 0%, transparent 46%),
            radial-gradient(circle at 52% 42%, rgba(201, 167, 199, 0.06) 0%, transparent 56%);
        background-size: 118% 118%;
        background-attachment: fixed;
        animation: esiAmbientFloat 22s ease-in-out infinite;
        color: var(--esi-text);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    .main {
        background: transparent;
        color: var(--esi-text);
    }

    [data-testid="stHeader"] {
        background: rgba(9, 7, 11, 0.48) !important;
        backdrop-filter: blur(16px) saturate(130%);
        -webkit-backdrop-filter: blur(16px) saturate(130%);
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        transition: background 0.3s var(--esi-ease);
    }

    /* Smoked-glass sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(16, 12, 22, 0.86) 0%, rgba(10, 8, 14, 0.92) 100%) !important;
        backdrop-filter: blur(24px) saturate(140%);
        -webkit-backdrop-filter: blur(24px) saturate(140%);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 8px 0 36px rgba(0, 0, 0, 0.45);
    }

    [data-testid="stSidebar"] > div:first-child {
        background: transparent !important;
    }

    /* Sidebar navigation & profile pills */
    [data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 4px !important;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label {
        border-radius: 12px !important;
        padding: 8px 12px !important;
        margin: 0 !important;
        width: 100% !important;
        border: 1px solid transparent !important;
        background: transparent !important;
        transition:
            background 0.28s var(--esi-ease),
            border-color 0.28s var(--esi-ease),
            transform 0.26s var(--esi-ease),
            box-shadow 0.28s var(--esi-ease) !important;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(201, 167, 199, 0.09) !important;
        border-color: rgba(201, 167, 199, 0.22) !important;
        transform: translateX(4px);
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked),
    [data-testid="stSidebar"] div[role="radiogroup"] label:has([aria-checked="true"]) {
        background: linear-gradient(
            90deg,
            rgba(201, 167, 199, 0.30) 0%,
            rgba(139, 98, 138, 0.14) 64%,
            rgba(201, 167, 199, 0.03) 100%
        ) !important;
        border-color: rgba(223, 197, 221, 0.30) !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14), 0 6px 18px rgba(0, 0, 0, 0.28) !important;
    }

    h1, h2, h3, h4 {
        color: var(--esi-text) !important;
        font-weight: 700;
        letter-spacing: -0.025em;
    }

    /* Frosted glass panels */
    .esi-hero {
        animation: esiFadeSlide 0.42s var(--esi-ease) both;
    }

    .esi-card {
        position: relative;
        background: linear-gradient(145deg, rgba(30, 23, 39, 0.64) 0%, rgba(15, 12, 20, 0.78) 100%);
        backdrop-filter: blur(20px) saturate(140%);
        -webkit-backdrop-filter: blur(20px) saturate(140%);
        border: 1px solid var(--esi-border);
        border-radius: 18px;
        padding: 20px 22px;
        margin-bottom: 18px;
        box-shadow: 0 10px 32px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.10);
        transition:
            transform 0.32s var(--esi-ease),
            border-color 0.28s ease,
            box-shadow 0.32s var(--esi-ease),
            background 0.28s ease;
        animation: esiFadeSlide 0.44s var(--esi-ease) both;
    }

    .esi-card:hover {
        transform: translateY(-3px);
        border-color: var(--esi-border-glow);
        box-shadow:
            0 16px 40px rgba(0, 0, 0, 0.56),
            0 0 28px rgba(201, 167, 199, 0.14),
            inset 0 1px 0 rgba(255, 255, 255, 0.16);
    }

    .esi-card-glow {
        background:
            radial-gradient(circle at 50% 112%, rgba(201, 167, 199, 0.22) 0%, rgba(139, 98, 138, 0.08) 42%, transparent 72%),
            linear-gradient(145deg, rgba(30, 23, 39, 0.68) 0%, rgba(15, 12, 20, 0.80) 100%);
        border-color: rgba(201, 167, 199, 0.24);
    }

    .esi-card-emerald {
        background:
            radial-gradient(circle at 50% 112%, rgba(82, 209, 138, 0.16) 0%, rgba(82, 209, 138, 0.05) 42%, transparent 72%),
            linear-gradient(145deg, rgba(24, 30, 32, 0.68) 0%, rgba(14, 15, 20, 0.80) 100%);
        border-color: rgba(82, 209, 138, 0.24);
    }

    .metric-box {
        background:
            radial-gradient(circle at 85% 15%, rgba(201, 167, 199, 0.10) 0%, transparent 55%),
            linear-gradient(145deg, rgba(31, 24, 41, 0.68) 0%, rgba(16, 13, 22, 0.82) 100%);
        backdrop-filter: blur(20px) saturate(140%);
        -webkit-backdrop-filter: blur(20px) saturate(140%);
        border: 1px solid var(--esi-border);
        border-radius: 18px;
        padding: 18px 14px;
        min-height: 142px;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.10);
        transition:
            transform 0.32s var(--esi-ease),
            border-color 0.28s ease,
            box-shadow 0.32s var(--esi-ease);
        animation: esiFadeSlide 0.40s var(--esi-ease) both;
    }

    .metric-box:hover {
        transform: translateY(-3px);
        border-color: var(--esi-border-glow);
        box-shadow:
            0 14px 36px rgba(0, 0, 0, 0.54),
            0 0 24px rgba(201, 167, 199, 0.16),
            inset 0 1px 0 rgba(255, 255, 255, 0.16);
    }

    .metric-value {
        font-size: clamp(1.35rem, 2.2vw, 1.75rem);
        font-weight: 800;
        color: var(--esi-accent-bright);
        line-height: 1.2;
        text-shadow: 0 0 22px rgba(201, 167, 199, 0.22);
    }

    .metric-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--esi-muted);
        margin-top: 6px;
    }

    .pred-badge {
        display: inline-flex;
        align-items: center;
        gap: 14px;
        background:
            radial-gradient(circle at 20% 100%, rgba(223, 197, 221, 0.24) 0%, transparent 60%),
            linear-gradient(135deg, rgba(166, 128, 164, 0.38) 0%, rgba(102, 69, 102, 0.46) 100%);
        backdrop-filter: blur(18px) saturate(140%);
        -webkit-backdrop-filter: blur(18px) saturate(140%);
        border: 1px solid rgba(223, 197, 221, 0.34);
        color: #ffffff;
        padding: 14px 24px;
        border-radius: 18px;
        font-size: 1.35rem;
        font-weight: 700;
        margin-bottom: 12px;
        box-shadow:
            0 10px 30px rgba(139, 98, 138, 0.26),
            inset 0 1px 0 rgba(255, 255, 255, 0.20);
        transition: transform 0.3s var(--esi-ease), box-shadow 0.3s var(--esi-ease);
        animation: esiFadeSlide 0.38s var(--esi-ease) both;
    }

    .pred-badge:hover {
        transform: translateY(-2px);
        box-shadow:
            0 14px 36px rgba(169, 131, 167, 0.34),
            inset 0 1px 0 rgba(255, 255, 255, 0.26);
    }

    .badge-sub {
        background: rgba(255, 255, 255, 0.045);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(201, 167, 199, 0.22);
        color: var(--esi-accent-bright);
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        display: inline-block;
        margin-right: 6px;
        margin-bottom: 6px;
        transition:
            transform 0.24s var(--esi-ease),
            background 0.24s ease,
            border-color 0.24s ease,
            box-shadow 0.24s ease;
    }

    .badge-sub:hover {
        transform: translateY(-1px);
        background: rgba(201, 167, 199, 0.14);
        border-color: rgba(223, 197, 221, 0.42);
        box-shadow: 0 4px 14px rgba(139, 98, 138, 0.20);
    }

    .callout-info {
        background: rgba(201, 167, 199, 0.10);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(201, 167, 199, 0.22);
        border-left: 4px solid var(--esi-accent);
        padding: 14px 18px;
        border-radius: 14px;
        margin: 12px 0;
        font-size: 0.94rem;
        color: var(--esi-text);
        animation: esiFadeSlide 0.36s var(--esi-ease) both;
    }

    .callout-warning {
        background: rgba(234, 179, 126, 0.11);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(234, 179, 126, 0.24);
        border-left: 4px solid var(--esi-warning);
        padding: 14px 18px;
        border-radius: 14px;
        margin: 12px 0;
        font-size: 0.94rem;
        color: #fde6c4;
        animation: esiFadeSlide 0.36s var(--esi-ease) both;
    }

    .callout-success {
        background: rgba(82, 209, 138, 0.10);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(82, 209, 138, 0.24);
        border-left: 4px solid var(--esi-success);
        padding: 14px 18px;
        border-radius: 14px;
        margin: 12px 0;
        font-size: 0.94rem;
        color: #bbf7d0;
        animation: esiFadeSlide 0.36s var(--esi-ease) both;
    }

    /* Pill buttons & frosted native controls */
    [data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #b48bb3 0%, #835982 100%) !important;
        border: 1px solid rgba(255, 255, 255, 0.22) !important;
        border-radius: 999px !important;
        color: #ffffff !important;
        box-shadow: 0 6px 22px rgba(166, 128, 164, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.24);
        transition:
            transform 0.26s var(--esi-ease),
            box-shadow 0.26s var(--esi-ease),
            filter 0.26s ease !important;
    }

    [data-testid="stBaseButton-primary"]:hover {
        transform: translateY(-2px);
        filter: brightness(1.07);
        box-shadow: 0 10px 28px rgba(182, 143, 180, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.30);
    }

    [data-testid="stBaseButton-secondary"] {
        background: rgba(255, 255, 255, 0.045) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        border-radius: 999px !important;
        color: var(--esi-text) !important;
        transition:
            transform 0.26s var(--esi-ease),
            background 0.26s ease,
            border-color 0.26s ease !important;
    }

    [data-testid="stBaseButton-secondary"]:hover {
        transform: translateY(-2px);
        background: rgba(201, 167, 199, 0.14) !important;
        border-color: rgba(223, 197, 221, 0.38) !important;
    }

    /* Pill tabs (Helios style) */
    [data-testid="stTabs"] [role="tablist"],
    div[data-baseweb="tab-list"] {
        gap: 6px !important;
        flex-wrap: wrap !important;
        overflow: visible !important;
        background: rgba(255, 255, 255, 0.035) !important;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-radius: 18px !important;
        padding: 5px !important;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        width: fit-content !important;
        max-width: 100% !important;
    }

    [data-testid="stTabs"] button[role="tab"],
    button[data-baseweb="tab"] {
        border-radius: 999px !important;
        padding: 6px 14px !important;
        height: auto !important;
        min-height: 32px !important;
        color: var(--esi-muted) !important;
        border: 1px solid transparent !important;
        background: transparent !important;
        transition:
            background 0.26s var(--esi-ease),
            color 0.24s ease,
            border-color 0.26s ease !important;
    }

    [data-testid="stTabs"] button[role="tab"]:hover,
    button[data-baseweb="tab"]:hover {
        color: var(--esi-text) !important;
        background: rgba(201, 167, 199, 0.09) !important;
    }

    [data-testid="stTabs"] button[role="tab"][aria-selected="true"],
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #ffffff !important;
        background: linear-gradient(135deg, rgba(182, 143, 180, 0.38) 0%, rgba(139, 98, 138, 0.24) 100%) !important;
        border-color: rgba(223, 197, 221, 0.32) !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16) !important;
    }

    [data-testid="stTabs"] [data-baseweb="tab-highlight"],
    [data-testid="stTabs"] [data-baseweb="tab-border"],
    [data-baseweb="tab-highlight"],
    [data-baseweb="tab-border"] {
        display: none !important;
        height: 0 !important;
        opacity: 0 !important;
    }

    /* Frosted glass widgets: expanders, selects, file dropzone, alerts, plots */
    [data-testid="stExpander"],
    [data-testid="stFileUploaderDropzone"],
    [data-testid="stAlert"] {
        background: var(--esi-glass) !important;
        backdrop-filter: blur(18px) saturate(135%);
        -webkit-backdrop-filter: blur(18px) saturate(135%);
        border: 1px solid var(--esi-border) !important;
        border-radius: 16px !important;
        transition: border-color 0.28s ease, box-shadow 0.28s ease;
    }

    [data-testid="stExpander"]:hover,
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--esi-border-glow) !important;
        box-shadow: 0 8px 26px rgba(0, 0, 0, 0.42);
    }

    [data-baseweb="select"] > div {
        background: rgba(24, 19, 32, 0.72) !important;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border-color: var(--esi-border) !important;
        border-radius: 12px !important;
        transition: border-color 0.24s ease, box-shadow 0.24s ease;
    }

    [data-baseweb="select"] > div:hover {
        border-color: var(--esi-border-glow) !important;
    }

    [data-testid="stPyplot"] {
        background: rgba(17, 13, 22, 0.78);
        border: 1px solid var(--esi-border);
        border-radius: 16px;
        padding: 8px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        animation: esiFadeSlide 0.42s var(--esi-ease) both;
    }

    .esi-table-wrap {
        overflow-x: auto;
        border: 1px solid var(--esi-border);
        border-radius: 16px;
        background: rgba(18, 14, 24, 0.72);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.44), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        animation: esiFadeSlide 0.40s var(--esi-ease) both;
    }

    .esi-table-wrap tbody tr {
        transition: background 0.22s ease;
    }

    .esi-table-wrap tbody tr:hover {
        background: rgba(201, 167, 199, 0.10) !important;
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            transition-duration: 0.01ms !important;
        }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(ttl=30)
def get_cached_metrics() -> Optional[Dict]:
    """Load Fold 5 evaluation metrics if available."""
    if config.METRICS_PATH.exists():
        try:
            with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None


@st.cache_data(ttl=30)
def get_cached_noise_metrics() -> Optional[Dict]:
    """Load Fold 5 noise robustness metrics if available."""
    if config.NOISE_METRICS_PATH.exists():
        try:
            with open(config.NOISE_METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None


@st.cache_data(ttl=30)
def get_cached_cv_comparison() -> Optional[Dict]:
    """Load 4-fold cross-validation model comparison metrics if available."""
    cv_path = config.RESULTS_DIR / "cv_comparison.json"
    if cv_path.exists():
        try:
            with open(cv_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def audio_to_wav_bytes(audio: np.ndarray, sr: int = config.SAMPLE_RATE) -> bytes:
    """Convert numpy audio array to playable WAV bytes for st.audio."""
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.getvalue()


def plot_waveform_figure(audio: np.ndarray, sr: int = config.SAMPLE_RATE):
    """Generate Matplotlib waveform figure."""
    fig, ax = plt.subplots(figsize=(7, 2))
    fig.patch.set_facecolor(THEME["bg_surface"])
    ax.set_facecolor(THEME["bg_surface"])

    time_axis = np.linspace(0, len(audio) / sr, len(audio))
    ax.fill_between(time_axis, audio, 0, color=THEME["accent"], alpha=0.14)
    ax.plot(time_axis, audio, color=THEME["accent"], lw=0.9, alpha=0.95)
    ax.set_title("Audio Amplitude Waveform", color=THEME["text"], fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (seconds)", color=THEME["muted"], fontsize=8)
    ax.set_ylabel("Amplitude", color=THEME["muted"], fontsize=8)
    ax.tick_params(colors=THEME["muted"], labelsize=8)
    ax.set_ylim([-1.05, 1.05])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(THEME["border"])
    ax.spines["bottom"].set_color(THEME["border"])
    ax.grid(True, color=THEME["border"], linestyle="--", alpha=0.55)
    plt.tight_layout()
    return fig


def plot_top_predictions_figure(top_5: List[Dict], figsize: Tuple[float, float] = (6, 2.8)):
    """Generate horizontal bar chart figure for top candidate matches."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(THEME["bg_surface"])
    ax.set_facecolor(THEME["bg_surface"])

    reversed_items = list(reversed(top_5))
    labels = [
        f"{r['icon']} {r['label']}"
        + (f" (F1 {r['class_f1_pct']}%)" if r.get("class_f1_pct") is not None else "")
        for r in reversed_items
    ]
    scores = [r["percentage"] for r in reversed_items]

    bars = ax.barh(labels, scores, color=THEME["accent_muted"], height=0.55)
    if len(bars) > 0:
        bars[-1].set_color(THEME["accent"])

    ax.set_xlim([0, 108])
    ax.set_xlabel("Match Score (%)", color=THEME["muted"], fontsize=9)
    ax.tick_params(colors=THEME["text_secondary"], labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(THEME["border"])
    ax.spines["bottom"].set_color(THEME["border"])
    ax.grid(axis="x", color=THEME["border"], linestyle="--", alpha=0.65)

    for bar in bars:
        w = bar.get_width()
        ax.annotate(
            f"{w:.1f}%",
            xy=(w + 2, bar.get_y() + bar.get_height() / 2),
            xytext=(0, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color=THEME["text"],
            fontsize=8,
            fontweight="bold",
        )

    plt.tight_layout()
    return fig


@st.cache_data(ttl=60)
def load_fold5_samples_by_category(csv_path: Path) -> Dict[str, List[str]]:
    """Load Fold 5 benchmark audio filenames grouped by category from CSV."""
    grouped: Dict[str, List[str]] = {}
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if str(row.get("fold", "")).strip() == "5":
                cat = row.get("category", "")
                filename = row.get("filename", "")
                if cat and filename:
                    grouped.setdefault(cat, []).append(filename)
    return grouped


def inject_synthetic_environment_noise(
    audio: np.ndarray,
    snr_db: float,
    noise_type: str = "pink",
    sr: int = config.SAMPLE_RATE,
) -> np.ndarray:
    """Mix controlled ambient pink or white Gaussian noise at a target SNR (dB)."""
    if noise_type == "white":
        return add_gaussian_noise(audio, snr_db=snr_db)
    sig_power = float(np.mean(np.square(audio)))
    if sig_power < 1e-10:
        return audio
    rng = np.random.default_rng(config.RANDOM_SEED)
    white = rng.normal(0.0, 1.0, size=len(audio))
    freqs = np.fft.rfftfreq(len(white), 1.0 / sr)
    pink = np.fft.irfft(np.fft.rfft(white) / (np.maximum(freqs, 20.0) ** 0.5), n=len(audio))
    pink = pink / (float(np.sqrt(np.mean(np.square(pink)))) + 1e-10)
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    return normalize_audio((audio + pink * np.sqrt(noise_power)).astype(np.float32))


def embed_sound_in_middle_of_noise(
    audio: np.ndarray,
    snr_db: float,
    noise_type: str = "pink",
    offset_sec: float = 1.7,
    burst_sec: float = 1.6,
    sr: int = config.SAMPLE_RATE,
) -> np.ndarray:
    """Extract active foreground sound burst and bury it inside 5.0s of background noise."""
    win = min(len(audio), int(burst_sec * sr))
    cs = np.concatenate([[0.0], np.cumsum(audio.astype(np.float64) ** 2)])
    best_s = int(np.argmax(cs[win:] - cs[:-win]))
    burst = audio[best_s : best_s + win].copy()

    fade = min(int(0.025 * sr), len(burst) // 6)
    if fade > 4:
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        burst[:fade] *= w
        burst[-fade:] *= w[::-1]

    rng = np.random.default_rng(config.RANDOM_SEED + 7)
    white = rng.normal(0.0, 1.0, size=config.TARGET_SAMPLES).astype(np.float32)
    if noise_type == "white":
        noise = white
    else:
        freqs = np.fft.rfftfreq(len(white), 1.0 / sr)
        noise = np.fft.irfft(np.fft.rfft(white) / (np.maximum(freqs, 20.0) ** 0.5), n=len(white)).astype(np.float32)

    p_b = float(np.mean(burst ** 2)) + 1e-10
    p_n = float(np.mean(noise ** 2)) + 1e-10
    scale = float(np.sqrt(p_b / (p_n * (10.0 ** (snr_db / 10.0)))))
    composite = (noise * scale).astype(np.float32)
    offset = min(max(0, int(offset_sec * sr)), max(0, len(composite) - win))
    composite[offset : offset + win] += burst
    return normalize_audio(composite)


def render_detected_sounds_chips(res: Dict) -> None:
    """Render simultaneous multi-label detections and closest-match F1 status."""
    detected = res.get("detected_sounds", [])
    status = res.get("match_status", "Exact Match")
    if detected:
        chips = []
        for d in detected[:5]:
            f1_txt = f" • F1 {d['class_f1_pct']}%" if d.get("class_f1_pct") is not None else ""
            win_txt = f" • ⏱️ {d['active_time_window']}" if d.get("active_time_window") else ""
            chips.append(
                f"<span style='background: rgba(82, 209, 138, 0.14); border: 1px solid rgba(82, 209, 138, 0.36); "
                f"backdrop-filter: blur(10px); padding: 5px 12px; border-radius: 999px; color: #bbf7d0; font-size: 0.82rem; font-weight: 600;'>"
                f"{d['icon']} {html.escape(d['label'])}: <strong>{d['percentage']}%</strong>{f1_txt}{win_txt}</span>"
            )
        st.markdown(
            f"<div style='margin: 6px 0 12px 0; display: flex; gap: 8px; flex-wrap: wrap;'>{''.join(chips)}</div>",
            unsafe_allow_html=True,
        )
    else:
        top1 = res["top_5"][0] if res.get("top_5") else None
        f1_txt = f" (Class F1: {top1['class_f1_pct']}%)" if top1 and top1.get("class_f1_pct") is not None else ""
        closest_lbl = f"{top1['icon']} {top1['label']} ({top1['percentage']}%{f1_txt})" if top1 else "None"
        st.markdown(
            f"<div style='margin: 6px 0 12px 0;'>"
            f"<span style='background: rgba(234, 179, 126, 0.14); border: 1px solid rgba(234, 179, 126, 0.36); "
            f"backdrop-filter: blur(10px); padding: 5px 12px; border-radius: 999px; color: #fde6c4; font-size: 0.82rem;'>"
            f"🏷️ Status: <strong>{html.escape(status)}</strong> • Closest Match: <strong>{html.escape(closest_lbl)}</strong>"
            f"</span></div>",
            unsafe_allow_html=True,
        )


def render_environment_and_timeline(res: Dict, show_audio_compare: bool = True) -> None:
    """Render SNR diagnostics, before/after denoised audio comparison, and 2s timeline scan."""
    env = res.get("environment_metrics", {})
    if env:
        snr_db = env.get("estimated_snr_db", 0.0)
        quality = env.get("environment_quality", "Unknown")
        active_pct = env.get("active_ratio_pct", 0.0)
        reduction_db = env.get("noise_reduction_db", 0.0)
        mode_lbl = {"auto": "Auto Adaptive", "noisy": "Noisy Place", "clean": "Studio Raw"}.get(
            res.get("noise_mode", "auto"), "Auto"
        )
        q_color = THEME["success"] if quality == "Clean" else (THEME["warning"] if quality == "Moderate Noise" else THEME["error"])
        room_badge = (
            "<span style='background: rgba(82, 209, 138, 0.14); border: 1px solid rgba(82, 209, 138, 0.34); "
            "padding: 4px 10px; border-radius: 999px; color: #52d18a;'>🎧 Room Profile Active</span>"
            if env.get("used_room_noise_profile")
            else ""
        )
        tiled_badge = (
            "<span style='background: rgba(201, 167, 199, 0.14); border: 1px solid rgba(201, 167, 199, 0.34); "
            "padding: 4px 10px; border-radius: 999px; color: #dfc5dd;'>🔁 Short Clip Looped</span>"
            if env.get("short_clip_tiled")
            else ""
        )
        ameta = res.get("audio_metadata", {})
        long_badge = (
            f"<span style='background: rgba(56, 189, 248, 0.14); border: 1px solid rgba(56, 189, 248, 0.34); "
            f"padding: 4px 10px; border-radius: 999px; color: #7dd3fc;'>🎞️ Full Scan: {ameta.get('windows_analyzed', 1)} windows (0.0s – {ameta.get('coverage_end_sec', 'N/A')}s)</span>"
            if ameta.get("full_coverage_long_audio")
            else ""
        )
        st.markdown(
            f"""
            <div style="display: flex; gap: 8px; flex-wrap: wrap; margin: 8px 0 10px 0; font-size: 0.8rem;">
                <span style="background: rgba(255, 255, 255, 0.045); border: 1px solid rgba(255, 255, 255, 0.10); backdrop-filter: blur(10px); padding: 4px 10px; border-radius: 999px; color: {q_color};">
                    📶 Est. SNR: <strong>{snr_db} dB</strong> ({html.escape(str(quality))})
                </span>
                <span style="background: rgba(255, 255, 255, 0.045); border: 1px solid rgba(255, 255, 255, 0.10); backdrop-filter: blur(10px); padding: 4px 10px; border-radius: 999px; color: #d7d0dc;">
                    🎚️ Mode: <strong>{mode_lbl}</strong>
                </span>
                <span style="background: rgba(255, 255, 255, 0.045); border: 1px solid rgba(255, 255, 255, 0.10); backdrop-filter: blur(10px); padding: 4px 10px; border-radius: 999px; color: #d7d0dc;">
                    🔇 Denoise: <strong>-{reduction_db} dB</strong> • Active: <strong>{active_pct}%</strong>
                </span>
                {room_badge}
                {tiled_badge}
                {long_badge}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if show_audio_compare and res.get("noise_mode", "auto") != "clean" and res.get("original_waveform") is not None:
        c_a1, c_a2 = st.columns(2)
        with c_a1:
            st.caption("🎙️ Original Input Audio")
            st.audio(audio_to_wav_bytes(res["original_waveform"]), format="audio/wav")
        with c_a2:
            st.caption("✨ Preprocessed / Cleaned Audio (Model Input)")
            st.audio(audio_to_wav_bytes(res["audio_waveform"]), format="audio/wav")

    timeline = res.get("segment_predictions", [])
    if timeline:
        st.markdown("#### 🕒 Temporal Event Scan (2.0s Sliding Windows)")
        cols = st.columns(len(timeline))
        for col, seg in zip(cols, timeline):
            with col:
                is_match = seg["category"] == res.get("predicted_class")
                border = "rgba(201, 167, 199, 0.55)" if is_match else "rgba(255, 255, 255, 0.09)"
                bg_seg = (
                    "linear-gradient(145deg, rgba(169, 131, 167, 0.22) 0%, rgba(20, 16, 28, 0.82) 100%)"
                    if is_match
                    else "rgba(24, 19, 32, 0.60)"
                )
                st.markdown(
                    f"""
                    <div style="background: {bg_seg}; backdrop-filter: blur(14px); border: 1px solid {border}; border-radius: 14px; padding: 10px 8px; text-align: center; transition: transform 0.26s ease, border-color 0.26s ease;">
                        <div style="font-size: 0.72rem; color: #a8a0ae;">{html.escape(seg['time_range'])}</div>
                        <div style="font-size: 1.35rem; margin: 2px 0;">{seg['icon']}</div>
                        <div style="font-size: 0.78rem; font-weight: 700; color: #f4f1f6; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">
                            {html.escape(seg['label'])}
                        </div>
                        <div style="font-size: 0.72rem; color: #dfc5dd;">{seg['confidence_percentage']}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_prediction_summary_card(res: Dict) -> None:
    """Render prediction badge, F1/confidence/latency/device pills, and waveform figure."""
    status = res.get("match_status", "Exact Match")
    sub_hdr = f"{res['predicted_group']} • {status}"
    st.markdown(
        f"""
        <div class="pred-badge">
            <span style="font-size: 2.2rem;">{res['predicted_icon']}</span>
            <div>
                <div style="font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; opacity: 0.85;">
                    {html.escape(sub_hdr)}
                </div>
                <div style="font-size: 1.75rem; line-height: 1.1;">{html.escape(res['predicted_label'])}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    dev_label = res.get("compute_device", "CPU")
    is_gpu = "GPU" in dev_label or "RTX" in dev_label or "DirectML" in dev_label and "Fallback" not in dev_label
    dev_badge = f"🎮 {html.escape(dev_label)}" if is_gpu else f"⚡ {html.escape(dev_label)}"
    f1_val = res.get("predicted_class_f1_pct")
    f1_pill = (
        f"<span style='background: rgba(234, 179, 126, 0.14); border: 1px solid rgba(234, 179, 126, 0.34); "
        f"backdrop-filter: blur(10px); padding: 4px 10px; border-radius: 999px; color: #fde6c4;'>Class F1: <strong>{f1_val}%</strong></span>"
        if f1_val is not None
        else ""
    )
    arch_lbl = html.escape(str(res.get("model_architecture", "SED")))
    st.markdown(
        f"""
        <div style="display: flex; gap: 8px; flex-wrap: wrap; margin-top: 6px; margin-bottom: 10px; font-size: 0.82rem;">
            <span style="background: rgba(201, 167, 199, 0.15); border: 1px solid rgba(201, 167, 199, 0.36); backdrop-filter: blur(10px); padding: 4px 10px; border-radius: 999px; color: #dfc5dd;">
                Match Score: <strong>{res['confidence_percentage']}%</strong>
            </span>
            {f1_pill}
            <span style="background: rgba(82, 209, 138, 0.14); border: 1px solid rgba(82, 209, 138, 0.34); backdrop-filter: blur(10px); padding: 4px 10px; border-radius: 999px; color: #52d18a;">
                ⚡ Latency: <strong>{res['inference_time_ms']} ms</strong>
            </span>
            <span style="background: rgba(216, 180, 254, 0.14); border: 1px solid rgba(216, 180, 254, 0.34); backdrop-filter: blur(10px); padding: 4px 10px; border-radius: 999px; color: #e9d5ff;">
                {dev_badge}
            </span>
            <span style="background: rgba(255, 255, 255, 0.06); border: 1px solid rgba(255, 255, 255, 0.16); padding: 4px 10px; border-radius: 999px; color: #d7d0dc;">
                🧠 {arch_lbl}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    fig_wave = plot_waveform_figure(res["audio_waveform"])
    st.pyplot(fig_wave)
    plt.close(fig_wave)


def render_inline_result_section(res: Dict) -> None:
    """Shared inline result panel for Live Sound Detection and Upload Audio pages."""
    if res.get("is_uncertain"):
        st.markdown(
            f'<div class="callout-warning">⚠️ <strong>{html.escape(res.get("match_status", "Uncertain"))}:</strong> '
            f'{html.escape(res.get("interpretation", ""))}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="callout-success">✅ <strong>{html.escape(res.get("match_status", "Match"))}:</strong> '
            f'{html.escape(res.get("interpretation", ""))}</div>',
            unsafe_allow_html=True,
        )

    render_detected_sounds_chips(res)

    col_p1, col_p2 = st.columns([1, 1.3])
    with col_p1:
        render_prediction_summary_card(res)
        st.caption(f"ℹ️ {res.get('out_of_domain_notice')}")

    with col_p2:
        st.markdown("#### Closest Acoustic Matches & Class F1 Scores")
        fig_top = plot_top_predictions_figure(res["top_5"], figsize=(6, 2.8))
        st.pyplot(fig_top)
        plt.close(fig_top)

        for rank, cand in enumerate(res.get("top_5", []), 1):
            f1_str = f" | Class F1: `{cand['class_f1_pct']}%`" if cand.get("class_f1_pct") is not None else ""
            win_str = f" | Active: `{cand['active_time_window']}`" if cand.get("active_time_window") else ""
            st.write(
                f"{rank}. {cand['icon']} **{cand['label']}** ({cand['group']}): "
                f"`{cand['percentage']}%`{f1_str}{win_str}"
            )

    render_environment_and_timeline(res, show_audio_compare=True)
    st.info("👉 Open **📊 Prediction Results** to inspect 3-channel Log-Mel/PCEN spectrograms and Grad-CAM heatmaps!")


def render_history_table(rows: List[Dict[str, str]]) -> str:
    """Render prediction history rows as a styled glassy dark-theme HTML table."""
    if not rows:
        return ""
    headers = list(rows[0].keys())
    header_html = "".join(
        f"<th style='padding: 9px 7px; text-align: left; border-bottom: 1px solid rgba(255, 255, 255, 0.08); "
        f"color: #dfc5dd; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.04em; white-space: normal;'>"
        f"{html.escape(str(h))}</th>"
        for h in headers
    )
    body_rows = []
    for idx, row in enumerate(rows):
        bg = "rgba(18, 14, 24, 0.45)" if idx % 2 == 0 else "rgba(255, 255, 255, 0.025)"
        cells = []
        for h in headers:
            wrap_style = (
                "white-space: normal; word-break: normal; min-width: 96px; max-width: 140px;"
                if h in {"Timestamp", "Source", "Top Match", "Engine", "Status"}
                else "white-space: nowrap;"
            )
            cells.append(
                f"<td style='padding: 8px 7px; border-bottom: 1px solid rgba(255, 255, 255, 0.05); color: #f4f1f6; "
                f"font-size: 0.77rem; line-height: 1.35; {wrap_style}'>{html.escape(str(row.get(h, '')))}</td>"
            )
        body_rows.append(f"<tr style='background: {bg};'>{''.join(cells)}</tr>")
    return (
        "<div class='esi-table-wrap'>"
        "<table style='width: 100%; border-collapse: collapse;'>"
        f"<thead style='background: rgba(201, 167, 199, 0.08);'><tr>{header_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


# Session State
if "mic_recorder_key" not in st.session_state:
    st.session_state.mic_recorder_key = 0
if "noise_recorder_key" not in st.session_state:
    st.session_state.noise_recorder_key = 0
if "room_noise_profile_bytes" not in st.session_state:
    st.session_state.room_noise_profile_bytes = None
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "current_audio_label" not in st.session_state:
    st.session_state.current_audio_label = None


def reset_microphone_state() -> None:
    """Clear previous recording, prediction, and confidence scores for immediate retry."""
    st.session_state.mic_recorder_key += 1
    st.session_state.prediction_result = None
    st.session_state.current_audio_label = None


def reset_noise_profile_state() -> None:
    """Clear calibrated ambient room noise recording."""
    st.session_state.noise_recorder_key += 1
    st.session_state.room_noise_profile_bytes = None


# -------------------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="text-align: center; padding: 10px 0 16px 0;">
            <div style="font-size: 2.5rem; line-height: 1;">🎧</div>
            <h2 style="margin: 8px 0 0 0; font-size: 1.25rem; font-weight: 800; color: #f4f1f6;">
                Environmental Sound<br><span style="color: #c9a7c7;">Intelligence</span>
            </h2>
            <div style="font-size: 0.72rem; color: #a8a0ae; margin-top: 4px;">
                51-Class Noise-Robust Multi-Label SED
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation Menu",
        [
            "🏠 Home Dashboard",
            "🎙️ Live Sound Detection",
            "📁 Upload Audio",
            "🏷️ Sound Categories",
            "📊 Prediction Results",
            "📜 Prediction History",
            "ℹ️ About Project",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("### ⚙️ Hardware & Offline Profile")

    gpu_telemetry = get_gpu_telemetry()
    dml_ready = is_directml_available()
    if dml_ready:
        if gpu_telemetry.get("available"):
            gpu_name = gpu_telemetry.get("name", "DirectML GPU")
            gpu_details = (
                f"VRAM: <strong>{gpu_telemetry.get('vram_gb', 4.0)} GB</strong> • "
                f"Temp: <strong>{gpu_telemetry.get('temperature_c', 50)}°C</strong> • "
                f"Load: <strong>{gpu_telemetry.get('gpu_util_pct', 0)}%</strong>"
            )
        else:
            gpu_name = "DirectX 12 GPU (DirectML)"
            gpu_details = "Hardware telemetry unavailable"

        st.markdown(
            f"""
            <div style="background: linear-gradient(145deg, rgba(82, 209, 138, 0.10) 0%, rgba(20, 16, 28, 0.72) 100%); backdrop-filter: blur(16px); border: 1px solid rgba(82, 209, 138, 0.28); border-radius: 14px; padding: 12px 14px; margin-bottom: 12px; box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);">
                <div style="color: #52d18a; font-weight: 700; font-size: 0.88rem;">🎮 GPU Accelerated (DirectML)</div>
                <div style="font-size: 0.84rem; color: #f4f1f6; margin-top: 5px; font-weight: 600;">{html.escape(gpu_name)}</div>
                <div style="font-size: 0.77rem; color: #a8a0ae; margin-top: 3px;">{gpu_details}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        compute_mode = st.radio(
            "Compute Acceleration Engine",
            ["🎮 DirectML GPU (Auto CPU Fallback)", "⚡ CPU Only (Offline ONNX/TFLite)"],
            index=0,
            key="hardware_engine_selector",
        )
        st.session_state["compute_device_choice"] = "gpu" if "GPU" in compute_mode else "cpu"
    else:
        st.markdown("⚡ **Device:** `CPU Only (Offline ONNX / TFLite)`")
        st.session_state["compute_device_choice"] = "cpu"

    st.markdown("---")
    st.markdown("### 🎚️ Noise & Environment Mode")
    noise_label = st.radio(
        "Acoustic Preprocessing Profile",
        [
            "🧠 Auto (Adaptive PCEN + TTA)",
            "🏙️ Noisy Place (Strong Denoise + TTA)",
            "🎙️ Studio / Clean (Raw)",
        ],
        index=0,
        key="noise_mode_selector",
    )
    if "Noisy Place" in noise_label:
        st.session_state["noise_mode_choice"] = "noisy"
    elif "Studio" in noise_label:
        st.session_state["noise_mode_choice"] = "clean"
    else:
        st.session_state["noise_mode_choice"] = "auto"

    st.markdown("---")
    st.markdown("### 🧠 Model Architecture")
    arch_choice_lbl = st.radio(
        "Inference Backbone",
        [
            "🚀 Auto (Best Validated Model)",
            "🎵 YAMNet-SED (16 kHz AudioSet)",
            "🛡️ MobileNetV2-SED (Fallback 22kHz)",
        ],
        index=0,
        key="model_arch_selector",
    )
    if "MobileNetV2" in arch_choice_lbl:
        st.session_state["model_arch_choice"] = "mobilenet"
    elif "YAMNet" in arch_choice_lbl:
        st.session_state["model_arch_choice"] = "yamnet"
    else:
        st.session_state["model_arch_choice"] = "auto"

    onnx_ready = config.ONNX_MODEL_PATH.exists()
    keras_ready = config.BEST_MODEL_PATH.exists()
    tflite_ready = config.TFLITE_MODEL_PATH.exists()
    _, _, _, macro_f1_sidebar = load_thresholds_and_f1()
    m_sidebar = get_cached_metrics() or {}
    active_arch_disp = m_sidebar.get("active_architecture", "yamnet_sed" if onnx_ready else "mobilenet_v2_sed")

    if keras_ready or onnx_ready or tflite_ready:
        st.markdown(f"🟢 **Primary:** `{len(config.TARGET_CATEGORIES)}-Class {active_arch_disp}`")
        if macro_f1_sidebar is not None:
            st.markdown(f"📈 **Fold 5 Macro F1:** `{macro_f1_sidebar}%`")
        if onnx_ready:
            onnx_mb = round(config.ONNX_MODEL_PATH.stat().st_size / (1024 * 1024), 2)
            st.markdown(f"🚀 **Active ONNX:** `{onnx_mb} MB`")
        mob_fb = config.MODELS_DIR / "mobilenet_sed.onnx"
        if mob_fb.exists():
            fb_mb = round(mob_fb.stat().st_size / (1024 * 1024), 2)
            st.markdown(f"🛡️ **Fallback ONNX:** `mobilenet_sed ({fb_mb} MB)`")
        if tflite_ready:
            tf_mb = round(config.TFLITE_MODEL_PATH.stat().st_size / (1024 * 1024), 2)
            st.markdown(f"⚡ **TFLite Edge:** `{tf_mb} MB`")
        if keras_ready:
            st.markdown(f"💾 **Keras Model:** `{get_model_size_mb()} MB`")
        st.markdown("🎯 **Scope:** `50 ESC-50 + Human Talking • Multi-Label`")
    else:
        st.markdown("🟡 **Model Status:** `Training required`")

    st.markdown("---")
    st.caption("100% Offline Execution • CPU & GPU Ready\n51-Class Acoustic Intelligence")


# =========================================================================
# PAGE 1: HOME DASHBOARD
# =========================================================================
if page == "🏠 Home Dashboard":
    gpu_active = is_directml_available()
    hw_badge = "🎮 DIRECTML GPU + CPU FALLBACK" if gpu_active else "⚡ OFFLINE CPU READY"

    num_classes = len(config.TARGET_CATEGORIES)
    st.markdown(
        f"""
        <div class="esi-hero" style="margin-bottom: 22px;">
            <span class="badge-sub">{num_classes}-CLASS SYSTEM</span>
            <span class="badge-sub">MULTI-LABEL SED</span>
            <span class="badge-sub">SOUND-IN-NOISE LOCALIZATION</span>
            <span class="badge-sub">{hw_badge}</span>
            <h1 style="margin: 10px 0 6px 0; font-size: 2.28rem;">
                Environmental Sound <span style="color: #c9a7c7;">Intelligence</span>
            </h1>
            <p style="color: #a8a0ae; font-size: 1.0rem; margin: 0;">
                Noise-Robust Multi-Label Sound Event Detection with PCEN Acoustic Features, Temporal Attention, Human Talking Recognition, F1-Calibrated Closest Matching, and Offline CPU/GPU Execution
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = get_cached_metrics()
    noise_m = get_cached_noise_metrics()
    c1, c2, c3, c4 = st.columns(4)

    acc_disp = f"{metrics['accuracy_percentage']}%" if metrics else "Pending"
    f1_disp = f"{metrics['macro_f1_percentage']}%" if metrics else "Pending"
    core16_disp = f"{metrics.get('core_16_accuracy_percentage', 'N/A')}%" if metrics else "Pending"
    lat_disp = f"{metrics['avg_inference_latency_ms']} ms" if metrics else "N/A"

    with c1:
        st.markdown(
            f'<div class="metric-box"><div class="metric-value">{num_classes}</div>'
            '<div class="metric-label">Sound Categories</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-box"><div class="metric-value">{acc_disp}</div>'
            f'<div class="metric-label">{num_classes}-Class Fold 5 Acc</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-box"><div class="metric-value">{f1_disp}</div>'
            '<div class="metric-label">Macro F1-Score</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="metric-box"><div class="metric-value">{core16_disp}</div>'
            '<div class="metric-label">Core-16 Benchmark Acc</div></div>',
            unsafe_allow_html=True,
        )

    cv_data_dash = get_cached_cv_comparison()
    if metrics or noise_m or cv_data_dash:
        st.markdown("<br>", unsafe_allow_html=True)
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            ov_f1 = metrics.get("multilabel_overlap_micro_f1_pct", "N/A") if metrics else "N/A"
            rej_pct = metrics.get("unknown_calibrated_rejection_pct", metrics.get("pure_noise_rejection_pct", "N/A")) if metrics else "N/A"
            far_pct = metrics.get("unknown_calibrated_far_pct", "N/A") if metrics else "N/A"
            mdr_pct = metrics.get("known_calibrated_mdr_pct", "N/A") if metrics else "N/A"
            st.markdown(
                f"""
                <div class="esi-card esi-card-glow" style="min-height: 205px; display: flex; flex-direction: column; justify-content: center;">
                    <h3 style="margin-top: 0; color: #dfc5dd;">🎯 Multi-Label & Calibrated Unknown Rejection</h3>
                    <p style="color: #d7d0dc; font-size: 0.92rem; margin: 0;">
                        • <strong>Simultaneous 2-Sound Overlap Micro-F1:</strong> {ov_f1}%<br>
                        • <strong>Held-Out Unknown Rejection:</strong> {rej_pct}% (FAR: {far_pct}% • Known MDR: {mdr_pct}%)<br>
                        • <strong>{num_classes}-Class Top-3 Recall:</strong> {metrics.get('top3_accuracy_percentage', 'N/A') if metrics else 'N/A'}%
                        &nbsp;|&nbsp; <strong>Offline CPU Latency:</strong> {lat_disp}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_b2:
            ms_rows = noise_m.get("realistic_ms_snsd_test_results", []) if noise_m else []
            ms_10 = next((x for x in ms_rows if x.get("snr_db") == 10), None)
            ms_5 = next((x for x in ms_rows if x.get("snr_db") == 5), None)
            mid_items = noise_m.get("sound_in_middle_of_noise", []) if noise_m else []
            mid_5 = next((x for x in mid_items if x.get("snr_db") == 5.0 or x.get("snr_db") == 5), None)
            if ms_10:
                ms_txt = (
                    f"• <strong>Unseen MS-SNSD Real Noise (10 dB / 5 dB):</strong> "
                    f"{ms_10['accuracy_percentage']}% / {ms_5['accuracy_percentage'] if ms_5 else 'N/A'}%<br>"
                )
            else:
                ms_txt = ""
            if mid_5:
                fused = mid_5.get("segment_fused", mid_5)
                mid_txt = (
                    f"{ms_txt}"
                    f"• <strong>Pink Mid-Burst (5 dB, {num_classes}-Class):</strong> {fused['accuracy_percentage']}% "
                    f"(Top-3: {fused['top3_percentage']}%)"
                )
            else:
                mid_txt = ms_txt or "Run evaluation/noise scripts to inspect unseen Fold 5 noise benchmarks."
            arch_label_dash = html.escape(str(metrics.get("active_architecture", "yamnet_sed"))) if metrics else "SED"
            st.markdown(
                f"""
                <div class="esi-card esi-card-emerald" style="min-height: 205px; display: flex; flex-direction: column; justify-content: center;">
                    <h3 style="margin-top: 0; color: #52d18a;">🔊 Realistic Noise & Sound-in-Noise</h3>
                    <p style="color: #d7d0dc; font-size: 0.92rem; margin: 0;">
                        {mid_txt}<br>
                        • <strong>Active Model:</strong> <code>{arch_label_dash}</code> • Full &gt;5s Overlapping Window Coverage
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Live CV + Untouched Fold 5 Comparison Table from measured JSONs
        f5_comp = metrics.get("fold5_model_comparison", {}) if metrics else {}
        if f5_comp:
            st.markdown("#### 📊 Measured Untouched Fold 5 Model Comparison (Identical Split)")
            comp_rows = []
            for key, disp in (
                ("mobilenet_v2_sed_fallback", "MobileNetV2-SED (22.05 kHz Fallback)"),
                ("yamnet_sed", "YAMNet-SED (16 kHz AudioSet Primary)"),
                ("panns_cnn14_frozen", "PANNs CNN14 (32 kHz Heavyweight Benchmark)"),
            ):
                if key in f5_comp:
                    r = f5_comp[key]
                    rm_s = r.get("noise_suites", {}).get("realistic_ms_snsd_test_snr_acc_pct", {})
                    comp_rows.append({
                        "Model": disp,
                        "Fold 5 Acc (%)": f"{r.get('accuracy_percentage', 0):.2f}%",
                        "Macro F1 (%)": f"{r.get('macro_f1_percentage', 0):.2f}%",
                        "Overlap F1 (%)": f"{r.get('multilabel_overlap_micro_f1_pct', 0):.2f}%",
                        "MS-SNSD 10dB (%)": f"{rm_s.get('10', 'N/A')}%",
                        "Unknown FAR (%)": f"{r.get('unknown_calibrated_far_pct', 'N/A')}%",
                        "Size (MB)": r.get("model_size_mb", "N/A"),
                    })
            if comp_rows:
                st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    st.markdown(f"### 🏷️ {num_classes} Supported Sound Categories (5 Acoustic Domains)")
    for grp, cats in config.CATEGORY_GROUPS.items():
        st.markdown(f"**{grp} ({len(cats)})**")
        badges = "".join(
            f"<span class='badge-sub'>{config.CATEGORY_METADATA[c]['icon']} {config.CATEGORY_METADATA[c]['label']}</span>"
            for c in cats
        )
        st.markdown(f"<div>{badges}</div>", unsafe_allow_html=True)


# =========================================================================
# PAGE 2: LIVE SOUND DETECTION
# =========================================================================
elif page == "🎙️ Live Sound Detection":
    st.markdown(
        """
        <div class="esi-hero">
            <h1>🎙️ Live Sound <span style="color: #c9a7c7;">Detection</span></h1>
            <p style="color: #a8a0ae; font-size: 1.02rem;">
                Real-time laptop microphone classification supporting background noise, simultaneous sounds, closest acoustic matching, and instant 🔄 retry.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("🎧 Room Noise Calibration (Optional — Recommended in Noisy Places)", expanded=False):
        st.caption(
            "Record 1–3 seconds of ambient background noise alone (fan, street traffic, AC) so the denoiser "
            "learns your room's noise spectrum before detecting target sounds."
        )
        noise_mic = st.audio_input(
            "Record ambient background noise sample:",
            key=f"noise_mic_{st.session_state.noise_recorder_key}",
        )
        if noise_mic is not None:
            st.session_state.room_noise_profile_bytes = noise_mic.getvalue()
        if st.session_state.room_noise_profile_bytes is not None:
            c_np1, c_np2 = st.columns([2.5, 1.5])
            with c_np1:
                st.success("✅ Room noise profile calibrated and active.")
            with c_np2:
                if st.button("🗑️ Clear Noise Profile", width="stretch"):
                    reset_noise_profile_state()
                    st.rerun()

    recorder_key = f"audio_mic_{st.session_state.mic_recorder_key}"
    audio_mic = st.audio_input(
        "Record sound using built-in laptop microphone:",
        key=recorder_key,
    )

    if audio_mic is not None:
        audio_bytes = audio_mic.getvalue()
        st.success("✅ Audio captured! Click Detect Sound:")
        st.audio(audio_mic, format="audio/wav")

        col_b1, col_b2 = st.columns([1.5, 2.5])
        with col_b1:
            if st.button("🚀 Detect Sound", type="primary", width="stretch"):
                with st.spinner("Extracting Log-Mel + PCEN + Delta features & running SED localization..."):
                    result = predict_sound(
                        audio_bytes,
                        with_explanation=True,
                        source_name="Laptop Microphone Recording",
                        device=st.session_state.get("compute_device_choice", "auto"),
                        noise_mode=st.session_state.get("noise_mode_choice", "auto"),
                        noise_profile_audio=st.session_state.get("room_noise_profile_bytes"),
                        model_arch=st.session_state.get("model_arch_choice", "auto"),
                    )
                    st.session_state.prediction_result = result
                    st.session_state.current_audio_label = "Live Laptop Microphone Recording"
                st.rerun()

        with col_b2:
            if st.button("🔄 Reset / Clear Recording", width="stretch"):
                reset_microphone_state()
                st.rerun()

    res = st.session_state.prediction_result
    if res is not None and st.session_state.current_audio_label == "Live Laptop Microphone Recording":
        st.markdown("---")
        st.markdown("### 🎯 Live Detection Output")
        if st.button("🔄 Retry Detection / Record Another Sound", type="primary"):
            reset_microphone_state()
            st.rerun()
        render_inline_result_section(res)


# =========================================================================
# PAGE 3: UPLOAD AUDIO & NOISE/OVERLAP BENCHMARK SIMULATOR
# =========================================================================
elif page == "📁 Upload Audio":
    st.markdown(
        """
        <div class="esi-hero">
            <h1>📁 Audio File & <span style="color: #c9a7c7;">Sound-in-Noise</span> Testing</h1>
            <p style="color: #a8a0ae; font-size: 1.02rem;">
                Upload any WAV/MP3/MPEG/OGG/FLAC recording or simulate sounds buried inside noise & overlapping multi-label mixtures on Fold 5.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_upload, tab_samples = st.tabs(["📤 Upload Audio File", "🎵 Fold 5 Benchmark & Noise Simulator"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Choose audio file",
            type=["wav", "mp3", "mpeg", "ogg", "flac"],
            help="Automatically resampled to the active model's native rate; recordings >5.0s scan overlapping 5s windows across the full duration.",
        )
        if uploaded_file is not None:
            ext = Path(uploaded_file.name).suffix.lower()
            audio_mime = {
                ".wav": "audio/wav",
                ".mp3": "audio/mpeg",
                ".mpeg": "audio/mpeg",
                ".ogg": "audio/ogg",
                ".flac": "audio/flac",
            }.get(ext, uploaded_file.type or "audio/wav")
            st.audio(
                uploaded_file,
                format=audio_mime,
                alt=f"Uploaded audio preview for {uploaded_file.name}",
            )
            c_u1, c_u2 = st.columns([1.5, 2.5])
            with c_u1:
                if st.button("🚀 Classify Uploaded Audio", type="primary", width="stretch"):
                    with st.spinner("Running 51-class multi-label SED pipeline..."):
                        try:
                            res = predict_sound(
                                uploaded_file,
                                with_explanation=True,
                                source_name=f"File: {uploaded_file.name}",
                                device=st.session_state.get("compute_device_choice", "auto"),
                                noise_mode=st.session_state.get("noise_mode_choice", "auto"),
                                noise_profile_audio=st.session_state.get("room_noise_profile_bytes"),
                                model_arch=st.session_state.get("model_arch_choice", "auto"),
                            )
                        except ValueError as exc:
                            st.error(
                                f"Could not decode `{uploaded_file.name}` ({exc}). "
                                "If this `.mpeg` file is a video container rather than MPEG audio, convert it to `.wav` or `.mp3` first."
                            )
                        else:
                            st.session_state.prediction_result = res
                            st.session_state.current_audio_label = uploaded_file.name
                            st.rerun()
            with c_u2:
                if st.button("🔄 Clear Upload", width="stretch"):
                    st.session_state.prediction_result = None
                    st.session_state.current_audio_label = None
                    st.rerun()

    with tab_samples:
        if config.TARGET_CSV_PATH.exists():
            samples_by_category = load_fold5_samples_by_category(config.TARGET_CSV_PATH)
            selected_class = st.selectbox(
                f"Select Primary Ground-Truth Category ({len(config.TARGET_CATEGORIES)} Classes):",
                options=sorted(config.TARGET_CATEGORIES),
                format_func=lambda c: f"{config.CATEGORY_METADATA.get(c, {}).get('icon', '')} {config.CATEGORY_METADATA.get(c, {}).get('label', c)} ({config.CATEGORY_METADATA.get(c, {}).get('group', '')})",
            )
            class_samples = samples_by_category.get(selected_class, [])
            sample_file = st.selectbox("Select Fold 5 Recording:", options=class_samples, format_func=lambda f: f"Sample: {f}")

            sample_path = resolve_audio_path(sample_file) if sample_file else None
            if sample_file and (sample_path is None or not sample_path.exists()):
                with st.spinner(f"Fetching sample `{sample_file}` on-demand..."):
                    sample_path = ensure_esc50_audio_file(sample_file)

            if sample_path and sample_path.exists():
                audio_data, _ = preprocess_audio(sample_path)

                c_sim1, c_sim2, c_sim3 = st.columns(3)
                with c_sim1:
                    sim_scenario = st.selectbox(
                        "Acoustic Scenario:",
                        [
                            "Clean (Original)",
                            "Full Clip + Noise",
                            "Sound in Middle of Noise (1.6s Burst)",
                            "2-Sound Overlapping Mix (Multi-Label)",
                        ],
                        index=0,
                    )
                with c_sim2:
                    sim_snr = st.selectbox("Noise / Mix SNR:", ["10 dB", "5 dB", "0 dB", "20 dB"], index=1, disabled=(sim_scenario == "Clean (Original)"))
                with c_sim3:
                    if sim_scenario == "2-Sound Overlapping Mix (Multi-Label)":
                        second_choices = [c for c in sorted(config.TARGET_CATEGORIES) if c != selected_class]
                        second_class = st.selectbox(
                            "Second Overlapping Sound:",
                            options=second_choices,
                            format_func=lambda c: f"{config.CATEGORY_METADATA[c]['icon']} {config.CATEGORY_METADATA[c]['label']}",
                        )
                    else:
                        sim_noise_kind = st.selectbox(
                            "Noise Type:",
                            ["Pink / Street Noise", "White Gaussian Noise"],
                            index=0,
                            disabled=(sim_scenario == "Clean (Original)"),
                        )

                scenario_ready = True
                if sim_scenario == "Clean (Original)":
                    test_input = sample_path
                    preview_wave = audio_data
                    tag = "Clean"
                elif sim_scenario == "Full Clip + Noise":
                    snr_val = float(sim_snr.split()[0])
                    kind_key = "pink" if "Pink" in sim_noise_kind else "white"
                    preview_wave = inject_synthetic_environment_noise(audio_data, snr_db=snr_val, noise_type=kind_key)
                    test_input = audio_to_wav_bytes(preview_wave)
                    tag = f"{int(snr_val)} dB {kind_key.title()} Noise"
                elif sim_scenario == "Sound in Middle of Noise (1.6s Burst)":
                    snr_val = float(sim_snr.split()[0])
                    kind_key = "pink" if "Pink" in sim_noise_kind else "white"
                    preview_wave = embed_sound_in_middle_of_noise(audio_data, snr_db=snr_val, noise_type=kind_key)
                    test_input = audio_to_wav_bytes(preview_wave)
                    tag = f"Mid-Burst @ {int(snr_val)} dB {kind_key.title()} Noise"
                else:
                    snr_val = float(sim_snr.split()[0])
                    sec_files = samples_by_category.get(second_class, [])
                    sec_file = sec_files[0] if sec_files else None
                    sec_path = resolve_audio_path(sec_file) if sec_file else None
                    if sec_file and (sec_path is None or not sec_path.exists()):
                        with st.spinner(f"Fetching overlapping sample `{sec_file}`..."):
                            sec_path = ensure_esc50_audio_file(sec_file)
                    if sec_path and sec_path.exists():
                        sec_wave, _ = preprocess_audio(sec_path)
                        p1 = float(np.mean(audio_data ** 2)) + 1e-10
                        p2 = float(np.mean(sec_wave ** 2)) + 1e-10
                        sc = float(np.sqrt(p1 / (p2 * (10.0 ** (snr_val / 10.0)))))
                        preview_wave = normalize_audio((audio_data + sec_wave * sc).astype(np.float32))
                        test_input = audio_to_wav_bytes(preview_wave)
                        tag = f"Multi-Label: {selected_class} + {second_class} ({int(snr_val)} dB)"
                    else:
                        scenario_ready = False
                        st.warning(
                            "Could not download the secondary ESC-50 sample right now. "
                            "Try another category or use Upload Audio File / Live Sound Detection."
                        )

                if scenario_ready:
                    st.audio(audio_to_wav_bytes(preview_wave), format="audio/wav")
                    if st.button("🚀 Classify Selected Scenario", type="primary"):
                        with st.spinner("Running 51-class noise-robust classification..."):
                            res = predict_sound(
                                test_input,
                                with_explanation=True,
                                source_name=f"Benchmark: {sample_file} ({tag})",
                                device=st.session_state.get("compute_device_choice", "auto"),
                                noise_mode=st.session_state.get("noise_mode_choice", "auto"),
                                noise_profile_audio=st.session_state.get("room_noise_profile_bytes"),
                                model_arch=st.session_state.get("model_arch_choice", "auto"),
                            )
                            st.session_state.prediction_result = res
                            st.session_state.current_audio_label = sample_file
                        st.rerun()
            elif sample_file:
                st.warning(
                    f"ESC-50 sample `{sample_file}` is not cached locally and could not be downloaded right now. "
                    "You can still use **Upload Audio File** or **Live Sound Detection**, or run `python src/download_data.py` locally."
                )
        else:
            st.warning("Target ESC-50 metadata not found. Run src/download_data.py first.")

    res = st.session_state.prediction_result
    if res is not None and st.session_state.current_audio_label != "Live Laptop Microphone Recording":
        st.markdown("---")
        st.markdown("### 🎯 Classification Result")
        render_inline_result_section(res)


# =========================================================================
# PAGE 4: SOUND CATEGORIES (51 CLASSES + PER-CLASS F1)
# =========================================================================
elif page == "🏷️ Sound Categories":
    st.markdown(
        f"""
        <div class="esi-hero">
            <h1>🏷️ {len(config.TARGET_CATEGORIES)} Supported <span style="color: #c9a7c7;">Sound Categories</span></h1>
            <p style="color: #a8a0ae; font-size: 1.02rem;">
                Complete 51-class acoustic taxonomy (50 ESC-50 + Human Talking) across 5 domains with per-category Fold 5 F1-scores.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, _, f1_map, _ = load_thresholds_and_f1()
    tabs = st.tabs([f"{grp} ({len(cats)})" for grp, cats in config.CATEGORY_GROUPS.items()])
    for tab, (grp, cats) in zip(tabs, config.CATEGORY_GROUPS.items()):
        with tab:
            for cat_name in cats:
                m = config.CATEGORY_METADATA.get(cat_name, {})
                f1_val = f1_map.get(cat_name)
                f1_badge = f"<span class='badge-sub' style='color:#52d18a; border-color: rgba(82, 209, 138, 0.34);'>Test F1: {f1_val}%</span>" if f1_val is not None else ""
                st.markdown(
                    f"""
                    <div class="esi-card" style="border-left: 3px solid {m.get('color', THEME['accent'])}; padding: 15px 18px; margin-bottom: 12px;">
                        <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;">
                            <h3 style="margin: 0; color: #f4f1f6; font-size: 1.12rem;">{m.get('icon', '🔊')} {m.get('label', cat_name)}</h3>
                            <div>{f1_badge}<span class="badge-sub">Code: {cat_name}</span></div>
                        </div>
                        <p style="color: #d7d0dc; margin: 8px 0 4px 0; font-size: 0.9rem;">{m.get('desc', '')}</p>
                        <div style="font-size: 0.8rem; color: #a8a0ae;">
                            📡 <strong>Acoustic Profile:</strong> {m.get('acoustic_profile', 'N/A')}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# =========================================================================
# PAGE 5: PREDICTION RESULTS & EXPLAINABLE AI
# =========================================================================
elif page == "📊 Prediction Results":
    st.markdown(
        """
        <div class="esi-hero">
            <h1>📊 Prediction & <span style="color: #c9a7c7;">Explainable AI</span> (XAI)</h1>
            <p style="color: #a8a0ae; font-size: 1.02rem;">
                Detailed multi-label probabilities, per-class F1 scores, 3-channel Log-Mel/PCEN spectrograms, and Grad-CAM heatmaps.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    result = st.session_state.prediction_result
    if result is None:
        st.markdown(
            """
            <div class="esi-card esi-card-glow" style="text-align: center; padding: 44px 20px;">
                <div style="font-size: 3rem; margin-bottom: 12px;">🎙️</div>
                <h3 style="color: #dfc5dd;">No Audio Analyzed Yet</h3>
                <p style="color: #a8a0ae; max-width: 500px; margin: 0 auto 20px auto;">
                    Use <strong>🎙️ Live Sound Detection</strong> or <strong>📁 Upload Audio</strong> to analyze a sound.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        render_inline_result_section(result)
        st.markdown("---")
        st.markdown("### 🧠 3-Channel Acoustic Features & Grad-CAM Saliency")

        raw_mel = result["raw_mel_db"]
        pcen_mel = result.get("pcen_mel")
        heatmap = result.get("gradcam_heatmap")

        rows_n = 3 if pcen_mel is not None else 2
        fig_spec, axes = plt.subplots(rows_n, 1, figsize=(9, 2.7 * rows_n), sharex=True)
        fig_spec.patch.set_facecolor(THEME["bg_surface"])
        for ax in axes:
            ax.set_facecolor(THEME["bg_surface"])
            ax.set_ylabel("Mel Bins", color=THEME["muted"], fontsize=8)
            ax.tick_params(colors=THEME["muted"], labelsize=8)

        im0 = axes[0].imshow(raw_mel, aspect="auto", origin="lower", cmap="magma")
        axes[0].set_title(f"1. Log-Mel Spectrogram ({config.N_MELS} Mel Bins x {config.TIME_STEPS} Frames)", color=THEME["text"], fontsize=10, fontweight="bold")
        plt.colorbar(im0, ax=axes[0], format="%+2.0f dB", pad=0.02)

        idx_next = 1
        if pcen_mel is not None:
            im1 = axes[1].imshow(pcen_mel, aspect="auto", origin="lower", cmap="viridis")
            axes[1].set_title("2. PCEN Foreground-in-Noise Channel (Background Noise Suppressed)", color=THEME["text"], fontsize=10, fontweight="bold")
            plt.colorbar(im1, ax=axes[1], pad=0.02)
            idx_next = 2

        if heatmap is not None and heatmap.ndim == 2:
            overlay = overlay_heatmap_on_spectrogram(result["normalized_mel"], heatmap, alpha=0.55)
            axes[idx_next].imshow(overlay, aspect="auto", origin="lower")
        else:
            axes[idx_next].imshow(raw_mel, aspect="auto", origin="lower", cmap="viridis")
        axes[idx_next].set_title(f"{idx_next + 1}. Grad-CAM Attribution Overlay (Time-Frequency Saliency)", color=THEME["text"], fontsize=10, fontweight="bold")
        axes[idx_next].set_xlabel("Time Frames (5.0s Duration)", color=THEME["muted"], fontsize=8)

        plt.tight_layout()
        st.pyplot(fig_spec)
        plt.close(fig_spec)

        expl = result.get("explanation", {})
        st.markdown(
            f"""
            <div class="esi-card esi-card-glow" style="margin-top: 10px; padding: 16px 20px;">
                <h4 style="color: #dfc5dd; margin: 0 0 6px 0; font-size: 0.95rem;">🎯 Acoustic Attribution Diagnosis:</h4>
                <p style="color: #d7d0dc; font-size: 0.88rem; margin: 0 0 4px 0;">
                    {html.escape(str(expl.get('explanation_summary', '')))}
                </p>
                <div style="font-size: 0.8rem; color: #a8a0ae; margin-top: 6px;">
                    ⏱️ <strong>Influential Time:</strong> {html.escape(str(expl.get('influential_time_window', 'N/A')))} &nbsp;|&nbsp;
                    📡 <strong>Dominant Band:</strong> {html.escape(str(expl.get('dominant_frequency_band', 'N/A')))}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================================
# PAGE 6: PREDICTION HISTORY
# =========================================================================
elif page == "📜 Prediction History":
    st.markdown(
        """
        <div class="esi-hero">
            <h1>📜 Prediction <span style="color: #c9a7c7;">History</span></h1>
            <p style="color: #a8a0ae; font-size: 1.02rem;">
                Session audit log with confidence, class F1 scores, match status, SNR diagnostics, and hardware engine.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    history = get_prediction_history()
    if not history:
        st.info("No prediction history recorded yet.")
    else:
        if st.button("🗑️ Clear History", type="secondary"):
            clear_prediction_history()
            st.success("Prediction history cleared.")
            st.rerun()

        rows = []
        for h in history[:50]:
            f1_h = h.get("predicted_class_f1_pct")
            snr_h = h.get("estimated_snr_db")
            rows.append({
                "Timestamp": h.get("timestamp", "N/A"),
                "Source": h.get("source_name", "N/A"),
                "Top Match": f"{h.get('predicted_icon', '🔊')} {h.get('predicted_label', 'Unknown')}",
                "Score": f"{h.get('confidence_percentage', 0.0)}%",
                "Class F1": f"{f1_h}%" if f1_h is not None else "—",
                "Status": h.get("match_status", "⚠️ Uncertain" if h.get("is_uncertain") else "✅ Match"),
                "Est. SNR": f"{snr_h} dB" if snr_h is not None else "—",
                "Latency": f"{h.get('inference_time_ms', 0)} ms",
                "Engine": h.get("compute_device", "CPU"),
            })
        st.markdown(render_history_table(rows), unsafe_allow_html=True)


# =========================================================================
# PAGE 7: ABOUT PROJECT
# =========================================================================
elif page == "ℹ️ About Project":
    st.markdown(
        """
        <div class="esi-hero">
            <span class="badge-sub">51-CLASS NOISE-ROBUST SED</span>
            <span class="badge-sub">100% OFFLINE CPU & GPU</span>
            <h1>About Environmental Sound <span style="color: #c9a7c7;">Intelligence</span></h1>
            <p style="color: #a8a0ae; font-size: 1.02rem;">
                Architecture upgrades for high accuracy, multi-label recognition, Human Talking detection, sound-in-noise localization, and offline execution.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="esi-card esi-card-glow">
            <h3 style="color: #dfc5dd; margin-top: 0;">🚀 Key Engineering Upgrades</h3>
            <p style="color: #d7d0dc; line-height: 1.68;">
                1. <strong>Audio-Pretrained Transfer Learning (YAMNet-SED + PANNs CNN14 Benchmark):</strong> Uses AudioSet-pretrained 16 kHz YAMNet embeddings + Temporal Attention SED (13.4 MB offline ONNX) compared via Folds 1–4 cross-validation against 32 kHz PANNs CNN14 and the preserved 22.05 kHz MobileNetV2-SED fallback.<br>
                2. <strong>Full-Duration Long Audio Windowing (&gt;5.0s):</strong> Recordings longer than 5 seconds scan overlapping 5.0s windows across the entire recording so late acoustic events after the first 5 seconds are preserved and localized.<br>
                3. <strong>Leak-Free Multi-Scenario Training &amp; Realistic Noise:</strong> Folds 1–3 training + curated FSD50K/MS-SNSD weak-class augmentation and unseen MS-SNSD realistic background noise; Fold 4 reserved for threshold calibration; Fold 5 isolated strictly for final testing.<br>
                4. <strong>51-Class Coverage + Calibrated Unknown Rejection:</strong> Classifies all 50 ESC-50 sounds plus speaker-disjoint Human Talking voice, detects simultaneous overlaps, and uses negative-calibrated rejection thresholds to flag unfamiliar sounds while reporting False Accept Rate and Missed Detection Rate.<br>
                5. <strong>Zero-Error Offline CPU &amp; GPU Fallback:</strong> Executes via ONNX Runtime DirectML GPU when present and falls back cleanly to ONNX CPU, TFLite, or Keras without internet downloads.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

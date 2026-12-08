"""Dataset validation and metadata filtering for the 51-class setup (50 ESC-50 + Human Talking)."""

import io
import json
import logging
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import soundfile as sf
import soxr

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ESC50_ZIP_URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"
ESC50_RAW_AUDIO_BASE_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio"
DEV_CLEAN_2_URL = "https://www.openslr.org/resources/31/dev-clean-2.tar.gz"

# Speaker-disjoint, pitch/gender-balanced fold assignment across all 26 Mini-LibriSpeech speakers
SPEECH_FOLD_SPEAKERS: Dict[int, List[str]] = {
    1: ["6295", "3752", "2803", "1988", "1462", "6319"],          # 3 male + 3 female (12 clips)
    2: ["3000", "777", "1272", "5895", "7976", "5338"],           # 3 male + 3 female (12 clips)
    3: ["2428", "6241", "3576", "2412", "1993", "3536"],          # 2 male + 4 female (12 clips)
    4: ["8297", "5694", "7850", "8842"],                          # Validation: 2 male + 2 female (8 clips)
    5: ["174", "251", "84", "2035"],                              # Test: 2 male + 2 female (8 clips)
}


def resolve_audio_path(filename: str) -> Optional[Path]:
    """Safely resolve an audio filename from either Human Talking or ESC-50 directories."""
    safe_name = Path(str(filename)).name
    if not safe_name or safe_name != str(filename):
        return None
    speech_candidate = config.SPEECH_AUDIO_DIR / safe_name
    if speech_candidate.exists() and speech_candidate.stat().st_size > 0:
        return speech_candidate
    esc_candidate = config.ESC50_AUDIO_DIR / safe_name
    if esc_candidate.exists() and esc_candidate.stat().st_size > 0:
        return esc_candidate
    return None


def ensure_esc50_audio_file(filename: str, timeout: int = 20) -> Optional[Path]:
    """Return local path to an audio clip (speech or ESC-50), downloading ESC-50 clips on-demand if missing."""
    safe_name = Path(filename).name
    if not safe_name or safe_name != filename:
        return None

    speech_path = config.SPEECH_AUDIO_DIR / safe_name
    if speech_path.exists() and speech_path.stat().st_size > 0:
        return speech_path

    dest_path = config.ESC50_AUDIO_DIR / safe_name
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    if safe_name.endswith(".flac") and "-speech-" in safe_name:
        return None

    config.ESC50_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    url = f"{ESC50_RAW_AUDIO_BASE_URL}/{safe_name}"
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        logger.info(f"Fetching ESC-50 sample {safe_name} from {url}...")
        req = urllib.request.Request(url, headers={"User-Agent": "EnvironmentalSoundIntelligence/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        tmp_path.replace(dest_path)
        return dest_path
    except Exception as exc:
        logger.warning(f"Could not fetch ESC-50 sample {safe_name}: {exc}")
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return None


def download_file(url: str, dest_path: Path):
    """Download a file with progress reporting."""
    logger.info(f"Downloading from {url} to {dest_path}...")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    def report_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = downloaded / total_size * 100
            if block_num % 1000 == 0 or downloaded >= total_size:
                logger.info(
                    f"Download progress: {downloaded / (1024 * 1024):.1f} MB / "
                    f"{total_size / (1024 * 1024):.1f} MB ({percent:.1f}%)"
                )

    urllib.request.urlretrieve(url, str(dest_path), reporthook=report_progress)
    logger.info(f"Download completed: {dest_path}")


def download_and_extract_esc50(force_download: bool = False) -> Path:
    """Download and extract ESC-50 if not already present."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = config.ESC50_META_FILE

    if csv_path.exists() and config.ESC50_AUDIO_DIR.exists() and not force_download:
        logger.info(f"ESC-50 dataset already exists at {config.ESC50_DIR}")
        return config.ESC50_DIR

    zip_path = config.DATA_DIR / "ESC-50-master.zip"
    if not zip_path.exists() or force_download:
        download_file(ESC50_ZIP_URL, zip_path)

    logger.info("Extracting ESC-50-master.zip...")
    extract_target = config.DATA_DIR / "temp_extract"
    if extract_target.exists():
        shutil.rmtree(extract_target)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_target)

    extracted_folder = extract_target / "ESC-50-master"
    if not extracted_folder.exists():
        subfolders = [f for f in extract_target.iterdir() if f.is_dir()]
        if subfolders:
            extracted_folder = subfolders[0]

    if config.ESC50_DIR.exists():
        shutil.rmtree(config.ESC50_DIR)

    shutil.move(str(extracted_folder), str(config.ESC50_DIR))
    if extract_target.exists():
        shutil.rmtree(extract_target)

    logger.info(f"ESC-50 successfully extracted to {config.ESC50_DIR}")
    return config.ESC50_DIR


def _extract_speech_excerpt(y: np.ndarray, sr: int, max_sec: float = 5.0) -> np.ndarray:
    """Resample waveform to config.SAMPLE_RATE, select highest-energy active window up to max_sec."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1, dtype=np.float32)
    if sr != config.SAMPLE_RATE and len(y) > 0:
        y = soxr.resample(y, sr, config.SAMPLE_RATE).astype(np.float32)

    target_len = int(max_sec * config.SAMPLE_RATE)
    if len(y) > target_len:
        cs = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
        best_start = int(np.argmax(cs[target_len:] - cs[:-target_len]))
        y = y[best_start : best_start + target_len]

    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1e-6:
        y = (y / peak * 0.92).astype(np.float32)
    return y


def download_and_prepare_human_talking(force_rebuild: bool = False) -> Path:
    """Download Mini-LibriSpeech (dev-clean-2) if needed and build 52 speaker-disjoint Human Talking clips."""
    config.SPEECH_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    if config.SPEECH_META_FILE.exists() and not force_rebuild:
        try:
            existing_df = pd.read_csv(config.SPEECH_META_FILE)
            if len(existing_df) >= 40 and all(
                (config.SPEECH_AUDIO_DIR / fn).exists() for fn in existing_df["filename"]
            ):
                logger.info(f"Human Talking dataset already ready at {config.SPEECH_AUDIO_DIR} ({len(existing_df)} clips)")
                return config.SPEECH_AUDIO_DIR
        except Exception:
            pass

    tar_path = config.DATA_DIR / "dev-clean-2.tar.gz"
    if not tar_path.exists():
        download_file(DEV_CLEAN_2_URL, tar_path)

    logger.info("Extracting speaker-balanced Human Talking clips from dev-clean-2.tar.gz...")
    speaker_to_fold = {
        spk: fold
        for fold, spks in SPEECH_FOLD_SPEAKERS.items()
        for spk in spks
    }
    speaker_members: Dict[str, List[tarfile.TarInfo]] = {}

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.name.endswith(".flac"):
                continue
            parts = member.name.split("/")
            if len(parts) < 4:
                continue
            spk = parts[2]
            if spk in speaker_to_fold:
                speaker_members.setdefault(spk, []).append(member)

        records = []
        for fold, speakers in sorted(SPEECH_FOLD_SPEAKERS.items()):
            for spk in speakers:
                members = sorted(speaker_members.get(spk, []), key=lambda m: m.name)
                if not members:
                    raise RuntimeError(f"Speaker {spk} not found inside {tar_path}")

                decoded = []
                for m in members[:24]:
                    raw_bytes = tf.extractfile(m).read()
                    y, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                    dur = len(y) / float(sr)
                    decoded.append((m.name, y, sr, dur))

                # Clip A: continuous ~5.0s speech utterance
                long_cands = [d for d in decoded if d[3] >= 4.4]
                pick_a = long_cands[0] if long_cands else max(decoded, key=lambda d: d[3])
                wave_a = _extract_speech_excerpt(pick_a[1], pick_a[2], max_sec=5.0)

                # Clip B: distinct shorter conversational phrase (2.2s - 3.9s)
                short_cands = [d for d in decoded if d[0] != pick_a[0] and 2.1 <= d[3] <= 4.0]
                if short_cands:
                    pick_b = short_cands[0]
                    wave_b = _extract_speech_excerpt(pick_b[1], pick_b[2], max_sec=4.0)
                else:
                    alt_cands = [d for d in decoded if d[0] != pick_a[0]] or [pick_a]
                    pick_b = alt_cands[-1]
                    wave_b = _extract_speech_excerpt(pick_b[1], pick_b[2], max_sec=2.8)

                for take, wave in [("A", wave_a), ("B", wave_b)]:
                    out_name = f"{fold}-speech-{spk}-{take}-50.flac"
                    out_path = config.SPEECH_AUDIO_DIR / out_name
                    sf.write(str(out_path), wave, config.SAMPLE_RATE, format="FLAC", subtype="PCM_16")
                    records.append({
                        "filename": out_name,
                        "fold": int(fold),
                        "target": 50,
                        "category": "human_talking",
                        "esc10": False,
                        "src_file": int(spk),
                        "take": take,
                    })

    speech_df = pd.DataFrame(records)
    speech_df.to_csv(config.SPEECH_META_FILE, index=False)
    logger.info(f"Prepared {len(speech_df)} Human Talking clips in {config.SPEECH_AUDIO_DIR}")
    return config.SPEECH_AUDIO_DIR


def validate_and_filter_dataset() -> pd.DataFrame:
    """Validate all 51 categories (50 ESC-50 + Human Talking) and build deterministic class mappings."""
    if not config.ESC50_META_FILE.exists():
        raise FileNotFoundError(f"Metadata file not found at {config.ESC50_META_FILE}")

    download_and_prepare_human_talking()

    df_esc = pd.read_csv(config.ESC50_META_FILE)
    logger.info(f"Loaded ESC-50 metadata with {len(df_esc)} total audio records across {df_esc['category'].nunique()} categories.")

    df_speech = pd.read_csv(config.SPEECH_META_FILE)
    df = pd.concat([df_esc, df_speech], ignore_index=True)

    available_cats = set(df["category"].unique())
    missing = [c for c in config.TARGET_CATEGORIES if c not in available_cats]
    if missing:
        raise ValueError(f"Required categories missing from combined dataset: {missing}")

    filtered_df = df[df["category"].isin(config.TARGET_CATEGORIES)].copy()
    filtered_df = filtered_df.sort_values(by=["fold", "category", "filename"]).reset_index(drop=True)

    missing_files = [
        row["filename"]
        for _, row in filtered_df.iterrows()
        if resolve_audio_path(row["filename"]) is None
    ]
    if missing_files:
        raise FileNotFoundError(f"Missing {len(missing_files)} audio files: {missing_files[:5]}")

    unique_classes = sorted(config.TARGET_CATEGORIES)
    class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}
    idx_to_class = {idx: cls for idx, cls in enumerate(unique_classes)}
    filtered_df["class_idx"] = filtered_df["category"].map(class_to_idx)

    filtered_df.to_csv(config.TARGET_CSV_PATH, index=False)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mapping_data = {
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(k): v for k, v in idx_to_class.items()},
        "classes": unique_classes,
        "core_16_classes": config.CORE_16_CATEGORIES,
        "category_groups": config.CATEGORY_GROUPS,
        "animal_classes": config.ANIMAL_CATEGORIES,
        "environmental_classes": config.ENVIRONMENTAL_CATEGORIES,
        "display_metadata": config.CATEGORY_METADATA,
    }
    with open(config.CLASS_MAPPING_PATH, "w", encoding="utf-8") as f:
        json.dump(mapping_data, f, indent=4)

    prep_config = {
        "sample_rate": config.SAMPLE_RATE,
        "duration_seconds": config.DURATION,
        "target_samples": config.TARGET_SAMPLES,
        "n_mels": config.N_MELS,
        "n_fft": config.N_FFT,
        "hop_length": config.HOP_LENGTH,
        "f_min": config.F_MIN,
        "f_max": config.F_MAX,
        "n_channels": config.N_CHANNELS,
        "channels": ["log_mel_db", "pcen", "delta_mel"],
        "time_steps": config.TIME_STEPS,
        "input_shape": list(config.INPUT_SHAPE),
    }
    with open(config.PREPROCESSING_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(prep_config, f, indent=4)

    train_count = len(filtered_df[filtered_df["fold"].isin(config.TRAIN_FOLDS)])
    val_count = len(filtered_df[filtered_df["fold"].isin(config.VAL_FOLDS)])
    test_count = len(filtered_df[filtered_df["fold"].isin(config.TEST_FOLDS)])

    summary = {
        "total_target_samples": len(filtered_df),
        "total_classes": len(unique_classes),
        "classes": unique_classes,
        "core_16_classes_count": len(config.CORE_16_CATEGORIES),
        "animal_classes_count": len(config.ANIMAL_CATEGORIES),
        "environmental_classes_count": len(config.ENVIRONMENTAL_CATEGORIES),
        "group_counts": {grp: len(cats) for grp, cats in config.CATEGORY_GROUPS.items()},
        "class_counts": filtered_df["category"].value_counts().to_dict(),
        "folds": {
            "train (folds 1,2,3)": train_count,
            "validation (fold 4)": val_count,
            "test (fold 5)": test_count,
        },
    }
    with open(config.DATASET_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    logger.info(f"Dataset validated: {len(filtered_df)} recordings across {len(unique_classes)} categories.")
    logger.info(f"Train samples: {train_count}, Val samples: {val_count}, Test samples: {test_count}")
    return filtered_df


if __name__ == "__main__":
    download_and_extract_esc50()
    download_and_prepare_human_talking()
    validate_and_filter_dataset()

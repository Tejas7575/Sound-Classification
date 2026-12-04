"""Dataset validation and metadata filtering for the 50-class ESC-50 setup."""

import json
import logging
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ESC50_ZIP_URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"
ESC50_RAW_AUDIO_BASE_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio"


def ensure_esc50_audio_file(filename: str, timeout: int = 20) -> Optional[Path]:
    """Return local path to an ESC-50 audio clip, downloading it on-demand if missing."""
    safe_name = Path(filename).name
    if not safe_name or safe_name != filename:
        return None

    dest_path = config.ESC50_AUDIO_DIR / safe_name
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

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


def validate_and_filter_dataset() -> pd.DataFrame:
    """Validate all 50 ESC-50 categories and build deterministic class mappings."""
    if not config.ESC50_META_FILE.exists():
        raise FileNotFoundError(f"Metadata file not found at {config.ESC50_META_FILE}")

    df = pd.read_csv(config.ESC50_META_FILE)
    logger.info(f"Loaded ESC-50 metadata with {len(df)} total audio records across {df['category'].nunique()} categories.")

    available_cats = set(df["category"].unique())
    missing = [c for c in config.TARGET_CATEGORIES if c not in available_cats]
    if missing:
        raise ValueError(f"Required categories missing from ESC-50: {missing}")

    filtered_df = df[df["category"].isin(config.TARGET_CATEGORIES)].copy()
    filtered_df = filtered_df.sort_values(by=["fold", "category", "filename"]).reset_index(drop=True)

    missing_files = [
        row["filename"]
        for _, row in filtered_df.iterrows()
        if not (config.ESC50_AUDIO_DIR / row["filename"]).exists()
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
    validate_and_filter_dataset()

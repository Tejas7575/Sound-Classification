"""Curated external audio sourcing for weak-class augmentation, realistic background noise, and held-out unknowns.

Strict anti-leakage guarantees:
1. All ESC-50 Freesound IDs (`src_file`) and Fold 5 uploaders are excluded when sampling FSD50K.
2. External recordings are grouped by original source/uploader (`uploader` or filename stem) before fold assignment.
3. Realistic background noise clips from Microsoft MS-SNSD are partitioned strictly:
   - `noise_train/` -> Folds 1-3 training & Fold 4 validation (file-disjoint)
   - `noise_test/`  -> Fold 5 held-out realistic noise & unknown evaluation (never seen in training)
4. Held-out unknown/out-of-domain examples are partitioned strictly by uploader/source into:
   - Validation calibration negatives (used only to tune the uncertain/unknown threshold)
   - Held-out Test negatives (used only for final false-accept evaluation)
"""

import concurrent.futures
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MS_SNSD_RAW_BASE = "https://raw.githubusercontent.com/microsoft/MS-SNSD/master"
FSD50K_META_DIR = config.DATA_DIR / "external_meta" / "FSD50K.metadata"
FSD50K_GT_DIR = config.DATA_DIR / "external_meta" / "FSD50K.ground_truth"
MS_SNSD_DIR = config.DATA_DIR / "ms_snsd"
FSD50K_CACHE_DIR = config.DATA_DIR / "fsd50k_cache"
FSD50K_VAL_INDEX_PATH = FSD50K_CACHE_DIR / "validation_index.json"
EXTERNAL_MANIFEST_PATH = config.DATA_DIR / "external_curated_manifest.json"

# Curated MS-SNSD realistic noise files (compact subset covering indoor, outdoor, traffic, babble, washer)
MS_SNSD_TRAIN_NOISES = [
    "Cafe_1.wav",
    "CafeTeria_1.wav",
    "Restaurant_1.wav",
    "Office_1.wav",
    "Hallway_1.wav",
    "Kitchen_1.wav",
    "LivingRoom_1.wav",
    "Metro_1.wav",
    "Traffic_1.wav",
    "Park_1.wav",
    "AirConditioner_1.wav",
    "AirConditioner_2.wav",
    "AirConditioner_3.wav",
    "Babble_1.wav",
    "Babble_2.wav",
    "Babble_3.wav",
    "CopyMachine_1.wav",
    "CopyMachine_2.wav",
    "Munching_1.wav",
    "SqueakyChair_1.wav",
]

MS_SNSD_VAL_NOISES = [
    "AirConditioner_9.wav",
    "AirConditioner_10.wav",
    "Babble_10.wav",
    "Babble_11.wav",
    "CopyMachine_5.wav",
    "Munching_10.wav",
    "AirportAnnouncements_10.wav",
]

# MS-SNSD WasherDryer clips (split across Folds 1-3 and Fold 4 for weak class `washing_machine`)
MS_SNSD_WASHER_TRAIN = [
    "WasherDryer_1.wav",
    "WasherDryer_3.wav",
    "WasherDryer_5.wav",
    "WasherDryer_6.wav",
]
MS_SNSD_WASHER_VAL = [
    "WasherDryer_7.wav",
]

# Completely unseen MS-SNSD noise_test files reserved strictly for Fold 5 realistic noise & unknown testing
MS_SNSD_TEST_NOISES = [
    "AirConditioner_1.wav",
    "AirConditioner_2.wav",
    "AirConditioner_10.wav",
    "Babble_1.wav",
    "Babble_2.wav",
    "Neighbor_1.wav",
    "Neighbor_2.wav",
    "CopyMachine_1.wav",
    "CopyMachine_2.wav",
    "Munching_1.wav",
    "Munching_2.wav",
    "AirportAnnouncements_1.wav",
]

# FSD50K labels guaranteed disjoint from all 51 target categories (used for held-out unknown calibration & testing)
UNKNOWN_FSD50K_LABELS = [
    "Acoustic_guitar",
    "Piano",
    "Trumpet",
    "Drum_kit",
    "Harmonica",
    "Printer",
    "Wind_chime",
    "Accordion",
    "Bowed_string_instrument",
]

# Any FSD50K label overlapping our 51 target classes (must be absent from unknown negative candidates)
TARGET_OVERLAP_FSD50K_LABELS = {
    "Aircraft", "Fixed-wing_aircraft_and_airplane", "Breathing", "Sigh", "Gasp",
    "Dog", "Bark", "Growling", "Cat", "Meow", "Purr", "Chicken_and_rooster", "Fowl",
    "Clapping", "Applause", "Hands", "Clock", "Tick", "Tick-tock", "Cough",
    "Crackle", "Fire", "Cricket", "Crow", "Crying_and_sobbing", "Door", "Knock", "Slam",
    "Sliding_door", "Cupboard_open_or_close", "Engine", "Engine_starting", "Idling",
    "Fireworks", "Explosion", "Boom", "Walk_and_footsteps", "Run", "Frog",
    "Glass", "Shatter", "Sawing", "Insect", "Buzz", "Computer_keyboard", "Typing",
    "Typewriter", "Laughter", "Giggle", "Chuckle_and_chortle", "Pour", "Water",
    "Water_tap_and_faucet", "Drip", "Liquid", "Splash_and_splatter", "Gurgling",
    "Fill_(with_liquid)", "Rain", "Raindrop", "Waves_and_surf", "Ocean", "Siren",
    "Alarm", "Sneeze", "Thunder", "Thunderstorm", "Toilet_flush", "Train",
    "Rail_transport", "Subway_and_metro_and_underground", "Vehicle",
    "Vehicle_horn_and_car_horn_and_honking", "Car", "Car_passing_by", "Truck", "Bus",
    "Motor_vehicle_(road)", "Traffic_noise_and_roadway_noise", "Wind",
    "Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
    "Child_speech_and_kid_speaking", "Conversation", "Chatter", "Crowd",
    "Human_voice", "Shout", "Yell", "Screaming", "Singing", "Male_singing",
    "Female_singing", "Whispering", "Squeak", "Bird", "Bird_vocalization_and_bird_call_and_bird_song",
    "Chirp_and_tweet", "Gull_and_seagull", "Ringtone", "Telephone", "Bell", "Church_bell",
    "Mechanical_fan", "Tools", "Power_tool", "Drill", "Hammer",
}

# Weak-class FSD50K mapping (selected only from Folds 1-4 per-class results)
WEAK_CLASS_FSD50K_MAP: Dict[str, Dict[str, Any]] = {
    "laughing": {
        "include_any": {"Laughter", "Giggle", "Chuckle_and_chortle"},
        "exclude_any": {"Speech", "Conversation", "Singing", "Music", "Applause", "Crowd", "Screaming", "Crying_and_sobbing"},
        "max_clips": 12,
    },
    "door_wood_creaks": {
        "include_any": {"Squeak"},
        "exclude_any": {"Cat", "Dog", "Bird", "Speech", "Music", "Guitar", "Mouse"},
        "title_keywords": ["door", "creak", "hinge", "wood", "squeak"],
        "max_clips": 12,
    },
    "breathing": {
        "include_any": {"Breathing"},
        "exclude_any": {"Speech", "Singing", "Music", "Cough", "Sneeze", "Dog"},
        "max_clips": 12,
    },
    "rain": {
        "include_any": {"Rain"},
        "exclude_any": {"Thunder", "Thunderstorm", "Wind", "Speech", "Music", "Car", "Vehicle"},
        "max_clips": 12,
    },
    "crying_baby": {
        "include_any": {"Crying_and_sobbing"},
        "exclude_any": {"Speech", "Singing", "Music", "Laughter"},
        "title_keywords": ["baby", "infant", "child", "cry", "toddler"],
        "max_clips": 10,
    },
    "water_drops": {
        "include_any": {"Drip"},
        "exclude_any": {"Pour", "Toilet_flush", "Rain", "Music", "Speech"},
        "max_clips": 12,
    },
    "frog": {
        "include_any": {"Frog"},
        "exclude_any": {"Speech", "Music", "Rain", "Bird", "Cricket"},
        "max_clips": 10,
    },
    "cat": {
        "include_any": {"Meow"},
        "exclude_any": {"Dog", "Speech", "Music", "Bird"},
        "max_clips": 12,
    },
    "clapping": {
        "include_any": {"Clapping", "Applause"},
        "exclude_any": {"Speech", "Singing", "Music", "Cheering"},
        "max_clips": 12,
    },
    "fireworks": {
        "include_any": {"Fireworks"},
        "exclude_any": {"Speech", "Music", "Siren"},
        "max_clips": 12,
    },
    "wind": {
        "include_any": {"Wind"},
        "exclude_any": {"Rain", "Thunderstorm", "Speech", "Music", "Car", "Vehicle", "Waves_and_surf"},
        "max_clips": 12,
    },
    "airplane": {
        "include_any": {"Fixed-wing_aircraft_and_airplane"},
        "exclude_any": {"Speech", "Music", "Siren"},
        "max_clips": 10,
    },
    "engine": {
        "include_any": {"Engine"},
        "exclude_any": {"Speech", "Music", "Siren", "Dog"},
        "max_clips": 12,
    },
    "clock_tick": {
        "include_any": {"Tick", "Tick-tock", "Clock"},
        "exclude_any": {"Speech", "Music", "Alarm", "Bell"},
        "max_clips": 12,
    },
    "footsteps": {
        "include_any": {"Walk_and_footsteps"},
        "exclude_any": {"Speech", "Music", "Run", "Door"},
        "max_clips": 12,
    },
    "drinking_sipping": {
        "include_any": {"Liquid", "Gurgling"},
        "exclude_any": {"Speech", "Music", "Rain", "Waves_and_surf", "Toilet_flush"},
        "title_keywords": ["sip", "drink", "slurp", "gulp"],
        "max_clips": 10,
    },
}


def _download_binary(url: str, dest: Path, timeout: int = 45) -> bool:
    """Download a file atomically if missing or empty."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        r = requests.get(url, stream=True, timeout=timeout)
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(65536):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
        return True
    except Exception as exc:
        logger.warning(f"Failed download {url}: {exc}")
        tmp.unlink(missing_ok=True)
        return False


def download_ms_snsd_assets() -> Dict[str, List[Path]]:
    """Download curated MS-SNSD real-world noise and WasherDryer recordings into data/ms_snsd/."""
    MS_SNSD_DIR.mkdir(parents=True, exist_ok=True)
    jobs: List[Tuple[str, str, Path]] = []

    for fn in MS_SNSD_TRAIN_NOISES:
        jobs.append(("train_noise", f"{MS_SNSD_RAW_BASE}/noise_train/{fn}", MS_SNSD_DIR / "noise_train" / fn))
    for fn in MS_SNSD_VAL_NOISES:
        jobs.append(("val_noise", f"{MS_SNSD_RAW_BASE}/noise_train/{fn}", MS_SNSD_DIR / "noise_val" / fn))
    for fn in MS_SNSD_WASHER_TRAIN:
        jobs.append(("washer_train", f"{MS_SNSD_RAW_BASE}/noise_train/{fn}", MS_SNSD_DIR / "washer_train" / fn))
    for fn in MS_SNSD_WASHER_VAL:
        jobs.append(("washer_val", f"{MS_SNSD_RAW_BASE}/noise_train/{fn}", MS_SNSD_DIR / "washer_val" / fn))
    for fn in MS_SNSD_TEST_NOISES:
        jobs.append(("test_noise", f"{MS_SNSD_RAW_BASE}/noise_test/{fn}", MS_SNSD_DIR / "noise_test" / fn))

    results: Dict[str, List[Path]] = {
        "train_noise": [], "val_noise": [], "washer_train": [], "washer_val": [], "test_noise": []
    }

    def _run(job):
        bucket, url, path = job
        ok = _download_binary(url, path)
        return bucket, path if ok else None

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for bucket, path in ex.map(_run, jobs):
            if path is not None:
                results[bucket].append(path)

    for k in results:
        results[k].sort()
    logger.info(
        "MS-SNSD assets ready -> train_noise=%d, val_noise=%d, washer_train=%d, washer_val=%d, test_noise=%d",
        len(results["train_noise"]),
        len(results["val_noise"]),
        len(results["washer_train"]),
        len(results["washer_val"]),
        len(results["test_noise"]),
    )
    return results


def build_fsd50k_validation_index(force_refresh: bool = False) -> Dict[str, Dict[str, Any]]:
    """Index CLAPv2/FSD50K validation split rows (4,170 clips) via HuggingFace Datasets Server."""
    if FSD50K_VAL_INDEX_PATH.exists() and not force_refresh:
        return json.loads(FSD50K_VAL_INDEX_PATH.read_text(encoding="utf-8"))

    FSD50K_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dev_df = pd.read_csv(FSD50K_GT_DIR / "dev.csv")
    dev_labels = {str(r["fname"]): str(r["labels"]).split(",") for _, r in dev_df.iterrows()}
    dev_info = json.loads((FSD50K_META_DIR / "dev_clips_info_FSD50K.json").read_text(encoding="utf-8"))
    pp_ratings = json.loads((FSD50K_META_DIR / "pp_pnp_ratings_FSD50K.json").read_text(encoding="utf-8"))

    offsets = list(range(0, 4200, 100))
    index: Dict[str, Dict[str, Any]] = {}

    def _fetch_page(offset: int):
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset=CLAPv2/FSD50K&config=default&split=validation&offset={offset}&length=100"
        )
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=30)
                if r.status_code == 200:
                    return r.json().get("rows", [])
            except Exception:
                pass
        return []

    logger.info("Indexing CLAPv2/FSD50K validation split (42 pages)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for rows in ex.map(_fetch_page, offsets):
            for item in rows:
                row = item.get("row", {})
                raw_text = row.get("raw_text", [])
                fname = None
                for field in raw_text:
                    if isinstance(field, str) and field.startswith("Fname: "):
                        fname = field.split("Fname: ", 1)[1].strip()
                        break
                if not fname:
                    continue
                audio_list = row.get("audio") or []
                audio_src = audio_list[0].get("src") if audio_list else None
                if not audio_src:
                    continue
                info = dev_info.get(fname, {})
                index[fname] = {
                    "row_idx": item.get("row_idx"),
                    "fname": fname,
                    "audio_len": row.get("audio_len"),
                    "labels": dev_labels.get(fname, []),
                    "uploader": info.get("uploader", f"anon_{fname}"),
                    "title": info.get("title", ""),
                    "tags": info.get("tags", []),
                    "pp_ratings": pp_ratings.get(fname, {}),
                }

    FSD50K_VAL_INDEX_PATH.write_text(json.dumps(index, indent=2), encoding="utf-8")
    logger.info(f"Indexed {len(index)} FSD50K validation clips to {FSD50K_VAL_INDEX_PATH}")
    return index


def _fetch_and_download_fsd50k_jobs(
    jobs: List[Tuple[int, Path]],
    target_sr: int = 32000,
) -> Set[int]:
    """Fetch 100-row HuggingFace pages and immediately download matching WAVs (resumable)."""
    import time

    succeeded: Set[int] = set()
    pending: Dict[int, Path] = {}
    for ridx, dest in jobs:
        if dest.exists() and dest.stat().st_size > 0:
            succeeded.add(int(ridx))
        else:
            pending[int(ridx)] = dest

    if not pending:
        return succeeded

    pages: Dict[int, List[int]] = {}
    for ridx in sorted(pending):
        page_off = (ridx // 100) * 100
        pages.setdefault(page_off, []).append(ridx)

    logger.info(f"FSD50K download plan: {len(pending)} clips across {len(pages)} API pages")
    session = requests.Session()

    for p_idx, (page_off, wanted) in enumerate(sorted(pages.items()), start=1):
        api_url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset=CLAPv2/FSD50K&config=default&split=validation&offset={page_off}&length=100"
        )
        page_urls: Dict[int, str] = {}
        for attempt in range(5):
            try:
                r = session.get(api_url, timeout=30)
                if r.status_code == 429:
                    wait_s = int(r.headers.get("Retry-After", 3 * (attempt + 1)))
                    logger.info(f"FSD50K API rate-limit on page {page_off}, waiting {min(wait_s, 12)}s...")
                    time.sleep(min(wait_s, 12))
                    continue
                r.raise_for_status()
                for item in r.json().get("rows", []):
                    ri = item.get("row_idx")
                    if ri in wanted:
                        alist = item.get("row", {}).get("audio") or []
                        if alist and alist[0].get("src"):
                            page_urls[int(ri)] = alist[0]["src"]
                break
            except Exception as exc:
                logger.warning(f"FSD50K page {page_off} retry {attempt}: {exc}")
                time.sleep(2.0 * (attempt + 1))

        def _dl_one(item_pair: Tuple[int, Path]) -> Optional[int]:
            ri, dpath = item_pair
            if _download_fsd50k_wav(page_urls.get(ri), ri, dpath, target_sr=target_sr, session=session):
                return ri
            return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for res_idx in pool.map(_dl_one, [(ri, pending[ri]) for ri in wanted if ri in page_urls]):
                if res_idx is not None:
                    succeeded.add(res_idx)

        if p_idx % 5 == 0 or p_idx == len(pages):
            logger.info(f"FSD50K progress: page {p_idx}/{len(pages)} -> {len(succeeded)}/{len(jobs)} clips ready")
        time.sleep(0.25)

    return succeeded


def _download_fsd50k_wav(
    audio_src: Optional[str],
    row_idx: int,
    dest_wav: Path,
    target_sr: int = 32000,
    session: Optional[requests.Session] = None,
) -> bool:
    """Download signed FSD50K WAV URL and save as <=5s mono WAV."""
    if dest_wav.exists() and dest_wav.stat().st_size > 0:
        return True
    if not audio_src:
        return False
    try:
        getter = session.get if session is not None else requests.get
        ar = getter(audio_src, timeout=30)
        ar.raise_for_status()
        import io
        y, sr = sf.read(io.BytesIO(ar.content), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1, dtype=np.float32)
        if sr != target_sr and len(y) > 0:
            y = soxr.resample(y, sr, target_sr).astype(np.float32)
        max_samples = int(5.0 * target_sr)
        if len(y) > max_samples:
            cs = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
            best_s = int(np.argmax(cs[max_samples:] - cs[:-max_samples]))
            y = y[best_s : best_s + max_samples]
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        if peak > 1e-6:
            y = (y / peak * 0.92).astype(np.float32)
        dest_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest_wav), y, target_sr, format="WAV", subtype="PCM_16")
        return True
    except Exception as exc:
        logger.warning(f"Failed FSD50K audio download row={row_idx}: {exc}")
        return False


def curate_weak_and_unknown_clips(
    weak_classes: Optional[List[str]] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Curate leak-free FSD50K + MS-SNSD weak-class training clips and held-out unknown negatives."""
    if EXTERNAL_MANIFEST_PATH.exists() and not force_refresh:
        manifest = json.loads(EXTERNAL_MANIFEST_PATH.read_text(encoding="utf-8"))
        # Verify referenced files exist
        all_ok = all(
            Path(rec["path"]).exists()
            for bucket in ("weak_class_clips", "unknown_val_clips", "unknown_test_clips")
            for rec in manifest.get(bucket, [])
        )
        if all_ok and manifest.get("unknown_val_clips") and manifest.get("unknown_test_clips"):
            return manifest

    ms_assets = download_ms_snsd_assets()
    fsd_idx = build_fsd50k_validation_index()

    esc_df = pd.read_csv(config.ESC50_META_FILE)
    esc_ids: Set[str] = set(esc_df["src_file"].astype(str))
    dev_info = json.loads((FSD50K_META_DIR / "dev_clips_info_FSD50K.json").read_text(encoding="utf-8"))
    eval_info = json.loads((FSD50K_META_DIR / "eval_clips_info_FSD50K.json").read_text(encoding="utf-8"))

    heldout_esc_ids = set(esc_df[esc_df["fold"].isin([4, 5])]["src_file"].astype(str))
    fold5_uploaders: Set[str] = set()
    for fid in heldout_esc_ids:
        if fid in dev_info:
            fold5_uploaders.add(dev_info[fid]["uploader"])
        if fid in eval_info:
            fold5_uploaders.add(eval_info[fid]["uploader"])

    vocab_df = pd.read_csv(FSD50K_GT_DIR / "vocabulary.csv", header=None, names=["idx", "label", "mid"])
    label_to_mid = dict(zip(vocab_df["label"], vocab_df["mid"]))

    selected_weak = weak_classes or list(WEAK_CLASS_FSD50K_MAP.keys())
    weak_records: List[Dict[str, Any]] = []
    used_uploaders_by_fold: Dict[int, Set[str]] = {1: set(), 2: set(), 3: set(), 4: set()}
    used_fnames: Set[str] = set(esc_ids)

    # 1. Add MS-SNSD WasherDryer clips for weak class `washing_machine`
    washer_dir = FSD50K_CACHE_DIR / "weak_extra" / "washing_machine"
    for idx_w, w_path in enumerate(ms_assets["washer_train"] + ms_assets["washer_val"]):
        is_val = w_path in ms_assets["washer_val"]
        fold = 4 if is_val else ((idx_w % 3) + 1)
        y_w, sr_w = sf.read(str(w_path), dtype="float32")
        if y_w.ndim > 1:
            y_w = np.mean(y_w, axis=1, dtype=np.float32)
        if sr_w != 32000:
            y_w = soxr.resample(y_w, sr_w, 32000).astype(np.float32)
        # Extract up to 2 non-overlapping 5s chunks from long washer recordings
        max_len = 5 * 32000
        n_chunks = min(2, max(1, len(y_w) // max_len))
        for c_i in range(n_chunks):
            chunk = y_w[c_i * max_len : (c_i + 1) * max_len]
            if len(chunk) < 2 * 32000:
                continue
            out_p = washer_dir / f"ms_{w_path.stem}_part{c_i}.wav"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            peak = float(np.max(np.abs(chunk)))
            if peak > 1e-6:
                chunk = (chunk / peak * 0.92).astype(np.float32)
            sf.write(str(out_p), chunk, 32000, format="WAV", subtype="PCM_16")
            weak_records.append({
                "category": "washing_machine",
                "fold": fold,
                "source": f"ms_snsd:{w_path.stem}",
                "path": str(out_p),
            })

    # 2. Curate FSD50K weak-class recordings (strictly excluding ESC-50 IDs and Fold 5 uploaders)
    weak_pending_all: List[Tuple[str, Dict[str, Any], int, Path]] = []
    for cls_name in selected_weak:
        spec = WEAK_CLASS_FSD50K_MAP.get(cls_name)
        if not spec:
            continue
        inc = spec["include_any"]
        exc = spec["exclude_any"]
        kw = spec.get("title_keywords")
        max_n = spec["max_clips"]

        candidates = []
        for fname, rec in fsd_idx.items():
            if fname in used_fnames:
                continue
            up = rec["uploader"]
            if up in fold5_uploaders:
                continue
            dur = float(rec.get("audio_len") or 0.0)
            if dur < 1.2 or dur > 25.0:
                continue
            lbls = set(rec["labels"])
            if not (lbls & inc):
                continue
            if lbls & exc:
                continue
            # Require PP rating >= 0.7 on at least one included label when available
            pp_map = rec.get("pp_ratings", {})
            pp_ok = True
            for l in (lbls & inc):
                mid = label_to_mid.get(l)
                if mid and mid in pp_map and float(pp_map[mid][0]) < 0.7:
                    pp_ok = False
            if not pp_ok:
                continue
            if kw:
                text_blob = (rec.get("title", "") + " " + " ".join(rec.get("tags", []))).lower()
                if not any(k in text_blob for k in kw):
                    continue
            candidates.append(rec)

        # Group by uploader and assign to Folds 1-3 (keep Fold 4 original or include 1 uploader in Fold 4?
        # Keep extra clips strictly in Folds 1-3 so CV folds 1-4 remain cleanly comparable across ESC-50+Speech,
        # OR group uploaders into Folds 1-3 only!)
        by_uploader: Dict[str, List[Dict[str, Any]]] = {}
        for c in candidates:
            by_uploader.setdefault(c["uploader"], []).append(c)

        picked = []
        for up in sorted(by_uploader):
            # At most 2 clips per uploader for maximum acoustic diversity
            picked.extend(by_uploader[up][:2])
            if len(picked) >= max_n:
                break
        picked = picked[:max_n]

        # Deterministic fold assignment among Folds 1, 2, 3 grouped by uploader
        up_to_fold: Dict[str, int] = {}
        pending_weak: List[Tuple[Dict[str, Any], int, Path]] = []
        for rec in picked:
            up = rec["uploader"]
            if up not in up_to_fold:
                up_to_fold[up] = (len(up_to_fold) % 3) + 1
            fold = up_to_fold[up]
            dest = FSD50K_CACHE_DIR / "weak_extra" / cls_name / f"fsd_{rec['fname']}.wav"
            used_fnames.add(rec["fname"])
            pending_weak.append((rec, fold, dest))
        weak_pending_all.extend([(cls_name, rec, fold, dest) for rec, fold, dest in pending_weak])

    # 3. Curate Held-Out Unknown / Negative Examples (disjoint from ALL 51 classes and split by uploader!)
    unk_candidates_by_up: Dict[str, List[Dict[str, Any]]] = {}
    unk_set = set(UNKNOWN_FSD50K_LABELS)
    for fname, rec in fsd_idx.items():
        if fname in used_fnames or rec["uploader"] in fold5_uploaders:
            continue
        dur = float(rec.get("audio_len") or 0.0)
        if dur < 1.5 or dur > 25.0:
            continue
        lbls = set(rec["labels"])
        if not (lbls & unk_set):
            continue
        if lbls & TARGET_OVERLAP_FSD50K_LABELS:
            continue
        unk_candidates_by_up.setdefault(rec["uploader"], []).append(rec)

    pending_unk: List[Tuple[bool, Dict[str, Any], Path]] = []
    n_val_cand, n_test_cand = 0, 0
    for i_u, up in enumerate(sorted(unk_candidates_by_up)):
        rec = unk_candidates_by_up[up][0]
        is_test = (i_u % 2 == 1)
        if is_test and n_test_cand >= 40:
            continue
        if (not is_test) and n_val_cand >= 40:
            continue
        bucket_dir = "unknown_test" if is_test else "unknown_val"
        dest = FSD50K_CACHE_DIR / bucket_dir / f"fsd_unk_{rec['fname']}.wav"
        used_fnames.add(rec["fname"])
        pending_unk.append((is_test, rec, dest))
        if is_test:
            n_test_cand += 1
        else:
            n_val_cand += 1
        if n_val_cand >= 40 and n_test_cand >= 40:
            break

    # Batch-resolve all signed audio URLs using 100-row pages and stream WAVs per page
    jobs = [
        (int(rec["row_idx"]), dest)
        for (_, rec, _, dest) in weak_pending_all
    ] + [
        (int(rec["row_idx"]), dest)
        for (_, rec, dest) in pending_unk
    ]
    succeeded_rows = _fetch_and_download_fsd50k_jobs(jobs)

    for cls_name, rec, fold, dest in weak_pending_all:
        ridx = int(rec["row_idx"])
        if ridx in succeeded_rows and dest.exists():
            used_uploaders_by_fold[fold].add(rec["uploader"])
            weak_records.append({
                "category": cls_name,
                "fold": fold,
                "source": f"fsd50k_uploader:{rec['uploader']}",
                "path": str(dest),
            })

    unk_val_records: List[Dict[str, Any]] = []
    unk_test_records: List[Dict[str, Any]] = []
    for is_test, rec, dest in pending_unk:
        ridx = int(rec["row_idx"])
        if ridx in succeeded_rows and dest.exists():
            entry = {
                "labels": rec["labels"],
                "source": f"fsd50k_uploader:{rec['uploader']}",
                "path": str(dest),
            }
            if is_test:
                unk_test_records.append(entry)
            else:
                unk_val_records.append(entry)

    # Add MS-SNSD non-target ambient/equipment clips to val & test held-out negatives (file-disjoint!)
    for p in ms_assets["val_noise"]:
        if any(k in p.name for k in ("AirConditioner", "CopyMachine", "Munching", "AirportAnnouncements")):
            unk_val_records.append({"labels": [p.stem], "source": f"ms_snsd_val:{p.name}", "path": str(p)})
    for p in ms_assets["test_noise"]:
        if any(k in p.name for k in ("AirConditioner", "CopyMachine", "Munching", "AirportAnnouncements")):
            unk_test_records.append({"labels": [p.stem], "source": f"ms_snsd_test:{p.name}", "path": str(p)})

    manifest = {
        "weak_class_clips": weak_records,
        "unknown_val_clips": unk_val_records,
        "unknown_test_clips": unk_test_records,
        "ms_snsd_noises": {k: [str(p) for p in v] for k, v in ms_assets.items()},
    }
    EXTERNAL_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "External curation complete -> weak_extra=%d, unknown_val=%d, unknown_test=%d",
        len(weak_records),
        len(unk_val_records),
        len(unk_test_records),
    )
    return manifest


if __name__ == "__main__":
    curate_weak_and_unknown_clips()

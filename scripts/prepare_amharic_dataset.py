"""Prepare Amharic TTS dataset manifests (train/val/test) for VITS."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
try:
    import soundfile as sf
except ImportError:  # pragma: no cover - fallback when soundfile is unavailable
    sf = None
from scipy.io import wavfile
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from languages import get_language
from scripts.validate_amharic_dataset import inspect_wav, resolve_wav_path

_AUG_SUFFIX_RE = re.compile(r"_(fast|slow)$")


def base_utterance_id(wav_id: str) -> str:
    return _AUG_SUFFIX_RE.sub("", wav_id)


def ensure_target_wav(
    src_path: Path,
    resampled_dir: Path,
    speaker: str,
    wav_id: str,
    target_sr: int,
) -> Path:
    info = inspect_wav(src_path)
    if (
        info["sample_rate"] == target_sr
        and info["channels"] == 1
        and info["bit_depth"] == 16
    ):
        return src_path

    out_path = resampled_dir / speaker / f"{wav_id}.wav"
    if out_path.is_file():
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if sf is not None:
        audio, sr = sf.read(str(src_path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
    else:
        sr, data = wavfile.read(str(src_path))
        if data.dtype == np.uint8:
            arr = (data.astype(np.float32) - 128.0) / 128.0
        elif np.issubdtype(data.dtype, np.integer):
            arr = data.astype(np.float32) / float(np.iinfo(data.dtype).max + 1)
        else:
            arr = data.astype(np.float32)
        mono = arr.mean(axis=1) if arr.ndim > 1 else arr
    if sr != target_sr:
        g = int(np.gcd(sr, target_sr))
        mono = resample_poly(mono, target_sr // g, sr // g).astype(np.float32)
    mono = np.clip(mono, -1.0, 1.0)
    if sf is not None:
        sf.write(str(out_path), mono, target_sr, subtype="PCM_16")
    else:
        pcm16 = (mono * 32767.0).astype(np.int16)
        wavfile.write(str(out_path), target_sr, pcm16)
    return out_path


def prepare_dataset(
    csv_path: Path,
    wav_dir: Path,
    output_dir: Path,
    target_sr: int = 16000,
    min_duration: float = 0.3,
    max_duration: float = 15.0,
    val_ratio: float = 0.02,
    test_ratio: float = 0.02,
    seed: int = 1234,
    include_augmented: bool = True,
    max_records: int | None = None,
    update_config: Path | None = None,
) -> dict[str, Any]:
    lang = get_language("am")
    output_dir.mkdir(parents=True, exist_ok=True)
    resampled_dir = output_dir / "wavs_16k"

    valid_items: list[dict[str, Any]] = []
    skipped = {"missing": 0, "corrupted": 0, "duration": 0, "empty_text": 0, "augmented_excluded": 0, "unknown_chars": 0}

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if max_records is not None and len(valid_items) >= max_records:
                break
            speaker = (row.get("speaker") or "").strip() or "unknown"
            wav_id = (row.get("wav_id") or "").strip()
            if not include_augmented and _AUG_SUFFIX_RE.search(wav_id):
                skipped["augmented_excluded"] += 1
                continue

            cleaned = lang.clean(row.get("transcription") or "")
            if not cleaned:
                skipped["empty_text"] += 1
                continue
            if lang.detect_unknown_chars(cleaned):
                skipped["unknown_chars"] += 1
                continue

            wav_path = resolve_wav_path(wav_dir, speaker, wav_id)
            if wav_path is None:
                skipped["missing"] += 1
                continue

            try:
                info = inspect_wav(wav_path)
            except Exception:
                skipped["corrupted"] += 1
                continue

            if info["n_frames"] == 0 or info["duration"] < min_duration or info["duration"] > max_duration:
                skipped["duration"] += 1
                continue

            final_wav = ensure_target_wav(wav_path, resampled_dir, speaker, wav_id, target_sr)
            valid_items.append({
                "speaker": speaker,
                "wav_id": wav_id,
                "group_key": (speaker, base_utterance_id(wav_id)),
                "wav_path": str(final_wav.resolve()),
                "text": cleaned,
                "duration": info["duration"],
            })

    # Reproducible group-level split to prevent _fast/_slow leakage across splits
    groups = sorted({item["group_key"] for item in valid_items})
    rng = random.Random(seed)
    rng.shuffle(groups)

    n_groups = len(groups)
    n_test = max(1, int(round(n_groups * test_ratio))) if n_groups >= 10 else 0
    n_val = max(1, int(round(n_groups * val_ratio))) if n_groups >= 5 else 0
    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test : n_test + n_val])

    speakers = sorted({item["speaker"] for item in valid_items})
    speaker_to_id = {spk: idx for idx, spk in enumerate(speakers)}

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for item in valid_items:
        sid = speaker_to_id[item["speaker"]]
        line = f"{item['wav_path']}|{sid}|{item['text']}\n"
        gk = item["group_key"]
        if gk in test_groups:
            splits["test"].append(line)
        elif gk in val_groups:
            splits["val"].append(line)
        else:
            splits["train"].append(line)

    for split_name, lines in splits.items():
        (output_dir / f"{split_name}_filelist.txt").write_text("".join(lines), encoding="utf-8")

    (output_dir / "speaker_map.json").write_text(
        json.dumps(speaker_to_id, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    stats = {
        "csv_path": str(csv_path),
        "output_dir": str(output_dir),
        "target_sr": target_sr,
        "total_valid": len(valid_items),
        "n_speakers": len(speakers),
        "train_count": len(splits["train"]),
        "val_count": len(splits["val"]),
        "test_count": len(splits["test"]),
        "total_hours": round(sum(x["duration"] for x in valid_items) / 3600.0, 3),
        "skipped": skipped,
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    if update_config is not None and update_config.is_file():
        cfg = json.loads(update_config.read_text(encoding="utf-8"))
        cfg["data"]["training_files"] = str((output_dir / "train_filelist.txt").resolve())
        cfg["data"]["validation_files"] = str((output_dir / "val_filelist.txt").resolve())
        cfg["data"]["n_speakers"] = len(speakers)
        cfg["data"]["sampling_rate"] = target_sr
        update_config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Amharic VITS filelists.")
    parser.add_argument("--csv", type=Path, default=Path("amharic_dataset/CAC_DA_TTS_am_augmented.csv"))
    parser.add_argument("--wav-dir", type=Path, default=Path("amharic_dataset/wav"))
    parser.add_argument("--output-dir", type=Path, default=Path("prepared_amharic"))
    parser.add_argument("--target-sr", type=int, default=16000)
    parser.add_argument("--min-duration", type=float, default=0.3)
    parser.add_argument("--max-duration", type=float, default=15.0)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--test-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-augmented", action="store_true")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--update-config", type=Path, default=None)
    args = parser.parse_args()

    stats = prepare_dataset(
        csv_path=args.csv,
        wav_dir=args.wav_dir,
        output_dir=args.output_dir,
        target_sr=args.target_sr,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        include_augmented=not args.no_augmented,
        max_records=args.max_records,
        update_config=args.update_config,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

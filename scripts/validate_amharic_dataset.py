"""Validate and analyze an Amharic TTS dataset (metadata CSV + WAV files)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import unicodedata
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ETHIOPIC_RANGES = (
    (0x1200, 0x137F),  # Ethiopic
    (0x1380, 0x139F),  # Ethiopic Supplement
    (0x2D80, 0x2DDF),  # Ethiopic Extended
    (0xAB00, 0xAB2F),  # Ethiopic Extended-A
)


def is_ethiopic_char(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ETHIOPIC_RANGES)


def resolve_wav_path(wav_dir: Path, speaker: str, wav_id: str) -> Path | None:
    candidates = [
        wav_dir / speaker / f"{wav_id}.wav",
        wav_dir / f"{wav_id}.wav",
        wav_dir / speaker / wav_id,
        wav_dir / wav_id,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def inspect_wav(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    duration = n_frames / float(framerate) if framerate > 0 else 0.0
    dtype_map = {1: np.int8, 2: np.int16, 4: np.int32}
    if sampwidth in dtype_map:
        arr = np.frombuffer(raw, dtype=dtype_map[sampwidth]).astype(np.float32)
        max_possible = float(2 ** (8 * sampwidth - 1))
        if sampwidth == 1:
            arr = (arr - 128.0) / 128.0
        else:
            arr = arr / max_possible
        if n_channels > 1:
            arr = arr.reshape(-1, n_channels).mean(axis=1)
        peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size > 0 else 0.0
        clipped = bool(peak >= 0.999)
    else:
        peak = 0.0
        rms = 0.0
        clipped = False

    return {
        "channels": n_channels,
        "bit_depth": sampwidth * 8,
        "sample_rate": framerate,
        "n_frames": n_frames,
        "duration": duration,
        "peak": peak,
        "rms": rms,
        "clipped": clipped,
    }


def validate_dataset(
    csv_path: Path,
    wav_dir: Path,
    min_duration: float = 0.3,
    max_duration: float = 20.0,
    silence_rms_threshold: float = 1e-4,
    allowed_chars: set[str] | None = None,
) -> dict[str, Any]:
    records: list[dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        for row in reader:
            records.append(row)

    speaker_counts: Counter[str] = Counter()
    sample_rates: Counter[int] = Counter()
    channels_counter: Counter[int] = Counter()
    bit_depths: Counter[int] = Counter()
    char_counts: Counter[str] = Counter()
    unsupported_char_counts: Counter[str] = Counter()
    latin_records = 0
    digit_records = 0
    non_nfc_records = 0

    durations: list[float] = []
    text_lengths: list[int] = []
    seen_keys: set[tuple[str, str]] = set()
    duplicates: list[dict[str, Any]] = []
    missing_audio: list[dict[str, Any]] = []
    corrupted_audio: list[dict[str, Any]] = []
    empty_transcriptions: list[dict[str, Any]] = []
    empty_audio: list[dict[str, Any]] = []
    duration_outliers: list[dict[str, Any]] = []
    silent_files: list[str] = []
    clipped_files: list[str] = []
    valid_records = 0

    for idx, row in enumerate(records):
        speaker = (row.get("speaker") or "").strip()
        wav_id = (row.get("wav_id") or "").strip()
        text = row.get("transcription") or ""

        if not speaker:
            speaker = "unknown"
        speaker_counts[speaker] += 1

        key = (speaker, wav_id)
        if key in seen_keys:
            duplicates.append({"row": idx, "speaker": speaker, "wav_id": wav_id})
        seen_keys.add(key)

        if text != unicodedata.normalize("NFC", text):
            non_nfc_records += 1

        text_stripped = text.strip()
        if not text_stripped:
            empty_transcriptions.append({"row": idx, "speaker": speaker, "wav_id": wav_id})

        text_lengths.append(len(text_stripped))
        has_latin = False
        has_digit = False
        for ch in unicodedata.normalize("NFC", text_stripped):
            char_counts[ch] += 1
            if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                has_latin = True
            if "0" <= ch <= "9":
                has_digit = True
            if allowed_chars is not None and ch not in allowed_chars:
                unsupported_char_counts[ch] += 1
        if has_latin:
            latin_records += 1
        if has_digit:
            digit_records += 1

        wav_path = resolve_wav_path(wav_dir, speaker, wav_id)
        if wav_path is None:
            missing_audio.append({"row": idx, "speaker": speaker, "wav_id": wav_id})
            continue

        try:
            info = inspect_wav(wav_path)
        except Exception as exc:
            corrupted_audio.append({"row": idx, "path": str(wav_path), "error": str(exc)})
            continue

        sample_rates[info["sample_rate"]] += 1
        channels_counter[info["channels"]] += 1
        bit_depths[info["bit_depth"]] += 1
        durations.append(info["duration"])

        is_valid = bool(text_stripped)
        if info["n_frames"] == 0 or info["duration"] <= 0.0:
            empty_audio.append({"row": idx, "path": str(wav_path)})
            is_valid = False
        if info["duration"] < min_duration or info["duration"] > max_duration:
            duration_outliers.append({"row": idx, "path": str(wav_path), "duration": round(info["duration"], 3)})
        if info["rms"] < silence_rms_threshold:
            silent_files.append(str(wav_path))
        if info["clipped"]:
            clipped_files.append(str(wav_path))

        if is_valid:
            valid_records += 1

    dur_arr = np.array(durations, dtype=np.float64) if durations else np.array([0.0])
    txt_arr = np.array(text_lengths, dtype=np.float64) if text_lengths else np.array([0.0])

    ethiopic_chars = sorted(ch for ch in char_counts if is_ethiopic_char(ch))
    non_ethiopic_chars = {
        ch: cnt for ch, cnt in char_counts.items() if not is_ethiopic_char(ch)
    }

    return {
        "csv_path": str(csv_path),
        "wav_dir": str(wav_dir),
        "columns": columns,
        "total_records": len(records),
        "valid_records": valid_records,
        "unique_speakers": len(speaker_counts),
        "speaker_top10": speaker_counts.most_common(10),
        "speaker_min_count": min(speaker_counts.values()) if speaker_counts else 0,
        "speaker_max_count": max(speaker_counts.values()) if speaker_counts else 0,
        "duplicates_count": len(duplicates),
        "duplicates_sample": duplicates[:10],
        "missing_audio_count": len(missing_audio),
        "missing_audio_sample": missing_audio[:10],
        "corrupted_audio_count": len(corrupted_audio),
        "corrupted_audio_sample": corrupted_audio[:10],
        "empty_audio_count": len(empty_audio),
        "empty_transcriptions_count": len(empty_transcriptions),
        "non_nfc_records": non_nfc_records,
        "latin_records": latin_records,
        "digit_records": digit_records,
        "audio_readable_count": len(durations),
        "sample_rates": dict(sample_rates),
        "channels": dict(channels_counter),
        "bit_depths": dict(bit_depths),
        "total_duration_hours": round(float(dur_arr.sum()) / 3600.0, 3),
        "duration_min": round(float(dur_arr.min()), 3),
        "duration_max": round(float(dur_arr.max()), 3),
        "duration_mean": round(float(dur_arr.mean()), 3),
        "duration_median": round(float(np.median(dur_arr)), 3),
        "duration_p95": round(float(np.percentile(dur_arr, 95)), 3),
        "duration_outliers_count": len(duration_outliers),
        "silent_files_count": len(silent_files),
        "clipped_files_count": len(clipped_files),
        "text_len_min": int(txt_arr.min()),
        "text_len_max": int(txt_arr.max()),
        "text_len_mean": round(float(txt_arr.mean()), 2),
        "unique_chars_total": len(char_counts),
        "unique_ethiopic_chars": len(ethiopic_chars),
        "ethiopic_chars": "".join(ethiopic_chars),
        "non_ethiopic_chars": dict(sorted(non_ethiopic_chars.items(), key=lambda x: -x[1])),
        "unsupported_chars": dict(unsupported_char_counts.most_common()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and analyze Amharic TTS dataset.")
    parser.add_argument("--csv", type=Path, default=Path("amharic_dataset/CAC_DA_TTS_am_augmented.csv"))
    parser.add_argument("--wav-dir", type=Path, default=Path("amharic_dataset/wav"))
    parser.add_argument("--output-json", type=Path, default=Path("reports/amharic_dataset_validation.json"))
    parser.add_argument("--min-duration", type=float, default=0.3)
    parser.add_argument("--max-duration", type=float, default=20.0)
    args = parser.parse_args()

    report = validate_dataset(
        csv_path=args.csv,
        wav_dir=args.wav_dir,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {k: v for k, v in report.items() if k != "ethiopic_chars"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

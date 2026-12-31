# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Generate a clearly labelled synthetic multi-speaker sample dataset for offline development.

Produces 48 kHz mono 16-bit PCM WAV files mirroring the exact Mozilla Data Collective
"Speaking Fast and Slow" schema, using open local Piper ONNX voices.
"""

from __future__ import annotations

import csv
import math
import re
import uuid
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
from piper import PiperVoice
from piper.config import SynthesisConfig
from scipy.signal import resample_poly

TARGET_SR = 48_000

DEV_SENTENCES: list[tuple[str, str]] = [
    # A1
    ("A1", "It is a very nice day today."),
    ("A1", "My friend Tom lives near the park."),
    ("A1", "Please open the window before class starts."),
    # A2
    ("A2", "What time does the city museum open tomorrow?"),
    ("A2", "We walked along the river and bought fresh bread."),
    ("A2", "She forgot her umbrella on the morning train."),
    # B1
    ("B1", "They asked us where we were staying during the conference."),
    ("B1", "He decided to practice listening for twenty minutes every evening."),
    ("B1", "Although the station was crowded, we found seats near the front."),
    # B2
    ("B2", "They were forced to reconsider their strategy after the budget review."),
    ("B2", "Clear pronunciation helps learners separate unfamiliar words in fast speech."),
    ("B2", "The committee postponed the vote until every department submitted feedback."),
    # C1
    ("C1", "The museum boasts an impressive collection of Renaissance paintings and drawings."),
    ("C1", "There is mounting evidence to suggest a link between sleep and memory retention."),
    ("C1", "Her concise explanation clarified several subtle ambiguities in the draft proposal."),
    # C2
    ("C2", "Their ostensible altruism masked a rather more self-serving political agenda."),
    ("C2", "The manuscript synthesizes disparate archival accounts into a remarkably coherent narrative."),
    ("C2", "Subtle prosodic cues often convey pragmatic nuance far beyond lexical meaning."),
]

TEST_SENTENCES: list[tuple[str, str]] = [
    # A1
    ("A1", "This is my friend Tom from London."),
    ("A1", "The coffee shop opens at seven every morning."),
    ("A1", "Please bring your notebook to the front desk."),
    # A2
    ("A2", "What time does the science museum open on Sunday?"),
    ("A2", "We took the early bus because the roads were quiet."),
    ("A2", "He carried two heavy bags across the wooden bridge."),
    # B1
    ("B1", "They asked us where we were staying near the harbor."),
    ("B1", "When speakers pause at phrase boundaries, learners follow the meaning more easily."),
    ("B1", "She checked the schedule twice before booking the return ticket."),
    # B2
    ("B2", "They were forced to reconsider their strategy before the autumn launch."),
    ("B2", "Careful pacing preserves natural rhythm while keeping every consonant sharp."),
    ("B2", "The report highlights a steady improvement in public transit reliability."),
    # C1
    ("C1", "The museum boasts an impressive collection of Renaissance sculpture and textiles."),
    ("C1", "Researchers observed that listeners comprehend slowed speech best when pauses feel deliberate."),
    ("C1", "The revised guidelines establish transparent benchmarks for independent verification."),
    # C2
    ("C2", "Their ostensible altruism masked a rather more calculated institutional motive."),
    ("C2", "Acoustic precision requires balancing segmental elongation against natural prosodic cadence."),
    ("C2", "Even subtle distortions in plosive bursts can erode perceived vocal authenticity."),
]

NOISY_OUTLIER_SENTENCES: list[tuple[str, str]] = [
    ("B1", "This noisy outlier clip tests automatic pair filtering."),
    ("B2", "Extreme duration mismatch should be excluded before fitting."),
]


def _synth_waveform(voice: PiperVoice, text: str, length_scale: float) -> tuple[np.ndarray, int]:
    cfg = SynthesisConfig(length_scale=length_scale, noise_scale=0.55, noise_w_scale=0.75)
    chunks = [chunk.audio_float_array for chunk in voice.synthesize(text, syn_config=cfg)]
    if not chunks:
        return np.zeros(1600, dtype=np.float32), voice.config.sample_rate
    audio = np.concatenate(chunks).astype(np.float32)
    return audio, int(voice.config.sample_rate)


def _trim_silence(audio: np.ndarray, sr: int, db_thresh: float = -36.0, pad_ms: float = 15.0) -> np.ndarray:
    win = max(1, int(sr * 0.01))
    if len(audio) <= win * 2:
        return audio
    energy = np.convolve(audio * audio, np.ones(win, dtype=np.float32) / win, mode="same")
    rms = np.sqrt(np.maximum(energy, 1e-12))
    peak = float(np.max(rms))
    if peak < 1e-6:
        return audio
    thresh = peak * (10.0 ** (db_thresh / 20.0))
    active = np.flatnonzero(rms >= thresh)
    if len(active) == 0:
        return audio
    pad = int(sr * pad_ms / 1000.0)
    start = max(0, int(active[0]) - pad)
    end = min(len(audio), int(active[-1]) + pad)
    return audio[start:end]


def _resample_48k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    if orig_sr == TARGET_SR:
        out = audio.astype(np.float32)
    else:
        g = math.gcd(TARGET_SR, orig_sr)
        out = resample_poly(audio, TARGET_SR // g, orig_sr // g).astype(np.float32)
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.95:
        out = out * (0.95 / peak)
    return np.clip(out, -1.0, 1.0)


def _split_prosodic_phrases(sentence: str) -> list[str]:
    """Split a sentence into natural classroom teacher phrases for synthetic slow reference."""
    parts = [p.strip() for p in re.split(r"(?<=[,;:])\s+", sentence) if p.strip()]
    expanded: list[str] = []
    boundary_words = {"because", "although", "while", "before", "after", "when", "where", "until", "that", "which", "and"}
    for part in parts:
        words = part.split()
        if len(words) >= 8:
            split_idx = None
            mid = len(words) // 2
            for offset in range(0, 4):
                for cand in (mid - offset, mid + offset):
                    if 2 <= cand <= len(words) - 3 and words[cand].lower().strip(",.") in boundary_words:
                        split_idx = cand
                        break
                if split_idx is not None:
                    break
            if split_idx is None:
                split_idx = mid
            expanded.append(" ".join(words[:split_idx]))
            expanded.append(" ".join(words[split_idx:]))
        else:
            expanded.append(part)
    return expanded


def _synth_teacher_slow(voice: PiperVoice, sentence: str, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Synthesize a realistic teacher-slow reading with phrase pauses + deliberate articulation."""
    phrases = _split_prosodic_phrases(sentence)
    sr = int(voice.config.sample_rate)
    segments: list[np.ndarray] = []
    for idx, phrase in enumerate(phrases):
        seg, sr = _synth_waveform(voice, phrase, length_scale=1.42)
        seg = _trim_silence(seg, sr, db_thresh=-36.0, pad_ms=10.0)
        segments.append(seg)
        if idx < len(phrases) - 1:
            pause_ms = float(rng.uniform(130.0, 210.0))
            pause_n = int(sr * pause_ms / 1000.0)
            # Subtle room-tone floor (-65 dB) instead of digital zero
            room_tone = rng.normal(0.0, 4e-4, size=pause_n).astype(np.float32)
            segments.append(room_tone)
    combined = np.concatenate(segments) if segments else np.zeros(1600, dtype=np.float32)
    return _trim_silence(combined, sr, db_thresh=-36.0, pad_ms=15.0), sr


def _write_wav(path: Path, audio: np.ndarray, sr: int = TARGET_SR) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr, subtype="PCM_16")
    return len(audio) / float(sr)


def _deterministic_uuid(seed_str: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tempowright-synthetic:{seed_str}"))


def main() -> None:
    import shutil

    root = Path(__file__).resolve().parents[1] / "data" / "sample_synthetic"
    tmp_voices = Path("/tmp/piper_tmp")
    rng = np.random.default_rng(20261230)

    # Clean stale synthetic WAV folders before regenerating with verified PD/CC0/CC-BY-4.0 voices
    for sub in ("dev/natural", "dev/slow", "test/natural", "test_refs/slow"):
        p = root / sub
        if p.exists():
            shutil.rmtree(p)

    # Strictly commercially-permissive, redistributable source voices (verified from MODEL_CARDs):
    # - en_US-ljspeech-medium: Public Domain (LJ Speech)
    # - en_GB-cori-medium: CC BY 4.0 (NVIDIA Hi-Fi TTS / LibriVox Cori Samuel)
    # - en_US-joe-medium: CC0 (OHF-Voice/voice-datasets, CC0 rdh base)
    voices = {
        "syn_spk_us_ljspeech": PiperVoice.load(str(tmp_voices / "en_US-ljspeech-medium.onnx")),
        "syn_spk_gb_cori": PiperVoice.load(str(tmp_voices / "en_GB-cori-medium.onnx")),
        "syn_spk_us_joe": PiperVoice.load(str(tmp_voices / "en_US-joe-medium.onnx")),
    }

    # 1. Dev split: 2 speakers (US Public Domain + GB CC BY 4.0), paired natural + slow
    dev_rows: list[dict[str, object]] = []
    for spk_id in ("syn_spk_us_ljspeech", "syn_spk_gb_cori"):
        voice = voices[spk_id]
        for idx, (cefr, sentence) in enumerate(DEV_SENTENCES):
            clip_id = _deterministic_uuid(f"dev:{spk_id}:{idx}:{sentence}")
            sent_id = _deterministic_uuid(f"sent:{sentence}")
            nat, sr = _synth_waveform(voice, sentence, length_scale=1.0)
            nat = _resample_48k(_trim_silence(nat, sr), sr)
            slow, sr_s = _synth_teacher_slow(voice, sentence, rng)
            slow = _resample_48k(slow, sr_s)
            nat_rel = f"natural/{clip_id}.wav"
            slow_rel = f"slow/{clip_id}.wav"
            nat_dur = _write_wav(root / "dev" / nat_rel, nat)
            slow_dur = _write_wav(root / "dev" / slow_rel, slow)
            dev_rows.append(
                {
                    "clip_id": clip_id,
                    "speaker_id": spk_id,
                    "sentence_id": sent_id,
                    "sentence": sentence,
                    "cefr_level": cefr,
                    "natural_path": nat_rel,
                    "natural_duration_s": f"{nat_dur:.3f}",
                    "slow_path": slow_rel,
                    "slow_duration_s": f"{slow_dur:.3f}",
                    "slow_ratio": f"{slow_dur / max(nat_dur, 1e-6):.3f}",
                }
            )

    # Add 2 deliberately noisy/extreme outlier pairs to exercise pair filtering
    for idx, (cefr, sentence) in enumerate(NOISY_OUTLIER_SENTENCES):
        spk_id = "syn_spk_us_ljspeech"
        voice = voices[spk_id]
        clip_id = _deterministic_uuid(f"dev_outlier:{idx}:{sentence}")
        sent_id = _deterministic_uuid(f"sent:{sentence}")
        nat, sr = _synth_waveform(voice, sentence, length_scale=1.0)
        nat = _resample_48k(_trim_silence(nat, sr), sr)
        if idx == 0:
            # Heavy clipping + white noise corruption
            slow = np.clip(nat * 4.5 + rng.normal(0, 0.25, size=len(nat)), -1.0, 1.0).astype(np.float32)
        else:
            # Extreme slow ratio (3.4x) outlier
            slow_raw, sr_s = _synth_waveform(voice, sentence, length_scale=3.2)
            slow = _resample_48k(_trim_silence(slow_raw, sr_s), sr_s)
        nat_rel = f"natural/{clip_id}.wav"
        slow_rel = f"slow/{clip_id}.wav"
        nat_dur = _write_wav(root / "dev" / nat_rel, nat)
        slow_dur = _write_wav(root / "dev" / slow_rel, slow)
        dev_rows.append(
            {
                "clip_id": clip_id,
                "speaker_id": spk_id,
                "sentence_id": sent_id,
                "sentence": sentence,
                "cefr_level": cefr,
                "natural_path": nat_rel,
                "natural_duration_s": f"{nat_dur:.3f}",
                "slow_path": slow_rel,
                "slow_duration_s": f"{slow_dur:.3f}",
                "slow_ratio": f"{slow_dur / max(nat_dur, 1e-6):.3f}",
            }
        )

    with (root / "dev" / "metadata.tsv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "clip_id",
                "speaker_id",
                "sentence_id",
                "sentence",
                "cefr_level",
                "natural_path",
                "natural_duration_s",
                "slow_path",
                "slow_duration_s",
                "slow_ratio",
            ],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(dev_rows)

    # 2. Held-out unseen speaker test split (CC0 US male) + separate slow refs for offline benchmarking
    test_rows: list[dict[str, object]] = []
    ref_rows: list[dict[str, object]] = []
    spk_id = "syn_spk_us_joe"
    voice = voices[spk_id]
    for idx, (cefr, sentence) in enumerate(TEST_SENTENCES):
        clip_id = _deterministic_uuid(f"test:{spk_id}:{idx}:{sentence}")
        sent_id = _deterministic_uuid(f"sent:{sentence}")
        nat, sr = _synth_waveform(voice, sentence, length_scale=1.0)
        nat = _resample_48k(_trim_silence(nat, sr), sr)
        slow, sr_s = _synth_teacher_slow(voice, sentence, rng)
        slow = _resample_48k(slow, sr_s)
        nat_rel = f"natural/{clip_id}.wav"
        slow_rel = f"slow/{clip_id}.wav"
        nat_dur = _write_wav(root / "test" / nat_rel, nat)
        slow_dur = _write_wav(root / "test_refs" / slow_rel, slow)
        row_base = {
            "clip_id": clip_id,
            "speaker_id": spk_id,
            "sentence_id": sent_id,
            "sentence": sentence,
            "cefr_level": cefr,
            "natural_path": nat_rel,
            "natural_duration_s": f"{nat_dur:.3f}",
        }
        test_rows.append(row_base)
        ref_rows.append(
            {
                **row_base,
                "slow_path": slow_rel,
                "slow_duration_s": f"{slow_dur:.3f}",
                "slow_ratio": f"{slow_dur / max(nat_dur, 1e-6):.3f}",
            }
        )

    with (root / "test" / "metadata.tsv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "clip_id",
                "speaker_id",
                "sentence_id",
                "sentence",
                "cefr_level",
                "natural_path",
                "natural_duration_s",
            ],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(test_rows)

    with (root / "test_refs" / "metadata.tsv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "clip_id",
                "speaker_id",
                "sentence_id",
                "sentence",
                "cefr_level",
                "natural_path",
                "natural_duration_s",
                "slow_path",
                "slow_duration_s",
                "slow_ratio",
            ],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(ref_rows)

    ratios = [float(r["slow_ratio"]) for r in dev_rows[:-2]]
    print(f"Generated dev={len(dev_rows)} pairs (clean median ratio={np.median(ratios):.3f}), test={len(test_rows)} clips")


if __name__ == "__main__":
    main()

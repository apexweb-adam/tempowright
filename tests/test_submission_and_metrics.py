# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Tests for official competition submission packager, validators, and metric evaluators."""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import pytest

from tempowright.metrics import (
    WavLMSpeakerEmbedder,
    acoustic_speaker_similarity,
    check_hard_invariants,
    compute_wer,
    objective_quality_proxy,
)
from tempowright.model import TeacherTempoModel, load_mono_audio
from tempowright.pipeline import (
    ensure_48k_mono,
    package_submission,
    read_metadata_tsv,
    transform_split,
    validate_submission_zip,
    write_pcm16_wav,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTH_TEST = REPO_ROOT / "data" / "sample_synthetic" / "test"
WAVLM_ONNX = REPO_ROOT / "models" / "wavlm-base-plus-sv-onnx" / "model_quantized.onnx"


def test_wer_computation_handles_punctuation_and_case() -> None:
    assert compute_wer("This is my friend Tom.", "this is my friend tom") == 0.0
    assert compute_wer("one two three four", "one two five four") == pytest.approx(0.25)
    assert compute_wer("", "") == 0.0


def test_hard_invariants_catch_leading_padding_and_wrong_length() -> None:
    sr = 48_000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    nat = (0.3 * np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32)

    # Planted trailing silence padding (0.7s of zeros appended) MUST fail padding check
    padded = np.concatenate([nat, np.zeros(int(0.7 * sr), dtype=np.float32)])
    res_pad = check_hard_invariants(nat, padded, sr, target_ratio=1.7)
    assert res_pad.length_ok is True
    assert res_pad.trailing_pad_ok is False
    assert res_pad.all_ok is False

    # Planted wrong ratio (1.50x) MUST fail length check
    short = np.tile(nat, 2)[: int(1.50 * sr)]
    res_short = check_hard_invariants(nat, short, sr, target_ratio=1.7)
    assert res_short.length_ok is False
    assert res_short.all_ok is False


def test_submission_packager_and_validator_enforce_flat_zip_and_format(tmp_path: Path) -> None:
    # Build a 3-clip mini split from SYNTH_TEST
    rows = read_metadata_tsv(SYNTH_TEST / "metadata.tsv")[:3]
    mini_test = tmp_path / "mini_test"
    (mini_test / "natural").mkdir(parents=True)
    header = "clip_id\tspeaker_id\tsentence_id\tsentence\tcefr_level\tnatural_path\tnatural_duration_s\n"
    lines = [header]
    for r in rows:
        src = SYNTH_TEST / r["natural_path"]
        dst = mini_test / r["natural_path"]
        dst.write_bytes(src.read_bytes())
        lines.append("\t".join(r[k] for k in header.strip().split("\t")) + "\n")
    (mini_test / "metadata.tsv").write_text("".join(lines), encoding="utf-8")

    out_wavs = tmp_path / "wavs"
    model = TeacherTempoModel()
    summary = transform_split(mini_test, model=model, out_dir=out_wavs, use_rerank=False)
    assert summary["clip_count"] == 3
    assert summary["padding_pass_rate"] == 1.0
    assert summary["max_length_ratio_error"] < 0.002

    zip_path = tmp_path / "submission.zip"
    val = package_submission(out_wavs, mini_test, zip_path)
    assert val["valid"] is True
    assert val["file_count"] == 3
    assert val["max_ratio_error"] < 0.002

    # Planted nested folder inside zip MUST be rejected
    bad_zip = tmp_path / "bad_nested.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        for wav in sorted(out_wavs.glob("*.wav")):
            zf.write(wav, arcname=f"nested/{wav.name}")
    with pytest.raises(ValueError, match="flat"):
        validate_submission_zip(bad_zip, mini_test)

    # Planted wrong sample rate (16 kHz) MUST be rejected
    wrong_sr_dir = tmp_path / "wrong_sr"
    wrong_sr_dir.mkdir()
    for wav in sorted(out_wavs.glob("*.wav")):
        a, _ = load_mono_audio(wav)
        write_pcm16_wav(wrong_sr_dir / wav.name, a[::3], sr=16_000)
    with pytest.raises(ValueError, match="format"):
        package_submission(wrong_sr_dir, mini_test, tmp_path / "bad_sr.zip")


def test_local_wavlm_onnx_and_quality_proxy_on_real_sample() -> None:
    rows = read_metadata_tsv(SYNTH_TEST / "metadata.tsv")
    nat_a, sr_a = ensure_48k_mono(*load_mono_audio(SYNTH_TEST / rows[0]["natural_path"]))
    q = objective_quality_proxy(nat_a, nat_a, sr_a)
    assert q.composite > 0.95
    assert acoustic_speaker_similarity(nat_a, nat_a, sr_a) > 0.98

    if WAVLM_ONNX.exists():
        emb = WavLMSpeakerEmbedder(WAVLM_ONNX, cpu_threads=2)
        self_sim = emb.similarity(nat_a, sr_a, nat_a, sr_a)
        assert self_sim > 0.99

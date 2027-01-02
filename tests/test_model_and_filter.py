# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Tests for TeacherTempoModel pair filtering, fitting, serialization, and independent inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tempowright.model import TeacherTempoModel, filter_training_pairs, load_mono_audio
from tempowright.pipeline import ensure_48k_mono, read_metadata_tsv, transform_clip

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTH_DEV = REPO_ROOT / "data" / "sample_synthetic" / "dev"
SYNTH_TEST = REPO_ROOT / "data" / "sample_synthetic" / "test"


def test_noisy_pair_filter_rejects_injected_outliers() -> None:
    rows = read_metadata_tsv(SYNTH_DEV / "metadata.tsv")
    clean, report = filter_training_pairs(rows, SYNTH_DEV)
    assert report.total_pairs == 38
    # Both deliberately injected noisy/extreme-ratio pairs must be caught and rejected
    assert report.rejected_pairs >= 2
    assert report.kept_pairs >= 30
    assert len(clean) == report.kept_pairs


def test_model_fit_save_load_roundtrip(tmp_path: Path) -> None:
    rows = read_metadata_tsv(SYNTH_DEV / "metadata.tsv")
    model = TeacherTempoModel.fit(rows, SYNTH_DEV, n_ensemble_folds=3)
    assert len(model.ensemble_checkpoints) == 3
    assert model.params.w_transient < model.params.w_fricative < model.params.w_content_voiced

    artifact = tmp_path / "teacher_tempo.json"
    model.save(artifact)
    loaded = TeacherTempoModel.load(artifact)
    assert loaded.params == model.params
    assert loaded.ensemble_checkpoints == model.ensemble_checkpoints
    assert loaded.filter_report.kept_pairs == model.filter_report.kept_pairs


def test_per_clip_inference_is_strictly_independent_and_deterministic() -> None:
    rows = read_metadata_tsv(SYNTH_TEST / "metadata.tsv")
    model = TeacherTempoModel()
    row = rows[3]
    nat, sr = ensure_48k_mono(*load_mono_audio(SYNTH_TEST / row["natural_path"]))

    out_a, info_a = transform_clip(nat, sr, row["sentence"], row["cefr_level"], model, use_rerank=True, seed=123)
    out_b, info_b = transform_clip(nat, sr, row["sentence"], row["cefr_level"], model, use_rerank=True, seed=123)
    assert np.array_equal(out_a, out_b)
    assert info_a["chosen_profile"] == info_b["chosen_profile"]
    assert info_a["padding_ok"] is True
    assert info_a["length_ratio_error"] < 0.002


def test_nonuniform_timing_lengthens_content_and_phrase_boundaries_over_function_words() -> None:
    rows = read_metadata_tsv(SYNTH_TEST / "metadata.tsv")
    model = TeacherTempoModel.load(REPO_ROOT / "models" / "teacher_tempo.json")
    assert model.params.w_function_voiced < 0.65
    assert model.params.w_content_voiced == 1.0

    contrasts = []
    boundary_stretches = []
    for row in rows:
        nat, sr = ensure_48k_mono(*load_mono_audio(SYNTH_TEST / row["natural_path"]))
        fr, pauses, prof, pros = model.plan_clip(nat, sr, row["sentence"], row["cefr_level"])
        timing = model.summarize_timing(fr, prof, pros, pauses)
        assert len(timing["word_spans"]) == len(pros.tokens)
        if any(w["is_function"] for w in timing["word_spans"]) and any(not w["is_function"] for w in timing["word_spans"]):
            contrasts.append(timing["content_function_contrast"])
        boundary_stretches.append(timing["mean_boundary_stretch"])

    assert float(np.mean(contrasts)) >= 0.08
    assert float(np.mean(boundary_stretches)) >= 1.80

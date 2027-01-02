# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Regression tests locking every P0/P1/P2 finding from independent review round 1."""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import pytest
import soundfile as sf

from tempowright.metrics import (
    LocalASREvaluator,
    TempoReranker,
    check_hard_invariants,
    check_wav_format,
)
from tempowright.model import TeacherTempoModel, load_mono_audio
from tempowright.pipeline import (
    PUBLIC_DEMO_DIR,
    build_demo_assets,
    package_submission,
    read_metadata_tsv,
    stable_clip_seed,
    transform_split,
    validate_submission_zip,
    write_pcm16_wav,
)
from tempowright.tsm import uniform_phase_vocoder, uniform_wsola

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTH_TEST = REPO_ROOT / "data" / "sample_synthetic" / "test"


def _make_mini_test_dir(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    mini = tmp_path / "mini_test"
    (mini / "natural").mkdir(parents=True, exist_ok=True)
    cols = ["clip_id", "speaker_id", "sentence_id", "sentence", "cefr_level", "natural_path", "natural_duration_s"]
    lines = ["\t".join(cols) + "\n"]
    for r in rows:
        dst = mini / r["natural_path"]
        dst.write_bytes((SYNTH_TEST / r["natural_path"]).read_bytes())
        lines.append("\t".join(r[c] for c in cols) + "\n")
    (mini / "metadata.tsv").write_text("".join(lines), encoding="utf-8")
    return mini


def test_p0_validator_rejects_silent_wav_wrong_ratio_and_renamed_flac(tmp_path: Path) -> None:
    rows = read_metadata_tsv(SYNTH_TEST / "metadata.tsv")[:1]
    mini = _make_mini_test_dir(tmp_path, rows)
    cid = rows[0]["clip_id"]
    nat, sr = load_mono_audio(mini / rows[0]["natural_path"])
    target_n = int(round(len(nat) * 1.7))

    # 1. Completely silent WAV of exact target length MUST be rejected
    silent_dir = tmp_path / "silent_wavs"
    write_pcm16_wav(silent_dir / f"{cid}.wav", np.zeros(target_n, dtype=np.float32), sr=sr)
    with pytest.raises(ValueError):
        package_submission(silent_dir, mini, tmp_path / "silent.zip")

    # 2. Output at 1.690x ratio MUST be rejected by strict default ratio_tol=0.005
    ratio_dir = tmp_path / "bad_ratio"
    short_out = uniform_wsola(nat, sr, factor=1.690)
    write_pcm16_wav(ratio_dir / f"{cid}.wav", short_out, sr=sr)
    with pytest.raises(ValueError, match="Length ratio"):
        package_submission(ratio_dir, mini, tmp_path / "bad_ratio.zip")

    # 3. FLAC container renamed to .wav MUST be rejected both on disk and inside zip
    flac_dir = tmp_path / "fake_flac"
    flac_dir.mkdir()
    good_out = uniform_wsola(nat, sr, factor=1.7)
    fake_wav = flac_dir / f"{cid}.wav"
    sf.write(str(fake_wav), good_out, sr, format="FLAC", subtype="PCM_16")
    ok_fmt, msg = check_wav_format(fake_wav, expected_sr=sr)
    assert ok_fmt is False and "format=FLAC" in msg

    fake_zip = tmp_path / "fake_flac.zip"
    with zipfile.ZipFile(fake_zip, "w") as zf:
        zf.write(fake_wav, arcname=f"{cid}.wav")
    with pytest.raises(ValueError, match="format=FLAC"):
        validate_submission_zip(fake_zip, mini)


def test_p0_boundary_check_rejects_20ms_added_edge_silence() -> None:
    sr = 48_000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    nat = (0.3 * np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32)
    base = uniform_wsola(nat, sr, factor=1.7)
    pad20 = np.zeros(int(sr * 0.020), dtype=np.float32)

    # 20 ms leading silence added (keeping total length exact 1.7x) MUST fail
    lead_bad = np.concatenate([pad20, base[:-len(pad20)]])
    res_lead = check_hard_invariants(nat, lead_bad, sr, target_ratio=1.7)
    assert res_lead.leading_pad_ok is False
    assert res_lead.all_ok is False

    # 20 ms trailing silence added MUST fail
    trail_bad = np.concatenate([base[len(pad20):], pad20])
    res_trail = check_hard_invariants(nat, trail_bad, sr, target_ratio=1.7)
    assert res_trail.trailing_pad_ok is False
    assert res_trail.all_ok is False


def test_p1_batch_order_independence_bit_identical_by_clip_id(tmp_path: Path) -> None:
    rows = read_metadata_tsv(SYNTH_TEST / "metadata.tsv")[:3]
    mini_fwd = _make_mini_test_dir(tmp_path / "fwd", rows)
    mini_rev = _make_mini_test_dir(tmp_path / "rev", list(reversed(rows)))
    model = TeacherTempoModel()

    out_fwd = tmp_path / "out_fwd"
    out_rev = tmp_path / "out_rev"
    transform_split(mini_fwd, model=model, out_dir=out_fwd, use_rerank=True)
    transform_split(mini_rev, model=model, out_dir=out_rev, use_rerank=True)

    for r in rows:
        cid = r["clip_id"]
        assert stable_clip_seed(cid) == stable_clip_seed(cid)
        assert (out_fwd / f"{cid}.wav").read_bytes() == (out_rev / f"{cid}.wav").read_bytes()


def test_p1_reranker_apples_to_apples_on_ties_and_fails_closed_on_all_invalid() -> None:
    sr = 48_000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    nat = (0.3 * np.sin(2.0 * np.pi * 160.0 * t)).astype(np.float32)
    valid_y = uniform_wsola(nat, sr, factor=1.7)
    fr = np.full(100, 1.7, dtype=np.float32)

    class _FakeASR:
        def wer(self, audio: np.ndarray, sr_in: int, ref: str) -> tuple[float, str]:
            return 0.15, "fake"

    # Identical valid candidates with ASR enabled: winner must come strictly from ASR-scored pool (top 2), never unverified #3
    rr = TempoReranker(asr=_FakeASR(), target_ratio=1.7)  # type: ignore[arg-type]
    cands = [
        ("cand_0", valid_y, fr, 0),
        ("cand_1", valid_y, fr, 0),
        ("cand_2_unscored", valid_y, fr, 0),
        ("cand_3_unscored", valid_y, fr, 0),
    ]
    winner = rr.select_best(nat, sr, "hello world test", cands)
    assert winner.name in {"cand_0", "cand_1"}
    assert winner.wer == pytest.approx(0.15)

    # All invalid candidates MUST fail closed with RuntimeError
    bad_y = np.zeros(len(valid_y), dtype=np.float32)
    with pytest.raises(RuntimeError, match="failed hard submission invariants"):
        rr.select_best(nat, sr, "hello world", [("bad_0", bad_y, fr, 0), ("bad_1", bad_y, fr, 0)])


def test_p1_wsola_preserves_trailing_120_sample_impulse() -> None:
    sr = 48_000
    n = 24_000
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (0.12 * np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32)
    # Plant a distinct high-amplitude impulse inside the final 120 samples
    sig[-60:-40] = 0.85
    out = uniform_wsola(sig, sr, factor=1.7)
    assert len(out) == int(round(n * 1.7))
    # The final 120 samples of output must preserve the planted impulse peak (> 0.65)
    assert float(np.max(np.abs(out[-120:]))) > 0.65


def test_p1_build_demo_refuses_public_overwrite_by_default() -> None:
    model = TeacherTempoModel()
    with pytest.raises(ValueError, match="allow_public_overwrite"):
        build_demo_assets(SYNTH_TEST, model=model, demo_dir=PUBLIC_DEMO_DIR, allow_public_overwrite=False)
    # Even with allow_public_overwrite=True, missing or whitespace-only notice MUST fail before touching files
    with pytest.raises(ValueError, match="sample-notice"):
        build_demo_assets(
            SYNTH_TEST, model=model, demo_dir=PUBLIC_DEMO_DIR, allow_public_overwrite=True, sample_notice="   "
        )


def test_r2_p0_validator_rejects_20ms_digital_zeros_appended_to_real_clip() -> None:
    rows = read_metadata_tsv(SYNTH_TEST / "metadata.tsv")
    target_row = next(r for r in rows if r["clip_id"].startswith("85cba618"))
    nat, sr = load_mono_audio(SYNTH_TEST / target_row["natural_path"])
    model = TeacherTempoModel()
    out, _, _, _, _ = model.synthesize(nat, sr, target_row["sentence"], target_row["cefr_level"])
    assert check_hard_invariants(nat, out, sr).all_ok is True

    # Appending 960 zero samples (20 ms digital silence, preserving exact 1.7x length) MUST fail!
    zero_pad = np.zeros(960, dtype=np.float32)
    tampered = np.concatenate([out[960:], zero_pad])
    res = check_hard_invariants(nat, tampered, sr)
    assert res.trailing_pad_ok is False
    assert res.all_ok is False


def test_r3_p1_all_38_dev_and_18_test_clips_pass_rerank_and_single_pass() -> None:
    """Every single dev (38) and test (18) clip must pass hard invariants under both saved and fitted models."""
    from tempowright.pipeline import ensure_48k_mono, transform_clip

    dev_dir = REPO_ROOT / "data" / "sample_synthetic" / "dev"
    saved_model = TeacherTempoModel.load(REPO_ROOT / "models" / "teacher_tempo.json")

    for split_dir in (dev_dir, SYNTH_TEST):
        rows = read_metadata_tsv(split_dir / "metadata.tsv")
        for row in rows:
            nat, sr = ensure_48k_mono(*load_mono_audio(split_dir / row["natural_path"]))
            # Single pass
            out_s, _, _, _, _ = saved_model.synthesize(
                nat, sr, row["sentence"], row["cefr_level"], seed=stable_clip_seed(row["clip_id"])
            )
            assert check_hard_invariants(nat, out_s, sr).all_ok, f"Single pass failed: {row['clip_id']}"
            # Reranked 4-candidate path
            out_r, info_r = transform_clip(
                nat, sr, row["sentence"], row["cefr_level"], saved_model, use_rerank=True, seed=stable_clip_seed(row["clip_id"])
            )
            assert info_r["padding_ok"] is True
            assert check_hard_invariants(nat, out_r, sr).all_ok, f"Rerank failed: {row['clip_id']}"


def test_r2_p1_missing_explicit_model_paths_fail_closed_before_writing(tmp_path: Path) -> None:
    from tempowright.pipeline import run_benchmark

    missing = tmp_path / "does_not_exist.onnx"
    model_out = tmp_path / "should_not_be_created.json"
    with pytest.raises(FileNotFoundError):
        run_benchmark(
            dev_dir=REPO_ROOT / "data" / "sample_synthetic" / "dev",
            test_dir=SYNTH_TEST,
            test_refs_dir=None,
            wavlm_onnx_path=missing,
            whisper_model_dir=None,
            model_out_path=model_out,
            out_md=tmp_path / "b.md",
            out_json=tmp_path / "b.json",
        )
    # Must fail BEFORE writing model_out
    assert not model_out.exists()

    with pytest.raises(FileNotFoundError):
        build_demo_assets(
            SYNTH_TEST,
            model=TeacherTempoModel(),
            demo_dir=tmp_path / "demo_priv",
            wavlm_onnx_path=missing,
            whisper_model_dir=None,
        )


def test_r3_p1_cli_works_without_optional_downloaded_models(tmp_path: Path) -> None:
    """Running benchmark and build-demo from a cwd with no downloaded optional models must succeed cleanly."""
    import subprocess
    import sys

    # Build a 2-clip mini test dir spanning 2 CEFR levels (A1 + A2) so CLI completes in ~3 seconds
    all_rows = read_metadata_tsv(SYNTH_TEST / "metadata.tsv")
    rows = [all_rows[0], all_rows[3]]
    mini_test = _make_mini_test_dir(tmp_path / "mini", rows)
    isolated_cwd = tmp_path / "no_models_cwd"
    isolated_cwd.mkdir()

    res_demo = subprocess.run(
        [
            sys.executable,
            "-m",
            "tempowright.cli",
            "build-demo",
            "--test-dir",
            str(mini_test),
            "--model",
            str(REPO_ROOT / "models" / "teacher_tempo.json"),
            "--demo-dir",
            str(tmp_path / "demo_out"),
            "--max-clips",
            "2",
        ],
        cwd=str(isolated_cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"clips_bundled": 2' in res_demo.stdout

    res_bench = subprocess.run(
        [
            sys.executable,
            "-m",
            "tempowright.cli",
            "benchmark",
            "--dev-dir",
            str(REPO_ROOT / "data" / "sample_synthetic" / "dev"),
            "--test-dir",
            str(mini_test),
            "--model-out",
            str(tmp_path / "m_nomodels.json"),
            "--out-md",
            str(tmp_path / "B_nomodels.md"),
            "--out-json",
            str(tmp_path / "b_nomodels.json"),
        ],
        cwd=str(isolated_cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "tempowright_reranked" in res_bench.stdout
    md_text = (tmp_path / "B_nomodels.md").read_text(encoding="utf-8")
    # Must honestly label as DSP-only when optional WavLM & Whisper are absent
    assert "Acoustic DSP only" in md_text
    assert "WavLM + ASR" not in md_text


def test_r4_missing_explicit_model_fails_closed_in_cli(tmp_path: Path) -> None:
    import subprocess
    import sys

    missing_model = tmp_path / "typo_teacher_tempo_mdc.json"
    rows = read_metadata_tsv(SYNTH_TEST / "metadata.tsv")[:1]
    mini_test = _make_mini_test_dir(tmp_path / "mini", rows)

    for cmd in (
        [
            sys.executable, "-m", "tempowright.cli", "transform",
            "--split-dir", str(mini_test),
            "--model", str(missing_model),
            "--out-dir", str(tmp_path / "out_tr"),
            "--no-rerank",
        ],
        [
            sys.executable, "-m", "tempowright.cli", "build-demo",
            "--test-dir", str(mini_test),
            "--model", str(missing_model),
            "--demo-dir", str(tmp_path / "out_demo"),
        ],
    ):
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode != 0
        assert "FileNotFoundError" in res.stderr


def test_r4_benchmarks_md_matches_json_renderer_byte_for_byte() -> None:
    import json
    from tempowright.pipeline import _render_benchmarks_md

    data = json.loads((REPO_ROOT / "artifacts" / "benchmarks.json").read_text(encoding="utf-8"))
    rendered = _render_benchmarks_md(data)
    actual = (REPO_ROOT / "BENCHMARKS.md").read_text(encoding="utf-8")
    assert actual == rendered
    assert "Internal Edge-Silence Check (<=12 ms added)" in actual
    assert "0.9088" in actual
    assert "12 ms" in actual and "8 ms" in actual


def test_r4_dc_offset_removed_across_full_output_including_margins() -> None:
    rows = read_metadata_tsv(SYNTH_TEST / "metadata.tsv")
    nat, sr = load_mono_audio(SYNTH_TEST / rows[0]["natural_path"])
    dc_sig = np.clip(nat + 0.02, -0.95, 0.95).astype(np.float32)
    model = TeacherTempoModel.load(REPO_ROOT / "models" / "teacher_tempo.json")
    out, _, _, _, _ = model.synthesize(dc_sig, sr, rows[0]["sentence"], rows[0]["cefr_level"])
    assert check_hard_invariants(dc_sig, out, sr).all_ok is True
    assert abs(float(np.mean(out))) < 1e-4


def test_p2_phase_vocoder_handles_short_300_and_1200_sample_inputs() -> None:
    sr = 48_000
    for n in (300, 1200):
        t = np.arange(n, dtype=np.float32) / float(sr)
        sig = (0.3 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
        out = uniform_phase_vocoder(sig, sr, factor=1.7)
        assert len(out) == int(round(n * 1.7))
        assert np.all(np.isfinite(out))


def test_p2_local_asr_refuses_empty_model_dir_offline(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_whisper"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="download_models.sh"):
        LocalASREvaluator(empty_dir, local_files_only=True)


def test_r5_single_word_with_trailing_silence_gets_zero_pre_boundary_boost() -> None:
    from tempowright.prosody import align_plan_to_acoustics, plan_prosody, sample_aligned_word_fields

    plan = plan_prosody("Hello.", "A1")
    rms_db = np.full(150, -50.0, dtype=np.float32)
    rms_db[10:70] = -8.0  # long trailing silence puts word rel_end around 0.47 (< 0.90)
    aligned = align_plan_to_acoustics(plan, rms_db)
    assert len(aligned.spans) == 1
    assert aligned.spans[0].is_phrase_final is False
    _, _, pre_bound = sample_aligned_word_fields(aligned, 150)
    assert float(np.max(pre_bound)) == 0.0


def test_r5_checkpoint_soup_uses_subset_voiced_unvoiced_medians(tmp_path: Path) -> None:
    """Verify multi-threshold checkpoint soup produces distinct subset-fitted voiced/unvoiced weights."""
    dev_dir = REPO_ROOT / "data" / "sample_synthetic" / "dev"
    rows = read_metadata_tsv(dev_dir / "metadata.tsv")
    model = TeacherTempoModel.fit(rows, dev_dir, n_ensemble_folds=3)
    assert len(model.ensemble_checkpoints) == 3
    # At least one checkpoint should differ in pause or phonetic weight across tiers/folds
    unique_ckpts = {repr(c) for c in model.ensemble_checkpoints}
    assert len(unique_ckpts) >= 2


def test_r5_summarize_timing_matches_plan_clip_14pct_pause_radius_and_out_to_in_map() -> None:
    from tempowright.acoustics import AcousticProfile
    from tempowright.prosody import plan_prosody
    from tempowright.tsm import PauseEvent

    sr = 48_000
    n_samples = 96_000
    n_frames = 200
    rms = np.full(n_frames, 0.2, dtype=np.float32)
    rms_db = np.full(n_frames, -10.0, dtype=np.float32)
    prof = AcousticProfile(
        sr=sr,
        n_samples=n_samples,
        hop_samples=480,
        n_frames=n_frames,
        rms=rms,
        rms_db=rms_db,
        transient_prob=np.zeros(n_frames, dtype=np.float32),
        voiced_prob=np.full(n_frames, 0.8, dtype=np.float32),
        fricative_prob=np.zeros(n_frames, dtype=np.float32),
        median_f0_hz=150.0,
        noise_floor_rms=1e-4,
        pause_fraction=0.0,
    )
    pros = plan_prosody("Although the station was crowded, we found seats near the front.", "B1")
    rates = np.full(n_frames, 1.6, dtype=np.float32)
    br_pos = pros.breaks[0].rel_pos
    # Place pause at 11% away from planned break (>8%, <=14%): MUST be counted in mean_boundary_stretch
    pe = PauseEvent(src_sample=int((br_pos + 0.11) * n_samples), duration_samples=int(0.10 * sr))
    t_no_p = TeacherTempoModel.summarize_timing(rates, prof, pros, [])
    t_with_p = TeacherTempoModel.summarize_timing(rates, prof, pros, [pe])
    assert t_with_p["mean_boundary_stretch"] > t_no_p["mean_boundary_stretch"] + 0.2
    # out_to_in_map must be monotonic from 0.0 to 1.0 and every word span must include out_rel_start/end
    lut = t_with_p["out_to_in_map"]
    assert len(lut) == 64 and lut[0] == 0.0 and lut[-1] == 1.0
    assert all(a <= b for a, b in zip(lut[:-1], lut[1:]))
    assert all("out_rel_start" in w and "out_rel_end" in w for w in t_with_p["word_spans"])


def test_r6_rejected_edge_pause_never_shifts_out_to_in_timeline() -> None:
    from tempowright.acoustics import analyze_acoustics
    from tempowright.prosody import plan_prosody
    from tempowright.tsm import PauseEvent, resolve_effective_pauses

    sr = 48_000
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    sig = (0.25 * np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32)
    prof = analyze_acoustics(sig, sr)
    pros = plan_prosody("Although the station was crowded, we found seats near the front.", "B1")
    rates = np.full(prof.n_frames, 1.7, dtype=np.float32)
    target = int(round(len(sig) * 1.7))

    # Edge pause at 5% (rejected by nonuniform_ps_wsola) must be dropped by resolve_effective_pauses AND ignored by summarize_timing
    edge_pause = PauseEvent(src_sample=int(0.05 * len(sig)), duration_samples=int(0.12 * sr))
    assert resolve_effective_pauses(sig, sr, target, [edge_pause]) == []
    t_base = TeacherTempoModel.summarize_timing(rates, prof, pros, [])
    t_edge = TeacherTempoModel.summarize_timing(rates, prof, pros, [edge_pause])
    assert t_edge["out_to_in_map"] == t_base["out_to_in_map"]
    assert t_edge["word_spans"] == t_base["word_spans"]

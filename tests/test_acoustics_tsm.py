# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Tests for acoustic analysis, F0 pitch estimation, and non-uniform PS-WSOLA synthesis."""

from __future__ import annotations

import numpy as np

from tempowright.acoustics import analyze_acoustics, estimate_speaker_f0, find_interior_valleys, synthesize_room_tone
from tempowright.metrics import check_hard_invariants
from tempowright.tsm import PauseEvent, nonuniform_ps_wsola, uniform_phase_vocoder, uniform_wsola


def _make_speech_like_signal(sr: int = 48_000, f0_hz: float = 140.0, duration_s: float = 2.0) -> np.ndarray:
    """Create a deterministic harmonic + consonant + interior valley test waveform."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Two voiced words separated by a clean 90 ms interior valley at midpoint
    voiced = (
        0.35 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.22 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
        + 0.14 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t)
    ).astype(np.float32)
    env = np.ones(n, dtype=np.float32)
    # Interior valley around 48%..53%
    v0, v1 = int(0.47 * n), int(0.53 * n)
    env[v0:v1] = 0.015
    # Sharp plosive burst near 55%
    b0, b1 = int(0.54 * n), int(0.555 * n)
    rng = np.random.default_rng(7)
    sig = voiced * env
    sig[b0:b1] += rng.normal(0.0, 0.35, size=b1 - b0).astype(np.float32)
    return np.clip(sig, -0.95, 0.95).astype(np.float32)


def test_f0_estimation_recovers_male_and_female_pitch() -> None:
    sr = 48_000
    male = _make_speech_like_signal(sr=sr, f0_hz=115.0, duration_s=1.2)
    female = _make_speech_like_signal(sr=sr, f0_hz=225.0, duration_s=1.2)
    f0_m, _ = estimate_speaker_f0(male, sr)
    f0_f, _ = estimate_speaker_f0(female, sr)
    assert abs(f0_m - 115.0) < 12.0
    assert abs(f0_f - 225.0) < 15.0


def test_interior_valleys_found_strictly_away_from_edges() -> None:
    sr = 48_000
    sig = _make_speech_like_signal(sr=sr, f0_hz=150.0, duration_s=2.0)
    prof = analyze_acoustics(sig, sr)
    valleys = find_interior_valleys(prof)
    assert len(valleys) >= 1
    assert any(0.44 <= v.rel_pos <= 0.56 for v in valleys)
    for v in valleys:
        assert 0.12 <= v.rel_pos <= 0.88


def test_nonuniform_ps_wsola_hits_exact_1_7x_and_preserves_boundaries() -> None:
    sr = 48_000
    sig = _make_speech_like_signal(sr=sr, f0_hz=135.0, duration_s=1.8)
    prof = analyze_acoustics(sig, sr)
    target = int(round(len(sig) * 1.7))
    rates = np.full(prof.n_frames, 1.55, dtype=np.float32)
    pauses = [PauseEvent(src_sample=int(0.50 * len(sig)), duration_samples=int(0.11 * sr))]

    out = nonuniform_ps_wsola(
        sig,
        sr=sr,
        frame_rates=rates,
        hop_samples=prof.hop_samples,
        pause_events=pauses,
        target_samples=target,
        f0_hz=prof.median_f0_hz,
        transient_prob=prof.transient_prob,
        seed=42,
    )
    assert len(out) == target
    checks = check_hard_invariants(sig, out, sr, target_ratio=1.7)
    assert checks.all_ok
    assert checks.length_ratio_error < 0.001
    # Ensure room-tone pause is NOT dead digital zeros
    assert not np.all(out[len(out) // 2 - 500 : len(out) // 2 + 500] == 0.0)


def test_edge_pauses_are_refused_to_prevent_padding_violation() -> None:
    sr = 48_000
    sig = _make_speech_like_signal(sr=sr, f0_hz=145.0, duration_s=1.5)
    prof = analyze_acoustics(sig, sr)
    target = int(round(len(sig) * 1.7))
    # Attempt to inject pauses near leading/trailing edge (must be ignored by nonuniform_ps_wsola)
    bad_pauses = [
        PauseEvent(src_sample=100, duration_samples=int(0.2 * sr)),
        PauseEvent(src_sample=len(sig) - 100, duration_samples=int(0.2 * sr)),
    ]
    out = nonuniform_ps_wsola(
        sig, sr=sr, frame_rates=np.full(prof.n_frames, 1.7, dtype=np.float32),
        hop_samples=prof.hop_samples, pause_events=bad_pauses, target_samples=target,
    )
    checks = check_hard_invariants(sig, out, sr, target_ratio=1.7)
    assert checks.all_ok


def test_uniform_baselines_match_target_ratio_and_room_tone_is_nonzero() -> None:
    sr = 48_000
    sig = _make_speech_like_signal(sr=sr, f0_hz=160.0, duration_s=1.0)
    ws = uniform_wsola(sig, sr, factor=1.7)
    pv = uniform_phase_vocoder(sig, sr, factor=1.7)
    assert abs(len(ws) / len(sig) - 1.7) < 0.002
    assert abs(len(pv) / len(sig) - 1.7) < 0.002
    rt = synthesize_room_tone(sig, sr, 4800, seed=1)
    assert len(rt) == 4800
    assert float(np.sqrt(np.mean(rt * rt))) > 1e-5

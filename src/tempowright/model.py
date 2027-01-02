# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""TeacherTempoModel: pair-fitted non-uniform pacing & pause planner with noisy-pair filtering.

Compliant with MDC Discourse Topic #89: learns ONLY prosodic timing and pause allocation
parameters from paired natural/slow development clips, never speaker identity or voice cloning.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.optimize import minimize

from .acoustics import AcousticProfile, analyze_acoustics, find_interior_valleys
from .prosody import (
    AlignedProsody,
    ProsodyPlan,
    align_plan_to_acoustics,
    plan_prosody,
    sample_aligned_word_fields,
)
from .tsm import PauseEvent, nonuniform_ps_wsola, resolve_effective_pauses


@dataclass(frozen=True)
class PacingParams:
    """Learned (or preset) Teacher Tempo pacing parameters.

    Calibrated to preserve vocal-tract formant integrity and WavLM speaker identity while
    protecting plosive bursts, keeping closed-class function words short, and lengthening
    stressed content words and interior phrase boundaries.
    """
    # Relative stretch weights before exact 1.700x budget normalization
    w_transient: float = 0.44       # plosives / bursts stretched gently (zero double-burst stutter)
    w_fricative: float = 0.68       # unvoiced fricatives stretched moderately
    w_function_voiced: float = 0.54 # closed-class function words stay noticeably shorter than content words
    w_content_voiced: float = 1.00  # stressed content vowels carry primary elongation
    w_valley_expand: float = 1.85   # existing acoustic valleys stretch smoothly in-place
    # Continuous boost on acoustic valleys & pre-boundary syllables near linguistic phrase breaks
    phrase_valley_boost: float = 1.25
    pre_boundary_boost: float = 0.28
    # Pause budget regression for deep inter-phrase silences (<-30 dB, >=25 ms)
    pause_share_base: float = 0.048
    pause_share_cefr: float = 0.026
    pause_share_words: float = 0.022
    pause_share_punct: float = 0.028
    pause_share_min: float = 0.00
    pause_share_max: float = 0.13
    # Maximum/minimum single interior micro-pause duration (seconds)
    max_single_pause_s: float = 0.120
    min_single_pause_s: float = 0.040


@dataclass(frozen=True)
class PairFilterReport:
    total_pairs: int
    kept_pairs: int
    rejected_pairs: int
    rejection_reasons: dict[str, int]


@dataclass(frozen=True)
class FittedModelArtifact:
    version: str
    params: PacingParams
    ensemble_checkpoints: tuple[PacingParams, ...]
    filter_report: PairFilterReport
    fit_stats: dict[str, float]


def load_mono_audio(path: Path) -> tuple[np.ndarray, int]:
    """Load WAV as mono float32 array and native sample rate."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1).astype(np.float32)
    return data, int(sr)


def filter_training_pairs(
    dev_rows: list[dict[str, str]],
    dev_dir: Path,
    min_ratio: float = 1.12,
    max_ratio: float = 2.60,
    max_clip_fraction: float = 0.015,
    min_duration_s: float = 0.45,
) -> tuple[list[dict[str, str]], PairFilterReport]:
    """Filter out noisy, clipped, silent, or duration-outlier training pairs before fitting."""
    kept: list[dict[str, str]] = []
    reasons: dict[str, int] = {}

    def _reject(reason: str) -> None:
        reasons[reason] = reasons.get(reason, 0) + 1

    for row in dev_rows:
        nat_path = dev_dir / row["natural_path"]
        slow_path = dev_dir / row["slow_path"]
        if not nat_path.exists() or not slow_path.exists():
            _reject("missing_audio_file")
            continue

        nat, sr_n = load_mono_audio(nat_path)
        slow, sr_s = load_mono_audio(slow_path)
        dur_n = len(nat) / float(max(sr_n, 1))
        dur_s = len(slow) / float(max(sr_s, 1))

        if dur_n < min_duration_s or dur_s < min_duration_s:
            _reject("too_short")
            continue

        ratio = dur_s / max(dur_n, 1e-6)
        if ratio < min_ratio or ratio > max_ratio:
            _reject("extreme_slow_ratio")
            continue

        clip_n = float(np.mean(np.abs(nat) >= 0.995))
        clip_s = float(np.mean(np.abs(slow) >= 0.995))
        if clip_n > max_clip_fraction or clip_s > max_clip_fraction:
            _reject("excessive_clipping")
            continue

        # Reject severely noisy slow recordings (noise floor > -16 dB relative to peak RMS)
        rms_n = float(np.sqrt(np.mean(nat * nat) + 1e-12))
        rms_s = float(np.sqrt(np.mean(slow * slow) + 1e-12))
        if rms_n < 0.005 or rms_s < 0.005:
            _reject("near_silent")
            continue

        prof_s = analyze_acoustics(slow, sr_s)
        peak_s = max(float(np.max(prof_s.rms)), 1e-6)
        noise_db_s = 20.0 * np.log10(max(prof_s.noise_floor_rms, 1e-7) / peak_s)
        if noise_db_s > -15.0:
            _reject("high_noise_floor")
            continue

        kept.append(row)

    report = PairFilterReport(
        total_pairs=len(dev_rows),
        kept_pairs=len(kept),
        rejected_pairs=len(dev_rows) - len(kept),
        rejection_reasons=reasons,
    )
    return kept, report


class TeacherTempoModel:
    """Learnable non-uniform speech pacing & pause model."""

    def __init__(
        self,
        params: PacingParams | None = None,
        ensemble_checkpoints: tuple[PacingParams, ...] | None = None,
        filter_report: PairFilterReport | None = None,
        fit_stats: dict[str, float] | None = None,
    ) -> None:
        self.params = params or PacingParams()
        self.ensemble_checkpoints = ensemble_checkpoints or (self.params,)
        self.filter_report = filter_report or PairFilterReport(0, 0, 0, {})
        self.fit_stats = fit_stats or {}

    @classmethod
    def fit(
        cls,
        dev_rows: list[dict[str, str]],
        dev_dir: Path,
        n_ensemble_folds: int = 3,
    ) -> "TeacherTempoModel":
        """Fit regularized pacing & pause-budget parameters from clean paired dev recordings.

        Extracts only non-identifying timing statistics (pause growth, voiced/unvoiced ratios)
        and ensembles K-fold checkpoints for robustness on unseen test speakers.
        """
        clean_rows, report = filter_training_pairs(dev_rows, dev_dir)
        if len(clean_rows) < 3:
            return cls(params=PacingParams(), filter_report=report, fit_stats={"fallback_default": 1.0})

        features: list[np.ndarray] = []
        target_pause_shares: list[float] = []
        pair_ratios: list[float] = []
        pair_noise_dbs: list[float] = []
        voiced_ratios: list[float | None] = []
        unvoiced_ratios: list[float | None] = []

        for row in clean_rows:
            nat, sr_n = load_mono_audio(dev_dir / row["natural_path"])
            slow, sr_s = load_mono_audio(dev_dir / row["slow_path"])
            dur_n = len(nat) / float(sr_n)
            dur_s = len(slow) / float(sr_s)
            added_time = max(0.05, dur_s - dur_n)
            pair_ratios.append(dur_s / max(dur_n, 1e-6))

            plan = plan_prosody(row.get("sentence", ""), row.get("cefr_level", "B1"))
            prof_n = analyze_acoustics(nat, sr_n)
            prof_s = analyze_acoustics(slow, sr_s)
            peak_s = max(float(np.max(prof_s.rms)), 1e-6)
            pair_noise_dbs.append(20.0 * np.log10(max(prof_s.noise_floor_rms, 1e-7) / peak_s))

            # Empirical interior pause time growth between natural and slow reading
            pause_n = prof_n.pause_fraction * dur_n * 0.80
            pause_s = prof_s.pause_fraction * dur_s * 0.80
            delta_pause = max(0.0, pause_s - pause_n)
            emp_share = float(np.clip(delta_pause / added_time, 0.03, 0.24))

            # Voiced vs unvoiced duration expansion ratio (indexed 1-to-1 with clean_rows for fold/tier subsets)
            v_n = float(np.mean(prof_n.voiced_prob)) * dur_n
            v_s = float(np.mean(prof_s.voiced_prob)) * dur_s
            u_n = float(np.mean(prof_n.fricative_prob + prof_n.transient_prob)) * dur_n
            u_s = float(np.mean(prof_s.fricative_prob + prof_s.transient_prob)) * dur_s
            if v_n > 0.15 and u_n > 0.05:
                voiced_ratios.append(float(np.clip(v_s / v_n, 1.05, 2.4)))
                unvoiced_ratios.append(float(np.clip(u_s / u_n, 0.85, 1.8)))
            else:
                voiced_ratios.append(None)
                unvoiced_ratios.append(None)

            norm_words = min(1.0, max(0.0, (len(plan.tokens) - 4.0) / 10.0))
            has_punct = min(1.0, float(plan.punctuation_count))
            features.append(np.array([1.0, plan.cefr_complexity, norm_words, has_punct], dtype=np.float64))
            target_pause_shares.append(emp_share)

        X = np.vstack(features)
        y = np.array(target_pause_shares, dtype=np.float64)
        ratios_arr = np.array(pair_ratios, dtype=np.float64)
        noise_arr = np.array(pair_noise_dbs, dtype=np.float64)

        # Fit multi-threshold filtered K-fold checkpoints ("model soup" weight averaging)
        prior = np.array([0.048, 0.026, 0.022, 0.028], dtype=np.float64)
        bounds = [(0.00, 0.095), (0.0, 0.05), (0.0, 0.045), (0.0, 0.055)]
        reg_lambda = 4.0

        def _fit_subset(idxs: np.ndarray) -> PacingParams:
            Xs, ys = X[idxs], y[idxs]

            def loss(w: np.ndarray) -> float:
                pred = Xs @ w
                mse = float(np.mean((pred - ys) ** 2))
                reg = reg_lambda * float(np.sum((w - prior) ** 2))
                return mse + reg

            res = minimize(loss, prior.copy(), method="L-BFGS-B", bounds=bounds)
            w = res.x if res.success else prior
            sub_v = [voiced_ratios[int(i)] for i in idxs if voiced_ratios[int(i)] is not None]
            sub_u = [unvoiced_ratios[int(i)] for i in idxs if unvoiced_ratios[int(i)] is not None]
            med_v = float(np.median(sub_v)) if sub_v else 1.55
            med_u = float(np.median(sub_u)) if sub_u else 1.25
            uv_rel = float(np.clip(0.54 + 0.30 * ((med_u - 1.0) / max(med_v - 1.0, 0.25)), 0.60, 0.74))
            # Keep closed-class function words clearly shorter than stressed content words
            func_w = float(np.clip(0.46 + 0.14 * uv_rel, 0.48, 0.60))
            return PacingParams(
                w_transient=round(float(np.clip(uv_rel * 0.64, 0.38, 0.50)), 4),
                w_fricative=round(uv_rel, 4),
                w_function_voiced=round(func_w, 4),
                w_content_voiced=1.0,
                w_valley_expand=1.85,
                phrase_valley_boost=1.25,
                pre_boundary_boost=0.28,
                pause_share_base=round(float(w[0]), 4),
                pause_share_cefr=round(float(w[1]), 4),
                pause_share_words=round(float(w[2]), 4),
                pause_share_punct=round(float(w[3]), 4),
                pause_share_min=0.00,
                pause_share_max=0.13,
                max_single_pause_s=0.120,
                min_single_pause_s=0.040,
            )

        n_samples = len(X)
        k = max(1, min(n_ensemble_folds, n_samples))
        all_idx = np.arange(n_samples)
        # Progressive filtering tiers (strict -> balanced -> broad) combined with fold holdout
        filter_tiers = [
            (1.22, 2.25, -20.0),
            (1.15, 2.45, -17.0),
            (1.12, 2.60, -15.0),
        ]
        checkpoints: list[PacingParams] = []
        for fold in range(k):
            lo_r, hi_r, max_noise = filter_tiers[fold % len(filter_tiers)]
            tier_mask = (ratios_arr >= lo_r) & (ratios_arr <= hi_r) & (noise_arr <= max_noise)
            fold_mask = (all_idx % k) != fold if k > 1 else np.ones(n_samples, dtype=bool)
            train_mask = tier_mask & fold_mask
            if int(np.sum(train_mask)) < max(3, n_samples // 4):
                train_mask = fold_mask if np.any(fold_mask) else np.ones(n_samples, dtype=bool)
            checkpoints.append(_fit_subset(all_idx[train_mask]))

        def _avg(field: str) -> float:
            return round(float(np.mean([getattr(c, field) for c in checkpoints])), 4)

        ensembled = PacingParams(
            w_transient=_avg("w_transient"),
            w_fricative=_avg("w_fricative"),
            w_function_voiced=_avg("w_function_voiced"),
            w_content_voiced=_avg("w_content_voiced"),
            w_valley_expand=_avg("w_valley_expand"),
            phrase_valley_boost=_avg("phrase_valley_boost"),
            pre_boundary_boost=_avg("pre_boundary_boost"),
            pause_share_base=_avg("pause_share_base"),
            pause_share_cefr=_avg("pause_share_cefr"),
            pause_share_words=_avg("pause_share_words"),
            pause_share_punct=_avg("pause_share_punct"),
            pause_share_min=0.00,
            pause_share_max=0.13,
            max_single_pause_s=0.120,
            min_single_pause_s=0.040,
        )

        valid_v = [v for v in voiced_ratios if v is not None]
        valid_u = [u for u in unvoiced_ratios if u is not None]
        fit_stats = {
            "clean_pairs": float(len(clean_rows)),
            "empirical_pause_share_median": round(float(np.median(y)), 4),
            "empirical_voiced_expansion_median": round(float(np.median(valid_v)) if valid_v else 1.55, 4),
            "empirical_unvoiced_expansion_median": round(float(np.median(valid_u)) if valid_u else 1.15, 4),
            "ensemble_checkpoints": float(len(checkpoints)),
        }
        return cls(
            params=ensembled,
            ensemble_checkpoints=tuple(checkpoints),
            filter_report=report,
            fit_stats=fit_stats,
        )

    def plan_clip(
        self,
        audio: np.ndarray,
        sr: int,
        sentence: str,
        cefr_level: str = "B1",
        target_ratio: float = 1.7,
        params_override: PacingParams | None = None,
    ) -> tuple[np.ndarray, list[PauseEvent], AcousticProfile, ProsodyPlan]:
        """Compute frame-level non-uniform stretch curve and interior micro-pauses for one clip."""
        p = params_override or self.params
        profile = analyze_acoustics(audio, sr)
        prosody = plan_prosody(sentence, cefr_level)
        aligned = align_plan_to_acoustics(prosody, profile.rms_db, profile.voiced_prob)

        n_in = len(audio)
        target_samples = max(1, int(round(n_in * target_ratio)))
        added_samples = max(0, target_samples - n_in)

        # 1. Determine interior pause budget from fitted Teacher Tempo regression
        norm_words = min(1.0, max(0.0, (len(prosody.tokens) - 4.0) / 10.0))
        has_punct = min(1.0, float(prosody.punctuation_count))
        pause_share = (
            p.pause_share_base
            + p.pause_share_cefr * prosody.cefr_complexity
            + p.pause_share_words * norm_words
            + p.pause_share_punct * has_punct
        )
        pause_share = float(np.clip(pause_share, p.pause_share_min, p.pause_share_max))

        # Match acoustically aligned linguistic breaks strictly to verified interior acoustic valleys
        valleys = find_interior_valleys(profile)
        pause_events: list[PauseEvent] = []
        if valleys and aligned.breaks and added_samples > int(sr * 0.25) and pause_share > 0.0:
            total_pause_budget = int(round(added_samples * pause_share))
            matched: list[tuple[int, float, str]] = []
            used_valleys: set[int] = set()
            for br in aligned.breaks:
                best_vi = None
                best_dist = 0.14  # valley must lie within ±14% of aligned linguistic break
                for vi, v in enumerate(valleys):
                    if vi in used_valleys:
                        continue
                    dist = abs(v.rel_pos - br.rel_pos)
                    if dist < best_dist:
                        best_dist = dist
                        best_vi = vi
                if best_vi is not None:
                    used_valleys.add(best_vi)
                    v = valleys[best_vi]
                    # Deeper acoustic valleys get higher confidence weight
                    depth_bonus = float(np.clip((-v.depth_db - 18.0) / 22.0, 0.2, 1.0))
                    matched.append((v.sample_idx, br.strength * depth_bonus, br.reason))

            # If linguistic breaks didn't align cleanly, use the single deepest interior valley
            if not matched and valleys and len(prosody.tokens) >= 6:
                deepest = min(valleys, key=lambda v: v.depth_db)
                if deepest.depth_db < -28.0:
                    matched.append((deepest.sample_idx, 0.65, "deep_interior_valley"))

            if matched:
                w_sum = sum(w for _, w, _ in matched)
                min_s = int(round(sr * p.min_single_pause_s))
                max_s = int(round(sr * p.max_single_pause_s))
                for s_idx, w, reason in matched:
                    dur_s = int(round(total_pause_budget * (w / max(w_sum, 1e-6))))
                    dur_s = int(np.clip(dur_s, min_s, max_s))
                    pause_events.append(PauseEvent(src_sample=s_idx, duration_samples=dur_s, reason=reason))

        # 2. Compute per-frame non-uniform stretch desirability:
        #    lengthen content words + phrase boundaries while keeping function words & plosives short.
        _, content_factor, pre_boundary = sample_aligned_word_fields(aligned, profile.n_frames)

        # Voiced weight separates short function words (w_function_voiced) from stressed content words (w_content_voiced)
        voiced_weight = p.w_function_voiced + (p.w_content_voiced - p.w_function_voiced) * content_factor
        # Pre-boundary lengthening on trailing half of phrase-final words before interior breaks
        voiced_weight = voiced_weight + p.pre_boundary_boost * pre_boundary
        # Modulate unvoiced/fricative weight mildly by word class so function-word consonants stay crisp & brief
        class_scale = 0.72 + 0.28 * content_factor

        low_energy_gap = np.clip((-profile.rms_db - 22.0) / 14.0, 0.0, 1.0)
        # Continuous linguistic phrase-break field boosts stretching smoothly across phrase boundaries
        grid = (np.arange(profile.n_frames, dtype=np.float32) + 0.5) / float(max(1, profile.n_frames))
        break_field = np.zeros(profile.n_frames, dtype=np.float32)
        for br in aligned.breaks:
            dist = np.abs(grid - br.rel_pos)
            break_field = np.maximum(break_field, br.strength * np.exp(-0.5 * (dist / 0.035) ** 2))

        # Strictly lock leading and trailing quiet margins (>=50 ms AND up to first/last active speech frame >= -34 dB)
        # to 1.00x so quiet consonant releases or trim pads never inflate into boundary-padding violations.
        edge_lock = min(5, max(0, profile.n_frames // 8))
        active_frames = np.flatnonzero(profile.rms_db >= -34.0)
        lead_lock = edge_lock
        trail_lock = edge_lock
        if len(active_frames) >= 2:
            lead_lock = min(profile.n_frames // 3, max(edge_lock, int(active_frames[0]) + 3))
            trail_lock = min(profile.n_frames // 3, max(edge_lock, (profile.n_frames - 1 - int(active_frames[-1])) + 3))
        edge_mask = np.ones(profile.n_frames, dtype=np.float32)
        if lead_lock > 0:
            edge_mask[:lead_lock] = 0.0
        if trail_lock > 0:
            edge_mask[-trail_lock:] = 0.0

        raw_desire = (
            profile.voiced_prob * voiced_weight
            + profile.fricative_prob * (p.w_fricative * class_scale)
            + profile.transient_prob * p.w_transient
            + low_energy_gap * (1.0 - profile.voiced_prob) * (p.w_valley_expand + p.phrase_valley_boost * break_field) * edge_mask
            + 0.35 * p.phrase_valley_boost * break_field * (1.0 - profile.transient_prob) * edge_mask
        )
        # Floor scales with word class so function-word troughs stay genuinely shorter than content words
        class_floor = p.w_transient * (0.70 + 0.30 * content_factor)
        raw_desire = np.maximum(raw_desire, class_floor)
        # Protect plosive bursts smoothly without forcing extreme compensatory vowel stretching
        raw_desire = raw_desire * (1.0 - 0.58 * profile.transient_prob) + p.w_transient * profile.transient_prob
        # Lock boundary edges strictly to 0 extra stretch (1.00x pass-through)
        raw_desire = raw_desire * edge_mask

        # Smooth lightly across 30 ms to avoid abrupt tempo jumps while preserving content/function contrast
        if len(raw_desire) >= 3:
            k3 = np.array([0.22, 0.56, 0.22], dtype=np.float32)
            raw_desire = np.convolve(np.pad(raw_desire, 1, mode="edge"), k3, mode="valid")
            raw_desire = raw_desire * edge_mask

        # Solve exact scaling factor so mean speech stretch hits remaining speech budget
        pause_total = sum(ev.duration_samples for ev in pause_events)
        speech_target_ratio = max(1.08, (target_samples - pause_total) / float(max(n_in, 1)))
        mean_desire = max(float(np.mean(raw_desire)), 1e-4)
        extra = (speech_target_ratio - 1.0) * (raw_desire / mean_desire)
        # Keep local stretch in the high-fidelity [1.00, 2.22] sweet spot
        frame_rates = np.clip(1.0 + extra, 1.00, 2.22).astype(np.float32)
        return frame_rates, pause_events, profile, prosody

    def synthesize(
        self,
        audio: np.ndarray,
        sr: int,
        sentence: str,
        cefr_level: str = "B1",
        target_ratio: float = 1.7,
        params_override: PacingParams | None = None,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, list[PauseEvent], AcousticProfile, ProsodyPlan]:
        """Slow a single natural clip independently to exact target_ratio."""
        frame_rates, pauses, profile, prosody = self.plan_clip(
            audio, sr, sentence, cefr_level, target_ratio=target_ratio, params_override=params_override
        )
        target_samples = max(1, int(round(len(audio) * target_ratio)))
        applied_pauses = resolve_effective_pauses(audio, sr, target_samples, pauses)
        out = nonuniform_ps_wsola(
            audio,
            sr=sr,
            frame_rates=frame_rates,
            hop_samples=profile.hop_samples,
            pause_events=applied_pauses,
            target_samples=target_samples,
            f0_hz=profile.median_f0_hz,
            transient_prob=profile.transient_prob,
            seed=seed,
        )
        return out, frame_rates, applied_pauses, profile, prosody

    def candidate_profiles(self) -> list[tuple[str, PacingParams]]:
        """Generate 4 diverse Teacher Tempo candidate profiles for per-clip reranking."""
        p = self.params
        profiles: list[tuple[str, PacingParams]] = [
            (
                "teacher_continuous_core",
                PacingParams(
                    w_transient=p.w_transient,
                    w_fricative=p.w_fricative,
                    w_function_voiced=p.w_function_voiced,
                    w_content_voiced=1.00,
                    w_valley_expand=p.w_valley_expand,
                    phrase_valley_boost=p.phrase_valley_boost,
                    pre_boundary_boost=p.pre_boundary_boost,
                    pause_share_base=0.0,
                    pause_share_cefr=0.0,
                    pause_share_words=0.0,
                    pause_share_punct=0.0,
                    pause_share_min=0.0,
                    pause_share_max=0.0,
                    max_single_pause_s=0.0,
                    min_single_pause_s=0.0,
                ),
            ),
            ("teacher_balanced_pause", p),
            (
                "teacher_articulate_crisp",
                PacingParams(
                    w_transient=max(0.30, p.w_transient * 0.78),
                    w_fricative=max(0.52, p.w_fricative * 0.86),
                    w_function_voiced=max(0.38, p.w_function_voiced * 0.82),
                    w_content_voiced=1.00,
                    w_valley_expand=2.05,
                    phrase_valley_boost=1.45,
                    pre_boundary_boost=min(0.40, p.pre_boundary_boost + 0.08),
                    pause_share_base=0.0,
                    pause_share_cefr=0.0,
                    pause_share_words=0.0,
                    pause_share_punct=0.0,
                    pause_share_min=0.0,
                    pause_share_max=0.0,
                    max_single_pause_s=0.0,
                    min_single_pause_s=0.0,
                ),
            ),
            (
                "teacher_gentle_smooth",
                PacingParams(
                    w_transient=min(0.58, p.w_transient * 1.15),
                    w_fricative=min(0.80, p.w_fricative * 1.10),
                    w_function_voiced=min(0.68, p.w_function_voiced * 1.14),
                    w_content_voiced=1.00,
                    w_valley_expand=1.60,
                    phrase_valley_boost=0.95,
                    pre_boundary_boost=max(0.18, p.pre_boundary_boost * 0.80),
                    pause_share_base=min(0.085, p.pause_share_base + 0.025),
                    pause_share_cefr=p.pause_share_cefr,
                    pause_share_words=p.pause_share_words,
                    pause_share_punct=p.pause_share_punct,
                    pause_share_min=0.0,
                    pause_share_max=0.14,
                    max_single_pause_s=0.125,
                    min_single_pause_s=0.040,
                ),
            ),
        ]
        return profiles

    @staticmethod
    def summarize_timing(
        frame_rates: np.ndarray,
        profile: AcousticProfile,
        prosody: ProsodyPlan,
        pause_events: list[PauseEvent],
    ) -> dict[str, Any]:
        """Compute measurable content-word, function-word, phrase-boundary, and output-time mapping stats."""
        aligned = align_plan_to_acoustics(prosody, profile.rms_db, profile.voiced_prob)
        n_f = len(frame_rates)
        if n_f == 0:
            return {
                "mean_content_stretch": 1.7,
                "mean_function_stretch": 1.7,
                "content_function_contrast": 0.0,
                "mean_boundary_stretch": 1.7,
                "phrase_breaks_rel": [],
                "out_to_in_map": [round(i / 63.0, 4) for i in range(64)],
                "word_spans": [],
            }

        # Build monotonic input -> output relative timeline incorporating non-uniform frame_rates
        # and only interior eligible pauses (ignoring any edge pauses that the synthesizer rejects).
        rates_f = np.maximum(np.asarray(frame_rates, dtype=np.float64), 0.5)
        frame_out_dur = rates_f * float(max(profile.hop_samples, 1))
        edge_margin = max(int(profile.sr * 0.12), int(profile.n_samples * 0.10))
        effective_pauses = [
            pe for pe in pause_events
            if edge_margin < pe.src_sample < (profile.n_samples - edge_margin) and pe.duration_samples > 0
        ]
        for pe in effective_pauses:
            f_idx = int(np.clip(round(pe.src_sample / float(max(profile.hop_samples, 1))), 0, n_f - 1))
            frame_out_dur[f_idx] += float(pe.duration_samples)
        cum_out = np.concatenate(([0.0], np.cumsum(frame_out_dur)))
        total_out = max(float(cum_out[-1]), 1e-9)
        cum_out_rel = cum_out / total_out
        in_edges = np.linspace(0.0, 1.0, n_f + 1, dtype=np.float64)

        def _in_to_out(in_rel: float) -> float:
            return round(float(np.interp(np.clip(in_rel, 0.0, 1.0), in_edges, cum_out_rel)), 4)

        out_grid = np.linspace(0.0, 1.0, 64, dtype=np.float64)
        out_to_in_map = [round(float(v), 4) for v in np.interp(out_grid, cum_out_rel, in_edges)]

        grid = (np.arange(n_f, dtype=np.float32) + 0.5) / float(n_f)
        content_vals: list[float] = []
        function_vals: list[float] = []
        word_spans: list[dict[str, Any]] = []

        for span in aligned.spans:
            mask = (grid >= span.rel_start) & (grid <= span.rel_end)
            if not np.any(mask):
                idx = int(np.clip(round(0.5 * (span.rel_start + span.rel_end) * (n_f - 1)), 0, n_f - 1))
                mean_r = float(frame_rates[idx])
            else:
                mean_r = float(np.mean(frame_rates[mask]))
            if span.is_function:
                function_vals.append(mean_r)
            else:
                content_vals.append(mean_r)
            word_spans.append(
                {
                    "text": span.text,
                    "trailing_punct": span.trailing_punct,
                    "is_function": span.is_function,
                    "is_phrase_final": span.is_phrase_final,
                    "rel_start": span.rel_start,
                    "rel_end": span.rel_end,
                    "out_rel_start": _in_to_out(span.rel_start),
                    "out_rel_end": _in_to_out(span.rel_end),
                    "mean_stretch": round(mean_r, 3),
                }
            )

        # Strict 1-to-1 greedy bipartite matching between effective pauses and aligned breaks within ±0.14
        pause_bonus_by_break: dict[int, float] = {}
        win_samples = max(1.0, 0.08 * profile.n_samples)
        if aligned.breaks and effective_pauses:
            pairs: list[tuple[float, int, int]] = []
            for pi, pe in enumerate(effective_pauses):
                p_rel = pe.src_sample / float(max(profile.n_samples, 1))
                for bi, br in enumerate(aligned.breaks):
                    dist = abs(br.rel_pos - p_rel)
                    if dist <= 0.14:
                        pairs.append((dist, bi, pi))
            pairs.sort(key=lambda item: (item[0], item[1], item[2]))
            used_breaks: set[int] = set()
            used_pauses: set[int] = set()
            for _, bi, pi in pairs:
                if bi in used_breaks or pi in used_pauses:
                    continue
                used_breaks.add(bi)
                used_pauses.add(pi)
                pause_bonus_by_break[bi] = effective_pauses[pi].duration_samples / win_samples

        bound_vals: list[float] = []
        for bi, br in enumerate(aligned.breaks):
            mask = np.abs(grid - br.rel_pos) <= 0.04
            local_r = float(np.mean(frame_rates[mask])) if np.any(mask) else float(np.mean(frame_rates))
            local_r += pause_bonus_by_break.get(bi, 0.0)
            bound_vals.append(local_r)

        mean_content = float(np.mean(content_vals)) if content_vals else float(np.mean(frame_rates))
        mean_func = float(np.mean(function_vals)) if function_vals else mean_content
        mean_bound = float(np.mean(bound_vals)) if bound_vals else mean_content
        return {
            "mean_content_stretch": round(mean_content, 4),
            "mean_function_stretch": round(mean_func, 4),
            "content_function_contrast": round(mean_content - mean_func, 4),
            "mean_boundary_stretch": round(mean_bound, 4),
            "phrase_breaks_rel": [round(b.rel_pos, 4) for b in aligned.breaks],
            "out_to_in_map": out_to_in_map,
            "word_spans": word_spans,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(
            FittedModelArtifact(
                version="0.1.0",
                params=self.params,
                ensemble_checkpoints=self.ensemble_checkpoints,
                filter_report=self.filter_report,
                fit_stats=self.fit_stats,
            )
        )
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TeacherTempoModel":
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        params = PacingParams(**raw["params"])
        ckpts = tuple(PacingParams(**c) for c in raw.get("ensemble_checkpoints", [raw["params"]]))
        fr = PairFilterReport(**raw.get("filter_report", {"total_pairs": 0, "kept_pairs": 0, "rejected_pairs": 0, "rejection_reasons": {}}))
        return cls(params=params, ensemble_checkpoints=ckpts, filter_report=fr, fit_stats=raw.get("fit_stats", {}))

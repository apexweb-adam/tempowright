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
from .prosody import ProsodyPlan, plan_prosody, sample_linguistic_prominence
from .tsm import PauseEvent, nonuniform_ps_wsola


@dataclass(frozen=True)
class PacingParams:
    """Learned (or preset) Teacher Tempo pacing parameters.

    Calibrated to preserve vocal-tract formant integrity and WavLM speaker identity while
    protecting plosive bursts and expanding content vowels + real phrase boundaries.
    """
    # Relative stretch weights before exact 1.700x budget normalization
    w_transient: float = 0.48       # plosives / bursts stretched gently (zero double-burst stutter)
    w_fricative: float = 0.70       # unvoiced fricatives stretched moderately
    w_function_voiced: float = 0.84 # function words stretch less than content words
    w_content_voiced: float = 1.00  # stressed content vowels carry primary elongation
    w_valley_expand: float = 1.65   # existing acoustic valleys stretch smoothly in-place
    # Continuous boost on acoustic valleys near linguistic phrase breaks
    phrase_valley_boost: float = 0.85
    # Pause budget regression for deep inter-phrase silences (<-30 dB, >=25 ms)
    pause_share_base: float = 0.045
    pause_share_cefr: float = 0.025
    pause_share_words: float = 0.020
    pause_share_punct: float = 0.025
    pause_share_min: float = 0.00
    pause_share_max: float = 0.12
    # Maximum/minimum single interior micro-pause duration (seconds)
    max_single_pause_s: float = 0.115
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
        voiced_ratios: list[float] = []
        unvoiced_ratios: list[float] = []

        for row in clean_rows:
            nat, sr_n = load_mono_audio(dev_dir / row["natural_path"])
            slow, sr_s = load_mono_audio(dev_dir / row["slow_path"])
            dur_n = len(nat) / float(sr_n)
            dur_s = len(slow) / float(sr_s)
            added_time = max(0.05, dur_s - dur_n)

            plan = plan_prosody(row.get("sentence", ""), row.get("cefr_level", "B1"))
            prof_n = analyze_acoustics(nat, sr_n)
            prof_s = analyze_acoustics(slow, sr_s)

            # Empirical interior pause time growth between natural and slow reading
            pause_n = prof_n.pause_fraction * dur_n * 0.80
            pause_s = prof_s.pause_fraction * dur_s * 0.80
            delta_pause = max(0.0, pause_s - pause_n)
            emp_share = float(np.clip(delta_pause / added_time, 0.03, 0.24))

            # Voiced vs unvoiced duration expansion ratio
            v_n = float(np.mean(prof_n.voiced_prob)) * dur_n
            v_s = float(np.mean(prof_s.voiced_prob)) * dur_s
            u_n = float(np.mean(prof_n.fricative_prob + prof_n.transient_prob)) * dur_n
            u_s = float(np.mean(prof_s.fricative_prob + prof_s.transient_prob)) * dur_s
            if v_n > 0.15 and u_n > 0.05:
                voiced_ratios.append(float(np.clip(v_s / v_n, 1.05, 2.4)))
                unvoiced_ratios.append(float(np.clip(u_s / u_n, 0.85, 1.8)))

            norm_words = min(1.0, max(0.0, (len(plan.tokens) - 4.0) / 10.0))
            has_punct = min(1.0, float(plan.punctuation_count))
            features.append(np.array([1.0, plan.cefr_complexity, norm_words, has_punct], dtype=np.float64))
            target_pause_shares.append(emp_share)

        X = np.vstack(features)
        y = np.array(target_pause_shares, dtype=np.float64)

        # Fit K-fold regularized checkpoints (L2 shrinkage toward empirically calibrated phonetic prior)
        prior = np.array([0.045, 0.025, 0.020, 0.025], dtype=np.float64)
        bounds = [(0.00, 0.09), (0.0, 0.05), (0.0, 0.04), (0.0, 0.05)]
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
            med_v = float(np.median(voiced_ratios)) if voiced_ratios else 1.55
            med_u = float(np.median(unvoiced_ratios)) if unvoiced_ratios else 1.25
            uv_rel = float(np.clip(0.55 + 0.35 * ((med_u - 1.0) / max(med_v - 1.0, 0.25)), 0.62, 0.78))
            return PacingParams(
                w_transient=round(float(np.clip(uv_rel * 0.68, 0.42, 0.56)), 4),
                w_fricative=round(uv_rel, 4),
                w_function_voiced=round(float(np.clip(0.76 + 0.12 * uv_rel, 0.78, 0.88)), 4),
                w_content_voiced=1.0,
                w_valley_expand=1.65,
                phrase_valley_boost=0.85,
                pause_share_base=round(float(w[0]), 4),
                pause_share_cefr=round(float(w[1]), 4),
                pause_share_words=round(float(w[2]), 4),
                pause_share_punct=round(float(w[3]), 4),
                pause_share_min=0.00,
                pause_share_max=0.12,
                max_single_pause_s=0.115,
                min_single_pause_s=0.040,
            )

        n_samples = len(X)
        k = max(1, min(n_ensemble_folds, n_samples))
        all_idx = np.arange(n_samples)
        checkpoints: list[PacingParams] = []
        for fold in range(k):
            train_mask = (all_idx % k) != fold if k > 1 else np.ones(n_samples, dtype=bool)
            if not np.any(train_mask):
                train_mask = np.ones(n_samples, dtype=bool)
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
            pause_share_base=_avg("pause_share_base"),
            pause_share_cefr=_avg("pause_share_cefr"),
            pause_share_words=_avg("pause_share_words"),
            pause_share_punct=_avg("pause_share_punct"),
            pause_share_min=0.00,
            pause_share_max=0.12,
            max_single_pause_s=0.115,
            min_single_pause_s=0.040,
        )

        fit_stats = {
            "clean_pairs": float(len(clean_rows)),
            "empirical_pause_share_median": round(float(np.median(y)), 4),
            "empirical_voiced_expansion_median": round(float(np.median(voiced_ratios)) if voiced_ratios else 1.55, 4),
            "empirical_unvoiced_expansion_median": round(float(np.median(unvoiced_ratios)) if unvoiced_ratios else 1.15, 4),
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

        # Match linguistic prosodic breaks strictly to verified interior acoustic valleys
        valleys = find_interior_valleys(profile)
        pause_events: list[PauseEvent] = []
        if valleys and prosody.breaks and added_samples > int(sr * 0.25) and pause_share > 0.0:
            total_pause_budget = int(round(added_samples * pause_share))
            matched: list[tuple[int, float, str]] = []
            used_valleys: set[int] = set()
            for br in prosody.breaks:
                best_vi = None
                best_dist = 0.14  # valley must lie within ±14% of planned linguistic break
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

        # 2. Compute per-frame relative elongation desirability from acoustics + linguistics
        prom = sample_linguistic_prominence(prosody, profile.n_frames)
        # Map linguistic prominence into function-vs-content voiced weight
        voiced_weight = p.w_function_voiced + (p.w_content_voiced - p.w_function_voiced) * np.clip(
            (prom - 0.35) / 0.65, 0.0, 1.0
        )

        low_energy_gap = np.clip((-profile.rms_db - 22.0) / 14.0, 0.0, 1.0)
        # Continuous linguistic phrase-break field boosts stretching smoothly on existing phrase valleys
        grid = (np.arange(profile.n_frames, dtype=np.float32) + 0.5) / float(max(1, profile.n_frames))
        break_field = np.zeros(profile.n_frames, dtype=np.float32)
        for br in prosody.breaks:
            dist = np.abs(grid - br.rel_pos)
            break_field = np.maximum(break_field, br.strength * np.exp(-0.5 * (dist / 0.04) ** 2))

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
            + profile.fricative_prob * p.w_fricative
            + profile.transient_prob * p.w_transient
            + low_energy_gap * (1.0 - profile.voiced_prob) * (p.w_valley_expand + p.phrase_valley_boost * break_field) * edge_mask
        )
        # Ensure every voiced/unvoiced frame has smooth stretch elasticity
        raw_desire = np.maximum(raw_desire, p.w_transient)
        # Protect plosive bursts smoothly without forcing extreme compensatory vowel stretching
        raw_desire = raw_desire * (1.0 - 0.55 * profile.transient_prob) + p.w_transient * profile.transient_prob
        # Lock boundary edges strictly to 0 extra stretch (1.00x pass-through)
        raw_desire = raw_desire * edge_mask

        # Smooth lightly across 30 ms to avoid abrupt tempo jumps
        if len(raw_desire) >= 5:
            k = np.array([0.15, 0.22, 0.26, 0.22, 0.15], dtype=np.float32)
            raw_desire = np.convolve(np.pad(raw_desire, 2, mode="edge"), k, mode="valid")
            raw_desire = raw_desire * edge_mask

        # Solve exact scaling factor so mean speech stretch hits remaining speech budget
        pause_total = sum(ev.duration_samples for ev in pause_events)
        speech_target_ratio = max(1.08, (target_samples - pause_total) / float(max(n_in, 1)))
        mean_desire = max(float(np.mean(raw_desire)), 1e-4)
        extra = (speech_target_ratio - 1.0) * (raw_desire / mean_desire)
        # Keep local stretch in the high-fidelity [1.00, 2.08] sweet spot
        frame_rates = np.clip(1.0 + extra, 1.00, 2.08).astype(np.float32)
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
        out = nonuniform_ps_wsola(
            audio,
            sr=sr,
            frame_rates=frame_rates,
            hop_samples=profile.hop_samples,
            pause_events=pauses,
            target_samples=target_samples,
            f0_hz=profile.median_f0_hz,
            transient_prob=profile.transient_prob,
            seed=seed,
        )
        return out, frame_rates, pauses, profile, prosody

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
                    w_transient=max(0.32, p.w_transient * 0.78),
                    w_fricative=max(0.55, p.w_fricative * 0.85),
                    w_function_voiced=max(0.72, p.w_function_voiced * 0.90),
                    w_content_voiced=1.00,
                    w_valley_expand=1.95,
                    phrase_valley_boost=1.20,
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
                    w_transient=min(0.65, p.w_transient * 1.18),
                    w_fricative=min(0.84, p.w_fricative * 1.12),
                    w_function_voiced=min(0.92, p.w_function_voiced * 1.06),
                    w_content_voiced=1.00,
                    w_valley_expand=1.40,
                    phrase_valley_boost=0.50,
                    pause_share_base=min(0.08, p.pause_share_base + 0.025),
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

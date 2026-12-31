# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Local competition compliance checks, speaker similarity, ASR WER, quality proxy, and reranker."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

from .acoustics import analyze_acoustics


@dataclass(frozen=True)
class HardChecksResult:
    length_ratio: float
    length_ratio_error: float
    length_ok: bool
    leading_pad_ok: bool
    trailing_pad_ok: bool
    padding_ok: bool
    finite_ok: bool
    energy_ok: bool
    all_ok: bool


@dataclass(frozen=True)
class QualityBreakdown:
    spectral_preservation: float
    transient_preservation: float
    harmonic_stability: float
    continuity: float
    pause_naturalness: float
    composite: float


@dataclass(frozen=True)
class RerankCandidate:
    name: str
    audio: np.ndarray
    frame_rates: np.ndarray
    pause_count: int
    hard_checks: HardChecksResult
    quality: QualityBreakdown
    acoustic_speaker_sim: float
    wer: float | None
    score: float


def _edge_silence_ms(
    sig: np.ndarray,
    sr: int,
    from_end: bool = False,
    db_thresh: float = -32.0,
    ref_peak: float | None = None,
) -> float:
    """Measure consecutive leading or trailing quiet duration (ms) below db_thresh relative to ref_peak."""
    step = max(1, int(round(sr * 0.005)))  # 5 ms resolution
    if len(sig) < step:
        return 0.0
    n_blocks = len(sig) // step
    blocks = sig[: n_blocks * step].reshape(n_blocks, step) if not from_end else sig[-n_blocks * step :].reshape(n_blocks, step)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
    peak = ref_peak if (ref_peak is not None and ref_peak >= 1e-6) else float(np.max(rms))
    if peak < 1e-6:
        return 1000.0 * len(sig) / float(sr)
    thresh = peak * (10.0 ** (db_thresh / 20.0))
    order = rms[::-1] if from_end else rms
    quiet_blocks = 0
    for val in order:
        if float(val) < thresh:
            quiet_blocks += 1
        else:
            break
    return quiet_blocks * (1000.0 * step / float(sr))


def _edge_near_zero_ms(sig: np.ndarray, sr: int, from_end: bool = False, abs_thresh: float = 1e-4) -> float:
    """Measure consecutive leading or trailing near-zero digital silence duration (ms)."""
    if len(sig) == 0:
        return 0.0
    quiet = np.abs(sig) < abs_thresh
    if from_end:
        quiet = quiet[::-1]
    non_quiet = np.flatnonzero(~quiet)
    n_zero = len(sig) if len(non_quiet) == 0 else int(non_quiet[0])
    return 1000.0 * n_zero / float(max(sr, 1))


def check_hard_invariants(
    natural: np.ndarray,
    output: np.ndarray,
    sr: int,
    target_ratio: float = 1.7,
    ratio_tol: float = 0.005,
    max_added_edge_silence_ms: float = 12.0,
    max_added_digital_zero_ms: float = 8.0,
) -> HardChecksResult:
    """Verify official competition hard constraints: exact length, finite/non-silent signal, and zero edge padding."""
    nat_len = max(1, len(natural))
    out_len = len(output)
    ratio = out_len / float(nat_len)
    err = abs(ratio - target_ratio)
    length_ok = err <= ratio_tol

    finite_ok = bool(out_len > 0 and np.all(np.isfinite(output)))
    if not finite_ok:
        return HardChecksResult(ratio, err, length_ok, False, False, False, False, False, False)

    nat_rms = float(np.sqrt(np.mean(natural * natural) + 1e-12))
    out_rms = float(np.sqrt(np.mean(output * output) + 1e-12))
    energy_ok = out_rms >= max(1e-4, nat_rms * 0.15)

    edge_n = min(int(sr * 0.030), nat_len // 4, max(1, out_len // 4))
    if edge_n <= 0:
        return HardChecksResult(ratio, err, length_ok, False, False, False, finite_ok, energy_ok, False)

    nat_lead = float(np.sqrt(np.mean(natural[:edge_n] ** 2) + 1e-12)) / max(nat_rms, 1e-6)
    out_lead = float(np.sqrt(np.mean(output[:edge_n] ** 2) + 1e-12)) / max(out_rms, 1e-6)
    nat_trail = float(np.sqrt(np.mean(natural[-edge_n:] ** 2) + 1e-12)) / max(nat_rms, 1e-6)
    out_trail = float(np.sqrt(np.mean(output[-edge_n:] ** 2) + 1e-12)) / max(out_rms, 1e-6)

    # Measure leading/trailing quiet duration against the SAME natural reference peak RMS so
    # tiny interior loudness fluctuations never cause false mismatches on identical boundary audio.
    step5 = max(1, int(round(sr * 0.005)))
    n_blk = len(natural) // step5
    nat_peak_rms = (
        float(np.max(np.sqrt(np.mean(natural[: n_blk * step5].reshape(n_blk, step5) ** 2, axis=1) + 1e-12)))
        if n_blk > 0
        else nat_rms
    )
    nat_lead_sil = _edge_silence_ms(natural, sr, from_end=False, ref_peak=nat_peak_rms)
    out_lead_sil = _edge_silence_ms(output, sr, from_end=False, ref_peak=nat_peak_rms)
    nat_trail_sil = _edge_silence_ms(natural, sr, from_end=True, ref_peak=nat_peak_rms)
    out_trail_sil = _edge_silence_ms(output, sr, from_end=True, ref_peak=nat_peak_rms)

    nat_lead_zero = _edge_near_zero_ms(natural, sr, from_end=False)
    out_lead_zero = _edge_near_zero_ms(output, sr, from_end=False)
    nat_trail_zero = _edge_near_zero_ms(natural, sr, from_end=True)
    out_trail_zero = _edge_near_zero_ms(output, sr, from_end=True)

    leading_pad_ok = (
        (out_lead >= min(0.04, nat_lead * 0.25))
        and (out_lead_sil <= nat_lead_sil + max_added_edge_silence_ms)
        and (out_lead_zero <= nat_lead_zero + max_added_digital_zero_ms)
    )
    trailing_pad_ok = (
        (out_trail >= min(0.04, nat_trail * 0.25))
        and (out_trail_sil <= nat_trail_sil + max_added_edge_silence_ms)
        and (out_trail_zero <= nat_trail_zero + max_added_digital_zero_ms)
    )
    padding_ok = leading_pad_ok and trailing_pad_ok
    return HardChecksResult(
        length_ratio=ratio,
        length_ratio_error=err,
        length_ok=length_ok,
        leading_pad_ok=leading_pad_ok,
        trailing_pad_ok=trailing_pad_ok,
        padding_ok=padding_ok,
        finite_ok=finite_ok,
        energy_ok=energy_ok,
        all_ok=length_ok and padding_ok and finite_ok and energy_ok,
    )


def check_wav_format(path: Path, expected_sr: int = 48_000) -> tuple[bool, str]:
    """Check official submission WAV requirements: RIFF WAV container, mono, 16-bit PCM, 48 kHz."""
    try:
        info = sf.info(str(path))
    except Exception as exc:
        return False, f"unreadable:{exc}"
    if info.format != "WAV":
        return False, f"format={info.format}!=WAV"
    if info.samplerate != expected_sr:
        return False, f"samplerate={info.samplerate}!={expected_sr}"
    if info.channels != 1:
        return False, f"channels={info.channels}!=1"
    if info.subtype != "PCM_16":
        return False, f"subtype={info.subtype}!=PCM_16"
    if info.frames <= 0:
        return False, "empty_audio"
    return True, "ok"


def _log_mel_summary(audio: np.ndarray, sr: int, n_bands: int = 24) -> np.ndarray:
    """Compute active-speech log-band spectral envelope summary (mean + std + spectral slope)."""
    x = np.asarray(audio, dtype=np.float32)
    nperseg = max(256, int(round(sr * 0.025)))
    hop = max(64, int(round(sr * 0.010)))
    nfft = 1 << int(np.ceil(np.log2(nperseg)))
    if len(x) < nperseg:
        x = np.pad(x, (0, nperseg - len(x)))

    freqs, _, Z = stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, nfft=nfft)
    power = (np.abs(Z) ** 2).astype(np.float64)  # [freq_bins, n_frames]

    # Build triangular mel filterbank in [80 Hz, min(7600 Hz, sr/2)]
    f_min, f_max = 80.0, min(7600.0, sr * 0.48)
    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mels = np.linspace(mel_min, mel_max, n_bands + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)

    fb = np.zeros((n_bands, len(freqs)), dtype=np.float64)
    for i in range(n_bands):
        left, center, right = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        fb[i] = np.maximum(0.0, np.minimum(up, down))

    mel_e = np.maximum(fb @ power, 1e-10)
    log_mel = np.log(mel_e)

    # Keep only active speech frames (top 75% energy) so pauses don't bias timbre comparison
    frame_e = np.mean(mel_e, axis=0)
    thresh = float(np.percentile(frame_e, 25))
    active = log_mel[:, frame_e >= thresh]
    if active.shape[1] == 0:
        active = log_mel

    # Normalize per-frame mean to make timbre comparison volume-invariant
    active_norm = active - np.mean(active, axis=0, keepdims=True)
    mean_v = np.mean(active_norm, axis=1)
    std_v = np.std(active_norm, axis=1)
    return np.concatenate([mean_v, std_v]).astype(np.float64)


def acoustic_speaker_similarity(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sr: int,
    prof_a: Any | None = None,
    prof_b: Any | None = None,
    mel_a: np.ndarray | None = None,
    mel_b: np.ndarray | None = None,
) -> float:
    """Fast, model-free acoustic speaker-timbre + pitch consistency cosine similarity in [-1, 1]."""
    va = mel_a if mel_a is not None else _log_mel_summary(audio_a, sr)
    vb = mel_b if mel_b is not None else _log_mel_summary(audio_b, sr)
    cos = float(np.dot(va, vb) / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-10))

    # Add F0 pitch consistency term (catches pitch-shift / tape-slowdown artifacts)
    pa = prof_a if prof_a is not None else analyze_acoustics(audio_a, sr)
    pb = prof_b if prof_b is not None else analyze_acoustics(audio_b, sr)
    f0_diff_semitones = abs(12.0 * math.log2(max(pb.median_f0_hz, 40.0) / max(pa.median_f0_hz, 40.0)))
    f0_score = float(np.exp(-0.25 * (f0_diff_semitones ** 2)))
    return float(np.clip(0.80 * cos + 0.20 * f0_score, -1.0, 1.0))


def objective_quality_proxy(
    natural: np.ndarray,
    output: np.ndarray,
    sr: int,
    prof_n: Any | None = None,
    prof_o: Any | None = None,
    mel_n: np.ndarray | None = None,
    mel_o: np.ndarray | None = None,
) -> QualityBreakdown:
    """Physically grounded objective speech quality proxy (0 to 1, higher is better).

    Measures:
    - Spectral envelope preservation on active speech frames (catches phase-vocoder muffling/phasiness)
    - Transient crispness preservation (catches smeared plosives and double-triggered stops)
    - Harmonic pitch stability (catches robotic buzz and pitch wobble)
    - Waveform continuity (catches clicks, clipping, splice glitches)
    - Pause naturalness (catches abrupt dead-zero dropouts and edge padding)
    """
    prof_n = prof_n if prof_n is not None else analyze_acoustics(natural, sr)
    prof_o = prof_o if prof_o is not None else analyze_acoustics(output, sr)

    # 1. Spectral envelope preservation (active speech timbre match)
    va = mel_n if mel_n is not None else _log_mel_summary(natural, sr)
    vb = mel_o if mel_o is not None else _log_mel_summary(output, sr)
    spec_cos = float(np.dot(va, vb) / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-10))
    spectral_preservation = float(np.clip((spec_cos + 0.2) / 1.2, 0.0, 1.0))

    # 2. Transient crispness: compare 95th percentile onset sharpness (penalize smearing OR stutter)
    sharp_n = float(np.percentile(prof_n.transient_prob, 95))
    sharp_o = float(np.percentile(prof_o.transient_prob, 95))
    ratio_sharp = sharp_o / max(sharp_n, 0.05)
    # Ideal ratio near 1.0; phase vocoder smears (<0.7), bad WSOLA duplicates (>1.35)
    transient_preservation = float(np.exp(-2.2 * (ratio_sharp - 1.0) ** 2))

    # 3. Harmonic stability: compare active voiced clarity + F0 consistency
    v_n = float(np.percentile(prof_n.voiced_prob, 85))
    v_o = float(np.percentile(prof_o.voiced_prob, 85))
    v_ratio = min(1.05, v_o / max(v_n, 0.1))
    f0_semitones = abs(12.0 * math.log2(max(prof_o.median_f0_hz, 40.0) / max(prof_n.median_f0_hz, 40.0)))
    harmonic_stability = float(np.clip(0.55 * min(1.0, v_ratio) + 0.45 * np.exp(-0.20 * f0_semitones ** 2), 0.0, 1.0))

    # 4. Waveform continuity: detect harsh clicks/discontinuities and clipping
    diff_n = np.abs(np.diff(natural))
    diff_o = np.abs(np.diff(output))
    p999_n = float(np.percentile(diff_n, 99.9)) if len(diff_n) else 0.01
    p999_o = float(np.percentile(diff_o, 99.9)) if len(diff_o) else 0.01
    click_excess = max(0.0, (p999_o / max(p999_n, 1e-4)) - 1.25)
    clip_frac = float(np.mean(np.abs(output) >= 0.995))
    continuity = float(np.clip(np.exp(-1.5 * click_excess) * (1.0 - 15.0 * clip_frac), 0.0, 1.0))

    # 5. Pause naturalness: penalize dead-zero digital dropouts (runs of >= 5 ms exact zeros)
    zero_win = max(1, int(sr * 0.005))
    dead_mask = np.abs(output) < 1e-6
    if len(dead_mask) >= zero_win:
        dead_runs = np.convolve(dead_mask.astype(np.int32), np.ones(zero_win, dtype=np.int32), mode="valid")
        dead_frac = float(np.mean(dead_runs >= zero_win))
    else:
        dead_frac = 0.0
    # Also penalize excessive pause bloat (> 35% silent frames)
    bloat = max(0.0, prof_o.pause_fraction - 0.35)
    pause_naturalness = float(np.clip(1.0 - 2.5 * dead_frac - 2.0 * bloat, 0.0, 1.0))

    composite = float(
        0.30 * spectral_preservation
        + 0.22 * transient_preservation
        + 0.20 * harmonic_stability
        + 0.16 * continuity
        + 0.12 * pause_naturalness
    )
    return QualityBreakdown(
        spectral_preservation=spectral_preservation,
        transient_preservation=transient_preservation,
        harmonic_stability=harmonic_stability,
        continuity=continuity,
        pause_naturalness=pause_naturalness,
        composite=composite,
    )


class WavLMSpeakerEmbedder:
    """Local ONNX WavLM-Base-Plus speaker verification embedder (16 kHz, 512-dim cosine similarity).

    Uses the quantized ONNX export (Xenova/wavlm-base-plus-sv) of microsoft/wavlm-base-plus-sv
    (CC BY-SA 3.0 per microsoft/UniSpeech LICENSE; permits commercial use under ShareAlike),
    matching the official competition speaker similarity architecture.
    """

    def __init__(self, model_path: Path, cpu_threads: int = 4) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"WavLM ONNX model not found at {self.model_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, cpu_threads)
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        out_names = [o.name for o in self.session.get_outputs()]
        self.embed_idx = out_names.index("embeddings") if "embeddings" in out_names else len(out_names) - 1

    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim > 1:
            x = np.mean(x, axis=1).astype(np.float32)
        if sr != 16_000:
            g = math.gcd(16_000, int(sr))
            x = resample_poly(x, 16_000 // g, int(sr) // g).astype(np.float32)
        # Match preprocessor_config.json: do_normalize=False, sampling_rate=16000
        if len(x) < 4000:
            x = np.pad(x, (0, 4000 - len(x)))
        inp = x[np.newaxis, :].astype(np.float32)
        outputs = self.session.run(None, {self.input_name: inp})
        emb = np.asarray(outputs[self.embed_idx][0], dtype=np.float64)
        norm = float(np.linalg.norm(emb))
        return (emb / max(norm, 1e-12)).astype(np.float32)

    def similarity(self, audio_a: np.ndarray, sr_a: int, audio_b: np.ndarray, sr_b: int) -> float:
        ea = self.embed(audio_a, sr_a)
        eb = self.embed(audio_b, sr_b)
        return float(np.clip(np.dot(ea, eb), -1.0, 1.0))


def normalize_text(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", (text or "").lower())
    return [w.strip("'") for w in cleaned.split() if w.strip("'")]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (Levenshtein distance / reference word count)."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=np.int32)
    dp[:, 0] = np.arange(len(ref) + 1)
    dp[0, :] = np.arange(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return float(dp[len(ref), len(hyp)]) / float(len(ref))


class LocalASREvaluator:
    """Local CPU English ASR evaluator using faster-whisper tiny.en (MIT license).

    Strictly offline during inference by default (local_files_only=True); refuses to download
    weights implicitly if model_dir is empty.
    """

    def __init__(self, model_dir: Path, cpu_threads: int = 4, local_files_only: bool = True) -> None:
        from faster_whisper import WhisperModel

        model_dir = Path(model_dir)
        if local_files_only:
            if not model_dir.exists() or not any(model_dir.rglob("model.bin")):
                raise FileNotFoundError(
                    f"Local faster-whisper tiny.en model not found under {model_dir}. "
                    "Run scripts/download_models.sh first."
                )
        self.model = WhisperModel(
            "tiny.en",
            device="cpu",
            compute_type="int8",
            download_root=str(model_dir),
            cpu_threads=max(1, cpu_threads),
            local_files_only=local_files_only,
        )

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim > 1:
            x = np.mean(x, axis=1).astype(np.float32)
        if sr != 16_000:
            g = math.gcd(16_000, int(sr))
            x = resample_poly(x, 16_000 // g, int(sr) // g).astype(np.float32)
        segments, _ = self.model.transcribe(x, language="en", beam_size=1, vad_filter=False)
        return " ".join(seg.text.strip() for seg in segments).strip()

    def wer(self, audio: np.ndarray, sr: int, reference_sentence: str) -> tuple[float, str]:
        hyp = self.transcribe(audio, sr)
        return compute_wer(reference_sentence, hyp), hyp


class TempoReranker:
    """Independent per-clip candidate reranker.

    Rejects any candidate failing hard length/padding invariants, then ranks surviving
    candidates using physically grounded acoustic quality, acoustic speaker-timbre match,
    and optional local ASR WER intelligibility (zero leaderboard metric gaming).
    """

    def __init__(
        self,
        asr: LocalASREvaluator | None = None,
        neural_sv: WavLMSpeakerEmbedder | None = None,
        target_ratio: float = 1.7,
    ) -> None:
        self.asr = asr
        self.neural_sv = neural_sv
        self.target_ratio = target_ratio

    def select_best(
        self,
        natural: np.ndarray,
        sr: int,
        sentence: str,
        candidates: list[tuple[str, np.ndarray, np.ndarray, int]],
    ) -> RerankCandidate:
        # Precompute natural profile & mel envelope ONCE per clip
        prof_n = analyze_acoustics(natural, sr)
        mel_n = _log_mel_summary(natural, sr)
        nat_emb = self.neural_sv.embed(natural, sr) if self.neural_sv is not None else None

        # Stage 1: Physical acoustic + speaker-timbre + optional local neural SV (against input clip only)
        prelim: list[tuple[float, str, np.ndarray, np.ndarray, int, HardChecksResult, QualityBreakdown, float, float | None]] = []
        for name, out_audio, frame_rates, pause_count in candidates:
            checks = check_hard_invariants(natural, out_audio, sr, target_ratio=self.target_ratio)
            prof_o = analyze_acoustics(out_audio, sr)
            mel_o = _log_mel_summary(out_audio, sr)
            qual = objective_quality_proxy(natural, out_audio, sr, prof_n=prof_n, prof_o=prof_o, mel_n=mel_n, mel_o=mel_o)
            ac_sim = acoustic_speaker_similarity(natural, out_audio, sr, prof_a=prof_n, prof_b=prof_o, mel_a=mel_n, mel_b=mel_o)

            sv_sim: float | None = None
            if checks.all_ok and nat_emb is not None and self.neural_sv is not None:
                out_emb = self.neural_sv.embed(out_audio, sr)
                sv_sim = float(np.clip(np.dot(nat_emb, out_emb), -1.0, 1.0))

            base_score = 0.42 * qual.composite + 0.28 * max(0.0, ac_sim) + 0.15 * qual.transient_preservation
            if sv_sim is not None:
                base_score = 0.45 * base_score + 0.55 * max(0.0, sv_sim)
            if not checks.all_ok:
                base_score -= 2.0
            prelim.append((base_score, name, out_audio, frame_rates, pause_count, checks, qual, ac_sim, sv_sim))

        # Filter strictly to candidates passing all hard submission invariants (fail closed!)
        valid_prelim = [item for item in prelim if item[5].all_ok]
        if not valid_prelim:
            failed_names = [(item[1], item[5]) for item in prelim]
            raise RuntimeError(f"All reranker candidates failed hard submission invariants: {failed_names}")

        valid_prelim.sort(key=lambda item: item[0], reverse=True)

        # Stage 2: Optional local ASR WER intelligibility verification on top-2 finalists ONLY,
        # selecting strictly among candidates evaluated on the exact same scoring scale.
        use_asr_stage = self.asr is not None and bool(sentence.strip())
        pool = valid_prelim[:2] if use_asr_stage else valid_prelim

        scored: list[RerankCandidate] = []
        for base_score, name, out_audio, frame_rates, pause_count, checks, qual, ac_sim, sv_sim in pool:
            wer_val: float | None = None
            score = base_score
            if use_asr_stage and self.asr is not None:
                wer_val, _ = self.asr.wer(out_audio, sr, sentence)
                score = 0.78 * base_score + 0.22 * max(0.0, 1.0 - wer_val)

            scored.append(
                RerankCandidate(
                    name=name,
                    audio=out_audio,
                    frame_rates=frame_rates,
                    pause_count=pause_count,
                    hard_checks=checks,
                    quality=qual,
                    acoustic_speaker_sim=ac_sim,
                    wer=wer_val,
                    score=float(score),
                )
            )

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[0]

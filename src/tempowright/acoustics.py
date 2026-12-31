# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Acoustic frame analysis, F0 pitch estimation, interior valley finding, and room-tone synthesis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import stft


@dataclass(frozen=True)
class AcousticProfile:
    sr: int
    n_samples: int
    hop_samples: int
    n_frames: int
    rms: np.ndarray              # [n_frames] linear RMS
    rms_db: np.ndarray           # [n_frames] dB relative to peak
    transient_prob: np.ndarray   # [n_frames] in [0, 1] (plosive / onset bursts)
    voiced_prob: np.ndarray      # [n_frames] in [0, 1] (harmonic vowels & sonorants)
    fricative_prob: np.ndarray   # [n_frames] in [0, 1] (unvoiced high-ZCR fricatives)
    median_f0_hz: float          # estimated speaker pitch (75..360 Hz)
    noise_floor_rms: float       # quietest-frame RMS estimate
    pause_fraction: float        # fraction of interior frames below -28 dB


@dataclass(frozen=True)
class InteriorValley:
    sample_idx: int
    rel_pos: float
    depth_db: float
    existing_gap_ms: float


def estimate_speaker_f0(audio: np.ndarray, sr: int) -> tuple[float, np.ndarray]:
    """Estimate speaker median F0 and frame-level periodicity via normalized autocorrelation."""
    # Downsample to ~16 kHz step for fast, clean pitch autocorrelation
    decim = max(1, int(round(sr / 16_000)))
    x = audio[::decim].astype(np.float32)
    fs = sr / float(decim)

    hop = max(1, int(round(fs * 0.010)))
    win = max(64, int(round(fs * 0.032)))
    min_lag = max(2, int(fs / 380.0))
    max_lag = min(win // 2 - 1, int(fs / 70.0))

    n_frames = max(1, 1 + max(0, len(x) - win) // hop)
    periodicity = np.zeros(n_frames, dtype=np.float32)
    f0_vals: list[float] = []

    if len(x) < win or max_lag <= min_lag:
        return 165.0, periodicity

    rms_global = float(np.sqrt(np.mean(x * x) + 1e-12))
    energy_gate = max(1e-5, rms_global * 0.15)
    hann = np.hanning(win).astype(np.float32)

    # Vectorized framed autocorrelation via single batched FFT (~10x faster on CPU)
    starts = np.arange(n_frames) * hop
    valid_starts = starts[starts + win <= len(x)]
    if len(valid_starts) == 0:
        return 165.0, periodicity

    idx_mat = valid_starts[:, None] + np.arange(win)[None, :]
    frames = x[idx_mat]
    frames = frames - np.mean(frames, axis=1, keepdims=True)
    rms_f = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    active = np.flatnonzero(rms_f >= energy_gate)
    if len(active) == 0:
        return 165.0, periodicity

    wframes = frames[active] * hann[None, :]
    nfft = 1 << int(np.ceil(np.log2(2 * win)))
    spec = np.fft.rfft(wframes, n=nfft, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n=nfft, axis=1)[:, : max_lag + 1]
    ac0 = ac[:, 0]

    for row_i, frame_idx in enumerate(active):
        a0 = float(ac0[row_i])
        if a0 <= 1e-10:
            continue
        seg = ac[row_i, min_lag : max_lag + 1] / a0
        best_rel = int(np.argmax(seg))
        peak = float(seg[best_rel])
        periodicity[frame_idx] = max(0.0, min(1.0, peak))
        if peak >= 0.42:
            lag = float(min_lag + best_rel)
            if 0 < best_rel < len(seg) - 1:
                y0, y1, y2 = float(seg[best_rel - 1]), peak, float(seg[best_rel + 1])
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-8:
                    lag = lag + 0.5 * (y0 - y2) / denom
            f0 = fs / max(lag, 1.0)
            if 75.0 <= f0 <= 360.0:
                f0_vals.append(float(f0))

    median_f0 = float(np.median(f0_vals)) if f0_vals else 165.0
    return median_f0, periodicity


def analyze_acoustics(audio: np.ndarray, sr: int, hop_ms: float = 10.0) -> AcousticProfile:
    """Compute frame-level acoustic classes (transient, voiced vowel, fricative, valleys)."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=1).astype(np.float32)
    n_samples = len(x)
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    nperseg = max(hop * 2, int(round(sr * 0.025)))
    nfft = 1 << int(np.ceil(np.log2(nperseg)))

    if n_samples < nperseg:
        pad = np.pad(x, (0, nperseg - n_samples))
    else:
        pad = x

    freqs, _, Z = stft(pad, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, nfft=nfft, boundary="zeros")
    mag = np.abs(Z).astype(np.float32)  # [freq_bins, n_frames]
    n_frames = mag.shape[1]

    # Frame RMS directly from waveform aligned to STFT centers
    rms = np.zeros(n_frames, dtype=np.float32)
    zcr = np.zeros(n_frames, dtype=np.float32)
    half = nperseg // 2
    for i in range(n_frames):
        c = i * hop
        a = max(0, c - half)
        b = min(len(pad), c + half)
        seg = pad[a:b]
        if len(seg) > 1:
            rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            zcr[i] = float(np.mean(seg[:-1] * seg[1:] < 0.0))

    peak_rms = max(float(np.max(rms)), 1e-6)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-7) / peak_rms)

    # Positive log-spectral flux for transient / plosive burst detection
    log_mag = np.log1p(mag * 40.0)
    diff = np.diff(log_mag, axis=1, prepend=log_mag[:, :1])
    pos_flux = np.mean(np.maximum(diff, 0.0), axis=0)
    flux_scale = float(np.percentile(pos_flux, 95)) + 1e-6
    flux_norm = np.clip(pos_flux / flux_scale, 0.0, 1.0)

    # Energy rise spikes amplify true plosive bursts (silence -> burst onset)
    rms_rise = np.maximum(np.diff(rms_db, prepend=rms_db[0]), 0.0)
    onset_boost = np.clip((rms_rise - 3.0) / 14.0, 0.0, 1.0)
    transient_prob = np.clip(0.65 * flux_norm + 0.55 * onset_boost, 0.0, 1.0)
    # Dilate transient protection by ±1 frame (~10 ms) so stop bursts stay crisp
    if n_frames >= 3:
        transient_prob = np.maximum.reduce(
            [transient_prob, np.roll(transient_prob, 1), np.roll(transient_prob, -1)]
        )
        transient_prob[0] = flux_norm[0]
        transient_prob[-1] = flux_norm[-1]

    # Low-frequency vs high-frequency energy ratio for voicing vs fricative distinction
    low_band = (freqs >= 80.0) & (freqs <= 2600.0)
    high_band = (freqs >= 3000.0) & (freqs <= 9000.0)
    low_e = np.mean(mag[low_band] ** 2, axis=0) + 1e-12
    high_e = np.mean(mag[high_band] ** 2, axis=0) + 1e-12
    hf_ratio = high_e / (low_e + high_e)

    # Speaker F0 & autocorrelation periodicity aligned to STFT frame count
    median_f0, period_raw = estimate_speaker_f0(pad, sr)
    if len(period_raw) != n_frames:
        periodicity = np.interp(
            np.linspace(0.0, 1.0, n_frames),
            np.linspace(0.0, 1.0, max(1, len(period_raw))),
            period_raw if len(period_raw) else np.zeros(1, dtype=np.float32),
        ).astype(np.float32)
    else:
        periodicity = period_raw

    speech_mask = np.clip((rms_db + 30.0) / 18.0, 0.0, 1.0)
    voiced_prob = np.clip(
        speech_mask * (0.65 * np.clip((periodicity - 0.25) / 0.55, 0.0, 1.0) + 0.35 * (1.0 - hf_ratio)),
        0.0,
        1.0,
    )
    # Reduce voiced weight directly on strong transient bursts
    voiced_prob = np.clip(voiced_prob * (1.0 - 0.7 * transient_prob), 0.0, 1.0)

    fricative_prob = np.clip(
        speech_mask * np.clip((hf_ratio - 0.25) / 0.45, 0.0, 1.0) * (1.0 - 0.8 * voiced_prob)
        + speech_mask * np.clip((zcr - 0.14) / 0.20, 0.0, 1.0) * (1.0 - voiced_prob),
        0.0,
        1.0,
    )

    # Estimate quiet room-tone floor from bottom 8% of frames
    noise_floor_rms = float(np.percentile(rms, 8))
    # Interior pause fraction (frames inside [10%, 90%] below -28 dB)
    i0 = int(0.10 * n_frames)
    i1 = max(i0 + 1, int(0.90 * n_frames))
    interior_db = rms_db[i0:i1]
    pause_fraction = float(np.mean(interior_db < -28.0)) if len(interior_db) else 0.0

    return AcousticProfile(
        sr=sr,
        n_samples=n_samples,
        hop_samples=hop,
        n_frames=n_frames,
        rms=rms,
        rms_db=rms_db,
        transient_prob=transient_prob.astype(np.float32),
        voiced_prob=voiced_prob.astype(np.float32),
        fricative_prob=fricative_prob.astype(np.float32),
        median_f0_hz=median_f0,
        noise_floor_rms=noise_floor_rms,
        pause_fraction=pause_fraction,
    )


def find_interior_valleys(
    profile: AcousticProfile,
    min_rel: float = 0.14,
    max_rel: float = 0.86,
    min_sep_ms: float = 300.0,
    valley_db_thresh: float = -30.0,
    min_gap_ms: float = 25.0,
) -> list[InteriorValley]:
    """Find true deep interior acoustic valleys (inter-phrase silences) safe for pause expansion.

    Strictly excludes leading/trailing clip margins and shallow mid-word stop closures so
    boundary padding checks pass and words are never split mid-syllable.
    """
    n_f = profile.n_frames
    if n_f < 12:
        return []

    # Smooth RMS dB slightly (~30 ms) to find clean inter-word dips rather than single-pitch ripples
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    smooth_db = np.convolve(np.pad(profile.rms_db, 1, mode="edge"), kernel, mode="valid")

    start_f = max(4, int(round(min_rel * n_f)))
    end_f = min(n_f - 4, int(round(max_rel * n_f)))
    hop_ms = 1000.0 * profile.hop_samples / float(profile.sr)
    min_sep_frames = max(4, int(round(min_sep_ms / max(hop_ms, 1.0))))

    candidates: list[tuple[float, int, float]] = []
    for i in range(start_f, end_f):
        val = float(smooth_db[i])
        if val > valley_db_thresh:
            continue
        # Local minimum within ±2 frames AND unvoiced (never split middle of a vowel or voiced stop!)
        local_win = smooth_db[max(0, i - 2) : min(n_f, i + 3)]
        if val <= float(np.min(local_win)) + 0.3 and profile.voiced_prob[i] < 0.22:
            left = i
            while left > start_f and smooth_db[left - 1] < valley_db_thresh + 4.0:
                left -= 1
            right = i
            while right < end_f - 1 and smooth_db[right + 1] < valley_db_thresh + 4.0:
                right += 1
            gap_ms = (right - left + 1) * hop_ms
            if gap_ms >= min_gap_ms:
                candidates.append((val, i, gap_ms))

    # Greedily pick deepest well-separated valleys
    candidates.sort(key=lambda item: item[0])
    chosen: list[InteriorValley] = []
    chosen_frames: list[int] = []
    for depth_db, frame_idx, gap_ms in candidates:
        if any(abs(frame_idx - cf) < min_sep_frames for cf in chosen_frames):
            continue
        chosen_frames.append(frame_idx)
        sample_idx = min(profile.n_samples - 1, max(1, frame_idx * profile.hop_samples))
        chosen.append(
            InteriorValley(
                sample_idx=sample_idx,
                rel_pos=sample_idx / float(max(profile.n_samples, 1)),
                depth_db=depth_db,
                existing_gap_ms=gap_ms,
            )
        )

    chosen.sort(key=lambda v: v.sample_idx)
    return chosen


def synthesize_room_tone(
    audio: np.ndarray,
    sr: int,
    n_samples: int,
    seed: int = 0,
    max_rms: float = 0.0022,
) -> np.ndarray:
    """Synthesize subtle room-tone matching the clip's own quiet noise floor.

    Avoids dead digital zero-dropouts (which degrade UTMOS22 and sound gated to listeners)
    while staying well below speech energy.
    """
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)

    x = np.asarray(audio, dtype=np.float32)
    win = min(len(x), max(256, int(sr * 0.025)))
    if len(x) < win * 2:
        rng = np.random.default_rng(seed)
        return rng.normal(0.0, 2e-4, size=n_samples).astype(np.float32)

    # Extract spectral envelope from the quietest frames of the recording
    hop = max(64, win // 2)
    frames = [x[i : i + win] for i in range(0, len(x) - win + 1, hop)]
    rms_list = np.array([float(np.sqrt(np.mean(f * f) + 1e-12)) for f in frames])
    k = max(1, int(round(0.08 * len(frames))))
    quiet_idx = np.argsort(rms_list)[:k]

    target_rms = float(np.median(rms_list[quiet_idx]))
    # Keep room tone quiet & subtle (between -72 dBFS and max_rms ~ -53 dBFS)
    target_rms = float(np.clip(target_rms * 0.85, 1.5e-4, max_rms))

    hann = np.hanning(win).astype(np.float32)
    avg_mag = np.mean([np.abs(np.fft.rfft(frames[i] * hann)) for i in quiet_idx], axis=0)
    avg_mag = np.maximum(avg_mag, 1e-7)

    # Shape white noise in frequency domain to match the quiet room spectrum
    rng = np.random.default_rng(seed)
    nfft = 1 << int(np.ceil(np.log2(max(win, n_samples))))
    noise = rng.normal(0.0, 1.0, size=nfft).astype(np.float32)
    noise_spec = np.fft.rfft(noise)
    freqs_src = np.linspace(0.0, 1.0, len(avg_mag))
    freqs_dst = np.linspace(0.0, 1.0, len(noise_spec))
    env = np.interp(freqs_dst, freqs_src, avg_mag).astype(np.float32)
    shaped = np.fft.irfft(noise_spec * env, n=nfft)[:n_samples].astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(shaped * shaped) + 1e-12))
    return (shaped * (target_rms / cur_rms)).astype(np.float32)

# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Time-scale modification kernels: Pitch-Synchronous Non-Uniform WSOLA & baselines.

All implementations are pure NumPy/SciPy under MPL-2.0 with zero GPL or non-commercial
dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import istft, stft

from .acoustics import synthesize_room_tone


@dataclass(frozen=True)
class PauseEvent:
    """Interior micro-pause to insert at a verified low-energy acoustic valley."""
    src_sample: int
    duration_samples: int
    reason: str = "phrase_boundary"


def _periodic_hann(win_len: int) -> np.ndarray:
    """Periodic Hann window with exact 50% COLA unity overlap."""
    n = np.arange(win_len, dtype=np.float32)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(win_len))).astype(np.float32)


def _best_wsola_offset(
    x: np.ndarray,
    ref_start: int,
    nominal_start: int,
    win_len: int,
    search_radius: int,
) -> int:
    """Find source offset near nominal_start maximizing waveform correlation with ref continuation."""
    n = len(x)
    max_start = max(0, n - win_len)
    nominal_start = int(np.clip(nominal_start, 0, max_start))
    ref_start = int(np.clip(ref_start, 0, max_start))
    if search_radius <= 0 or max_start == 0:
        return nominal_start

    lo = max(0, nominal_start - search_radius)
    hi = min(max_start, nominal_start + search_radius)
    if hi <= lo:
        return nominal_start

    # Subsample comparison by stride 3 at 48 kHz for fast CPU execution while preserving pitch phase
    stride = 3 if win_len >= 900 else (2 if win_len >= 500 else 1)
    ref = x[ref_start : ref_start + win_len : stride]
    ref_norm = float(np.sqrt(np.dot(ref, ref) + 1e-10))
    if ref_norm < 1e-5:
        return nominal_start

    # Extract search slice and compute sliding correlation via FFT
    seg_end = hi + win_len
    cand_slice = x[lo:seg_end:stride]
    m = len(ref)
    n_cands = len(cand_slice) - m + 1
    if n_cands <= 1:
        return nominal_start

    nfft = 1 << int(np.ceil(np.log2(len(cand_slice) + m)))
    corr = np.fft.irfft(
        np.fft.rfft(cand_slice, n=nfft) * np.conj(np.fft.rfft(ref, n=nfft)),
        n=nfft,
    )[:n_cands]

    # Normalized cosine similarity via cumulative squared energy
    csum = np.concatenate(([0.0], np.cumsum(cand_slice.astype(np.float64) ** 2)))
    cand_e = np.maximum(csum[m : m + n_cands] - csum[:n_cands], 1e-10)
    score = corr / (np.sqrt(cand_e) * ref_norm)

    # Tiny parabolic preference toward nominal_start to prevent drift in quiet regions
    nom_rel = (nominal_start - lo) / float(stride)
    offsets = np.arange(n_cands, dtype=np.float64)
    penalty = 0.015 * ((offsets - nom_rel) / max(1.0, search_radius / float(stride))) ** 2
    best_rel = int(np.argmax(score - penalty))
    return int(np.clip(lo + best_rel * stride, 0, max_start))


def _synthesize_segment_nonuniform_wsola(
    x: np.ndarray,
    sr: int,
    rate_per_sample: np.ndarray,
    target_len: int,
    f0_hz: float = 165.0,
    transient_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Pitch-synchronous, transient-protected non-uniform WSOLA on one contiguous audio segment."""
    n_in = len(x)
    target_len = max(1, int(target_len))
    if n_in == 0:
        return np.zeros(target_len, dtype=np.float32)
    if target_len == n_in:
        return x.astype(np.float32).copy()
    if n_in < 128 or target_len < 128:
        idx = np.linspace(0.0, max(0, n_in - 1), target_len)
        return np.interp(idx, np.arange(n_in), x).astype(np.float32)

    # Adapt window & search radius to speaker pitch period T0
    t0_samples = sr / float(np.clip(f0_hz, 75.0, 360.0))
    win_len = int(round(2.5 * t0_samples))
    win_min = int(round(sr * 0.018))
    win_max = int(round(sr * 0.032))
    win_len = int(np.clip(win_len, win_min, win_max))
    win_len = min(win_len, max(64, n_in - 2))
    if win_len % 2 == 1:
        win_len -= 1
    hs = max(32, win_len // 2)
    search_radius = int(np.clip(round(0.75 * t0_samples), int(sr * 0.004), int(sr * 0.011)))

    # Map source frame starts [0 .. max_src] monotonically onto output frame starts [0 .. final_out_pos]
    # so nominal_src never hits max_src prematurely and repeats the trailing quiet tail.
    max_src = max(0, n_in - win_len)
    final_out_pos = max(0, target_len - win_len)
    rates = np.asarray(rate_per_sample, dtype=np.float64)
    if len(rates) != n_in:
        rates = np.interp(
            np.linspace(0.0, 1.0, n_in),
            np.linspace(0.0, 1.0, max(1, len(rates))),
            rates if len(rates) else np.ones(1),
        )
    rates = np.clip(rates, 0.85, 2.60)
    span_in = max(1, max_src)
    rates_span = rates[:span_in].copy()
    if final_out_pos > span_in:
        excess = np.maximum(rates_span - 1.0, 0.0)
        excess_sum = float(np.sum(excess))
        if excess_sum > 1e-6:
            rates_span = 1.0 + excess * ((final_out_pos - span_in) / excess_sum)
        else:
            rates_span = np.full(span_in, final_out_pos / float(span_in), dtype=np.float64)
    else:
        rates_span = rates_span * (final_out_pos / max(float(np.sum(rates_span)), 1e-9))

    cum_out = np.concatenate(([0.0], np.cumsum(rates_span)))
    if cum_out[-1] > 1e-9:
        cum_out = cum_out * (final_out_pos / cum_out[-1])

    window = _periodic_hann(win_len)
    # Left-anchored flat-top window for frame 0 (unity gain from sample 0..hs -> zero boundary taper!)
    lead_window = window.copy()
    lead_window[:hs] = 1.0
    # Right-anchored flat-top window for final frame (unity gain through trailing sample)
    trail_window = window.copy()
    trail_window[hs:] = 1.0

    out = np.zeros(target_len + win_len, dtype=np.float64)
    norm = np.zeros(target_len + win_len, dtype=np.float64)

    n_steps = max(1, int(np.ceil(max(0, target_len - win_len) / float(hs))) + 1)

    # First frame anchored exactly at sample 0 with unity leading half -> zero edge padding distortion
    prev_src = 0
    out[:win_len] += x[:win_len] * lead_window
    norm[:win_len] += lead_window

    for step in range(1, n_steps):
        out_pos = step * hs
        if out_pos >= final_out_pos:
            break
        nominal_src = int(np.searchsorted(cum_out, out_pos, side="left"))
        nominal_src = int(np.clip(nominal_src, 0, max_src))

        ref_src = min(max_src, prev_src + hs)
        local_search = search_radius
        if rates_span[min(nominal_src, len(rates_span) - 1)] <= 1.01:
            local_search = 0
        elif transient_mask is not None and transient_mask[min(nominal_src + hs // 2, n_in - 1)]:
            local_search = min(local_search, max(8, int(sr * 0.002)))
        src_pos = _best_wsola_offset(x, ref_src, nominal_src, win_len, local_search)

        frame = x[src_pos : src_pos + win_len]
        out[out_pos : out_pos + win_len] += frame * window
        norm[out_pos : out_pos + win_len] += window
        prev_src = src_pos

    # Anchor final frame explicitly at target_len - win_len with unity trailing half so the tail is never truncated
    if final_out_pos > 0:
        out[final_out_pos : final_out_pos + win_len] += x[max_src : max_src + win_len] * trail_window
        norm[final_out_pos : final_out_pos + win_len] += trail_window

    valid = norm[:target_len] > 1e-4
    result = np.zeros(target_len, dtype=np.float32)
    result[valid] = (out[:target_len][valid] / norm[:target_len][valid]).astype(np.float32)
    return result


def _compute_active_margin_samples(x: np.ndarray, sr: int, db_thresh: float = -28.0) -> tuple[int, int]:
    """Compute leading and trailing margin sample counts to preserve at exact 1.00x pass-through.

    Guarantees that leading/trailing quiet consonant releases or trim pads never stretch
    and trigger competition boundary-padding rejections on any clip.
    """
    n = len(x)
    min_margin = int(round(sr * 0.020))  # 20 ms minimum boundary anchor
    max_margin = n // 6                  # never lock more than 1/6 of the clip on either side
    if max_margin <= min_margin:
        return 0, 0

    step = max(1, int(round(sr * 0.005)))
    n_blocks = n // step
    if n_blocks < 8:
        return min_margin, min_margin

    blocks = x[: n_blocks * step].reshape(n_blocks, step)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
    peak = float(np.max(rms))
    if peak < 1e-6:
        return min_margin, min_margin
    thresh = peak * (10.0 ** (db_thresh / 20.0))
    active = np.flatnonzero(rms >= thresh)
    if len(active) < 2:
        return min_margin, min_margin

    buf = int(round(sr * 0.015))  # 15 ms safety buffer past first/last active block
    lead_n = int(np.clip(int(active[0]) * step + buf, min_margin, max_margin))
    trail_blocks = (n_blocks - 1) - int(active[-1])
    trail_n = int(np.clip(trail_blocks * step + buf, min_margin, max_margin))
    return lead_n, trail_n


def _filter_core_pauses(
    core_n: int,
    sr: int,
    target_core: int,
    pause_events: list[PauseEvent],
) -> list[PauseEvent]:
    """Apply the exact interior-margin, budget-cap, and non-overlap rules to core pauses."""
    margin = max(int(sr * 0.12), int(core_n * 0.10))
    valid_pauses = sorted(
        [
            p
            for p in pause_events
            if margin < p.src_sample < (core_n - margin) and p.duration_samples > 0
        ],
        key=lambda p: p.src_sample,
    )

    max_total_pause = int(max(0, (target_core - int(1.12 * core_n)) * 0.55))
    total_pause = sum(p.duration_samples for p in valid_pauses)
    if total_pause > max_total_pause and total_pause > 0:
        scale = max_total_pause / float(total_pause)
        valid_pauses = [
            PauseEvent(
                src_sample=p.src_sample,
                duration_samples=max(0, int(round(p.duration_samples * scale))),
                reason=p.reason,
            )
            for p in valid_pauses
        ]
        valid_pauses = [p for p in valid_pauses if p.duration_samples >= int(sr * 0.025)]

    # Guard against degenerate overlapping cut points
    cut_points = [0] + [p.src_sample for p in valid_pauses] + [core_n]
    speech_chunks = [(a, b) for a, b in zip(cut_points[:-1], cut_points[1:]) if b > a]
    if len(speech_chunks) != len(valid_pauses) + 1:
        return []
    return valid_pauses


def resolve_effective_pauses(
    audio: np.ndarray,
    sr: int,
    target_samples: int,
    pause_events: list[PauseEvent],
) -> list[PauseEvent]:
    """Return the exact pause events (in original audio sample coordinates) that nonuniform_ps_wsola will apply."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=1).astype(np.float32)
    n_in = len(x)
    target_samples = max(1, int(target_samples))
    if n_in == 0 or not pause_events:
        return []

    lead_n, trail_n = _compute_active_margin_samples(x, sr)
    core_n = n_in - lead_n - trail_n
    target_core = target_samples - lead_n - trail_n
    use_margin_split = (
        lead_n > 0
        and trail_n > 0
        and core_n >= int(sr * 0.25)
        and target_core > core_n
    )
    if use_margin_split:
        core_pauses = [
            PauseEvent(src_sample=p.src_sample - lead_n, duration_samples=p.duration_samples, reason=p.reason)
            for p in pause_events
            if lead_n < p.src_sample < (n_in - trail_n)
        ]
        applied_core = _filter_core_pauses(core_n, sr, target_core, core_pauses)
        return [
            PauseEvent(src_sample=p.src_sample + lead_n, duration_samples=p.duration_samples, reason=p.reason)
            for p in applied_core
        ]
    return _filter_core_pauses(n_in, sr, target_samples, pause_events)


def nonuniform_ps_wsola(
    audio: np.ndarray,
    sr: int,
    frame_rates: np.ndarray,
    hop_samples: int,
    pause_events: list[PauseEvent],
    target_samples: int,
    f0_hz: float = 165.0,
    transient_prob: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Apply Teacher Tempo: non-uniform pitch-synchronous WSOLA + room-tone interior pauses.

    Uses a Boundary-Preserving Core/Margin Split: leading and trailing quiet margins are
    preserved at exact 1.00x pass-through and crossfaded smoothly into the stretched interior
    speech core. Guarantees exact target_samples length and zero boundary silence inflation.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=1).astype(np.float32)
    n_in = len(x)
    target_samples = max(1, int(target_samples))
    if n_in == 0:
        return np.zeros(target_samples, dtype=np.float32)

    # Boundary-Preserving Core/Margin Split: keep leading & trailing margins untouched at 1.00x
    lead_n, trail_n = _compute_active_margin_samples(x, sr)
    core_n = n_in - lead_n - trail_n
    target_core = target_samples - lead_n - trail_n
    use_margin_split = (
        lead_n > 0
        and trail_n > 0
        and core_n >= int(sr * 0.25)
        and target_core > core_n
    )
    if use_margin_split:
        core_x = x[lead_n : n_in - trail_n]
        core_pauses = [
            PauseEvent(src_sample=p.src_sample - lead_n, duration_samples=p.duration_samples, reason=p.reason)
            for p in pause_events
            if lead_n < p.src_sample < (n_in - trail_n)
        ]
        # Slice frame_rates & transient_prob proportionally to core span
        f0 = int(round(lead_n / float(max(hop_samples, 1))))
        f1 = max(f0 + 2, int(round((n_in - trail_n) / float(max(hop_samples, 1)))))
        core_rates = frame_rates[min(f0, max(0, len(frame_rates) - 1)) : min(f1, len(frame_rates))]
        if len(core_rates) < 2:
            core_rates = frame_rates
        core_trans = (
            transient_prob[min(f0, max(0, len(transient_prob) - 1)) : min(f1, len(transient_prob))]
            if transient_prob is not None and len(transient_prob) > 0
            else None
        )
        stretched_core = _nonuniform_ps_wsola_core(
            core_x,
            sr=sr,
            frame_rates=core_rates,
            hop_samples=hop_samples,
            pause_events=core_pauses,
            target_samples=target_core,
            f0_hz=f0_hz,
            transient_prob=core_trans,
            seed=seed,
            room_tone_ref=x,
        )
        out = np.concatenate([x[:lead_n], stretched_core, x[n_in - trail_n :]]).astype(np.float32)
        # Apply tiny 4 ms seam smoothing strictly inside the core side of each splice (leaves edges untouched)
        seam = min(int(round(sr * 0.004)), max(8, len(stretched_core) // 8))
        if seam >= 8:
            # Left seam between lead_n-1 and lead_n
            ramp = np.linspace(0.0, 1.0, seam, dtype=np.float32)
            out[lead_n : lead_n + seam] = (
                x[lead_n : lead_n + seam] * (1.0 - ramp) + stretched_core[:seam] * ramp
            )
            # Right seam before trailing margin
            r_start = target_samples - trail_n - seam
            out[r_start : r_start + seam] = (
                stretched_core[-seam:] * (1.0 - ramp) + x[n_in - trail_n - seam : n_in - trail_n] * ramp
            )
        out = out - float(np.mean(out))
        peak = float(np.max(np.abs(out))) if len(out) else 0.0
        if peak > 0.97:
            out = out * (0.97 / peak)
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    return _nonuniform_ps_wsola_core(
        x,
        sr=sr,
        frame_rates=frame_rates,
        hop_samples=hop_samples,
        pause_events=pause_events,
        target_samples=target_samples,
        f0_hz=f0_hz,
        transient_prob=transient_prob,
        seed=seed,
        room_tone_ref=x,
    )


def _nonuniform_ps_wsola_core(
    x: np.ndarray,
    sr: int,
    frame_rates: np.ndarray,
    hop_samples: int,
    pause_events: list[PauseEvent],
    target_samples: int,
    f0_hz: float = 165.0,
    transient_prob: np.ndarray | None = None,
    seed: int = 0,
    room_tone_ref: np.ndarray | None = None,
) -> np.ndarray:
    """Core non-uniform pitch-synchronous WSOLA + room-tone interior pauses on a contiguous core."""
    n_in = len(x)
    target_samples = max(1, int(target_samples))
    if n_in == 0:
        return np.zeros(target_samples, dtype=np.float32)
    rt_ref = room_tone_ref if room_tone_ref is not None else x

    # Upsample frame_rates & transient_prob to sample grid
    sample_positions = np.arange(n_in, dtype=np.float64) / float(max(hop_samples, 1))
    frame_idx = np.arange(len(frame_rates), dtype=np.float64)
    rate_samples = np.interp(sample_positions, frame_idx, np.asarray(frame_rates, dtype=np.float64))

    trans_mask: np.ndarray | None = None
    if transient_prob is not None and len(transient_prob) > 0:
        tp_s = np.interp(sample_positions, np.arange(len(transient_prob)), transient_prob)
        trans_mask = tp_s >= 0.62

    # Filter pause events using the single canonical core pause policy
    valid_pauses = _filter_core_pauses(n_in, sr, target_samples, pause_events)

    # Split input waveform into contiguous speech chunks separated by interior pause valleys
    cut_points = [0] + [p.src_sample for p in valid_pauses] + [n_in]
    speech_chunks: list[tuple[int, int]] = [(a, b) for a, b in zip(cut_points[:-1], cut_points[1:]) if b > a]

    # Allocate added speech stretch proportionally to each chunk's excess stretch weight (> 1.0)
    # so edge-locked 1.0x boundary chunks are never over-allocated extra stretch.
    fade_len = int(round(sr * 0.014))  # 14 ms raised-cosine crossfade per pause boundary
    total_pause_net = sum(p.duration_samples for p in valid_pauses)
    speech_budget = target_samples - total_pause_net
    extra_budget = max(0, speech_budget - n_in)

    chunk_excess = [float(np.sum(np.maximum(rate_samples[a:b] - 1.0, 0.0))) for a, b in speech_chunks]
    total_ex = sum(chunk_excess)
    if extra_budget > 0 and total_ex > 1e-6:
        raw_targets = [
            (b - a) + int(round(extra_budget * (w / total_ex)))
            for (a, b), w in zip(speech_chunks, chunk_excess)
        ]
    else:
        chunk_lens = [b - a for a, b in speech_chunks]
        raw_targets = [
            max(64, int(round(speech_budget * (cl / float(max(n_in, 1))))))
            for cl in chunk_lens
        ]

    # Reconcile integer rounding drift onto the longest speech chunk so sum == speech_budget exactly
    drift = speech_budget - sum(raw_targets)
    if drift != 0:
        longest_idx = int(np.argmax(raw_targets))
        raw_targets[longest_idx] = max(64, raw_targets[longest_idx] + drift)

    stretched_chunks: list[np.ndarray] = []
    for (a, b), t_len in zip(speech_chunks, raw_targets):
        seg = x[a:b]
        seg_rates = rate_samples[a:b]
        seg_trans = trans_mask[a:b] if trans_mask is not None else None
        stretched_chunks.append(
            _synthesize_segment_nonuniform_wsola(
                seg,
                sr=sr,
                rate_per_sample=seg_rates,
                target_len=t_len,
                f0_hz=f0_hz,
                transient_mask=seg_trans,
            )
        )

    if not valid_pauses:
        out = stretched_chunks[0]
    else:
        # Crossfade stretched chunks with room-tone-matched interior micro-pauses
        pieces: list[np.ndarray] = [stretched_chunks[0]]
        for idx, pause in enumerate(valid_pauses):
            nxt = stretched_chunks[idx + 1]
            prev = pieces[-1]
            cf = min(fade_len, len(prev) // 4, len(nxt) // 4, max(16, pause.duration_samples // 2))
            # Room tone length = pause.duration_samples + 2*cf so overlap-add preserves exact total length
            rt = synthesize_room_tone(rt_ref, sr, pause.duration_samples + 2 * cf, seed=seed + idx * 97)
            ramp_up = (0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, cf, dtype=np.float32))).astype(np.float32)
            ramp_dn = 1.0 - ramp_up

            # Crossfade out of previous chunk into room tone
            prev_mod = prev.copy()
            prev_mod[-cf:] = prev_mod[-cf:] * ramp_dn + rt[:cf] * ramp_up
            pieces[-1] = prev_mod

            # Middle pure room-tone interior
            mid = rt[cf : cf + pause.duration_samples]
            pieces.append(mid)

            # Crossfade from room tone into next chunk
            nxt_mod = nxt.copy()
            nxt_mod[:cf] = rt[cf + pause.duration_samples :] * ramp_dn + nxt_mod[:cf] * ramp_up
            pieces.append(nxt_mod)

        out = np.concatenate(pieces)

    # Exact final length reconciliation (within ±1-2 samples from crossfade rounding)
    if len(out) > target_samples:
        out = out[:target_samples]
    elif len(out) < target_samples:
        # Never pad with silence; micro-resample last interior 40 ms slightly to exact sample count
        deficit = target_samples - len(out)
        if len(out) > 256:
            mid = len(out) // 2
            span = min(len(out) // 4, max(64, deficit * 4))
            seg = out[mid : mid + span]
            resampled = np.interp(
                np.linspace(0.0, len(seg) - 1, span + deficit),
                np.arange(len(seg)),
                seg,
            ).astype(np.float32)
            out = np.concatenate([out[:mid], resampled, out[mid + span :]])
        else:
            out = np.interp(
                np.linspace(0.0, max(0, len(out) - 1), target_samples),
                np.arange(len(out)),
                out,
            ).astype(np.float32)

    # Remove DC offset and soft-limit safely below 0 dBFS
    out = out - float(np.mean(out))
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.97:
        out = out * (0.97 / peak)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def uniform_wsola(audio: np.ndarray, sr: int, factor: float = 1.7) -> np.ndarray:
    """Length-corrected uniform WSOLA baseline (mirrors DrivenData reference baseline)."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=1).astype(np.float32)
    target_samples = max(1, int(round(len(x) * factor)))
    # Fixed 22 ms window, uniform stretch curve = 1.7 everywhere, zero pauses, no transient protection
    rates = np.full(len(x), float(factor), dtype=np.float64)
    return _synthesize_segment_nonuniform_wsola(
        x,
        sr=sr,
        rate_per_sample=rates,
        target_len=target_samples,
        f0_hz=115.0,  # fixed ~22 ms window
        transient_mask=None,
    )


def uniform_phase_vocoder(audio: np.ndarray, sr: int, factor: float = 1.7) -> np.ndarray:
    """Standard STFT phase vocoder uniform time-stretch baseline (exact 1.700x length)."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=1).astype(np.float32)
    n_in = len(x)
    target_samples = max(1, int(round(n_in * factor)))
    if n_in < 64:
        return np.interp(np.linspace(0.0, max(0, n_in - 1), target_samples), np.arange(n_in), x).astype(np.float32)

    max_nperseg = 2048 if sr >= 44_100 else 1024
    # Clamp STFT window cleanly to a power of 2 <= n_in so short clips (e.g. 300-1200 samples) never raise ValueError
    pow2 = 1 << max(6, n_in.bit_length() - 1)
    nperseg = min(max_nperseg, pow2)
    hop = max(16, nperseg // 4)
    _, _, Z = stft(x, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg - hop)
    n_bins, n_frames = Z.shape
    if n_frames < 2:
        return np.interp(np.linspace(0.0, max(0, n_in - 1), target_samples), np.arange(n_in), x).astype(np.float32)

    out_frames = max(2, int(round((n_frames - 1) * factor)) + 1)
    time_steps = np.linspace(0.0, n_frames - 1.0001, out_frames)

    omega = 2.0 * np.pi * hop * np.arange(n_bins) / float(nperseg)
    phase_acc = np.angle(Z[:, 0]).astype(np.float64)
    Z_out = np.zeros((n_bins, out_frames), dtype=np.complex128)

    for idx, t in enumerate(time_steps):
        i0 = int(np.floor(t))
        i1 = min(n_frames - 1, i0 + 1)
        frac = t - i0
        mag = (1.0 - frac) * np.abs(Z[:, i0]) + frac * np.abs(Z[:, i1])
        if idx == 0:
            Z_out[:, idx] = mag * np.exp(1j * phase_acc)
        else:
            dphi = np.angle(Z[:, i1]) - np.angle(Z[:, i0]) - omega
            dphi = dphi - 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
            phase_acc = phase_acc + omega + dphi
            Z_out[:, idx] = mag * np.exp(1j * phase_acc)

    _, y = istft(Z_out, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg - hop)
    y = np.asarray(y, dtype=np.float32)
    if len(y) != target_samples:
        y = np.interp(
            np.linspace(0.0, max(0, len(y) - 1), target_samples),
            np.arange(len(y)),
            y,
        ).astype(np.float32)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.97:
        y = y * (0.97 / peak)
    return np.clip(y, -1.0, 1.0).astype(np.float32)

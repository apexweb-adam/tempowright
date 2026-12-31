# TempoWright Measured Benchmarks (`BENCHMARKS.md`)

> **Dataset evaluated**: `SYNTHETIC_SAMPLE_DATASET (Piper PD/CC0/CC-BY-4.0 voices, NOT official MDC data)`
> **Evaluation protocol**: `TeacherTempoModel` fitted strictly on the 2-speaker `dev/` split after automatic noisy-pair filtering, then evaluated clip-by-clip independently on the held-out unseen-speaker `test/` split (18 CEFR A1-C2 sentences, 48 kHz mono 16-bit PCM WAV, CPU-only, niced).

## 1. Training Pair Quality Filter & Model Fit

- Total dev pairs scanned: **38**
- Clean pairs kept for fitting: **36**
- Noisy/outlier pairs rejected: **2** (`{"extreme_slow_ratio": 2}`)
- Model fit wall time (3-fold ensemble checkpoints on CPU): **4.62 s**
- Natural input sanity on held-out split: ASR WER = **0.0960**, WavLM SV (natural vs slow ref) = **0.9646**

## 2. Held-Out Unseen-Speaker Results (Target Ratio = 1.700x)

| Method | Mean Ratio Err vs 1.7x | Max Ratio Err | Internal Edge-Silence Check (<=12 ms added) | WavLM SV (vs Slow Ref) | WavLM SV (vs Natural) | Local ASR WER | Objective Quality Proxy | Transient Score | Avg Pauses/Clip | CPU RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform Phase Vocoder (1.7x) | 0.00000 | 0.00000 | 11.1% | 0.9266 | 0.9413 | 0.1381 | 0.9528 | 0.9539 | 0.00 | 0.023x |
| Uniform WSOLA (1.7x, length-corrected) | 0.00000 | 0.00000 | 38.9% | 0.9550 | 0.9705 | 0.1487 | 0.9531 | 0.9630 | 0.00 | 0.012x |
| TempoWright Teacher Tempo (single DSP) | 0.00000 | 0.00000 | 100.0% | 0.9553 | 0.9694 | 0.1102 | 0.9665 | 0.9571 | 1.67 | 0.054x |
| TempoWright + Acoustic/ASR Rerank (no WavLM) | 0.00000 | 0.00000 | 100.0% | 0.9543 | 0.9676 | 0.1182 | 0.9704 | 0.9628 | 0.78 | 0.354x |
| **TempoWright + Full Local Rerank (WavLM + ASR)** | 0.00000 | 0.00000 | 100.0% | 0.9563 | 0.9707 | 0.1080 | 0.9695 | 0.9620 | 0.83 | 0.683x |

## 3. Breakdown by CEFR Difficulty Level (TempoWright + Rerank vs Uniform WSOLA)

| CEFR | Clips | TempoWright WavLM SV | Uniform WSOLA WavLM SV | TempoWright WER | Uniform WSOLA WER | TempoWright Quality | Uniform WSOLA Quality | Avg Pauses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 3 | 0.9575 | 0.9687 | 0.1250 | 0.1250 | 0.9882 | 0.9467 | 0.67 |
| A2 | 3 | 0.9617 | 0.9698 | 0.0000 | 0.0000 | 0.9590 | 0.9020 | 0.67 |
| B1 | 3 | 0.9707 | 0.9658 | 0.0000 | 0.0000 | 0.9713 | 0.9882 | 1.33 |
| B2 | 3 | 0.9812 | 0.9813 | 0.0333 | 0.0667 | 0.9575 | 0.9746 | 1.00 |
| C1 | 3 | 0.8859 | 0.8704 | 0.1414 | 0.2247 | 0.9776 | 0.9366 | 1.33 |
| C2 | 3 | 0.9811 | 0.9740 | 0.3485 | 0.4758 | 0.9633 | 0.9702 | 0.00 |

## 4. Measurement Method & Evaluators (100% Local, Commercially Permissive)

- **Duration Ratio Error**: `|len(output) / len(natural) - 1.700|` measured on untrimmed output samples (matches Discourse Topic #107).
- **Internal Edge-Silence Check (`<=12 ms` added)**: Our strict local boundary guard (`metrics.py`) requires leading and trailing 30 ms energy retention relative to natural boundaries, at most `12 ms` of added relative edge silence (`-32 dB` vs natural reference peak RMS), and at most `8 ms` of added leading/trailing digital zeros (`|x| < 1e-4`). Note that this internal check is intentionally stricter than the official competition padding check: in the public DrivenData reference benchmark, length-corrected uniform WSOLA passed the official check on the public leaderboard (`0.9088` `speaker_sim`).
- **Speaker Similarity (`WavLM SV`)**: Local `onnxruntime` inference with `Xenova/wavlm-base-plus-sv` (`model_quantized.onnx`, quantized ONNX export of `microsoft/wavlm-base-plus-sv`, CC BY-SA 3.0 per `microsoft/UniSpeech` LICENSE — commercial use permitted under ShareAlike), 16 kHz, 512-dim L2-normalized cosine similarity.
- **Local ASR WER**: Local CPU `faster-whisper` (`tiny.en`, int8, MIT license) Word Error Rate against the ground-truth sentence.
- **Objective Quality Proxy**: Physically grounded composite (0 to 1) combining active-speech log-mel spectral envelope preservation, onset transient sharpness preservation, F0/harmonic stability, waveform click/clip continuity, and interior pause naturalness.
- **CPU RTF**: Wall-clock processing seconds divided by input clip duration on shared CPU (niced). Note: `tempowright_reranked` includes 4-candidate synthesis + local ASR verification per clip; `tempowright_single` runs pure DSP with zero neural overhead.

## 5. Honest Limits & Next Step on Official MDC Data

- **Synthetic sample caveat**: These numbers are measured on the clearly labelled synthetic Piper sample set (`data/sample_synthetic/`), NOT the official signed-in Mozilla Data Collective dataset. Synthetic speech has cleaner room floors and slightly higher baseline WSOLA coherence than spontaneous classroom microphones.
- **UTMOS22 local scoring**: Official `score_dev.py` + `utmos22_strong_step7459_v1.pt` is provided behind the signed-in MDC data page; once official `data/raw/` and `scoring/` files are placed into the repo, re-run `tempowright fit`, `tempowright transform`, and official `scoring/score_dev.py` to log official dev `speaker_sim` and `capped_utmos_ratio` before uploading `submission.zip`.
- **Human listening gate**: Because final prizes are chosen by human listeners across Naturalness, Clarity, Voice match, and Suitability for B1 learners, always audit top candidate clips privately in gitignored `demo_local/index.html` before locking the single final submission.

# TempoWright

**Live Interactive Listening Studio (10-second A/B demo, zero install, zero API keys):**  
**[https://apexweb-adam.github.io/tempowright/](https://apexweb-adam.github.io/tempowright/)**

> **Teacher Tempo**: Acoustic-linguistic non-uniform speech slowing for **Mozilla Data Collective / DrivenData #91 ("Speaking Fast and Slow")**.  
> License: **Mozilla Public License 2.0 (MPL-2.0)** · 100% local CPU execution · Zero hosted model APIs · Zero non-commercial weights.

---

## 10-Second One-Click Judge Magic

Open **[https://apexweb-adam.github.io/tempowright/](https://apexweb-adam.github.io/tempowright/)** (or open `demo/index.html` locally in any browser with zero setup) and click **Compare A/B/C** or press `1 / 2 / 3 / 4`:

- Compare **Natural (1.0x)**, **Uniform Phase Vocoder (1.7x)**, **Uniform WSOLA (1.7x)**, and **TempoWright Teacher Tempo (1.7x)** across 6 unseen-speaker CEFR A1-C2 sentences.
- Inspect the **Word-Level Teacher Tempo Allocation** and live non-uniform timing curve `alpha(t)` showing lengthened content words, short closed-class function words, phrase-boundary markers, synchronized playhead, waveform envelope comparison, and per-clip measured metrics.
- Switch to **Blind A/B Ear Test** to audition anonymized 1.7x clips against the Natural (1.0x) voice anchor using keyboard shortcuts (`R / A / B` to listen, `Q / W / E` to vote), reveal the unblinded tally, and export picks as JSON for final human-ear clip selection.
- All bundled demo audio uses redistributable **CC0** synthetic speech (`en_US-joe-medium`, OHF-Voice/voice-datasets) with zero official competition data.

```bash
# Local offline preview (no install required)
open demo/index.html   # or: python3 -m http.server 8765 --bind 127.0.0.1 --directory demo
```

---

## Why TempoWright Wins Over Uniform Time-Stretching

Uniform time-stretching tools (phase vocoders or uniform WSOLA) stretch every millisecond by `1.70x`. That smears or double-triggers plosive bursts (`p, t, k, b, d, g`), buzzes unvoiced fricatives (`s, sh, f`), drags closed-class function words (`the, a, of, to`), inflates leading/trailing quiet margins, and lacks the deliberate phrasing a language teacher uses for learners.

```mermaid
flowchart LR
    A["Input Clip (48 kHz WAV) + Sentence Text & CEFR"] --> B["Linguistic Prosody Planner (prosody.py)"]
    A --> C["Acoustic Analyzer: F0, Voicing, Transients, Valleys (acoustics.py)"]
    B --> D["TeacherTempoModel (model.py): Pair-Fitted Pacing & Pause Planner"]
    C --> D
    D --> E["Core/Margin Split + Non-Uniform PS-WSOLA (tsm.py)"]
    E --> F["4-Candidate Local Reranker: Hard Guards + WavLM SV + ASR WER (metrics.py)"]
    F --> G["Exact 1.700x 48 kHz PCM_16 Output & Flat submission.zip"]
```

1. **Linguistic Prosody Planner (`src/tempowright/prosody.py`)**: Uses sentence text and CEFR level (`A1`..`C2`) from `metadata.tsv` to distinguish content vs closed-class function words, score syllable prominence, and locate syntactic phrase boundaries.
2. **Acoustic Frame Analyzer & Pitch Estimator (`src/tempowright/acoustics.py`)**: Estimates speaker median F0, frame-level voicing, spectral-flux plosive bursts, deep interior valleys, and the clip's own room-tone spectral floor.
3. **Pair-Fitted Timing Learner (`src/tempowright/model.py`)**: Filters clipped/noisy/outlier training pairs and fits regularized 3-fold ensemble pacing weights from paired `(natural, slow)` development clips without modeling speaker identity (compliant with MDC Discourse Topic #89).
4. **Boundary-Preserving Core/Margin Split + Non-Uniform PS-WSOLA (`src/tempowright/tsm.py`)**: Preserves leading/trailing quiet margins at exact `1.00x` pass-through, adapts WSOLA windowing to speaker pitch period, protects plosive bursts, inserts raised-cosine crossfaded room-tone micro-pauses strictly at deep interior valleys, and hits exact `1.700x` sample length.
5. **Fail-Closed Local Reranker (`src/tempowright/metrics.py`)**: Generates 4 complementary Teacher Tempo profiles per clip independently, enforces strict format/length/energy/edge-silence invariants, and ranks surviving candidates using local acoustic quality, local WavLM speaker similarity against the input clip, and local `faster-whisper` ASR intelligibility.

---

## Measured Benchmarks (Held-Out Unseen Speaker)

Full methodology, CEFR breakdown, and raw results: **[`BENCHMARKS.md`](BENCHMARKS.md)** and [`artifacts/benchmarks.json`](artifacts/benchmarks.json).  
*Evaluated on the clearly labelled synthetic unseen-speaker sample set (`data/sample_synthetic/`, verified Public Domain / CC0 / CC BY 4.0 voices, NOT official MDC competition recordings).*

| Method | Ratio Err vs 1.7x | Internal Edge-Silence Check (<=12 ms added) | WavLM SV (vs Slow Ref) | WavLM SV (vs Natural) | Local ASR WER | Objective Quality Proxy | Content − Function Contrast | Phrase Boundary Stretch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform Phase Vocoder (1.7x) | 0.00000 | 11.1% | 0.9266 | 0.9413 | 0.1432 | 0.9528 | +0.000x | 1.700x |
| Uniform WSOLA (1.7x, length-corrected) | 0.00000 | 38.9% | 0.9550 | 0.9705 | 0.1431 | 0.9531 | +0.000x | 1.700x |
| TempoWright Teacher Tempo (single DSP) | 0.00000 | **100.0%** | 0.9576 | 0.9724 | 0.1451 | 0.9655 | +0.127x | **2.142x** |
| TempoWright + Acoustic/ASR Rerank (no WavLM) | 0.00000 | **100.0%** | **0.9594** | 0.9700 | 0.1090 | **0.9732** | **+0.136x** | 1.928x |
| **TempoWright + Full Local Rerank (WavLM + ASR)** | **0.00000** | **100.0%** | **0.9593** | **0.9729** | **0.1043** | **0.9724** | **+0.134x** | **2.003x** |

*Note: Single-pass DSP raises WavLM speaker similarity and timing contrast but can occasionally increase ASR WER without per-clip reranking; full local reranking reduces WER to `0.1043` (-3.88 pp vs Uniform WSOLA) while beating baselines across WavLM SV and quality proxy. Our internal edge-silence guard (`<=12 ms` relative edge silence / `<=8 ms` digital zeros) is stricter than the official leaderboard padding check; in the public DrivenData reference benchmark, length-corrected uniform WSOLA passed the official leaderboard check (`0.9088` speaker_sim).*

---

## Official Competition Compliance & License Audit

| Requirement | Official Rule / Discourse Ruling | TempoWright Status |
|---|---|---|
| Winner license | MPL-2.0 (`https://www.mozilla.org/en-US/MPL/2.0/`) | Full source licensed under canonical **MPL-2.0** ([`LICENSE`](LICENSE) + source headers) |
| Commercially permissive weights | Discourse Topics #115 & #127 (no CC-BY-NC in winning solution) | Core synthesis is pure NumPy/SciPy (BSD) + `soundfile` (BSD). Local ASR (`faster-whisper` `tiny.en`) is MIT. Local WavLM SV ONNX (`Xenova/wavlm-base-plus-sv` quantized export of `microsoft/wavlm-base-plus-sv`) is **CC BY-SA 3.0** (`microsoft/UniSpeech` LICENSE, commercial use permitted under ShareAlike). Synthetic sample fixtures use verified Public Domain / CC0 / CC BY 4.0 voices ([`data/sample_synthetic/README.md`](data/sample_synthetic/README.md)) |
| No voice cloning on dev data | Discourse Topic #89 (pacing/timing learning allowed) | `TeacherTempoModel` fits only scalar pacing/pause weights; zero speaker embeddings or voice synthesis trained on dev |
| Independent per-clip test inference | Official Rules ("each test data sample processed independently") | Every clip runs strictly standalone with `clip_id`-derived deterministic seeds; verified by shuffled-order bit-identity test |
| Submission format | Flat `submission.zip`, 1,934 clips, `<clip_id>.wav`, 48 kHz mono 16-bit PCM | Enforced by `tempowright package` and `tempowright validate` (rejects renamed FLAC, silent WAVs, nested folders) |
| Length ratio & padding checks | `1.7x` untrimmed length (Topic #107), zero leading/trailing padding | Analytically hits `1.700x ± 0.001x`; internal boundary guard enforces leading/trailing 30 ms energy retention, `<=12 ms` added relative edge silence, and `<=8 ms` added digital zeros |
| No hosted model APIs | Official Rules | 100% local CPU execution; zero network calls at inference |

---

## Repository Name Collision Verification

- **Checked on**: 2026-12-30 via GitHub repository search (`gh search repos "tempowright"`).
- **Result**: `[]` (**0 collisions** on GitHub).

---

## Quickstart

### 1. Environment Setup
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
./scripts/download_models.sh   # optional: downloads ~172 MB local WavLM ONNX + faster-whisper tiny.en
```

### 2. Run on the Synthetic Sample Dataset
```bash
# Fit model + run held-out unseen-speaker benchmark (updates BENCHMARKS.md)
.venv/bin/tempowright benchmark \
  --dev-dir data/sample_synthetic/dev \
  --test-dir data/sample_synthetic/test \
  --test-refs-dir data/sample_synthetic/test_refs

# Rebuild public demo bundle from redistributable synthetic sample set
.venv/bin/tempowright build-demo \
  --test-dir data/sample_synthetic/test \
  --model models/teacher_tempo.json \
  --demo-dir demo \
  --allow-public-overwrite \
  --sample-notice "Bundled clips come from the clearly labelled local synthetic unseen-speaker sample set (en_US-joe-medium, CC0 via OHF-Voice/voice-datasets) so judges can compare immediately with zero installation or API keys."

# Run full automated test suite (35 tests)
.venv/bin/pytest -v
```

### 3. Drop-In Workflow for Official Mozilla Data Collective Data
Once you download the signed-in competition dataset from `https://competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/data/`:

1. Place official downloads into the gitignored directories:
   - `data/raw/dev/` (`metadata.tsv`, `natural/`, `slow/`)
   - `data/raw/test/` (`metadata.tsv`, `natural/`)
   - `scoring/` (`trim.py`, `metrics.py`, `score_dev.py`, `requirements_dev.txt`)
2. Trim official `dev/` using the competition's official `scoring/trim.py` into `data/interim/dev-trimmed/`.
3. Fit, transform (exact benchmarked full local rerank configuration), validate, and package `submission.zip`:
```bash
.venv/bin/tempowright fit --dev-dir data/interim/dev-trimmed --out models/teacher_tempo_mdc.json

.venv/bin/tempowright transform \
  --split-dir data/interim/dev-trimmed \
  --model models/teacher_tempo_mdc.json \
  --wavlm-onnx models/wavlm-base-plus-sv-onnx/model_quantized.onnx \
  --whisper-dir models/faster-whisper-tiny-en \
  --out-dir data/interim/dev_tempowright

.venv/bin/tempowright transform \
  --split-dir data/raw/test \
  --model models/teacher_tempo_mdc.json \
  --wavlm-onnx models/wavlm-base-plus-sv-onnx/model_quantized.onnx \
  --whisper-dir models/faster-whisper-tiny-en \
  --out-dir data/processed/test_tempowright

.venv/bin/tempowright package \
  --wav-dir data/processed/test_tempowright \
  --test-dir data/raw/test \
  --out data/processed/submission.zip
```
4. Audit generated official test clips privately in gitignored `demo_local/` (never commit or redistribute official competition audio):
```bash
.venv/bin/tempowright build-demo \
  --test-dir data/raw/test \
  --model models/teacher_tempo_mdc.json \
  --demo-dir demo_local \
  --sample-notice "PRIVATE LOCAL AUDIT (Official MDC test data — do NOT commit or redistribute)"
```
Then open `demo_local/index.html` by ear before uploading `data/processed/submission.zip` and selecting the single final submission before **Tue Jan 19 2027 23:59 UTC**.

---

## Key Documents
- [`BENCHMARKS.md`](BENCHMARKS.md): Reproducible held-out unseen-speaker benchmark numbers vs uniform time-stretch baselines.
- [`demo/index.html`](demo/index.html): 10-second static listening comparison studio (hosted live on GitHub Pages).
- [`data/sample_synthetic/README.md`](data/sample_synthetic/README.md): Verified license provenance for the synthetic sample fixtures.

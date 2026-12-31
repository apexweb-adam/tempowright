# Synthetic Sample Dataset (NOT Official MDC Competition Data)

> **IMPORTANT LABEL**: Every audio file in this directory is a **self-made synthetic English sample** generated locally via open-source Piper ONNX TTS voices whose upstream training datasets have **verified commercially permissive, redistributable licenses** (Public Domain, CC0, and CC BY 4.0).
>
> **This folder is NOT official Mozilla Data Collective competition data.**
> None of these synthetic TTS voices are used in TempoWright's inference pipeline; they exist strictly for offline development, deterministic unit testing, local benchmarking, and the zero-install Judge Magic listening demo. When official signed-in data is downloaded from `https://competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/data/`, place it in `data/raw/dev/` and `data/raw/test/` (gitignored) and run `tempowright` against `data/raw/`.

## Verified Source Voice Licenses & Attributions

| Split Role | Speaker ID | Piper Voice Model | Upstream Dataset License (Verified from `MODEL_CARD`) | Attribution / Source URL |
|---|---|---|---|---|
| Dev Speaker 1 | `syn_spk_us_ljspeech` | `en_US-ljspeech-medium` | **Public Domain** (`LJ Speech Dataset`) | `https://keithito.com/LJ-Speech-Dataset/` · `https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/ljspeech/medium/MODEL_CARD` |
| Dev Speaker 2 | `syn_spk_gb_cori` | `en_GB-cori-medium` | **CC BY 4.0** (`Hi-Fi Multi-Speaker English TTS Dataset`, NVIDIA Corp., Bakhturina et al. Interspeech 2021; voice of LibriVox volunteer Cori Samuel) | `https://www.openslr.org/109/` · `https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_GB/cori/medium/MODEL_CARD` |
| Held-Out Test Speaker | `syn_spk_us_joe` | `en_US-joe-medium` | **CC0** (`OHF-Voice/voice-datasets`, fine-tuned from CC0 `rdh` base) | `https://github.com/OHF-Voice/voice-datasets` · `https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/joe/medium/MODEL_CARD` |

## Structure (Mirrors Official MDC Competition Schema)

- `dev/metadata.tsv` + `dev/natural/*.wav` + `dev/slow/*.wav`: 2 speakers (`syn_spk_us_ljspeech`, `syn_spk_gb_cori`), 36 clean paired CEFR A1-C2 sentences + 2 deliberately noisy outlier pairs (for testing the noisy-pair quality filter), 48 kHz mono 16-bit PCM WAV, trimmed.
- `test/metadata.tsv` + `test/natural/*.wav`: 1 unseen speaker (`syn_spk_us_joe`, CC0 US male), 18 CEFR A1-C2 sentences, 48 kHz mono 16-bit PCM WAV, trimmed.
- `test_refs/slow/*.wav` + `test_refs/metadata.tsv`: Held-out slow-speech reference readings for `test/` used exclusively by `tempowright benchmark` to evaluate speaker similarity against a slow reference (matching the official leaderboard setup).

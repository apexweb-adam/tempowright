#!/usr/bin/env bash
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Download local, commercially-permissive evaluation models (total ~172 MB).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p models/wavlm-base-plus-sv-onnx models/faster-whisper-tiny-en

echo "Downloading quantized ONNX WavLM-Base-Plus-SV (~97 MB)..."
curl -fsSL -o models/wavlm-base-plus-sv-onnx/preprocessor_config.json \
  "https://huggingface.co/Xenova/wavlm-base-plus-sv/resolve/main/preprocessor_config.json"
curl -fsSL -o models/wavlm-base-plus-sv-onnx/config.json \
  "https://huggingface.co/Xenova/wavlm-base-plus-sv/resolve/main/config.json"
curl -fsSL -o models/wavlm-base-plus-sv-onnx/model_quantized.onnx \
  "https://huggingface.co/Xenova/wavlm-base-plus-sv/resolve/main/onnx/model_quantized.onnx"

echo "Downloading faster-whisper tiny.en (~75 MB, MIT license)..."
.venv/bin/python -c "
from faster_whisper import WhisperModel
WhisperModel('tiny.en', device='cpu', compute_type='int8', download_root='models/faster-whisper-tiny-en', cpu_threads=2)
print('Downloaded faster-whisper tiny.en successfully.')
"
echo "All local evaluation models ready."

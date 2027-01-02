# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Tests for CLI entrypoints, bundled Judge Magic static demo integrity, and license compliance."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_fit_and_validate_end_to_end(tmp_path: Path) -> None:
    model_out = tmp_path / "fitted.json"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "tempowright.cli",
            "fit",
            "--dev-dir",
            str(REPO_ROOT / "data" / "sample_synthetic" / "dev"),
            "--out",
            str(model_out),
            "--folds",
            "3",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert model_out.exists()
    assert payload["filter"]["kept_pairs"] >= 30
    assert payload["filter"]["rejected_pairs"] >= 2


def test_demo_bundle_is_complete_and_self_contained() -> None:
    demo_dir = REPO_ROOT / "demo"
    index_html = (demo_dir / "index.html").read_text(encoding="utf-8")
    assert "TempoWright Listening Studio" in index_html
    assert 'src="manifest.js"' in index_html
    assert "Blind A/B Ear Test" in index_html
    assert 'aria-live="polite"' in index_html
    assert "word-ribbon" in index_html

    manifest = json.loads((demo_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_js = (demo_dir / "manifest.js").read_text(encoding="utf-8")
    assert manifest_js.startswith("window.TEMPOWRIGHT_MANIFEST = ")
    assert len(manifest["clips"]) == 6

    for clip in manifest["clips"]:
        assert len(clip.get("word_spans", [])) >= 3
        assert "timing_summary" in clip
        assert "mean_content_stretch" in clip["timing_summary"]
        assert "mean_function_stretch" in clip["timing_summary"]
        for track in ("natural", "phase_vocoder", "uniform_wsola", "tempowright"):
            wav_path = demo_dir / clip["files"][track]
            assert wav_path.exists(), f"Missing demo audio: {wav_path}"
            info = sf.info(str(wav_path))
            assert info.channels == 1
            assert info.subtype == "PCM_16"
            assert info.frames > 1000
        # Verify TempoWright demo clip meets 1.700x target within tight tolerance
        assert abs(clip["metrics"]["tempowright"]["ratio"] - 1.7) <= 0.005


def test_public_docs_are_clean_and_grounded() -> None:
    benchmarks = (REPO_ROOT / "BENCHMARKS.md").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    license_txt = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Mozilla Public License Version 2.0" in license_txt
    assert "SYNTHETIC_SAMPLE_DATASET" in benchmarks
    assert "TempoWright + Full Local Rerank" in benchmarks
    assert "0 collisions" in readme
    # Only public documentation markdown files belong at the repository root
    root_md = sorted(p.name for p in REPO_ROOT.glob("*.md"))
    assert root_md == ["BENCHMARKS.md", "README.md"]
    assert "notes/" not in readme
    assert "notes/" not in benchmarks

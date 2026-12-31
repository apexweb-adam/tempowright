# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Command-line interface for TempoWright."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .metrics import LocalASREvaluator, WavLMSpeakerEmbedder
from .model import TeacherTempoModel
from .pipeline import (
    build_demo_assets,
    package_submission,
    read_metadata_tsv,
    run_benchmark,
    transform_split,
    validate_submission_zip,
)


DEFAULT_MODEL_PATH = Path("models/teacher_tempo.json")
DEFAULT_WAVLM_ONNX = Path("models/wavlm-base-plus-sv-onnx/model_quantized.onnx")
DEFAULT_WHISPER_DIR = Path("models/faster-whisper-tiny-en")


def _load_model_arg(explicit: Path | None) -> TeacherTempoModel:
    """Fail closed if the user explicitly passed a missing --model path; otherwise use default if present."""
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Requested --model file does not exist: {explicit}")
        return TeacherTempoModel.load(explicit)
    return TeacherTempoModel.load(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.is_file() else TeacherTempoModel()


def _resolve_optional_model(explicit: Path | None, default_path: Path, expect_file: bool = False) -> Path | None:
    """If caller explicitly passed a path, return it as-is (caller fails closed if missing).
    If omitted (None), auto-enable the default local model path only when downloaded locally.
    """
    if explicit is not None:
        return explicit
    if expect_file:
        return default_path if default_path.is_file() else None
    return default_path if (default_path.is_dir() and any(default_path.rglob("model.bin"))) else None


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tempowright",
        description="Teacher Tempo non-uniform speech slowing for Speaking Fast and Slow (#91).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit", help="Fit TeacherTempoModel pacing parameters on paired dev clips.")
    p_fit.add_argument("--dev-dir", type=Path, required=True)
    p_fit.add_argument("--out", type=Path, default=Path("models/teacher_tempo.json"))
    p_fit.add_argument("--folds", type=int, default=3)

    p_tr = sub.add_parser("transform", help="Slow all natural clips in a split to 1.700x 48 kHz PCM_16 WAVs.")
    p_tr.add_argument("--split-dir", type=Path, required=True)
    p_tr.add_argument("--model", type=Path, default=None, help="Explicit model JSON path (fails closed if missing; auto-loads models/teacher_tempo.json if omitted).")
    p_tr.add_argument("--out-dir", type=Path, required=True)
    p_tr.add_argument("--target-ratio", type=float, default=1.7)
    p_tr.add_argument("--no-rerank", action="store_true")
    p_tr.add_argument("--whisper-dir", type=Path, default=None)
    p_tr.add_argument("--wavlm-onnx", type=Path, default=None, help="Optional local WavLM ONNX for ablation reranking.")

    p_pkg = sub.add_parser("package", help="Validate WAVs and build flat competition submission.zip.")
    p_pkg.add_argument("--wav-dir", type=Path, required=True)
    p_pkg.add_argument("--test-dir", type=Path, required=True)
    p_pkg.add_argument("--out", type=Path, required=True)
    p_pkg.add_argument("--target-ratio", type=float, default=1.7)

    p_val = sub.add_parser("validate", help="Validate an existing submission.zip against all MDC rules.")
    p_val.add_argument("--zip-path", type=Path, required=True)
    p_val.add_argument("--test-dir", type=Path, required=True)
    p_val.add_argument("--target-ratio", type=float, default=1.7)

    p_bench = sub.add_parser("benchmark", help="Fit on dev and benchmark TempoWright vs uniform baselines on held-out split.")
    p_bench.add_argument("--dev-dir", type=Path, required=True)
    p_bench.add_argument("--test-dir", type=Path, required=True)
    p_bench.add_argument("--test-refs-dir", type=Path, default=None)
    p_bench.add_argument("--wavlm-onnx", type=Path, default=None, help="Explicit WavLM ONNX path (auto-detected if omitted).")
    p_bench.add_argument("--whisper-dir", type=Path, default=None, help="Explicit faster-whisper dir (auto-detected if omitted).")
    p_bench.add_argument("--model-out", type=Path, default=Path("models/teacher_tempo.json"))
    p_bench.add_argument("--out-md", type=Path, default=Path("BENCHMARKS.md"))
    p_bench.add_argument("--out-json", type=Path, default=Path("artifacts/benchmarks.json"))
    p_bench.add_argument("--dataset-label", type=str, default="SYNTHETIC_SAMPLE_DATASET (Piper PD/CC0/CC-BY-4.0 voices, NOT official MDC data)")

    p_demo = sub.add_parser("build-demo", help="Generate bundled audio & manifest for static Judge Magic studio.")
    p_demo.add_argument("--test-dir", type=Path, required=True)
    p_demo.add_argument("--model", type=Path, default=None, help="Explicit model JSON path (fails closed if missing; auto-loads models/teacher_tempo.json if omitted).")
    p_demo.add_argument("--demo-dir", type=Path, default=Path("demo_local"))
    p_demo.add_argument("--wavlm-onnx", type=Path, default=None, help="Explicit WavLM ONNX path (auto-detected if omitted).")
    p_demo.add_argument("--whisper-dir", type=Path, default=None, help="Explicit faster-whisper dir (auto-detected if omitted).")
    p_demo.add_argument("--max-clips", type=int, default=6)
    p_demo.add_argument("--sample-notice", type=str, default=None)
    p_demo.add_argument(
        "--allow-public-overwrite",
        action="store_true",
        help="Required to overwrite the git-tracked public demo/ folder (only for redistributable sample data).",
    )

    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "fit":
        rows = read_metadata_tsv(args.dev_dir / "metadata.tsv")
        model = TeacherTempoModel.fit(rows, args.dev_dir, n_ensemble_folds=args.folds)
        model.save(args.out)
        print(json.dumps({"saved": str(args.out), "fit_stats": model.fit_stats, "filter": model.filter_report.__dict__}, indent=2))
        return 0

    if args.command == "transform":
        model = _load_model_arg(args.model)
        if args.whisper_dir is not None and not args.whisper_dir.exists():
            raise FileNotFoundError(f"Requested --whisper-dir does not exist: {args.whisper_dir}")
        if args.wavlm_onnx is not None and not args.wavlm_onnx.exists():
            raise FileNotFoundError(f"Requested --wavlm-onnx does not exist: {args.wavlm_onnx}")
        asr = LocalASREvaluator(args.whisper_dir) if args.whisper_dir is not None else None
        sv = WavLMSpeakerEmbedder(args.wavlm_onnx) if args.wavlm_onnx is not None else None
        summary = transform_split(
            args.split_dir,
            model=model,
            out_dir=args.out_dir,
            target_ratio=args.target_ratio,
            use_rerank=not args.no_rerank,
            asr=asr,
            neural_sv=sv,
        )
        summary_short = {k: v for k, v in summary.items() if k != "clips"}
        print(json.dumps(summary_short, indent=2))
        return 0

    if args.command == "package":
        res = package_submission(args.wav_dir, args.test_dir, args.out, target_ratio=args.target_ratio)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "validate":
        res = validate_submission_zip(args.zip_path, args.test_dir, target_ratio=args.target_ratio)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "benchmark":
        wavlm_path = _resolve_optional_model(args.wavlm_onnx, DEFAULT_WAVLM_ONNX, expect_file=True)
        whisper_dir = _resolve_optional_model(args.whisper_dir, DEFAULT_WHISPER_DIR, expect_file=False)
        res = run_benchmark(
            dev_dir=args.dev_dir,
            test_dir=args.test_dir,
            test_refs_dir=args.test_refs_dir,
            wavlm_onnx_path=wavlm_path,
            whisper_model_dir=whisper_dir,
            model_out_path=args.model_out,
            out_md=args.out_md,
            out_json=args.out_json,
            dataset_label=args.dataset_label,
        )
        print(json.dumps(res["summary"], indent=2))
        return 0

    if args.command == "build-demo":
        wavlm_path = _resolve_optional_model(args.wavlm_onnx, DEFAULT_WAVLM_ONNX, expect_file=True)
        whisper_dir = _resolve_optional_model(args.whisper_dir, DEFAULT_WHISPER_DIR, expect_file=False)
        model = _load_model_arg(args.model)
        manifest = build_demo_assets(
            test_dir=args.test_dir,
            model=model,
            demo_dir=args.demo_dir,
            wavlm_onnx_path=wavlm_path,
            whisper_model_dir=whisper_dir,
            max_clips=args.max_clips,
            sample_notice=args.sample_notice,
            allow_public_overwrite=args.allow_public_overwrite,
        )
        print(json.dumps({"clips_bundled": len(manifest["clips"]), "demo_dir": str(args.demo_dir)}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

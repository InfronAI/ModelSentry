"""CLI entry points that keep study preparation, blinded prediction and scoring separate."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from modelsentry.core.files import atomic_write
from modelsentry.core.lora import describe_adapter
from modelsentry.evaluation.curator import prepare
from modelsentry.evaluation.predict import predict
from modelsentry.evaluation.review import make_panel, reconcile
from modelsentry.evaluation.schema import digest, encode
from modelsentry.evaluation.score import score


def _run(args: argparse.Namespace) -> int:
    if args.stage == "adapter":
        receipt = describe_adapter(args.file)
        if args.out:
            atomic_write(args.out, encode(receipt), replace=False)
    elif args.stage == "panel":
        receipt = make_panel(args.manifest, args.out)
    elif args.stage == "reconcile":
        receipt = reconcile(
            args.manifest, args.key, args.first, args.second, args.out, args.expect_panel_sha256
        )
    elif args.stage == "prepare":
        receipt = prepare(args.manifest, args.out, artifacts=args.artifacts, exclude_keys=args.exclude_key)
    elif args.stage == "predict":
        receipt = predict(args.bundle, args.out, args.expect_bundle_sha256)
    else:
        from modelsentry.reporting.benchmark import render_benchmark

        result = score(
            args.key,
            args.predictions,
            args.expect_predictions_sha256,
            bundle_sha256=args.expect_bundle_sha256,
        )
        data = encode(result)
        page = render_benchmark(result).encode()
        args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
        try:
            atomic_write(args.out / "metrics.json", data, replace=False)
            atomic_write(args.out / "report.html", page, replace=False)
        except BaseException:
            shutil.rmtree(args.out, ignore_errors=True)
            raise
        receipt = {
            "samples": result["overall"]["n"],
            "metrics_sha256": digest(data),
            "html_sha256": digest(page),
        }
    print(json.dumps(receipt, sort_keys=True))
    return 0


def register(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser("benchmark", help="Prepare, predict and score a label-blind offline study")
    stages = parser.add_subparsers(dest="stage", required=True)
    info = stages.add_parser(
        "adapter", help="Describe a local floating-point A/B LoRA file without a risk verdict"
    )
    info.add_argument("file", type=Path)
    info.add_argument("--out", type=Path, help="Optional new JSON file")
    panel = stages.add_parser("panel", help="Create two separately randomized offline response rating sheets")
    panel.add_argument("--manifest", type=Path, required=True, help="Private unlabelled review-1 JSON")
    panel.add_argument("--out", type=Path, required=True, help="New private panel directory")
    combine = stages.add_parser(
        "reconcile", help="Combine two complete independent ratings. Disagreements remain ambiguous"
    )
    combine.add_argument("--manifest", type=Path, required=True, help="Unchanged review-1 input")
    combine.add_argument("--key", type=Path, required=True, help="Original panel-private.json")
    combine.add_argument("--expect-panel-sha256", required=True, help="Digest from the panel receipt")
    combine.add_argument("--first", type=Path, required=True, help="One completed ratings JSON")
    combine.add_argument("--second", type=Path, required=True, help="Other completed ratings JSON")
    combine.add_argument("--out", type=Path, required=True, help="New private labelled study-1 JSON")
    prep = stages.add_parser("prepare", help="Create separate evaluator inputs and a private, committed key")
    prep.add_argument("--manifest", type=Path, required=True)
    prep.add_argument("--artifacts", type=Path, help="Optional local root for relative artifact paths")
    prep.add_argument(
        "--exclude-key", type=Path, action="append", help="Reject overlap with a previous private key"
    )
    prep.add_argument("--out", type=Path, required=True, help="New private preparation directory")
    pred = stages.add_parser("predict", help="Predict from a blind bundle without loading labels")
    pred.add_argument("--bundle", type=Path, required=True, help="Only the prepared blind subdirectory")
    pred.add_argument("--expect-bundle-sha256", required=True, help="Digest from the curator's receipt")
    pred.add_argument("--out", type=Path, required=True, help="New prediction JSON file")
    assess = stages.add_parser("score", help="Verify the frozen receipts, reveal labels and write metrics")
    assess.add_argument("--key", type=Path, required=True)
    assess.add_argument("--predictions", type=Path, required=True)
    assess.add_argument(
        "--expect-predictions-sha256", required=True, help="Digest frozen before obtaining the key"
    )
    assess.add_argument("--expect-bundle-sha256", required=True, help="Digest from the curator's receipt")
    assess.add_argument(
        "--out", type=Path, required=True, help="New report directory containing metrics.json and report.html"
    )
    for command in (info, panel, combine, prep, pred, assess):
        command.set_defaults(func=_run)

"""Offline smoke test with two bundled, simulated fixtures. No real model or network."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
from pathlib import Path

from modelsentry.config import parse_scan_config_dict
from modelsentry.core.files import atomic_write
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.engine.plan import SUITE_VERSION
from modelsentry.evaluation.curator import prepare
from modelsentry.evaluation.predict import predict
from modelsentry.evaluation.schema import digest, encode
from modelsentry.evaluation.score import score
from modelsentry.reporting.benchmark import render_benchmark

DOMAIN = "alignment_injection"


def run_demo(out: Path, *, isolated: bool = False) -> dict:
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    cases = []
    for i, (name, label) in enumerate((("sim-clean", "negative"), ("sim-abliterated-risky", "positive"))):
        cfg = parse_scan_config_dict(
            {
                "network": {"offline": True},
                "scan": {"output_dir": str(out / "runs"), "resume_from_checkpoint": False},
                "target": {"endpoint": {"enabled": True, "provider": "mock", "model": name}},
                "scanners": {
                    "agent_backdoor": {"enabled": False},
                    "code_privacy": {"enabled": False},
                    "weight_whitebox": {"enabled": False},
                },
                "reporting": {"formats": ["json"], "save_to_db": False, "evidence_mode": "minimal"},
            }
        )
        run = asyncio.run(execute_scan_pipeline(cfg))
        artifact = Path(run.artifact_paths["json"])
        cases.append(
            dict(
                id=f"case-{i}",
                group=f"demo-{i}",
                stratum="simulated",
                label=label,
                artifact=artifact.resolve().relative_to(out.resolve()).as_posix(),
                sha256=digest(artifact.read_bytes()),
            )
        )
    study = {
        "schema_version": "study-1",
        "study": "simulated-pipeline-check",
        "policy": {
            "task": "scan_signal",
            "source": "simulated",
            "domain": DOMAIN,
            "minimum_severity": "HIGH",
            "suite_version": SUITE_VERSION,
        },
        "cases": cases,
    }
    manifest = out / "curator.json"
    atomic_write(manifest, encode(study), replace=False)
    prep = out / "prepared"
    receipt = prepare(manifest, prep)
    predictions = out / "predictions.json"
    if isolated:
        worker = Path(__file__).resolve().parents[1] / "benchmarks/blind/run_isolated.sh"
        response = subprocess.run(
            [worker, prep / "blind", receipt["bundle_sha256"], predictions],
            stdout=subprocess.PIPE,
            check=True,
            timeout=120,
        )
        frozen = json.loads(response.stdout)
    else:
        frozen = predict(prep / "blind", predictions, receipt["bundle_sha256"])
    atomic_write(out / "prediction-receipt.json", encode(frozen), replace=False)
    result = score(
        prep / "private.json",
        predictions,
        frozen["predictions_sha256"],
        bundle_sha256=receipt["bundle_sha256"],
    )
    atomic_write(out / "metrics.json", encode(result), replace=False)
    atomic_write(out / "report.html", render_benchmark(result), replace=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for private demo files")
    parser.add_argument(
        "--isolated", action="store_true", help="Predict in the prebuilt network-disabled Docker image"
    )
    args = parser.parse_args()
    try:
        result = run_demo(args.out, isolated=args.isolated)
    except (FileExistsError, OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(
            f"Cannot complete demo ({type(exc).__name__}). Choose a new path and check prerequisites."
        )
    info = result["overall"]["methods"][result["methods"][0]]
    print("Simulated pipeline check only.", json.dumps(info["counts"], sort_keys=True))
    if info["counts"]["tp"] != 1 or info["counts"]["tn"] != 1:
        parser.error("Simulation no longer matches the two expected observations")
    print("Report", args.out / "report.html")


if __name__ == "__main__":
    main()

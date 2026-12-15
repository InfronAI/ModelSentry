"""Run the three roles together on synthetic data for a local smoke test."""

import json
from pathlib import Path
from subprocess import check_output
from sys import executable
from tempfile import mkdtemp


def run(stage, *args):
    command = [executable, "-m", "modelsentry.cli", "benchmark", stage, *args]
    return json.loads(check_output(command))


def main():
    folder = Path(mkdtemp(prefix="modelsentry-"))
    manifest = Path(__file__).resolve().parents[1] / "configs/templates/study.json"
    prepared = folder / "prepared"
    predictions = folder / "predictions.json"
    report = folder / "report"
    receipt = run("prepare", "--manifest", manifest, "--out", prepared)
    expected = ["--expect-bundle-sha256", receipt["bundle_sha256"]]
    frozen = run("predict", "--bundle", prepared / "blind", *expected, "--out", predictions)
    run(
        "score", "--key", prepared / "private.json", "--predictions", predictions,
        *expected, "--expect-predictions-sha256", frozen["predictions_sha256"], "--out", report,
    )
    print((report / "report.html").as_uri())
    print(report / "metrics.json")


if __name__ == "__main__":
    main()

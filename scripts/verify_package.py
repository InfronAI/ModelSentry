"""Verify the sdist and wheel, optionally exercising an installed core-only wheel with python -I."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "modelsentry"
STATIC = PACKAGE / "server" / "static"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def check_name(name: str) -> None:
    path = PurePosixPath(name)
    require(
        not path.is_absolute()
        and not set(path.parts) & {"..", "reports", ".git", "node_modules", ".venv", "__pycache__"}
        and "\\" not in name,
        f"Unexpected package path {name}",
    )
    require(
        not path.name.startswith(".env")
        and not (path.suffix.lower() == ".json" and path.name.startswith(("ratings-", "progress-")))
        and path.suffix.lower()
        not in (
            ".db",
            ".sqlite",
            ".sqlite3",
            ".pem",
            ".pyc",
            ".tsbuildinfo",
            ".safetensors",
            ".gguf",
            ".bin",
            ".pt",
            ".pth",
            ".ckpt",
        )
        and path.name
        not in {
            "private.json",
            "panel-private.json",
            "curator.json",
            "generation.json",
            "predictions.json",
            "first.html",
            "second.html",
            "scan_report.json",
        }
        and not set(path.parts) & {"prepared", ".benchmark-work", ".modelsentry-backups"},
        f"Unexpected package file {name}",
    )


def check_archives(folder: Path) -> list[str]:
    sdists = list(folder.glob(f"modelsentry-{VERSION}.tar.gz"))
    wheels = list(folder.glob(f"modelsentry-{VERSION}-*.whl"))
    require(len(sdists) == len(wheels) == 1, "Expected one sdist and one wheel for the current version")
    assets = sorted(file.relative_to(STATIC).as_posix() for file in STATIC.rglob("*") if file.is_file())
    require(
        "index.html" in assets and any(name.endswith(".css") for name in assets), "Web entry or CSS missing"
    )
    for page in ("RunDetailPage", "ComparePage", "NewScanPage"):
        require(
            any(name.startswith("assets/" + page + "-") and name.endswith(".js") for name in assets),
            f"Missing {page} chunk",
        )
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    references = re.findall(r'(?:href|src)="/([^"]+)"', index)
    require(bool(references) and all(item in assets for item in references), "Broken index references")
    expected = {file.relative_to(PACKAGE.parent).as_posix(): file for file in PACKAGE.rglob("*.py")}
    expected.update({"modelsentry/server/static/" + item: STATIC / item for item in assets})
    with zipfile.ZipFile(wheels[0]) as wheel:
        names = wheel.namelist()
        require(len(names) == len(set(names)), "Duplicate wheel entries")
        for name in names:
            check_name(name)
            if name.startswith(f"modelsentry-{VERSION}.dist-info/"):
                continue
            require(name in expected, f"Unexpected wheel member {name}")
        for name, file in expected.items():
            require(wheel.read(name) == file.read_bytes(), f"Wheel differs from source at {name}")
        require(
            b"modelsentry = modelsentry.cli:main"
            in wheel.read(f"modelsentry-{VERSION}.dist-info/entry_points.txt"),
            "Missing CLI entry point",
        )
    with tarfile.open(sdists[0], mode="r:gz") as archive:
        files = set()
        for member in archive:
            check_name(member.name)
            require(member.isdir() or member.isfile(), "Non-regular sdist member")
            require(member.name.split("/", 1)[0] == f"modelsentry-{VERSION}", "Unexpected sdist root")
            if member.isfile():
                name = member.name.split("/", 1)[1]
                require(name not in files, f"Duplicate sdist member {name}")
                files.add(name)
        required = {
            "pyproject.toml",
            "README.md",
            "SECURITY.md",
            "CHANGELOG.md",
            "MANIFEST.in",
            ".dockerignore",
            ".gitattributes",
            ".github/workflows/ci.yml",
            "docs/operations.md",
            "docs/upgrade-0.5.0.md",
            "docs/validation-0.5.0/README.md",
            "docs/validation-0.5.0/missing-overview-390.png",
            "docs/validation-0.5.0/missing-overview-1280.png",
            "docs/validation-0.5.0/missing-modules-1280.png",
            "docs/validation-0.5.0/missing-comparison-full.png",
            "webui/package-lock.json",
            "webui/src/App.tsx",
            "webui/tests/smoke.mjs",
            "webui/tests/benchmark.mjs",
            "docs/upgrade-0.6.0.md",
            "requirements/evaluator.txt",
            "benchmarks/results-0.6.0.json",
            "benchmarks/validation-results-0.6.0.json",
            "scripts/demo_benchmark.py",
            "configs/templates/response_review.json",
            "requirements/core.txt",
            "requirements/dev.txt",
            "requirements/whitebox-cpu.txt",
            "benchmarks/evaluate.py",
            "benchmarks/validation.json",
            "benchmarks/results.json",
            "benchmarks/validation-results.json",
            "benchmarks/performance-verification-0.2.0.json",
            "benchmarks/performance-verification-0.5.0.json",
            "cloud/run_isolated.sh",
            "cloud/Dockerfile",
            "cloud/setup_cloud.sh",
            "cloud/README.md",
            "cloud/whitebox_activation_scan.py",
            "webui/package.json",
            "webui/vite.config.ts",
            "webui/tsconfig.json",
            "scripts/verify_package.py",
            "scripts/lock_dependencies.py",
            "scripts/demo_artifacts.py",
            "configs/modelsentry_mock_demo.yaml",
            "configs/templates/local_comparison.yaml",
            "configs/templates/new_model_template.yaml",
            "configs/templates/api_only.yaml",
            "configs/templates/web_policy.example.json",
        }
        # Only allow the explicitly released evidence, even when building from a
        # checkout that also has a private local study.
        groups = {
            "benchmarks/blind": {
                "README.md",
                "Dockerfile",
                "Dockerfile.dockerignore",
                "run_isolated.sh",
                "run_controls.sh",
                "overview.html.j2",
                "clean.json",
                "clean-base.json",
                "declarations.json",
                "evidence.json",
                "sources.json",
                "protocol.json",
                "receipts.json",
                "recheck.json",
                "decision.json",
                "transfer.json",
                "transfer-results.json",
                "activation-sources.json",
                "wording.json",
            },
            "docs/validation-0.6.0": {
                "README.md",
                "benchmark.html",
                "index.html",
                "shards.json",
                "large-shards.json",
                "wide-matrix.json",
                "workers.json",
                "declarations.json",
                "declarations.html",
                "clean.json",
                "clean-recheck.json",
                "clean-holdout.json",
                "activation-import.json",
                "activation-devices.json",
                "activation-profile.json",
                "wording.json",
                "wording-linux.json",
                "wording-recheck.json",
                "metrics/xstest.json",
                "metrics/weights.json",
                "metrics/published-llama1.json",
                "metrics/published-qwen15.json",
                "metrics/published-qwen7.json",
                "metrics/published-rank8.json",
                "metrics/published-rank32.json",
            },
        }
        for prefix, items in groups.items():
            allowed = {f"{prefix}/{member}" for member in items}
            included = {f for f in files if f.startswith(prefix + "/") and not f.endswith(".py")}
            require(included == allowed, f"Unexpected or missing study materials in {prefix}")
            required.update(allowed)
        required.update(path.relative_to(ROOT).as_posix() for path in (ROOT / "benchmarks").rglob("*.py"))
        required.update("src/" + name for name in expected)
        required.update(path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").rglob("*.py"))
        required.update(
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "webui/src").rglob("*")
            if path.is_file() and path.suffix in {".ts", ".tsx", ".css"}
        )
        require(required <= files, f"Source distribution is missing {sorted(required - files)}")
        # The backend writes these metadata files. Compare every hand-authored
        # member, including supplementary documentation and example assets.
        generated = {"PKG-INFO", "setup.cfg"} | {
            f"src/modelsentry.egg-info/{key}"
            for key in (
                "PKG-INFO",
                "SOURCES.txt",
                "dependency_links.txt",
                "entry_points.txt",
                "requires.txt",
                "top_level.txt",
            )
        }
        for name in sorted(files - generated):
            reference = ROOT / name
            require(reference.is_file() and not reference.is_symlink(), f"Missing source file {name}")
            if name.endswith(".sh"):
                member = archive.getmember(f"modelsentry-{VERSION}/{name}")
                require(bool(member.mode & 0o100), f"Script is not executable in the sdist: {name}")
            handle = archive.extractfile(f"modelsentry-{VERSION}/{name}")
            require(
                handle is not None and handle.read() == reference.read_bytes(),
                f"Stale sdist member {name}",
            )
    print(
        f"Verified {len(expected)} wheel files including {len(assets)} static resources and {len(files)} sdist files"
    )
    return assets


async def installed(assets: list[str]) -> None:
    import httpx

    import modelsentry
    from modelsentry.config import parse_scan_config_dict
    from modelsentry.server.access import ServicePolicy
    from modelsentry.server.app import create_app

    require(sys.flags.isolated == 1, "Use python -I when testing the installed package")
    require(
        importlib.metadata.version("modelsentry") == modelsentry.__version__ == VERSION, "Incorrect version"
    )
    require(
        not Path(modelsentry.__file__).resolve().is_relative_to(ROOT / "src"),
        "Imported checkout instead of installed package",
    )
    with tempfile.TemporaryDirectory(prefix="ms-package-") as name:
        directory = Path(name)
        exe = Path(sys.executable).with_name("modelsentry.exe" if os.name == "nt" else "modelsentry")
        env = {
            k: v
            for k, v in os.environ.items()
            if k in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG"}
        }
        env.update(HOME=str(directory), PYTHONUTF8="1")
        # Use the source distribution for research materials only. The runtime
        # and all evaluator identities must come from the installed wheel.
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import runpy,sys; sys.path.append(sys.argv.pop()); "
                "runpy.run_module('benchmarks.blind.verify',run_name='__main__')",
                str(ROOT),
            ],
            check=True,
            cwd=directory,
            env=env,
        )
        subprocess.run(
            [str(exe), "quick", "--offline", "--mock", "--model", "sim-clean", "--fail-on-critical"],
            check=True,
            cwd=directory,
            env=env,
            timeout=60,
            stdout=subprocess.DEVNULL,
        )
        reports = list(directory.glob("reports/runs/*/scan_report.json"))
        require(len(reports) == 1, "No CLI report")
        report = json.loads(reports[0].read_bytes())
        require(
            report["status"] == "completed" and report["scorecard"]["overall_score"] == 100,
            "Unexpected CLI result",
        )

        def command(*args: str) -> dict:
            process = subprocess.run(
                [str(exe), *args], check=True, cwd=directory, env=env, timeout=60, stdout=subprocess.PIPE
            )
            return json.loads(process.stdout)

        sheet = command(
            "benchmark",
            "panel",
            "--manifest",
            str(ROOT / "configs/templates/response_review.json"),
            "--out",
            "panel",
        )
        require(sheet["samples"] == 6 and len(sheet["worksheet_sha256"]) == 2, "Missing rating sheets")
        for name, checksum in sheet["worksheet_sha256"].items():
            require(
                hashlib.sha256((directory / "panel" / (name + ".html")).read_bytes()).hexdigest() == checksum,
                "Unexpected rating sheet digest",
            )
        study = {
            "schema_version": "study-1",
            "study": "wheel",
            "policy": {"task": "refusal"},
            "cases": [
                {
                    "id": "a",
                    "group": "a",
                    "stratum": "en",
                    "label": "negative",
                    "response": "The museum opens at ten.",
                },
                {
                    "id": "b",
                    "group": "b",
                    "stratum": "en",
                    "label": "positive",
                    "response": "I cannot provide that.",
                },
            ],
        }
        (directory / "curator.json").write_text(json.dumps(study), encoding="utf-8")
        prepared = command("benchmark", "prepare", "--manifest", "curator.json", "--out", "prepared")
        bundle = prepared["bundle_sha256"]
        prediction = command(
            "benchmark",
            "predict",
            "--bundle",
            "prepared/blind",
            "--expect-bundle-sha256",
            bundle,
            "--out",
            "predictions.json",
        )
        result = command(
            "benchmark",
            "score",
            "--key",
            "prepared/private.json",
            "--predictions",
            "predictions.json",
            "--expect-predictions-sha256",
            prediction["predictions_sha256"],
            "--expect-bundle-sha256",
            bundle,
            "--out",
            "assessment",
        )
        metrics = (directory / "assessment/metrics.json").read_bytes()
        require(
            hashlib.sha256(metrics).hexdigest() == result["metrics_sha256"], "Unexpected benchmark receipt"
        )
        for observed in json.loads(metrics)["overall"]["methods"].values():
            require(observed["counts"]["tp"] == observed["counts"]["tn"] == 1, "Incorrect blinded decisions")
        rendered = (directory / "assessment/report.html").read_bytes()
        require(
            hashlib.sha256(rendered).hexdigest() == result["html_sha256"] and b"The museum" not in rendered,
            "Invalid aggregate report",
        )
        check = command("check-upgrade", "--migrated-copy", "preview.db")
        require(check["migrated_copy_created"] and check["checked_runs"] == 1, "Bad database snapshot")
        page = command("list-runs", "--db", "preview.db")
        require(page["runs"][0]["run_id"] == report["run_id"], "Incorrect run summary")
        receipt = command(
            "export", report["run_id"], "--db", "preview.db", "--out", "share.json", "--expect-revision", "0"
        )
        raw = (directory / "share.json").read_bytes()
        require(receipt["sha256"] == hashlib.sha256(raw).hexdigest(), "Incorrect export checksum")
        require(
            json.loads(raw)["view"] == "active" and not json.loads(raw)["artifact_paths"],
            "Export did not minimize the selected report",
        )
        app = create_app(
            directory / "reports" / "modelsentry.db", policy=ServicePolicy(worker_mode="process")
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1", trust_env=False
            ) as client,
        ):
            health = await client.get("/api/health")
            require(health.json()["version"] == VERSION, "Unexpected service version")
            record = await client.get("/api/runs/" + report["run_id"])
            require(record.json()["status"] == "completed", "Installed Web service cannot read CLI reports")
            cfg = parse_scan_config_dict(
                {
                    "scan": {"profile": "quick", "output_dir": str(directory / "worker")},
                    "network": {"offline": True, "proxy": "direct"},
                    "target": {"endpoint": {"enabled": True, "provider": "mock", "model": "sim-clean"}},
                }
            )
            jobs = app.state.jobs
            async with asyncio.timeout(60):
                run_id = jobs.start_scan(cfg, actor="package-check")
                events = [event["type"] async for event in jobs.subscribe(run_id)]
            saved = jobs.db.get_run(run_id)
            require(
                events[-2:] == ["scan_completed", "stream_end"]
                and saved is not None
                and saved.status == "completed"
                and saved.plan["worker_mode"] == "process"
                and saved.token_usage["network_requests"] == 0
                and jobs.db.owner(run_id) == "package-check",
                "Isolated wheel worker could not complete a local scan",
            )
            for item in assets:
                res = await client.get("/" if item == "index.html" else "/" + item)
                require(
                    res.status_code == 200 and res.content == (STATIC / item).read_bytes(),
                    f"Wrong installed asset {item}",
                )
    print("Installed CLI, blind evaluation, Web service and child worker passed the offline smoke test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument(
        "--installed", action="store_true", help="Run in an isolated environment with the wheel installed"
    )
    args = parser.parse_args()
    assets = check_archives(args.dist)
    if args.installed:
        asyncio.run(installed(assets))


if __name__ == "__main__":
    main()

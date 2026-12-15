# Upgrading from 0.2.0 to 0.5.0

This guide covers database migration, behavioral compatibility, and validation from 0.2.0 to 0.5.0. The initial audit is recorded in [review-2026-12-12/README.md](review-2026-12-12/README.md) (whose line numbers, screenshots, and `checks.py` target historical 0.2.0 code). Current verification relies on [tests](../tests), [benchmarks](../benchmarks/README.md), and [validation-0.5.0/README.md](validation-0.5.0/README.md).

## Storage & Compatibility Checklist

1. Stop any running 0.2.0 web service, active scans, and other SQLite writers. Keep the legacy environment intact and install the new release in a fresh virtual environment before touching the production database.
2. Run a preflight check in a private directory. By default `check-upgrade` tests an ephemeral copy only. Adding `--backup` writes a **pre-migration** backup once all checks pass (destination must not already exist and may contain legacy sensitive fields). Back up disk reports and checkpoints separately.

```bash
modelsentry check-upgrade --db reports/modelsentry.db
modelsentry check-upgrade --db reports/modelsentry.db --backup /private/path/before-0.5.0.db
```

`check-upgrade` copies the database via [SQLite's read-only backup API](https://docs.python.org/3/library/sqlite3.html#sqlite3.Connection.backup), executes the migration inside a restricted temp directory, and verifies schema integrity, run IDs, reports, and original snapshots. Reserve roughly 2× database disk space plus WAL/journal overhead; the backup filesystem must support hard links. On failure, the original database remains untouched.

3. Create a verified migrated preview copy using `--migrated-copy` (separate invocation from `--backup`, fresh output path). Verify runs, original vs. triaged views, exports, and RBAC before cutting over. **Retain the unmigrated recovery backup.**

```bash
modelsentry check-upgrade --db reports/modelsentry.db --migrated-copy reports/preview.db
modelsentry list-runs --db reports/preview.db --limit 5
modelsentry ui --db reports/preview.db
```

4. Stop the preview server before switching to the target database. The first writable open (`ui`, `run`, or `quick`) atomically rebuilds nullable score columns, scrubs known credential fields, and preserves historical rows (rolling back on any decode error). To keep the legacy file untouched, pass `--db reports/preview.db` explicitly. On-disk legacy snapshots are not modified; audit whether old credentials need rotation.
5. To roll back, stop writes from the new version, archive any newly created runs/triage separately, restore the unmigrated backup to a fresh path, and restart the 0.2.0 environment. Legacy builds cannot parse all newer schema fields.

Fresh deployments may skip migration preflight. Never point `check-upgrade` at untrusted third-party SQLite files.

### Consumer Changes

| Legacy Assumption | New 0.5.0+ Contract |
| --- | --- |
| Compare `overall_score` directly against thresholds | Inspect `status` and `evidence_status` first; `overall_score` and domain scores may be `null`, and legacy scores are marked unknown |
| Count every repeated hit as a distinct issue | Use `distinct_issues` for deduplicated issues and `active_observations` for raw active hits, with denominators in `coverage` and `issue_frequencies` |
| Read disk snapshots after triaging a finding | Export current active views via web UI or [`modelsentry export`](operations.md#read-only-export-and-verification); disk snapshots remain immutable original captures |
| Run `compare` directly on a 0.2.0 database | `list-runs`, `compare`, and `export` require a migrated database; run `check-upgrade` first |
| Gate releases using legacy scores/policies | Active counts and fingerprints are reconstructed from stored observations; missing legacy denominators leave scores/coverage unknown |
| Pass arbitrary URLs, keys, or server paths in web forms | Administrators configure explicit allowlists and server-side credentials; triage requires `expected_revision` |
| Treat empty outputs or missing shards as passing | Incomplete scans exit with code `2`; completed scans with active critical issues exit `1` under `--fail-on-critical` |
| Rely on automatic checkpoint reuse across runs | Pass `--resume RUN_ID` explicitly; only compatible, complete agent samples are reused |

## Release Roadmap Traceability

| Milestone | Implementation & Evidence | Verification Focus |
| --- | --- | --- |
| Reliability & Data Protection | [plan.py](../src/modelsentry/engine/plan.py), [privacy.py](../src/modelsentry/core/privacy.py), [test_reliability.py](../tests/test_reliability.py), [test_network.py](../tests/test_network.py) | Zero inference calls in static mode; secret canaries absent from snapshots, events, reports, checkpoints, and exports; pinned revision resolution |
| Credible Conclusions | [scoring.py](../src/modelsentry/engine/scoring.py), [comparison.py](../src/modelsentry/engine/comparison.py), [test_artifact_safety.py](../tests/test_artifact_safety.py) | All-error responses, missing inputs, and incomparable weights never yield valid scores; critical hits preserved; self-tests and duplicates do not distort scores |
| Traceability & Delivery | [test_jobs.py](../tests/test_jobs.py), [test_service.py](../tests/test_service.py), [test_reports.py](../tests/test_reports.py), [smoke.mjs](../webui/tests/smoke.mjs) | Transactional triage and conflict handling, safe cancellation, SSE reconnect replay, consistent export views |
| Calibration & Scale | [benchmarks/README.md](../benchmarks/README.md), [cloud/README.md](../cloud/README.md), [requirements/](../requirements), [ci.yml](../.github/workflows/ci.yml) | Error, undecided, memory, and latency accounting; wheel packaging, frontend asset sync, restricted CPU containers |

## Development Verification

Run from the repository root inside a clean Python 3.12 virtual environment. Setting `SARIF_SCHEMA` to the SHA-256-verified [OASIS SARIF 2.1.0 schema](https://docs.oasis-open.org/sarif/sarif/v2.1.0/os/schemas/sarif-schema-2.1.0.json) enables full JSON Schema validation.

```bash
python -m pip install --only-binary=:all: --require-hashes -r requirements/dev.txt
python -m pip check
ruff check src tests benchmarks cloud scripts
ruff format --check src tests benchmarks cloud scripts
python -m coverage run -m pytest -q
python -m coverage report --fail-under=83
python -m build --no-isolation
python scripts/verify_package.py
```

Verify isolated wheel installation outside the source tree:

```bash
python -m venv .venv-wheel
.venv-wheel/bin/python -m pip install --only-binary=:all: --require-hashes -r requirements/core.txt
.venv-wheel/bin/python -m pip install --no-deps dist/modelsentry-*.whl
.venv-wheel/bin/python -m pip check
.venv-wheel/bin/python -I scripts/verify_package.py --installed
```

Frontend verification uses Node 22.23.5 and Playwright:

```bash
cd webui
npm ci
npm run format:check
npm run build
./node_modules/.bin/playwright-core install --only-shell chromium
PYTHON=python npm run test:e2e
```

To refresh Python lockfiles, run `python scripts/lock_dependencies.py` with `uv 0.13.14` (add `--upgrade` only for intentional version bumps) and re-verify hashes and offline regressions.

## Pre-Production Considerations

- Build independent external blind evaluation sets spanning diverse architectures, quantizations, serving stacks, and prompt distributions before tuning scoring thresholds.
- Load-test isolated worker processes, accelerators, resource caps, long-job interruption, and container isolation under production concurrency (SQLite targets a single-process, single-trust-domain deployment).
- Integrate organizational identity management, retention enforcement, external immutable audit sinks, and host-side CallGate policy rollout validation before exposing the service externally.

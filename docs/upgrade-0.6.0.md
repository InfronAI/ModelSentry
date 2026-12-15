# Upgrading from 0.5.0 to 0.6.0

Upgrading from 0.5.0 to 0.6.0 requires **no database schema migration**. Config and report schema remain `2.0`, scoring version `2.1`, and suite version `2026.12.3`. If upgrading from 0.2.0, follow the [0.5.0 migration and backup guide](upgrade-0.5.0.md) first on a verified copy.

## Installation & Rollback

1. Stop any running 0.5.0 web service and active writers if you want a point-in-time snapshot. Retain the 0.5.0 environment, reports, raw snapshots, configs, and independent backups, and keep trial runs separate from your production database.
2. Install 0.6.0 in a fresh Python 3.12 virtual environment from the repository root (`$db` points to your 0.5.0 database; `$private` is a private directory):

```bash
python3.12 -m venv .venv-060
source .venv-060/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r requirements/core.txt
python -m pip install --no-deps .
python -m pip check
modelsentry --version
modelsentry check-upgrade --db "$db" --backup "$private/restore.db"
modelsentry check-upgrade --db "$db" --migrated-copy "$private/preview.db"
modelsentry list-runs --db "$private/preview.db" --limit 5
```

3. Both output paths must not already exist. For a 0.5.0 database, `check-upgrade` reports `requires_migration=false`. Compare run counts, original snapshots, and latest triaged views before cutting over. Fresh installations can start directly with the [offline walkthrough](../README.md#quick-start).
4. Start a trial server via `modelsentry ui --db "$private/preview.db"`, verify reads, exports, and RBAC, and execute an offline mock run into an independent output directory. Stop the trial server before switching to the production database so two schedulers never open the same SQLite file concurrently.
5. To roll back, stop writes from 0.6.0, archive any newly created runs/triage, and start the 0.5.0 environment against a **copy** of the pre-upgrade backup (leaving the original backup untouched). Older builds cannot interpret all new 0.6.0 fields or blind-evaluation artifacts.

## Notable 0.6.0 Behavior

| Area | 0.6.0 Behavior | Recommended Check |
| --- | --- | --- |
| Refusal & Scoring | Retains the 0.5.0 refusal rule; candidate refusal rules and research LoRA thresholds do not alter default risk scoring | Review ground-truth definitions in [validation-0.6.0/README.md](validation-0.6.0/README.md) |
| Original Reports | Weight module adds declaration-check status and numeric coverage; missing fields in legacy records remain unknown | Never backfill negative outcomes from absent alerts; retain undecided counts |
| Checkpoint Resume | `--resume RUN_ID` remains explicit and reuses only complete, compatible agent samples matching model revision, protocol, suite, cases, source, and settings | Keep original output directories and review reused vs. fresh request counts separately |
| Large Matrices | `stream_large_matrices` defaults to `false`; when enabled, eligible tall/wide 2D float matrices use block-QR streaming SVD | Avoid comparing aggregate scores across mismatched settings or incomplete coverage; column-wise reads may add latency |
| Activation Import | New measurements use `last_token_contrast_v3` recording device, dtype, and runtime versions; qualifying v2 reports remain importable | Generate fresh evidence with v3 and keep target, baseline, tokenizer, context, and hardware consistent; see [cloud/README.md](../cloud/README.md) |
| Web Workers | `worker_mode` defaults to `in_process`; `--worker-mode process` spawns a subprocess per job under parent concurrency and event control | Measure host latency, cancellation, and restart behavior per [operations.md](operations.md#optional-isolated-worker-processes) |
| Blind Evaluation | Study artifacts live in isolated filesystem workspaces with SHA-256 verification of bundles and frozen predictions | Follow [benchmarks/blind/README.md](../benchmarks/blind/README.md) to keep label keys, worksheets, and predictions out of shared report directories |

## Upgrade Drill Record

Running `quick --offline --mock --model sim-clean` with a preserved 0.5.0 wheel in a temporary workspace, both 0.6.0 preflight checks confirmed 1 run, 1 original snapshot, and `requires_migration=false`. Exports matched digests, `--resume` reused 6 complete agent samples, both runs scored 100 with zero comparable delta, the original database SHA-256 remained unchanged, and 0.5.0 read the restored copy cleanly. Production cutovers should still validate backups, permissions, capacity, and maintenance windows in an isolated staging environment.

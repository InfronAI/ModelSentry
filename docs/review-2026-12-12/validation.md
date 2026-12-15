# Audit Evidence & Reproduction Methods (Historical 0.2.0 Archive)

[Back to 0.2.0 Audit](README.md) · [Checks Script](checks.py) · [Observed Summary](observed.json)

## Re-Running Historical Core Observations

Designed for the historical 0.2.0 snapshot in a Python 3.11+ development environment:

```bash
.venv/bin/python -B docs/review-2026-12-12/checks.py
```

The script runs in temporary directories using `httpx.ASGITransport` against the built-in simulator and `MockTransport` for synthetic errors and repository trees, checking synthetic credential canaries across outputs without external models, accounts, or GPUs. Exit code `0` confirms observation completion; `SAFE` entries represent the historical 0.2.0 defects targeted by 0.5.0.

| Observation Key | Control Variable & Interpretation |
| --- | --- |
| `missing_dir`, `all_disabled`, `io_failure` | Nonexistent path, all scanners disabled, and injected static I/O error (invoking CLI argument parsing and exit handling) |
| `all_503` | Quick profile dynamic domains returning HTTP 503 (14 initial calls + 28 retries = 42 HTTP attempts, 0 valid replies) |
| `synthetic_marker_counts` | Counts presence of two synthetic secret markers per export path (`2` = both leaked, `0` = absent) |
| `profile`, `no_self_test` | Compares YAML profile vs. CLI `--profile` override and toggling synthetic SVD self-test |
| `samples`, `reuse_internal_run_id` | Varies agent sample count and internal run ID checkpoint reuse |
| `compare_to_missing`, `all_mitigated` | Compares mock run against missing-directory run, then marks all findings mitigated in a temp DB to inspect export drift |
| `integer_change`, `unmatched_shards`, `rescale_1pct` | Tiny synthetic SafeTensors exercising INT8 edits, mismatched shard filenames, and 1% uniform matrix scaling |
| `svd_control`, `cloud_layers_2_vs_1` | SVD self-test threshold/manifest control and mismatched layer-count activation comparison without model loading |
| `repository`, `benign_examples` | Mock repository tree logging requested revision paths plus benign Jinja/README false-positive checks |

## Historical 0.2.0 Baseline & Coverage

- Evaluated on the 2026-12-12 snapshot on macOS arm64 (Python 3.12.15, pytest 9.2.0, 10/10 tests passing; wheel verified in Python 3.11.16; WebUI rebuilt cleanly on Node 26.12.0 / Vite 6.4.6).
- Baseline branch+line coverage (`coverage.py 7.18.0`): 1,924/2,956 statements (65.1%) and 433/938 branches (46.2%), 61% combined. Priority gaps included `cli.py` (0%), `core/hf_diff.py` (22%), `server/runner.py` (24%), `network.py` (27%), `core/static_audit.py` (33%), and `scanners/weight_whitebox.py` (36%).

## Standalone Verification Notes (0.2.0)

- **Browser:** Headless Chromium / Playwright verified cancel-prompt PATCH leak, YAML-tab edit loss, stuck button on SSE error, and `456px` scroll width on `390×844` viewports.
- **Concurrency & Lifecycle:** Reproduced concurrent triage lost update, SSE replay race, `100 / SAFE` placeholder during active runs, duplicate failure events, and `running` status left behind after cancel.
- **External Auditor & SARIF:** Verified `modelaudit` return payload dropped before module report; OASIS SARIF 2.1.0 schema with `FORMAT_CHECKER` flagged 12 invalid `artifactLocation.uri` values.
- **Resources & Bundle:** 64 MiB zero-filled ONNX sample peaked at 68 MiB Python heap vs. 8 MiB under bounded 4 MiB stream read; lazy-loading WebUI routes cut initial gzip JS from 172.47 kB to 54.71 kB.
- **Remote Range & Cloud Scripts:** Mock server ignoring HTTP Range delivered full bodies on both header requests; shell scripts passed `bash -n` without live CUDA execution.

## Questions Carried into 0.5.0 / 0.6.0 Validation

1. **Fail-Closed Behavior:** Do timeouts, partial failures, unsupported formats, and 100% errors suppress false green verdicts while retaining observed critical findings across CLI, API, UI, and exports?
2. **Fair Version Comparison:** Are comparisons restricted to overlapping valid scope with pinned revisions, protocols, sample counts, and scoring versions?
3. **Generalization:** Are precision, recall, false positive rates, and undecided rates measured on separate blind/holdout sets with explicit uncertainty intervals before setting production thresholds?

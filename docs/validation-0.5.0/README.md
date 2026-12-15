# ModelSentry 0.5.0 Validation Record

2026-12-12 · Scoring `2.1` · Suite `2026.12.3`

**Validated for isolated workstation and staging evaluation; start with the offline demo.** This validation covers scan planning, error handling, artifact diffing, triage, database migration, and packaging. Real-model recall, false positive rates, and production capacity require independent measurement. See [review-2026-12-12/README.md](../review-2026-12-12/README.md) for the historical 0.2.0 findings and [upgrade-0.5.0.md](../upgrade-0.5.0.md) for rollback and reproduction steps.

## From Legacy Symptoms to 0.5.0 Behavior

| Historical Scenario | 0.5.0 Observed Behavior | Verification Basis |
| --- | --- | --- |
| Missing model directory scored 100 in 0.2.0 | `failed`, `INCONCLUSIVE`, overall score `N/A`; directory check `0/1` valid; exit code `2` | [CLI](../../tests/test_cli.py) · [Browser](../../webui/tests/smoke.mjs) |
| Endpoint probe disabled; all quick-profile calls return HTTP 503 | 14 logical calls, 42 attempts, 0 valid responses; overall score and hit rates `null`; HTTP 400/401 stop at 14 attempts | [Reliability](../../tests/test_reliability.py) |
| Critical finding observed while other checks fail | Preserves observed findings and critical alert while hiding incomplete overall score; interrupted multi-turn probes are not reused | [Boundaries](../../tests/test_boundaries.py) · [Jobs](../../tests/test_jobs.py) |
| Static profile issued inference calls; remote fetches ignored planned revision | Zero inference/network requests on local comparison; remote fetches resolve commit first and abort if Range is ignored | [Examples](../../tests/test_examples.py) · [Network](../../tests/test_network.py) · [Artifacts](../../tests/test_artifact_safety.py) |
| Zero matching shards, missing digests, or self-test only | Never awards a target weight score without comparable evidence; single-element local demo flags `LOW_RANK_CHANGE` | [Artifacts](../../tests/test_artifact_safety.py) · [Demo](../../scripts/demo_artifacts.py) |
| Repeated hits depressed score proportionally to sample count | Agent quick suite with 6, 12, and 24 valid samples produced 4, 8, and 16 active observations — all deduplicated to 4 distinct issues and identical score `40.8` | [Scoring](../../src/modelsentry/engine/scoring.py) · [Reliability](../../tests/test_reliability.py) |
| Comparing a behavioral run against a missing-directory run | Suppresses aggregate delta; all 10 active issues marked untested in comparison target (`0` auto-resolved) | [Comparison](../../src/modelsentry/engine/comparison.py) · [WebUI harness](../../tests/support/serve_webui.py) |
| Shared exports leaked secrets, raw transcripts, or internal notes | Synthetic secret canaries absent across persistence/export paths; default CLI export and read-only web roles strip transcripts, tool args, and triage notes | [SECURITY.md](../../SECURITY.md) · [CLI](../../tests/test_cli.py) |
| Triage mutations drifted from exports | Immutable r0 snapshot retained; stale triage/export/delete return `409`; CLI and web produce byte-identical outputs across all six formats | [Service](../../tests/test_service.py) · [Reports](../../tests/test_reports.py) |

### Visual Evidence

Captured against a disposable SQLite database and the in-process simulator across two executed offline runs (standard mock run vs. missing local model directory):

| View | 0.2.0 Baseline | 0.5.0 Verified |
| --- | --- | --- |
| Missing directory overview | [Legacy overview](../review-2026-12-12/missing-overview.png) | [Desktop 1280px](missing-overview-1280.png) · [Mobile 390px](missing-overview-390.png) |
| Module breakdown | [Legacy modules](../review-2026-12-12/missing-modules.png) | [Failure reasons & valid counts](missing-modules-1280.png) |
| Mismatched-scope comparison | [Legacy comparison](../review-2026-12-12/comparison-proof.png) | [Score delta & per-issue scope](missing-comparison-full.png) |

## Delivery Checks

| Area | Verified Result |
| --- | --- |
| Python matrix | CPython 3.11.16, 3.12.15, 3.13.18, 3.14.10, and 3.15.2 on macOS arm64 + Python 3.13 in Linux container — all 246 tests passed in each environment |
| Coverage | Python 3.12: 91.4% line, 81.8% branch, 88.7% combined (Linux Python 3.13: 88.7%, exceeding the 83% CI floor) |
| Lint & CI | Ruff check/format, Prettier, TypeScript, Vite, and actionlint passed on [ci.yml](../../.github/workflows/ci.yml) |
| Service & E2E | Verified RBAC, cross-page search, YAML editing, SSE reconnect/replay, cancel confirmation, policy approval, export digests, and 390px/1280px layouts |
| Standalone HTML | Verified offline: missing-directory explanation, 10 distinct issues / 16 active observations, keyboard severity filtering, policy status banners, and single-line narrow-screen scores |
| Upgrade drill | Rehearsed on private copies checking identity, index/body consistency, immutable r0, post-triage counts, and WAL commits without clobbering existing targets |
| SARIF 2.1.0 | Validated against SHA-256-pinned [OASIS SARIF 2.1.0 schema](https://docs.oasis-open.org/sarif/sarif/v2.1.0/os/schemas/sarif-schema-2.1.0.json); behavioral findings omit synthetic file URIs |
| Packaging & assets | Built wheel from sdist and verified CLI, web API, and all 11 static assets in minimal-dependency macOS and Linux environments; Linux Node 22.23.5 asset build matched macOS byte-for-byte |
| Whitebox smoke | Verified two-layer synthetic checkpoints (9,024 params) natively and inside the `--network=none` CPU container with matching paired verdicts; see [cloud/README.md](../../cloud/README.md) |

### Performance & Error Summary

- Gzip level-6 bundle size: entry JavaScript fell from `172,470` bytes to `54,431` bytes (−68.4%); total JavaScript fell from `172,470` bytes to `86,262` bytes (−50.0%).
- Across both benchmark rounds, 64 MiB ONNX peak Python allocation fell from ~68 MiB to ~8 MiB, with speedups on identical, single-tensor, and all-tensor constant shifts and no claimed speedup on dense random SVD.
- [benchmarks/README.md](../../benchmarks/README.md) publishes all 117 synthetic observations, strata, undecided counts, and Wilson intervals.

## Re-Verification

Run the offline demo and local comparison per [README.md](../../README.md) (54 simulated requests, 0 network requests, 48 valid behavioral probes, 16 active observations, 10 distinct issues), and follow [upgrade-0.5.0.md](../upgrade-0.5.0.md#development-verification) for full test, wheel, and browser checks.

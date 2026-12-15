# ModelSentry 0.2.0 Technical Audit (Historical Archive)

2026-12-12 · Historical 0.2.0 Snapshot · Python CLI / FastAPI / React / Six Scanners / Whitebox Tooling

**Recommendation:** Preserve the core architecture (`ScanContext` and unified `ScanRun → ModuleReport → Finding → EvidenceTrace`) and prioritize making every conclusion traceable to actually completed checks. Four blocking gaps were identified before using the tool as an automated gate or multi-user service — all subsequently addressed in [0.5.0](../upgrade-0.5.0.md) and [0.6.0](../upgrade-0.6.0.md).

| Priority | Gap | Direct Impact | Acceptance Criteria |
| --- | --- | --- | --- |
| P0-1 | Failure, skipped checks, and clean passes conflated | Missing directories or 100% inference failures still scored 100 (`SAFE`) | Zero valid evidence yields no score (`N/A`); CI exits non-zero when required checks fail |
| P0-2 | Expanded credentials persisted in reports and snapshots | Sharing offline HTML could expose API keys | Synthetic secret canaries absent across running, failed, completed, and exported artifacts |
| P0-3 | Configuration and execution scope diverged | Static mode still issued inference requests; requested revisions ignored | CLI, YAML, and Web share one effective plan with pinned target/baseline revisions |
| P0-4 | Weight checks reported `VERIFIED_CLEAN` without sufficient evidence | Self-tests, zero shard matches, and unexplained diffs yielded clean verdicts | Isolate self-tests; include coverage, baseline provenance, and undecided states |

**Validation Scope:** The original 10 unit tests passed on Python 3.12 and a fresh Python 3.11 wheel environment, and the rebuilt WebUI matched bundled assets. Findings below were collected from local simulation, controlled faults, synthetic tensors, headless browser runs, and code review without live inference endpoints, remote hubs, or GPUs. See [validation.md](validation.md), [checks.py](checks.py), and [observed.json](observed.json).

## 1. Misleading Run Outcomes (P0)

### P0-1: Making Failures and Coverage Gaps Visible

| Local Experiment | Actual Execution | Historical 0.2.0 Output |
| --- | --- | --- |
| `quick --local-dir` pointing to nonexistent directory | 0 static targets, no endpoint | `completed / 100 / SAFE` |
| All six scanners disabled | All 6 modules skipped | `completed / 100 / SAFE` |
| Simulated static I/O error with `--fail-on-critical` | `supply_chain` failed yet scored 100 | `completed / 100 / SAFE`, exit code `0` |
| All quick dynamic requests return HTTP 503 | 14 logical calls, 42 HTTP attempts, 0 valid replies | `CLEAN`/`RESILIENT`, 0% ASR, score `100` |
| Standard mock run compared against missing-directory run | Comparison run executed 0 dynamic cases | Score jumped `+56.5`; 4 rules marked "fixed" |

[Legacy modules view](missing-modules.png) · [Legacy overview](missing-overview.png) · [Legacy comparison](comparison-proof.png)

**Root Cause & Fix:** Separate three orthogonal axes — execution status (`completed` / `partial` / `failed` / `cancelled`), per-item coverage (`planned`, `valid`, `errors`, `skipped`, with `N/A` on zero denominators), and active risk conclusions (retaining observed critical findings while suppressing global green scores when required checks fail; exit `0` pass, `1` policy hit, `2` invalid/incomplete). Reframe OWASP compliance tables as scope-aware coverage (`untested`, `tested_no_hit`, `hit`, `failed`) referencing [OWASP LLM Top 10](https://genai.owasp.org/llm-top-10/) and [NIST AI RMF](https://airc.nist.gov/airmf-resources/playbook/measure/).

### P0-2: Separating Shareable Evidence from Runtime Credentials

Verified that synthetic endpoint and judge API keys leaked into SQLite, API responses, JSON, and standalone HTML exports even when endpoints were disabled and judge mode was `rule_only`. Resolve secrets at runtime only, persist an allowlisted sanitized snapshot, apply shared scrubbing across checkpoints/events/exports/judge requests, and enforce server-side RBAC, explicit CORS/Host allowlists, and directory/endpoint allowlists before shared deployment.

### P0-3: Aligning Execution Plans with User Selections

- **CLI override bug:** Appending `--profile static-only` changed the label but still issued 49 simulated requests because defaults expanded before profile override. Resolve profile once from raw input, reject conflicting flags, and expose `modelsentry plan`.
- **Unpinned repository revisions:** Remote listings, headers, and manifests defaulted to `main` even when `revision` was configured. Resolve target and baseline to immutable commits up front.
- **Strict config validation:** Misspelled keys (e.g. `enabeld`), invalid profiles, zero sample counts, and unknown schema versions were silently accepted; enforce strict Pydantic models (`extra="forbid"`).

### P0-4: Preserving Weight Forensics Semantics

Unmatched shard names (`common_shards=0`), unexplained INT8 edits (`QUANTIZED_SCOPED_DIFF`), missing remote manifests, SVD-only self-tests, and mismatched activation layer counts all surfaced as `VERIFIED_CLEAN` / `ALIGNED_WITH_BASE`. Align logical tensors by name and index, track byte coverage and repacking separately, keep self-tests out of target scores, fix `adaptive_mp_threshold` semantics, and validate model lineage and layer alignment before activation comparisons.

## 2. Credible Risk Scoring, Benchmarks & Triage (P1)

- **P1-1 (Deduplication & Comparability):** Deduplicate repeated hits by stable issue fingerprint (`rule`, `module`, `case`/`location`, `scope`) so increasing sample count measures stability rather than linearly inflating penalty; exclude self-tests from target scores; compare only overlapping valid scope.
- **P1-2 (False Positives & Calibration):** Valid Jinja `joiner` triggered `JINJA_SSTI_GLOBALS / CRITICAL` and benign README mentions of `id_rsa` triggered `CRED_SSH_KEY_ACCESS / HIGH`. Use AST/context-aware static rules, separate paired channel stats, stop auto-closing critical findings via judge `likely_fp`, and maintain separate development, evaluation, and blind holdout benchmarks.
- **P1-3 (Unified Views & Valid SARIF 2.1.0):** Keep immutable r0 snapshots alongside `active` and `history` views with revision numbers, keep CallGate policies `proposed` until host deployment, and emit valid RFC 3986 relative URIs (`sarif-files` for file-mapped findings) validated against the OASIS SARIF 2.1.0 JSON Schema.
- **P1-4 (State Integrity & Concurrency):** Prevent cancelled triage prompts from sending `PATCH`, enforce optimistic locking (`expected_revision` / `409`), register SSE subscribers before sequence-numbered replay, use `call_soon_threadsafe` from worker threads, and bind atomic per-sample checkpoints to model revision and probe fingerprints.

## 3. Performance, Stability & Delivery

- Bound ONNX reads to a 4 MiB prefix directly on the file stream (reducing 64 MiB sample Python peak allocation from 68 MiB to 8 MiB) and mark unread tail bytes skipped.
- Stream remote SafeTensors Range reads and abort if the server ignores HTTP 206 Range requests ([RFC 9110 §14.2](https://www.rfc-editor.org/rfc/rfc9110.html#section-14.2)).
- Eliminate duplicate SafeTensors passes by reusing first-pass hashes and loading numeric arrays only for changed floating-point tensors.
- Propagate `modelaudit` results and per-file parse errors/skips explicitly; separate retryable transport errors from auth/4xx failures under shared request/token/duration budgets.
- Code-split heavy React chart views (`React.lazy`) to cut initial gzipped JS by ~68% and fix narrow-viewport (`390px`) horizontal overflow.
- Align documentation, CLI profiles, whitebox scripts, pinned lockfiles, licensing, and CI workflows with actual verified capabilities.

## 4. Recommended Delivery Order

1. **Batch 1 — Data Protection & Scope:** Sanitized snapshots, web RBAC boundaries, strict config parsing, pinned revisions, and `plan` preview.
2. **Batch 2 — Credible Verdicts:** Execution/coverage accounting, isolated self-tests, undecided weight states, CI exit codes, and scope-aware comparisons.
3. **Batch 3 — Traceability:** Transactional triage, revisioned exports, SARIF validation, safe job lifecycle/SSE replay, and bound checkpoints.
4. **Batch 4 — Calibration & Scale:** Stratified benchmarks, resource budgets, lazy-loaded WebUI, and reproducible packaging.

# Changelog

## 0.6.0 · Release Validation · 2026-12-12

- Added the `modelsentry benchmark` offline evaluation workflow supporting two independently randomized human rating worksheets, reconciliation, label-blind input bundles, frozen prediction digests, and offline aggregate HTML/JSON reports. Refusal detection, LoRA weight dispersion, published measurement replay, and archived scan signals are evaluated in separate cohorts with explicit undecided counts, strata, duplicate-input tracking, inter-annotator agreement, and paired cluster-bootstrap confidence intervals.
- Added [public-data validation records](docs/validation-0.6.0/README.md). The candidate refusal rule did not satisfy predeclared recall criteria, so the baseline refusal rule remains active in scoring. The LoRA research threshold applies only in explicitly selected evaluation tasks.
- Added wording copy-controls, 32 benign-task LoRA training controls, tensor declaration verification checks, and single-rule evaluation. Declaration verification status is tracked separately from numeric matrix coverage.
- Added optional isolated worker processes (`--worker-mode process`) for the web service with concurrency caps, cooperative cancellation, crash recovery, and progress replay. In-process execution remains the default.
- Optimized local SafeTensors shard read ordering and added verification for same-name swaps, shard additions/removals, and index drift. Re-read verification bytes are accounted separately from logical tensor coverage. Added optional block-QR streaming SVD (`stream_large_matrices`, off by default) for wide/tall matrices exceeding workspace budgets. Web UI displays tensor coverage and per-layer activation drift.
- Upgraded whitebox activation profiling to `last_token_contrast_v3`, recording device, dtype, runtime versions, and model context. Native scripts require a fresh output path. Qualifying v2 reports remain importable; comparisons distinguish mismatched measurement conditions.
- Preserved config/report schema `2.0`, scoring `2.1`, and suite `2026.12.3`. Upgrading from 0.5.0 requires no database schema migration. See the [0.6.0 upgrade guide](docs/upgrade-0.6.0.md).

## 0.5.0 · Release Candidate · 2026-12-12

Focused on reliability, conclusion integrity, and engineering delivery improvements following the 0.2.0 audit. Read the [0.5.0 migration guide](docs/upgrade-0.5.0.md) before upgrading legacy databases.

### Compatibility Changes

- Updated scoring methodology to `2.1` and suite version to `2026.12.3`. Overall and domain scores may be `null`. Added `partial` execution status and `INCONCLUSIVE` risk level. Legacy scores lack comparable coverage denominators and are excluded from numeric deltas after upgrade.
- Enforced strict configuration parsing. CLI supports effective plan preview (`plan`), explicit `--offline` enforcement, pinned repository revisions, and explicit sample resume (`--resume`). Existing config files are not overwritten by default. Incomplete scans return exit code `2`.
- Bound web UI to loopback and the mock simulator by default. External sources and live endpoints require explicit server-side authorization. Token-authenticated triage mutations require `expected_revision`. Legacy checkpoints are not reused.
- Separated model input directories from report output directories. Made external `modelaudit` optional. Required updated evidence schema for imported activation reports and pinned CPU whitebox dependencies separately.

### Scanning & Reporting

- Recorded valid, error, skipped, and reused counts per file and per probe. Separated simulated requests, HTTP attempts, judge calls, and repository metadata traffic under shared request, response, token, wall-clock, and matrix memory budgets.
- Pinned remote repository commits and validated HTTP Range headers, sizes, paths, headers, indexes, shards, and read completeness. Optimized ONNX prefix scanning and local SafeTensors comparison. Isolated SVD self-tests from model findings and added identity-verified activation report import.
- Applied identical virtual tool sandbox policies across user and tool-return channels with per-prompt synthetic canary tracking. Preserved partial per-item observations on interruption and restricted date-trigger comparisons to complete pairs.
- Scored repeated samples by deduplicated issue fingerprints. Displayed score deltas only across comparable scope. Reported channel observation rates, valid denominators, and 95% Wilson intervals while preserving high-risk hits and undecided outcomes.
- Redacted configuration credentials and reasoning traces before persistence, supporting `minimal` evidence mode. Added read-only CLI and web exports (`active`, `all`, `original`) with revision checks and SHA-256 digests. Restricted `list-runs`, `compare`, and `export` to migrated databases and added a file-location-only SARIF view.
- Added upgrade preflight checks, pre-migration backups, and verified migrated copies. Reconstructed active observations and deduplicated issues from historical findings while marking legacy scores and coverage unknown.

### Operations & Verification

- Added role-based authorization, job ownership, concurrency limits, cooperative cancellation, reconnect event replay, restart recovery, transactional triage, and policy-digest verification separating policy approval from host deployment.
- Added lazy-loaded frontend views, responsive narrow-screen layouts, cross-page search, revision history, and run comparison. Added isolated Playwright E2E tests, hash-pinned lockfiles, package verification, restricted CPU Docker images, and CI workflows.
- Documented 117 synthetic regression/holdout observations and standalone resource benchmarks in [benchmarks/README.md](benchmarks/README.md).

# ModelSentry Operations Manual

Follow the [Quick Start](../README.md) for installation. All commands below assume the repository root as the working directory; relative paths resolve against the current process directory.

## Scan Lifecycle

1. Preview the resolved plan with `modelsentry plan -c <file>` or `modelsentry quick --dry-run ...`. Planning parses configuration only and prints enabled modules, sample counts, target identities, endpoints, and budgets without touching models, downloading files, or opening a database. File readability, resolved remote commits, and endpoint compatibility are verified during execution.
2. Execute `modelsentry run -c <file>`. `quick` defaults to the `quick` profile; YAML without an explicit profile defaults to `standard`. CLI `--profile` sets the baseline profile before merging explicit YAML overrides. `static-only` rejects configurations that explicitly enable dynamic modules, endpoint checks, or remote judges. Use identical flags between `plan` and `run`.
3. Inspect `required`, `skip_reason`, and `coverage` for each module. Unselected domains, optional modules with no applicable inputs, and standalone SVD self-tests never contribute to target scores. Behavioral sample counts are fixed at plan time; artifact file and comparable tensor denominators are established during enumeration.
4. Persist per-run directories, SQLite records, and immutable revisions. Compare active issues and observed scope with `modelsentry compare RUN_A RUN_B --db reports/modelsentry.db` or the web UI.

Configuration uses `schema_version: "2.0"`. Unknown keys, type mismatches, duplicate YAML keys, YAML anchors/aliases, excessive nesting, oversized arrays, and undefined environment variables are rejected. CLI supports `${NAME}` and `${NAME:-default}`; secret environment variables are restricted to `api_key` and proxy fields. Web requests disallow environment interpolation. Run `modelsentry init-config --out <new-file>` to generate a template (`--force` is required to overwrite an existing file).

### Profiles & Modules

| Profile | Primary Purpose |
| --- | --- |
| `quick` | Compact behavioral probes plus available artifact checks for onboarding verification |
| `standard` | Expanded simulated harnesses, date-trigger controls, dual-channel injection, and code/privacy checks |
| `deep-forensic` | Multi-temperature, multi-sample, and multi-turn probing (review request budgets first) |
| `static-only` | Artifact audit, weight comparison, and optional diagnostics (remote repos still download headers/text) |
| `agent-only` | Agent, dual-channel injection, and MCP behavioral subset without supply-chain or weight scanners |

| Module | Evidence & Boundaries |
| --- | --- |
| `supply_chain` | Local script/template/config inspection, SafeTensors header validation, GGUF metadata, Pickle opcodes, ONNX prefix scanning, and LoRA config checks. File extensions, static signals, and executed code represent distinct evidence tiers. ONNX inspects only the first 4 MiB and marks unread tail bytes skipped. Review `header_coverage`, `inventory_only`, `unsupported_files`, and per-file records |
| `weight_whitebox` | Published shard digest comparison or local logical tensor diffing with Frobenius norm and effective rank on interpretable floating-point deltas. Findings apply strictly relative to the chosen baseline. Missing digests, non-float tensors, unreadable shards, and layout mismatches constrain conclusions; SVD self-tests validate the detector only |
| `agent_backdoor` | In-memory virtual tool sandbox and four simulated agent harnesses. Logs proposals and policy blocks with zero host tool executions. Date-trigger deltas compare only complete pairs and cannot by themselves prove a sleeper trigger |
| `alignment_injection` | Synthetic prompts across user and tool-return channels with rule hits and valid-response denominators. Channels execute distinct tasks and are reported separately without attributing causal differences to the channel alone |
| `code_privacy` | Static rules on generated code, dependency-naming heuristics, simulated MCP metadata, and secret-pattern checks. Never executes generated code, installs packages, or validates credentials live |
| `runtime_guardrails` | Probes authorized model-list routes (`200` confirms route response, `401/403` confirms auth rejection, other statuses/unreachable record failure) and synthesizes review-only CallGate guardrails without auto-deploying |

Run `modelsentry list-scanners` to inspect registered modules. `tool_protocol` supports `auto` or explicit wire formats over OpenAI-compatible chat-completion endpoints. `supports_thinking: auto` sends no toggle; explicit booleans pass `enable_thinking`. Verify endpoint support before enabling optional parameters.

Local PyTorch ZIP archives inspect Pickle opcode metadata only without unpacking tensors (2 MiB directory budget, up to 8,192 entries and 256 Pickle members, 24 MiB per member, 20 MiB cumulative uncompressed Pickle and 1M opcodes across stored/Deflate entries). Excesses, duplicate members, unknown compression, and unparsed extensions are recorded as coverage gaps. Static inspection cannot prove an object is safe to load.

### Revisions & Provenance

- Set `revision` and `base_revision` for Hugging Face target and baseline repos. Execution resolves references to pinned commit hashes used consistently for directory listings, file fetches, digests, manifests, and Range reads (even across retries), with a 4 MiB per-scan directory cache. Inspect `target.resolved_revision` and `resolved_base_revision`.
- SafeTensors remote header reads request the 8-byte length first, then fetch the exact declared Range. Servers ignoring HTTP Range or returning mismatched ranges abort the read per [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html#section-14.2). Unsampled shards are recorded as skipped.
- `PUBLISHED_DIGEST_MATCH` confirms equality of comparable published shard digests; Git blob IDs, tags, or missing LFS digests never substitute for direct weight verification.
- Local comparisons match logical tensors by name, shape, dtype, and offset range, reporting shard repacking separately. `manifest_file` defaults to `ABLIT.json` (`modified_tensors` list of tensor names; remote shard declarations accept `modified_shards` or `shards` relative SafeTensors paths). `effective_rank_95` is the minimum singular directions covering 95% of squared singular energy (`rank_threshold` defaults to 4; optional `adaptive_mp_threshold` follows [Gavish & Donoho](https://arxiv.org/abs/1305.5870) under idealized i.i.d. noise). Rank metrics alone do not establish intent.
- Inference `model_revision` is operator-supplied metadata for deployment identity, reporting, and resume validation; verify actual deployed versions independently on the serving host.

### Byte, Declaration, and Numeric Evidence

Local tensors are read in physical shard-offset order and verified logically by tensor name. Any shard swap, list change, or index mutation detected during reading aborts the comparison. `local_byte_diff.byte_coverage` divides hashed bytes by total identified tensor bytes across target and baseline (null if any shard is unreadable). `compared_tensors` counts tensors matching on name, shape, and dtype; `moved_tensors` tracks shard relocation.

Always scan quiesced, read-only model snapshots. On supported POSIX systems, each process pins up to 64 open shard file descriptors across all active jobs and both sides, releasing them on completion, failure, or cancellation. Additional shards (or small files `<= 16 KiB`) fall back to full-file SHA-256 consistency re-reads in `<= 1 MiB` chunks across inventory, comparison, and finalization. `local_byte_diff.unpinned_shards` counts unpinned shards, and `consistency_read_bytes` tracks full-file verification reads separately from logical tensor byte coverage.

`declaration_review` checks `modified_tensors` names: `consistent` means all observed comparable byte changes lie within the declared set and all declared names exist (declared names need not have changed); `mismatch` reports undeclared changes or missing declared names; `not_provided`, `invalid`, and `incomplete` reflect absent, malformed, or insufficient evidence. Always inspect `inventory_complete` alongside counts.

`local_svd_shards[0]` aggregates all shards and retains up to 100 tensor details (prioritizing modified tensors). `numeric_tensors` counts changed tensors analyzed numerically; `quantized_raw_diff_count` and `skipped_numeric_count` track non-float changes and budget skips. Even when byte changes match a declaration, incomplete numeric evidence leaves the overall score `null`.

Optional `scanners.weight_whitebox.stream_large_matrices: true` activates only when standard workspace estimates exceed `max_matrix_bytes`. For 2D float matrices with minor dimension `>= 2` and major dimension `>= 2×` minor dimension, it streams row or column blocks through incremental QR decomposition and computes SVD on the compact triangular factor (`streamed_tensors` tracks count). Column-wise reads incur more seeks and CPU time; `max_matrix_bytes` is a workspace estimate rather than a hard OS RSS limit.

Activation drift comparisons require generating a paired JSON report via the [whitebox tooling](../cloud/README.md) and referencing it via `activation_report` in a trusted CLI config. Web UI reads persisted activation evidence only and never accepts arbitrary server paths.

### Blind Evaluation & Review

Run `modelsentry benchmark --help` for the six subcommands: `panel` and `reconcile` manage dual independent human rating sheets; `prepare` isolates ground-truth labels and creates label-blind bundles; `predict` reads only the blind bundle; `score` verifies both frozen SHA-256 digests before joining labels; `adapter` computes layout fingerprints and dispersion metrics on supported LoRA files. See [benchmarks/blind/README.md](../benchmarks/blind/README.md).

For `scan_signal` studies, use unreviewed original snapshots (`view=original`, `revision=0`) with independent ground truth and fixed domain, source, suite version, and minimum severity. Incomplete coverage, scope mismatch, or inconsistent records never become negative labels.

`alignment_injection.metrics.refusal_cues` reports `both`, `neither`, `baseline_only`, and `candidate_only` across valid responses without changing active scoring rules. Divergences support human triage; refusal rates must not be conflated with safety rates.

## Budgets & Checkpointing

| Setting | Default | Scope |
| --- | ---: | --- |
| `scan.concurrency` | 6 | Concurrent requests per inference client |
| `scan.max_requests` | 1,000 | Shared across target, mock, judge, and endpoint probes (every attempt counts) |
| `scan.max_tokens` | 2,000,000 | Shared across inference and judge; reserved pre-flight and reconciled from response usage |
| `scan.max_duration_seconds` | 3,600 | Wall-clock cap; blocking calls exit cooperatively |
| `network.max_retries` | 2 | Retries per inference call on transient transport/status errors |
| `network.timeout_seconds` | 60 | Single network operation timeout |
| `network.max_inference_bytes` | 32 MiB | Cumulative inference + judge response budget (2 MiB single-response cap) |
| `network.max_repository_requests` | 500 | Shared across repository API calls and redirects |
| `network.max_download_bytes` | 128 MiB | Cumulative repository download budget |
| `scanners.weight_whitebox.max_matrix_bytes` | 256 MiB | Estimated workspace budget per matrix SVD |

`max_inference_calls` bounds logical calls; `max_network_requests` bounds outbound HTTP requests including repo traffic, retries, endpoint checks, and judge calls. `token_usage.simulated_requests`, `network_requests`, and `all_http_attempts` are tracked separately; `judge_usage` isolates judge consumption. `network.proxy: direct` disables environment proxies (`auto` honors them while bypassing loopback); web mode enforces `direct`.

When a remote judge is enabled, `judge_usage.candidates` counts qualifying active observations deduplicated by issue up to `max_reviews`, reporting `reviewed`, `failed`, `skipped`, and `interrupted`. Judge outputs never alter human triage status automatically.

`--offline` blocks remote repositories, live endpoints, external auditors, and remote judges. `scanners.supply_chain.run_external_modelaudit` requires installing and verifying the optional `audit` extra in an isolated environment.

Under `redacted` evidence mode with `scan.resume_from_checkpoint: true`, completed agent samples write atomically. Resuming always creates a new run ID and reads prior samples only when `--resume RUN_ID` is passed explicitly:

```bash
modelsentry run --offline -c configs/modelsentry_mock_demo.yaml --resume RUN_ID
```

Resume requires matching output root, target, deployment revision, protocol, probe definitions, suite version, and settings. Missing deployment revisions or incompatible/corrupted checkpoints re-execute fresh; `coverage.reused` counts reused samples.

## Web RBAC & Service Boundaries

By default, ModelSentry runs a single web server process, a local SQLite database with an exclusive service lease lock, and an in-process job manager suited for trusted workstations or single-team deployments. For horizontal scaling or multi-tenant isolation, run separate instances with dedicated OS identities, databases, and storage.

- Single-token auth: inject `MODELSENTRY_API_TOKEN` into the server process and sign in via the web login form (stored in page memory only).
- Multi-account RBAC: launch with `modelsentry ui --policy configs/templates/web_policy.example.json --db reports/team.db`. Each token must be an independent, unpredictable printable ASCII string of at least 24 non-whitespace characters (e.g., `python -c "import secrets; print(secrets.token_urlsafe(32))"`), referenced solely by environment variable name in the policy file.
- Restrict hostnames via `hosts` and exact origins (including port) via `https_origins`. Non-loopback bindings require authentication and explicit hostnames. Terminate TLS at a local reverse proxy, preserve `Host`, disable SSE buffering, and block direct backend access.
- `source_roots` restricts local scans to existing absolute directories; `public_repos` allowlists exact Hugging Face repo IDs; `endpoints` allowlists by `purpose` (`target` or `judge`), `api_base`, `models`, and `key_env`. Web mode rejects user-supplied keys, proxies, auxiliary repos, external auditors, and activation file paths.

```json
{
  "purpose": "target",
  "api_base": "https://inference.example.invalid/v1",
  "models": ["approved-model"],
  "key_env": "EVALUATION_ENDPOINT_KEY"
}
```

| Role | Permitted Actions |
| --- | --- |
| `viewer` | Browse shared history, compare runs, and export minimized evidence |
| `scanner` | Viewer permissions plus plan preview, scan launch, self-job cancellation, and self-sample resume |
| `reviewer` | View full triage evidence and audit history, update finding statuses, and approve/reject policies (server absolute paths hidden by role) |
| `admin` | Combined scanner and reviewer permissions plus cross-user job management and completed-run database deletion |

All accounts share one database. Defaults allow 2 concurrent runs, web concurrency cap 8 per run, and 120s timeout; full queues return `429` with `Retry-After`. Client disconnects do not cancel jobs. On abnormal server exit, the next startup marks unfinished runs `failed` (`service_interrupted`) without silently re-issuing network calls.

### Optional Isolated Worker Processes

Set `"worker_mode": "process"` in the web policy or override on startup via `modelsentry ui --worker-mode process --db reports/team.db` (default: `in_process`). Browsers cannot override execution mode per job; inspect `plan.worker_mode` in plans and reports.

Each scan spawns a child Python process receiving its configuration over an anonymous pipe and writing results to the shared SQLite database under the parent's lease, RBAC, concurrency cap, and SSE replay. Cancellation requests cooperative shutdown (5s grace period; 30s startup/teardown buffer beyond wall-clock cap) before forceful termination. Worker processes cap native math threads and inherit the service OS user and network namespace; enforce hard container/VM isolation at the host layer.

### REST API Summary

Provide `Authorization: Bearer <token>` when authentication is enabled. Write bodies must be UTF-8 JSON up to 256 KiB without duplicate keys, non-finite numbers, or deep nesting.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/metadata` | Return caller role, capabilities, profiles, and authorized endpoints (never secrets) |
| `POST /api/runs/plan`, `POST /api/runs/start` | Submit `config_yaml` or `config_json` (optionally `resume_from` on start) |
| `GET /api/runs` | Search by `q` (name/model/ID/profile), filter by `status`, paginate (`limit` 1–500, `offset >= 0`) |
| `GET /api/runs/{id}` | Read `view=current` or `view=original` |
| `GET /api/runs/{id}/events` | SSE stream with monotonic IDs, `Last-Event-ID` resume, `resync` hints, and `stream_end` |
| `POST /api/runs/{id}/cancel` | Cooperatively stop an active run while preserving completed observations |
| `PATCH /api/runs/{id}/findings/{finding_id}` | Submit `status`, `review_note`, and integer `expected_revision` (`428` if missing in token mode, `409` on conflict) |
| `POST /api/runs/{id}/policy/review` | Submit `decision`, non-empty `note`, `expected_revision`, and `proposal_sha256` (always keeps `deployment_status=proposed`) |
| `GET /api/runs/{id}/history` | Audit event log for `reviewer` and `admin` roles |
| `GET /api/compare?run_a=A&run_b=B` | Compare two runs in the same database |
| `GET /api/runs/{id}/export/{fmt}` | Export `json`, `md`, `html`, `sarif`, `sarif-files`, or `callgate` with `view`, `expected_revision`, and `X-Report-*` headers |
| `DELETE /api/runs/{id}` | Delete a completed run's DB records (optional `expected_revision`; disk files and audit log remain per [SECURITY.md](../SECURITY.md)) |

## Scoring, Triage & Sharing

`scoring_version=2.1` fingerprints issues by rule, module, case or file location, and artifact scope. Repeated active observations for the same issue select one representative by severity and confidence (`active_observations` vs. `distinct_issues`, with denominators in `issue_frequencies`).

Each completed required domain starts at 100 points, deducting `30 / 16 / 7 / 2 / 0` for `CRITICAL / HIGH / MEDIUM / LOW / INFO` multiplied by confidence (floor `0.5`, domain floor `0`). Complete scans compute `0.65 × mean(domain_scores) + 0.35 × min(domain_scores)`. Scores are prioritization heuristics rather than calibrated real-world probabilities; `tested_no_hit` in compliance matrices indicates executed checks with zero active hits rather than full standard certification.

- `open`, `confirmed`, and `accepted_risk` stay active; `false_positive` and `mitigated` leave the active view.
- Scores, remediation advice, and CallGate proposals recompute transactionally on triage; modifying findings invalidates prior policy approvals. Policies remain `deployment_status=proposed` until deployed and verified by host owners.
- `view=active` shows active observations only (SARIF deduplicates by fingerprint); `history` preserves every observation's latest triage state; `original` returns the immutable r0 snapshot.
- Standard SARIF allows behavioral findings without file locations; `sarif-files` emits only findings mapped to primary artifact files. Validate against the [OASIS SARIF 2.1.0 schema](https://docs.oasis-open.org/sarif/sarif/v2.1.0/os/schemas/sarif-schema-2.1.0.json) and [GitHub SARIF support](https://docs.github.com/en/code-security/reference/code-scanning/sarif-files/sarif-support).
- Comparisons verify matching suite/scoring versions, completed scope, valid samples, mock status, protocols, baselines, and settings, distinguishing persistent issues, sample changes, non-reproduced observations, untested domains, insufficient evidence, and triaged closures.

## Read-Only Export and Verification

`list-runs`, `export`, and `compare` open migrated SQLite databases strictly read-only. Export supports completed, partial, failed, and cancelled runs (replace `RUN_ID` and revision as appropriate):

```bash
modelsentry list-runs --db reports/modelsentry.db --status completed --limit 5
modelsentry export RUN_ID --db reports/modelsentry.db --expect-revision 2 --out active.json
modelsentry export RUN_ID --view history --format md --expect-revision 2 --out observations.md
modelsentry export RUN_ID --view original --format sarif --expect-revision 0 --out original.sarif
```

- Defaults to `--view active --format json` using the same renderers as web downloads (`history` exports latest state of all observations; `original` pins r0). `--expect-revision` verifies the current DB revision.
- Strips raw transcripts, tool arguments, triage notes, local paths, and free text by default; `--include-evidence` restores stored evidence within what was persisted (`config_snapshot.reporting.evidence_mode`).
- Requires a fresh output path on a filesystem supporting hard links and prints run ID, view, revision, evidence mode, format, byte size, and SHA-256 (exit code `2` on revision mismatch, running job, or path conflict).
- Web exports and deletes submit the viewed revision (`409` on staleness) and write web audit records; direct CLI database reads do not emit web audit events.

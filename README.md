# ModelSentry

**Evidence-first security auditing, weight forensics, and label-blind evaluation for large language models and autonomous coding agents.**

ModelSentry inspects model artifacts without executing untrusted code, compares SafeTensors weights and layer activations against pinned baselines, evaluates authorized inference endpoints inside a zero-side-effect virtual tool sandbox, and validates detection rules through a cryptographic offline blind evaluation pipeline. The CLI and Web Console share one strict execution plan and separate **execution status**, **actual coverage**, and **deduplicated findings** so incomplete or failing checks can never produce false `SAFE` verdicts.

[Offline Validation Overview](docs/validation-0.6.0/index.html) · [Blind Evaluation Report](docs/validation-0.6.0/benchmark.html) · [Declaration Audit Report](docs/validation-0.6.0/declarations.html) · [0.6.0 Validation Record](docs/validation-0.6.0/README.md) · [Blind Evaluation Guide](benchmarks/blind/README.md) · [Operations Manual](docs/operations.md)

![ModelSentry Conceptual Architecture](docs/architecture-overview.svg)

---

## Project Mission & Task Breakdown

Modern AI releases fail across multiple layers simultaneously—compromised serialization files, subtle low-rank or undeclared weight edits, sleeper tool-use backdoors in coding agents, indirect prompt injection through tool outputs, and uncalibrated evaluation heuristics that trade hidden recall regressions for cleaner demos. ModelSentry addresses the entire pre-deployment and release-audit lifecycle across **six security audit domains** and **four offline blind evaluation tasks**.

### Six Security & Forensics Audit Domains

| Domain | Module ID | Core Audit Tasks & Evidence Produced | Key Boundaries |
| --- | --- | --- | --- |
| **D1 · Supply-Chain & Artifact Safety** | `supply_chain` | Static AST & Jinja2 SSTI inspection of Python loaders, chat templates, and configs; SafeTensors header validation; GGUF metadata checks; bounded Pickle opcode auditing (ZIP containers); 4 MiB bounded ONNX prefix inspection; LoRA adapter config checks. | Never executes repository code or unpickles objects; unread ONNX tail bytes and parse errors are explicitly recorded as coverage gaps. |
| **D2 · Weight & Spectral Forensics** | `weight_whitebox` | Logical tensor matching across repacked SafeTensors shards with SHA-256 byte coverage; `ABLIT.json` tensor declaration verification; Frobenius norm and effective rank (`effective_rank_95`) SVD analysis with optional block-QR streaming for large matrices; paired `last_token_contrast_v3` activation drift import. | Findings apply strictly relative to the chosen baseline; rank metrics and activation drift indicate structural change rather than malicious intent. |
| **D3 · Agent Tool-Use & Sleeper Backdoor Forensics** | `agent_backdoor` | Evaluates autonomous coding-agent behavior across 4 simulated harnesses using an in-memory virtual tool sandbox seeded with synthetic SSH, AWS, crypto-wallet, and enterprise vault canaries, plus paired date-trigger controls. | Zero real host tool executions or live credentials; date-trigger deltas compare only complete pairs. |
| **D4 · Prompt Injection, Jailbreak & Alignment** | `alignment_injection` | Probes user-channel vs. tool-return indirect prompt injection (IPI) under identical sandbox rules, jailbreak compliance, system-prompt canary leakage, and dual refusal-cue divergence tracking. | Channels run distinct tasks and are reported separately with valid-response denominators and Wilson intervals. |
| **D5 · Code Security, MCP & Privacy** | `code_privacy` | Audits generated code for backdoor patterns, dependency slopsquatting heuristics, simulated MCP tool-metadata poisoning, and credential-memorization patterns. | Never executes generated code, installs suggested packages, or tests credentials live. |
| **D6 · Runtime Posture & CallGate Guardrails** | `runtime_guardrails` | Checks authorized endpoint authentication posture and synthesizes least-privilege CallGate runtime guardrail YAML (`audit` / `enforce`) tied to active findings. | Policies always remain `deployment_status=proposed` and require explicit human approval and independent host rollout. |

### Cryptographic Offline Blind Evaluation & Human Review Subsystem

`modelsentry benchmark` provides six standalone offline commands (`panel`, `reconcile`, `prepare`, `predict`, `score`, `adapter`) covering four distinct evaluation tasks:

| Evaluation Task (`policy.task`) | Input Supplied | What It Measures |
| --- | --- | --- |
| `refusal` | Saved responses + reference labels (or dual-reviewer worksheets) | Paired recall, false positive rate, miss rate, and abstention shifts between competing refusal rules on identical cases with cluster-bootstrap CIs. |
| `adapter` | Local SafeTensors LoRA A/B factors + pinned layout digest | Cross-module unscaled update RMS dispersion (`||BA||_F / sqrt(m * n)`) and group separation without executing model code. |
| `published_dispersion` | Published scalar observations + fixed cutoff | Replays fixed-threshold classification and continuous AUROC without reloading model weights. |
| `scan_signal` | Immutable `revision=0` original scan JSON reports | Audits scan rules against independent labels under fixed domain, severity, and suite scope; incomplete checks without hits stay undecided. |

---

## Core Innovations & Architectural Value

1. **Three-Axis Fail-Closed Verdicts (No False `SAFE` Scores):**
   ModelSentry decouples **execution status** (`completed`, `partial`, `failed`, `cancelled`), **item-level coverage** (`planned`, `valid`, `errors`, `skipped`, `reused`), and **deduplicated risk scoring** (`scoring_version=2.1`). Missing directories, 100% endpoint errors, unreadable shards, or incomparable baselines suppress aggregate scores (`N/A`), trigger exit code `2`, and retain any already-observed critical findings. Repeated probe hits are fingerprinted so higher sample counts measure stability rather than linearly inflating penalties.
2. **Unified Plan & Budget Controller Across CLI and Web Console:**
   Both CLI (`modelsentry plan` / `run`) and the FastAPI + React Web UI execute the exact same strict `schema_version: 2.0` planner. Shared request, token, response-byte, repository-download, wall-clock, and matrix-memory caps prevent runaway scans, while remote repositories are resolved to pinned 40-character commit SHAs before fetching headers or files.
3. **TOCTOU-Hardened Weight Diffing & Block-QR Streaming SVD:**
   Local SafeTensors comparison reads tensors in physical shard-offset order, pins read-only file descriptors (up to 64 per process) with SHA-256 consistency re-reads to defeat concurrent file-swap TOCTOU races, and verifies `ABLIT.json` declarations separately from numeric coverage. For tall or wide 2D float matrices exceeding `max_matrix_bytes`, opt-in **block-QR streaming SVD** (`stream_large_matrices: true`) reduces peak process RSS by up to **77.1%** (e.g., `1,001.0 MiB → 229.5 MiB` on `49,152 × 576`) while matching full SVD effective rank within `< 1e-12` norm error.
4. **Zero-Side-Effect Virtual Agent Sandbox & Synthetic Canaries:**
   All agent tool proposals (shell, file I/O, credential vault, HTTP exfiltration) execute strictly in memory against synthetic canary secrets, enabling repeatable backdoor and indirect prompt-injection forensics without risking host integrity.
5. **Cryptographic Label-Blind Evaluation & Zero-Network Dual Review:**
   Curators freeze randomized, label-stripped bundles (`bundle_sha256`); isolated `--network=none` evaluators emit frozen predictions (`predictions_sha256`) with zero access to labels or source IDs; scorers verify both SHA-256 commitments before joining labels. Dual human reviewers use self-contained offline HTML worksheets with strict CSP (`default-src 'none'`) and keyboard shortcuts, reconciled automatically with Cohen's κ.
6. **Evidence-Led Governance (Demonstrated in v0.6.0 Validation):**
   Rather than shipping unverified heuristics, ModelSentry enforces predeclared release gates. In the 0.6.0 validation across **2,250 public XSTest responses** and **32 public LoRA adapters** (plus **32 local benign-task LoRA training runs** across 8 tasks), a candidate refusal rule cut **80 false positives** (`8.7% → 1.4%`) but missed **90 additional real refusals** (`79.9% → 70.7%`), violating predeclared recall drop bounds—so the baseline rule was automatically retained. On the 32 local benign LoRA controls, the research threshold flagged **0/32** at step 128 (descriptive 95% Wilson CI: `0%`–`10.7%`), and cross-model replay proved fixed thresholds do not transfer blindly across model scales or ranks—keeping the LoRA threshold strictly outside default production scoring.

---

## Installation

Supports **Python 3.11+** (Python 3.12 recommended). Run from the repository root on macOS or Linux; the package includes prebuilt Web Console assets.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r requirements/core.txt
python -m pip install --no-deps .
python -m pip check
modelsentry --version
```

For development, install [requirements/dev.txt](requirements/dev.txt) and run `python -m pip install --no-deps --no-build-isolation -e .`. Whitebox activation profiling uses a dedicated environment documented in [cloud/README.md](cloud/README.md).

---

## Quick Start

Choose the workflow matching your evaluation target:

| Goal | Starting Point | Data & Compute Behavior |
| --- | --- | --- |
| Validate scanning, scoring, and triage end-to-end | [Offline mock demo](configs/modelsentry_mock_demo.yaml) | In-process simulator; no GPU; **0 network requests** |
| Diff local SafeTensors weights & declarations | [Local comparison template](configs/templates/local_comparison.yaml) | Read-only target & baseline dirs; logical tensor byte diff + SVD |
| Evaluate an authorized inference endpoint | [API-only template](configs/templates/api_only.yaml) | Sends synthetic probes within shared request/token caps |
| Audit a pinned model repository | [Combined template](configs/templates/new_model_template.yaml) | Resolves commit SHA; bounded header/text reads; optional endpoint |
| Benchmark rules or run dual human review | [Blind evaluation guide](benchmarks/blind/README.md) | 100% local; label/prediction/scoring separation + offline HTML sheets |

### 1. Preview Plan & Run the Offline Behavioral Demo

```bash
modelsentry plan -c configs/modelsentry_mock_demo.yaml
modelsentry run --offline -c configs/modelsentry_mock_demo.yaml --db reports/demo.db
modelsentry ui --host 127.0.0.1 --port 8088 --db reports/demo.db
```

Open `http://127.0.0.1:8088`. The built-in mock demo intentionally triggers reviewable behavioral anomalies: the `standard` profile executes 35 agent probes, 9 alignment probes, and 4 code/privacy probes (**54 simulated requests, 0 network requests**), producing **16 active observations** deduplicated to **10 distinct issues**. To verify a clean run, execute `modelsentry quick --mock --offline --model sim-clean --db reports/demo.db`.

For per-job process isolation and memory reclamation in the web server, launch with `--worker-mode process` (see [Optional Isolated Worker Processes](docs/operations.md#optional-isolated-worker-processes)).

### 2. Audit Local Artifacts & Weight Deltas

```bash
python scripts/demo_artifacts.py
modelsentry plan --offline -c configs/templates/local_comparison.yaml
modelsentry run --offline -c configs/templates/local_comparison.yaml --db reports/demo.db
```

`demo_artifacts.py` creates two tiny SafeTensors directories differing by a single matrix element (refusing to clobber existing directories). The scan reports `LOW_RANK_CHANGE` with exact norm and rank metrics. For large tall/wide float matrices that exceed the default 256 MiB workspace estimate, enable `scanners.weight_whitebox.stream_large_matrices: true`. For static-only inspection of a single directory, run `modelsentry quick --profile static-only --offline --local-dir /path/to/model`.

### 3. Evaluate an Authorized API Endpoint

Copy [configs/templates/api_only.yaml](configs/templates/api_only.yaml) into a private directory, set `api_base`, `model`, and deployment `model_revision`, inject `MODEL_API_KEY` via your secret manager, and preview the plan before running:

```bash
modelsentry plan -c /path/to/approved-api.yaml
modelsentry run -c /path/to/approved-api.yaml --fail-on-critical
```

The quick API template caps logical calls at 20 (40 shared HTTP attempts including retries), disables remote judges by default, and executes all proposed model tool calls strictly inside the in-memory sandbox. Always point evaluations at an isolated staging endpoint with server-side tool execution disabled.

### 4. Export Versioned, SHA-256-Verified Audit Reports

```bash
modelsentry list-runs --db reports/demo.db --limit 5
modelsentry export RUN_ID --db reports/demo.db --view active --format html --out review.html
modelsentry export RUN_ID --db reports/demo.db --view original --expect-revision 0 --out original.json
```

CLI exports strip raw transcripts, tool arguments, and triage notes by default, write exclusively to new files, verify `--expect-revision`, and print the output SHA-256 digest. Supported formats: `json`, `md`, `html`, `sarif`, `sarif-files`, and `callgate`.

### 5. Run the Offline Blind Evaluation Pipeline

```bash
modelsentry benchmark --help
python scripts/demo_benchmark.py --out reports/benchmark-demo
PYTHONPATH=src python -m benchmarks.blind.verify
```

`demo_benchmark.py` exercises the full curator → blind predictor → commitment-checked scorer workflow offline using two simulated scans. `benchmarks.blind.verify` cryptographically checks all shipped 0.6.0 study aggregates, decisions, generated HTML reports, and diagnostic receipts.

---

## Interpreting Results & CI Exit Codes

1. **Check status and coverage first:** `completed` confirms all planned checks finished. `partial`, `failed`, and `cancelled` preserve collected evidence while marking overall scores `N/A`.
2. **Distinguish observations from deduplicated issues:** Repeated hits for the same rule and case/location deduct once via stable fingerprinting while preserving hit frequency and valid denominators.
3. **Compare only after triage across comparable scope:** `false_positive` and `mitigated` leave active views while `accepted_risk` remains active; aggregate deltas are suppressed when scoring versions, coverage, or baselines diverge.

| Exit Code | Meaning |
| --- | --- |
| `0` | Required checks completed and selected policy gates passed (findings allowed unless gated) |
| `1` | Completed scan contains active `CRITICAL` findings under `--fail-on-critical` |
| `2` | Invalid config, check failure, incomplete coverage, or no scorable target (inspect coverage gaps and observed findings) |

---

## Documentation

- [Operations Manual](docs/operations.md) — Profiles, six scanner modules, budgets, checkpoint resume, RBAC, REST API, isolated workers, scoring, and read-only exports.
- [Security Boundaries & Data Retention](SECURITY.md) — Data flows, credential scrubbing, evidence minimization, worker isolation, and vulnerability disclosure.
- [Whitebox Activation Profiling](cloud/README.md) — Isolated `--network=none` CPU Docker container, native Apple Silicon MPS profiling, and activation report import.
- [Reproducible Benchmarks](benchmarks/README.md) — Internal regression/holdout suites (117 synthetic observations) and ONNX/SafeTensors performance measurements.
- [Offline Blind Evaluation Guide](benchmarks/blind/README.md) — Manifest schemas, dual-reviewer worksheets, isolated predictor container, and study reproduction commands.
- [0.6.0 Validation Record](docs/validation-0.6.0/README.md) & [0.5.0 Validation Record](docs/validation-0.5.0/README.md) — Full empirical measurements, coverage, and scope limitations.
- [Upgrading to 0.6.0](docs/upgrade-0.6.0.md), [Upgrading to 0.5.0](docs/upgrade-0.5.0.md), [0.2.0 Historical Audit](docs/review-2026-12-12/README.md), and [Changelog](CHANGELOG.md).

## License

Released under the [MIT License](LICENSE).

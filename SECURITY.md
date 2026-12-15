# Security Boundaries & Data Retention

Run ModelSentry only against targets and artifacts you are explicitly authorized to evaluate. Use a dedicated OS service account and isolated working directory, and mount model inputs read-only. Default settings are intended for a trusted single-user local workstation. Multi-user deployments share a single history database; separate teams require isolated service instances, credentials, databases, output directories, and network boundaries.

## Data Flow

| Path | Data That May Leave the Host | Exposure Controls |
| --- | --- | --- |
| Local static audit, weight diff, and in-process mock | Zero application network traffic when `--offline` is enabled | Set `network.offline: true` and enforce outbound network isolation at the container/OS layer |
| Remote repositories | Repository ID, commit revision, relative paths, and HTTP headers; CLI may use local Hugging Face tokens | Grant read-only credentials only; web mode restricts to public repos and ignores local hub tokens |
| Target inference endpoints | Model name, synthetic evaluation prompts, virtual tool schemas/outputs, and prior turn messages | Use isolated staging endpoints, review provider retention/billing policies, and disable server-side tool execution |
| Optional remote judge | Rule ID, module, severity, evidence type, tool-call/block counts, presence of file location, and rule advice | Default is `rule_only`; remote judge requests omit file paths, raw excerpts, tool arguments, and target model names |
| Optional external auditor | Local third-party process reads the selected artifact directory | Opt-in on trusted CLI only; environment and output are bounded, while OS-level sandboxing remains the operator's responsibility |
| Local blind evaluation & review | Zero network access required at runtime; preparation directory and offline review sheets contain raw inputs | Keep an isolated private workspace; expose only `prepared/blind` to the evaluator and store source manifests, label keys, votes, predictions, and aggregates separately |
| Whitebox activation profiling | Native process may access local caches; explicit download mode contacts model hubs | Prefer the [isolated CPU container](cloud/README.md) with read-only mounts, `--network=none`, and strict memory/CPU caps |

Static auditing never executes repository Python modules or unpickles serialized weights. Parsers, model loaders, and third-party libraries can still encounter malformed inputs or high resource usage. When inspecting untrusted artifacts, run inside disposable environments with dedicated accounts and OS-level resource/network limits. Prevent concurrent modification of input directories during a scan.

## Credentials & Evidence Minimization

- CLI YAML configs support environment variable interpolation; review resolved plans before execution (`modelsentry plan`). Store secrets in dedicated environment variables rather than CLI arguments, committed configs, tags, file paths, or triage notes. Web mode disables environment variable expansion and loads credentials strictly from server-authorized policies.
- Run snapshots use an explicit field allowlist. Before writing reports, databases, checkpoints, or event logs, ModelSentry scrubs configured keys, common credential patterns, URL query strings, and model reasoning traces. Pattern redaction cannot guarantee removal of arbitrary proprietary text, encoded secrets, or split tokens.
- The default `reporting.evidence_mode: redacted` retains scrubbed excerpts, visible assistant replies, and tool call traces for authorized triage. `minimal` strips prompts, responses, excerpts, tool arguments, multi-turn transcripts, judge explanations, and free-text fields, and disables sample checkpoint/resume. Model names, relative paths, rule verdicts, summaries, metrics, and reviewer notes still require access control.
- Review exported files before sharing. Web `viewer`/`scanner` roles and default `modelsentry export` emit minimized evidence, though target names, repo IDs, endpoint URLs, rule IDs, and relative paths may still be sensitive. Passing `--include-evidence` exports full stored evidence and triage notes. Direct filesystem access to SQLite databases, report directories, and backups bypasses web RBAC and requires separate OS access controls.
- The local web server trusts loopback clients by default. Enable authentication and run under a dedicated OS user whenever untrusted local processes share the host. Terminate TLS at a reverse proxy for remote access, restrict direct backend connections, avoid passing tokens in URLs or proxy logs, and restart the service after token rotation.

## Evaluation Artifacts & Worker Processes

- Blind evaluation commands operate directly on supplied manifests; `evidence_mode` does not automatically scrub study manifests, raw inputs, or HTML rating sheets. Review sensitive content and authorization scope in a private workspace first, and secure browser download folders used for offline rating sheets.
- Deliver each reviewer worksheet only to its assigned reviewer. Each sheet uses independent randomized tokens; filenames alone do not prove independent review. Restrict access to `panel-private.json`, `private.json`, raw manifests, predictions, and item-level labels. Record prediction SHA-256 digests independently before revealing label keys. Digests verify artifact consistency and do not substitute for cryptographic signing or organizational oversight.
- Blind bundles still contain the raw responses, scalar values, or reordered tensors needed for evaluation. Public datasets, repeated responses, or distinctive measurements may hint at sample identity. Even aggregate reports can leak metadata via study names, stratum labels, small-cell counts, or hashes; review before external distribution.
- Optional `worker_mode=process` isolates each scan inside a dedicated child process while the parent web server manages RBAC, concurrency caps, cancellation, and SQLite leases. Authorized endpoint credentials are passed only over an anonymous pipe. Child processes share the same OS user identity as the web server and do not provide multi-tenant kernel isolation; enforce hard CPU, memory, disk, and network limits at the host/container layer.

## Retention, Migration & Deletion

By default, `reports/modelsentry.db` stores original snapshots, current triaged state, audit logs, and job ownership, while `reports/runs/<run_id>/` stores exported reports, CallGate policy drafts, optional checkpoints, and SVD self-test artifacts. Back up and protect both locations together. Before opening a legacy database with a newer version, stop writers and create a [reversible backup](docs/upgrade-0.5.0.md).

The UI delete action lets administrators remove completed runs' database records, original snapshots, and job ownership rows. Files on disk, prior downloads, external backups, and audit history remain intact. No automatic TTL or cryptographic erasure is built in; data owners must manage disk copies, SQLite freelist pages, logs, and backups according to organizational retention policies. Because the local audit table can be altered by a database administrator, forward audit events to an independent log sink in regulated environments.

Database upgrades scrub known credential fields from legacy records while leaving pre-existing disk snapshots and backups untouched. If any real secret was captured in a legacy report, revoke or rotate the credential first and dispose of historical copies per incident-response policy.

## Reporting Security Issues

Report vulnerabilities privately to the maintainers through the organization's private security channel, including a minimal reproduction, software version, impact scope, and any mitigations applied. Use synthetic data only and strip access tokens, user content, internal paths, and proprietary model weights. Never upload sensitive scan reports to public issue trackers.

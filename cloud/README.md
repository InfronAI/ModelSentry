# Optional Whitebox Activation Profiling

Core ModelSentry scans inspect artifact files without loading weights into a deep-learning runtime. This standalone workflow loads causal language model weights via Hugging Face Transformers in an isolated process to collect controlled, offline activation drift evidence. Select two comparable causal LMs with complete SafeTensors weights, configs, and tokenizers using standard architectures that support `output_hidden_states=True` under `trust_remote_code=False`. See the [Transformers model documentation](https://huggingface.co/docs/transformers/en/main_classes/model).

## Running in a Restricted CPU Container

Build the image from the repository root. Building downloads pinned dependencies; execution reads only the mounted model directories. Configure Docker to allow bind mounts for the input and report parent directories.

```bash
docker build -f cloud/Dockerfile -t modelsentry-whitebox:0.6.0 .
mkdir -p reports
bash cloud/run_isolated.sh /path/to/candidate /path/to/baseline reports/activation.json
```

The runner mounts only the two read-only model directories and a temporary output directory under a non-root user, `--network=none`, a read-only root filesystem, dropped Linux capabilities, and process/file-descriptor limits. Defaults cap resources at 2 CPUs, 4 GiB RAM, and 512 MiB tmpfs (override memory via `MODELSENTRY_WORKER_MEMORY`). The script requires a new output path with no commas, and input directories should contain only files needed for measurement. See [Docker run options](https://docs.docker.com/engine/containers/run/).

CPU execution uses `float32`, so weight loading, workspace buffers, and hidden states consume substantial RAM. The script loads the two models sequentially; feasible model sizes depend on host RAM and architecture. Timing and memory on tiny synthetic fixtures do not extrapolate to multi-billion-parameter checkpoints.

Merge the following block into [local_comparison.yaml](../configs/templates/local_comparison.yaml), keeping target and baseline order identical:

```yaml
scanners:
  weight_whitebox:
    enabled: true
    run_local_shard_diff: true
    activation_report: reports/activation.json
```

Run `modelsentry run --offline -c /path/to/comparison.yaml` via CLI and inspect `weight_whitebox.metrics.activation_comparison` alongside the `activation` coverage record. The web server rejects arbitrary server-side file imports.

## Native Environment & Smoke Tests

In trusted local environments you may use a dedicated virtual environment. The CPU lockfile targets Python 3.12 with pinned hashes in [whitebox-cpu.txt](../requirements/whitebox-cpu.txt):

```bash
bash cloud/setup_cloud.sh cpu
PYTHONPATH=src .venv-cloud/bin/python cloud/whitebox_activation_scan.py \
  --target-model /path/to/candidate --base-model /path/to/baseline \
  --device cpu --output reports/native-activation.json
.venv-cloud/bin/python tests/support/whitebox_smoke.py \
  --isolated --core-python "$PWD/.venv/bin/python"
```

The smoke test exercises both the CPU container and the core `.venv` installation by generating two-layer random SafeTensors checkpoints and comparing identical vs. independently initialized pairs. Omit `--isolated` and `--core-python` to test native execution alone. Both native and containerized commands require a fresh output path outside both model directories.

`bash cloud/setup_cloud.sh accelerator` installs the optional `whitebox` extra including [Accelerate](https://huggingface.co/docs/transformers/main/en/big_models). `--device` accepts `cpu`, `cuda`, `mps`, and `auto` (defaults: `float32` on CPU, `float16` on MPS/CUDA; override with `--dtype float32` or `--dtype float16`). Prefer explicit device selection, verify the recorded device in the output JSON, and keep MPS CPU fallback disabled (`PYTORCH_ENABLE_MPS_FALLBACK=0`). Version 0.6.0 was verified natively on Apple Silicon (`cpu/float32`, `mps/float32`, `mps/float16`) and in the isolated Linux CPU container; CUDA paths have not been hardware-verified on this release. See [validation records](../docs/validation-0.6.0/README.md#whitebox-retesting).

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 PYTHONPATH=src \
  .venv-cloud/bin/python cloud/whitebox_activation_scan.py \
  --target-model /path/to/candidate --base-model /path/to/baseline \
  --device mps --dtype float32 --output reports/mps-f32.json
```

Native profiling verifies local weight and config digests before and after loading, rejecting missing, unexpected, or mismatched parameter tensors. Remote downloads are allowed only in native mode when `--allow-download` is explicitly set alongside full 40-character commit hashes for each repository; download traffic is independent of core CLI budgets.

## Interpreting Results

- Reports record `method`, `device`, `dtype`, and runtime library versions. Qualifying legacy `last_token_contrast_v2` files remain importable with `device: unknown`. Run comparisons suppress weight score deltas (and aggregate deltas relying on weight scores) when method, device, dtype, or runtime versions differ.
- Imported details appear under `modules -> weight_whitebox -> metrics.activation_comparison`. The web console lets reviewers toggle between direction cosine similarity and contrast norm ratio and step through layers (0-indexed) via slider or arrow keys.
- `last_token_contrast_v3` runs four descriptive contrast prompt pairs in pure forward passes (no generation or tool execution), computes the mean difference of last-token hidden states per layer, and compares directional cosine similarity and norm ratio between target and baseline.
- Exploratory diagnostic bounds flag a layer when direction cosine `< 0.7`, norm ratio `< 0.4`, or norm ratio `> 1.8`. Layer drift can arise from benign instruction tuning, tokenizer updates, or numeric precision changes and always requires human interpretation.
- `NO_DRIFT_ABOVE_THRESHOLD` applies strictly to the four descriptive prompt pairs. `ACTIVATION_DRIFT_DETECTED` warrants manual review. `INCOMPARABLE` indicates failed preconditions (exit code `2`). Running without a baseline yields `PROFILE_ONLY`, whereas unified scan reports accept only paired two-model comparisons.
- Import validation verifies method identifier, prompt-pair digest, target/baseline identity, contiguous layer indices, finite numeric bounds, and completeness (plus logical tensor and config digests for local sources), and recomputes the summary verdict inside the core scanner. Digest checks ensure consistency rather than proving execution on a trusted host; retain provenance records independently.

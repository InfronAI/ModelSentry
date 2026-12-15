# Build from the repository root: docker build -f cloud/Dockerfile -t modelsentry-whitebox:0.6.0 .
# This reproducible image is CPU-only. GPU installations use the optional whitebox extra.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
WORKDIR /opt/worker
COPY requirements/whitebox-cpu.txt /opt/worker/requirements.txt
RUN python -m pip install --no-cache-dir --disable-pip-version-check \
    --only-binary=:all: --require-hashes \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt && python -m pip check
COPY src/modelsentry/__init__.py ./modelsentry/
COPY src/modelsentry/core/__init__.py src/modelsentry/core/activation.py src/modelsentry/core/artifacts.py src/modelsentry/core/files.py src/modelsentry/core/tensor_svd.py ./modelsentry/core/
COPY cloud/whitebox_activation_scan.py ./
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/huggingface HOME=/tmp OMP_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
USER 65532:65532
ENTRYPOINT ["python", "/opt/worker/whitebox_activation_scan.py"]

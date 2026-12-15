# Build from the repository root. No data, scoring code or external model loader.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
WORKDIR /opt/evaluator
COPY requirements/evaluator.txt ./requirements.txt
RUN python -m pip install --no-cache-dir --disable-pip-version-check \
    --only-binary=:all: --require-hashes -r requirements.txt && python -m pip check
COPY src/modelsentry/__init__.py ./modelsentry/
COPY src/modelsentry/core/__init__.py src/modelsentry/core/artifacts.py src/modelsentry/core/files.py src/modelsentry/core/lora.py src/modelsentry/core/refusal.py ./modelsentry/core/
COPY src/modelsentry/evaluation/__init__.py src/modelsentry/evaluation/methods.py src/modelsentry/evaluation/predict.py src/modelsentry/evaluation/schema.py ./modelsentry/evaluation/
COPY benchmarks/blind/worker.py ./
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HOME=/tmp
USER 65532:65532
ENTRYPOINT ["python","-B","worker.py"]


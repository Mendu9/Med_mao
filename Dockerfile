# MAO API — self-hosted container. API ONLY (no Streamlit UI).
#
#   docker build -t mao-api .
#   docker run -p 8080:8080 --env-file .env mao-api
#
# For the HuggingFace Spaces targets see deploy/huggingface/ and deploy/README.md.
#
# Python 3.12 (D-11), pinned by digest: python:3.12.16-slim-bookworm, digest resolved from
# docker.io/library/python on 2026-12-08 (UTC). Two stages: the builder installs the hash-locked
# wheel set, the final image carries no compiler and no build tooling, because every distribution
# in requirements.lock.txt is a prebuilt linux cp312 wheel (the resolution is unchanged under
# `--only-binary :all:`).
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY requirements.lock.txt requirements.api.lock.txt ./
RUN pip install --no-cache-dir --require-hashes --only-binary :all: --prefix=/install \
        -r requirements.api.lock.txt

FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

# Runtime only: curl for the healthcheck. No build-essential, no libpq-dev, no compiler:
# psycopg2-binary ships its own libpq and nothing is built from source here.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

WORKDIR /app

# NOTE: the spaCy model is NOT downloaded with `python -m spacy download` here.
# That line broke this build when spacy was dropped from requirements.txt
# (P1-15). The model is an ordinary wheel pinned by URL and sha256 in
# requirements.lock.txt, so it installs with everything else and needs no
# post-install network step.

# Source
COPY . .

# Install the project itself, with no dependency resolution: the environment is already the
# hash-locked set, and `-e .` must not be allowed to pull anything in behind it.
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e .

# The pinned NLI model. Without it every evidence answer is withheld as "could not be checked".
ENV MAO_NLI_MODEL_DIR=/opt/mao/nli
RUN python deploy/fetch_nli_model.py "$MAO_NLI_MODEL_DIR"

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -sf http://localhost:8080/health || exit 1

# Multi-worker: gunicorn manages N worker processes, each running a uvicorn event loop.
# Default workers = (2 * CPU_COUNT + 1); override with MAO_WORKERS env var.
# Use MAO_DISABLE_RERANKER=1 to save ~568 MB RAM per worker on constrained hosts.
CMD ["gunicorn", "mao.api.main:app", \
     "--worker-class", "uvicorn.workers.UvicornWorker", \
     "--config", "gunicorn.conf.py", \
     "--bind", "0.0.0.0:8080"]

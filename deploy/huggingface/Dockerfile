# MAO — HuggingFace Spaces, Docker SDK variant (two processes: FastAPI + Streamlit).
#
# Build from the REPO ROOT so the whole source tree is in context:
#   docker build -f deploy/huggingface/Dockerfile -t mao-hf .
#
# The existing Space uses the **Space branch's** root Dockerfile (`publish/medmao-space-evals`):
# one process, `streamlit run app.py`, `EXPOSE 8501`, matching that branch's `app_port: 8501`,
# which is what its retired Streamlit SDK did. That is NOT the root Dockerfile of this branch,
# which is the API-only self-hosted gunicorn image on 8080. This file is a third thing again, the
# two-process variant, and nothing deploys it; see deploy/README.md for all three.
#
# Python 3.12 (D-11), pinned by digest: python:3.12.16-slim-bookworm, digest resolved from
# docker.io/library/python on 2026-12-08 (UTC). Two stages: the builder installs the hash-locked
# wheel set, the final image carries no compiler and no build tooling, because every distribution
# in requirements.lock.txt is a prebuilt linux cp312 wheel.
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY requirements.lock.txt ./
RUN pip install --no-cache-dir --require-hashes --only-binary :all: --prefix=/install \
        -r requirements.lock.txt

FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

# Runtime only: curl for the readiness probe in start_hf.sh. No compilers, no build-essential,
# no libpq-dev, no git: nothing is built from source in this image.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

WORKDIR /app

# Source
COPY . .

# The project itself, with no dependency resolution: the environment is already the hash-locked
# set, and `-e .` must not pull anything in behind it.
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e .

# The pinned NLI model. Without it every evidence answer is withheld as "could not be checked".
ENV MAO_NLI_MODEL_DIR=/opt/mao/nli
RUN python deploy/fetch_nli_model.py "$MAO_NLI_MODEL_DIR"

# The public demo's pinned reranker (owner rulings on the dev benchmark, 2026-12-18): fetched once here, read
# from this directory only at runtime, so no request downloads it.
ENV MAO_RERANK_MODEL_DIR=/opt/mao/rerank
RUN python deploy/fetch_rerank_model.py "$MAO_RERANK_MODEL_DIR"

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    MAO_API_URL=http://localhost:8080 \
    MAO_API_PORT=8080 \
    PORT=7860 \
    HF_HOME=/tmp/hf_cache

RUN chmod +x deploy/huggingface/start_hf.sh

# D-03 HA tier 2: the in-image copy of the evidence package, if scripts/build_retrieval_replica.py put
# one in the build context (build/ is gitignored, so a plain checkout has none and tier 2 stays off).
# Root-owned and read-only, outside /app, and the process is not root: it cannot change the copy it
# checks its own working copy against. mao/rag/retrieval/replica.py refuses tier 2 if it can.
RUN mkdir -p /opt/mao     && if [ -d build/retrieval_replica ]; then mv build/retrieval_replica /opt/mao/retrieval_replica; fi     && chown -R root:root /opt/mao     && find /opt/mao -type d -exec chmod 0555 {} +     && find /opt/mao -type f -exec chmod 0444 {} +     && useradd --create-home --uid 1000 user     && chown -R user:user /app
ENV HOME=/home/user     MAO_RETRIEVAL_REPLICA_IMAGE_PATH=/opt/mao/retrieval_replica     MAO_RETRIEVAL_REPLICA_PATH=/tmp/mao_retrieval_replica
USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -sf http://localhost:8080/health || exit 1

CMD ["./deploy/huggingface/start_hf.sh"]

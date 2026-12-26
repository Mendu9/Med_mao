# Deployment targets

Deployment differences live here, one directory per target. Core application
logic lives in `mao/` and `app/` and is identical for every target — nothing in
this tree may fork behaviour per environment, only wiring (P1-16).

Before this directory existed there were four divergent entrypoints with no
statement of which one was real: `app.py`, `start.sh`, `Dockerfile` and an
untracked `Dockerfile.hf`. The table below is now the single answer.

Superseded copies of the HuggingFace glue (`Dockerfile.hf` and
`scripts/start_hf.sh`) may still be present, untracked, in a working tree that
predates this directory. They are git-ignored and are **not** used by any target
in the table; the live files are the ones under `deploy/huggingface/`. Delete the
local copies whenever you like — nothing references them.

## The three release artifacts

One source tree, three published artifacts. Only the first is deployed anywhere:

* **`publish/medmao-space-evals` — the Space branch. This is the live artifact.** Its README front
  matter is `sdk: docker` with `app_port: 8501`, so HuggingFace builds and runs the **root
  `Dockerfile` of that branch**: a two-stage, digest-pinned `python:3.12.16-slim-bookworm` image
  that installs `requirements.lock.txt` with `--require-hashes --only-binary :all:`, carries no
  compiler, runs as UID 1000, `EXPOSE`s 8501 only, and runs one process,
  `python -m app.serve run app.py`. It is that branch's root Dockerfile — not this branch's, which is the
  API-only self-hosted image — that sets `MAO_TRUST_LOOPBACK_CLIENT_IP=1`, because there the UI
  and the API genuinely share one process. The SR-12 hardening therefore does reach production.
* **`publish/medmao-evals` — the GitHub lineage.** It is the only artifact that still carries
  `sdk: streamlit` / `sdk_version: "1.40.0"` / `app_file: app.py` in its front matter, and **no
  Space deploys it** (owner decision OD-4). Nothing is served from it; it is the public source
  lineage.
* **The self-hosted API image — the root `Dockerfile` of this branch and of the GitHub lineage.**
  API only, no UI, `gunicorn` on 8080, and it installs `requirements.api.lock.txt`. Nothing
  deploys it for us; it is for anyone running the API themselves.

`packages.txt` (apt: `build-essential`, `python3-dev`, `python3-setuptools`) exists for the apt
step of the retired Streamlit SDK. The Docker-SDK Space never runs that step, so it installs
nothing. It has been **removed from the Space branch** (`publish/medmao-space-evals @ 29290ec`),
so the live artifact no longer carries it; it is still present on this branch and on the GitHub
lineage, where nothing installs it either.

## Which entrypoint is authoritative

| Target | Entrypoint | Processes | Ports | Notes |
|---|---|---|---|---|
| **HuggingFace Space (live)** | the Space branch's root `Dockerfile` → `python -m app.serve run app.py` → `deploy/huggingface/space_entrypoint.py` | one: Streamlit, with FastAPI on a background thread | UI 8501 (`app_port`), API 8080 (in-process, published by nothing) | **This is what actually runs today**, from `publish/medmao-space-evals`. HF reads `sdk: docker` and `app_port: 8501` from the README front matter, builds that branch's root `Dockerfile`, and installs `requirements.lock.txt` with `pip install --require-hashes --only-binary :all:`. `requirements.txt` and `packages.txt` are installed by nothing here. |
| **HuggingFace Space (Docker SDK, two-process)** | `deploy/huggingface/Dockerfile` → `deploy/huggingface/start_hf.sh` | two: uvicorn + Streamlit | UI 7860 (`PORT`), API 8080 | Alternative, deployed by nothing. Installs `requirements.lock.txt` with `--require-hashes --only-binary :all:`. HF's Docker SDK expects the Dockerfile at the repo root, so this file would have to be copied or symlinked there to be used. |
| **Self-hosted API** | root `Dockerfile` → `gunicorn` + `gunicorn.conf.py` | N gunicorn workers | API 8080 | API only, no UI. Installs `requirements.api.lock.txt` with `--require-hashes --only-binary :all:`. Workers default to `2 * CPU + 1`; override with `MAO_WORKERS`. **Set `MAO_WORKERS=1` or attach a Redis**: without Redis the rate limiter is in-process, so N workers multiply every limit by N (SR-02/D-04). Set `MAO_DISABLE_RERANKER=1` to drop ~568 MB per worker. |
| **Local dev services** | `docker-compose.yml` | Postgres | 5432 | Backing services only; run the app from your own shell. |

Both page images start Streamlit through [`app/serve.py`](../app/serve.py), which limits what its server takes (request
bodies, files, message size) before the first visitor. A plain `streamlit run` of the Space page stops the server at the first visit; a
local `streamlit run app/streamlit_app.py` works, for your own computer only. After a Streamlit update, run
`tests/deploy/test_upload_door.py` with it and add the version to `TESTED` there.

`app.py` must stay at the repo root — HF resolves `app_file` relative to the
repo. It is a shim and nothing else; the HF-specific toggles, the FastAPI
thread and the Qdrant keep-alive all live in `space_entrypoint.py`.

## Dependency manifests

`requirements.txt` is the authoritative **source** manifest for every target: there is no
per-target requirements file, and `requirements.lock.txt` is compiled from it, for every target,
rather than beside it. (`requirements-hf.txt` was retired because it had drifted from reality —
it claimed "FastAPI server not running on HF Spaces", which stopped being true once `app.py`
started it on 8080 — and nothing ever installed it, P1-14.)

What is *installed* is a lock. Since `10665b9` no target installs `requirements.txt`: each image
installs a fully pinned, hash-locked file with `pip install --require-hashes --only-binary :all:`,
so a build cannot resolve a different version than the one that was audited.

| File | Installed by | Contents |
|---|---|---|
| `requirements.txt` | **nothing** — it is the source the locks are compiled from, and what `tests/deploy/test_deployment_manifests.py` reconciles against a real AST import scan | the full serving path: API, Streamlit UI, GraphRAG retrieval, spaCy NER + model, DB drivers, metrics |
| `requirements.lock.txt` | the Space branch's root `Dockerfile` (the live artifact) and `deploy/huggingface/Dockerfile`, both with `pip install --require-hashes --only-binary :all:` | the full resolution of `requirements.txt` for CPython 3.12 / linux x86-64: 185 distributions, every one hash-locked: exact `==` pins, except the spaCy model `en-core-web-sm` and the CPU build of `torch`, which are pinned by URL + sha256 |
| `requirements.api.lock.txt` | the root `Dockerfile` of this branch and of the GitHub lineage (the self-hosted API image), with `pip install --require-hashes --only-binary :all:` | the same resolution plus the API image's own extra, `gunicorn` |
| `requirements-optional.txt` | nobody | opt-in extras: TensorFlow/OpenCV MRI prediction, Whisper audio, ChromaDB backend, corpus-ingestion tooling, the legacy Gradio UI |
| `requirements-dev.txt` | developers and CI (never an image) | pytest, ruff, playwright |

The licence and vulnerability audit of the locked set is
`deploy/DEPENDENCY_LICENCES_312.md`. It covers what the live Space installs, because
the Space branch installs exactly `requirements.lock.txt`.

`tests/deploy/test_deployment_manifests.py` reconciles these against an AST
import scan of the repository and fails if a runtime import has no declaration,
if a declaration has no import, or if a Dockerfile `COPY`s an untracked path.

## Setting `MAO_TRUSTED_PROXY_HOPS` after the first deploy

How many proxies HuggingFace puts in front of the Space is a fact about the deployment. Nothing in
the repository can know it, and both errors are real: too high a hop count reads a
**caller-supplied** entry as the client address, which hands a caller its own choice of rate-limit
bucket; too low discards the entry the router vouched for. The default, `1`, is the documented
`proxy_add_x_forwarded_for` behaviour of one appending router, and it is an assumption until it is
measured.

So measure it once, from one request:

1. Deploy, then open the Space in a browser and send a single chat message.
2. Open the Space's **Logs** tab and find the one line beginning
   `forwarded chain observed:`. It appears **once per process** (container start or wake from
   sleep), from `mao.api.client_address`. The count is of the browser-facing `X-Forwarded-For`
   exactly as HF's proxies delivered it to the UI, which forwards it to the API unchanged. It
   reads, for example:

   ```
   forwarded chain observed: 2 entries; MAO_TRUSTED_PROXY_HOPS is currently 1. Set
   MAO_TRUSTED_PROXY_HOPS to the number of rightmost entries appended by proxies you trust, and
   restart. Only this count is recorded: no entry, address or header text.
   ```

3. Set `MAO_TRUSTED_PROXY_HOPS` as a Space variable (not a secret - it is not one) to the number
   of those entries that **your trusted proxies appended**, counted from the right. With one
   appending router in front of a browser the chain is 2 entries and the answer is `1`: the
   rightmost entry is what the router observed, and the entry to its left is whatever the browser
   sent. Add one for each further trusted proxy you put in front of it.
4. Restart the Space and confirm the line now reports the hop count you set.

**What that line records, and what it does not.** It records one number: how many entries the
chain had. It never records an entry, an address, a hostname or any part of the header's text -
every value interpolated into it is a number, and
`tests/p3_privacy/test_hop_count_observation_records_only_a_count.py` is the test that no header
value can reach it, under any header a caller can send. A count of entries is not personal data;
an address is. That is why the check is a count.

If you set the number too high, a caller can choose its own bucket again (Tier B review HIGH-2);
if the chain is ever shorter than the number, the limiter fails closed to the peer address rather
than trusting anything in it.

## The release L4: the lock-exact Linux test container

The release L4 runs in `deploy/test_container`, not on a developer's host (A26, owner ruling 2026-12-19). The host
suites ran on conda Python 3.10 on Windows, where most locked packages differ from `requirements.lock.txt`, so a defect
that only the locked versions show could pass every host run. The container is the Space's Python 3.12 base, pinned
by the same digest, with the lock installed from its hashes. The test tools, chromadb for the optional Chroma
write path among them, are in it alone: `deploy/test_container/requirements-test.txt` is generated from
`requirements-test.in` with every hash and with the lock as a constraint.

    docker build -f deploy/test_container/Dockerfile -t mao-l4-test .
    git clone --bare <repository> <bare>        # the history, mounted read-only for the tests only
    docker run --rm --cpus=<all> -v <bare>:/repo.git:ro -v <data>:/data:ro -v <out>:/out \
        -v <artifacts>:/home/user/.cache/mao/artifacts:ro -e HEAD_SHA=<commit> mao-l4-test

`<artifacts>` is the local artifact cache (`~/.cache/mao/artifacts`), read-only: the chunking tests re-derive the
committed digests from the pinned corpus artifact in it.

`run_l4.sh` clones the commit from the mount (so git, the history and `reports/` reach the tests and never a shipped
image), copies `golden_dataset.json` and `provenance.json` from `/data`, and runs `scripts/check_lock_exact.py` first:
any installed version that differs from the lock fails the run before a test starts. The pass rule is unchanged:
0 failed and 0 `GUARD TRIPPED` in the full log. Run it with nothing else running.

## Environment variables that change deployment behaviour

| Variable | Default | Effect |
|---|---|---|
| `MAO_API_PORT` | `8080` | Port the FastAPI backend binds |
| `PORT` | `7860` | Streamlit UI port of the two-process `deploy/huggingface/` variant only. The live Space serves `app_port: 8501` and does not read this |
| `HF_HOME` | `/tmp/hf_cache` on Spaces, `<repo>/hf_cache` otherwise | Model download cache, honoured by the embedder, the reranker and the MRI predictor |
| `MAO_WORKERS` | `2 * CPU + 1` | gunicorn worker count (self-hosted target) |
| `MAO_TRUST_LOOPBACK_CLIENT_IP` | unset; `1` on the live Space | Believe `X-MAO-Forwarded-For` - the browser-facing `X-Forwarded-For` chain, which the UI forwards unchanged (or not at all over 1024 characters or 32 entries) - when the peer is loopback. Set by `space_entrypoint.py::configure_environment`, which is what creates that hop, and by nothing else: without it the API counts every Space caller as `127.0.0.1` and the per-IP limit throttles the whole Space (SR-02/D-04) |
| `MAO_TRUSTED_PROXY_HOPS` | `1` | How many entries at the **right** of the browser-facing `X-Forwarded-For` chain were appended by trusted proxies. The API applies it once, to the chain the UI forwards unchanged; the UI applies no hop rule. The chain is read from the right, because the leftmost entry is caller-supplied; a chain shorter than this fails closed to the peer address. Set it from the post-deploy observation below, not from a guess |
| `MAO_DISABLE_RERANKER` | `0` | Skip the reranker. Part of the retrieval cache key, so toggling it cannot serve stale results |
| `MAO_DISABLE_BM25` | `1` on Spaces | BM25 over 154K docs costs 4+ min/query on free CPU |
| `MAO_DISABLE_MEM0` | `1` on Spaces | Mem0 needs a local ChromaDB service |
| `MAO_INDEX_VERSION` | `v1` | Bump after re-ingesting the corpus to invalidate every cached retrieval |
| `VECTOR_BACKEND` | `qdrant` | `chromadb` requires the optional extra |

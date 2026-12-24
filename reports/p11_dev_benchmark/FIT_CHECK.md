# Fit check of the MedCPT reranker in the Space image (owner condition, 2026-12-18)

**Image:** built from the Space branch's own root Dockerfile (`publish/medmao-space-evals:Dockerfile`, read with `git show`; the branch was not changed). The build ran over a clean `git archive f1c0130` copy of p3/launch, with no `.env` and no untracked files. Only these lines were added after `COPY`; the Space Dockerfile needs them when this code is published:

```dockerfile
USER root
ENV MAO_RERANK_MODEL_DIR=/opt/mao/rerank
RUN python deploy/fetch_rerank_model.py "$MAO_RERANK_MODEL_DIR" \
    && chown -R root:root /opt/mao && find /opt/mao -type d -exec chmod 0555 {} + && find /opt/mao -type f -exec chmod 0444 {} +
USER user
```

The same step is in `deploy/huggingface/Dockerfile`. Docker: engine 29.6.2; each measurement container ran with `--cpus=2`.

| Condition | Result |
| --- | --- |
| Installs from the hashed lock, no conflicts | **Pass.** MedCPT needs no new package (a BERT sequence classifier via transformers). `pip install --require-hashes` succeeded and `pip check` reports no broken requirements: torch 2.15.0+cpu, transformers 4.57.6, sentence-transformers 5.7.0, tokenizers 0.22.2, huggingface-hub 0.36.2, FlagEmbedding 1.4.2, safetensors 0.8.0. |
| Ships pinned, no download per request | **Pass.** The build step fetches revision 71caf65d4927987813984f54c284405a13fcca49 into `/opt/mao/rerank` (root-owned, read-only) and checks the weights' sha256. At runtime `MAO_RERANK_MODEL_DIR` names that directory and the reranker reads only from there; a missing directory or a sha256 mismatch fails closed (`tests/public_search/test_rerank_in_image.py`). The memory run loaded it with the network on, and the CPU runs had no network. |
| Memory with the embedder, bge-reranker and MedCPT loaded | **Pass: about 2.4 GB at peak against the Space's 16 GB.** One process, resident MB: torch imported 228; + MedCPT 487 (load 7.5 s); + embedder (pubmedbert-base-embeddings) 892; + bge-reranker 1,212; after five reranks of 40 × 192 tokens 1,789; peak 2,148. The whole Space container with the API warmed (bge-reranker and embedder, no secrets): API process 1,378 MB, Streamlit 61 MB, plus MedCPT's increment. |
| Is bge-reranker needed on the public path? | **No.** The promoted retrieval package has no reranker (`manifests/retrieval_package.manifest.json`, `reranker: null`), so library passages use the passthrough. bge-reranker is loaded only by the API's startup warm-up when `MAO_DISABLE_RERANKER=0`; no public request uses it. |
| CPU: 4 s p95 with two concurrent questions, one rerank at a time | **Pass** for the settings below. Measured on 40 dev questions (their stored candidates, Best Match order), sent in pairs, with a lock so that one rerank runs at a time. |
| Provenance, egress, deployment-manifest guards with it declared | **Pass.** torch is declared in `requirements.txt` (e261c01) and the new module is pinned (c33a2ec). Provenance, egress registry, trust, deploy and the W8 identity check: 14,383 passed, 1 skipped, 0 failed, 0 GUARD TRIPPED. |

Rerank seconds, 2 CPUs, two questions arriving together:

| Candidates/tokens/precision | Rerank median | Rerank p95 | With queue wait, median | With queue wait, p95 |
| --- | --- | --- | --- | --- |
| 40/128/fp32 | 5.26 | 5.88 | 7.14 | 10.97 |
| 30/128/fp32 | 3.88 | 3.99 | 5.33 | 7.92 |
| 25/128/fp32 | 3.22 | 3.35 | 4.68 | 6.55 |
| 20/128/fp32 | 2.54 | 2.67 | 3.77 | 5.18 |
| 20/192/fp32 | 3.95 | 4.08 | 6.08 | 8.10 |
| 40/128/int8 | 3.42 | 3.67 | 4.65 | 7.11 |
| 30/160/int8 | 3.26 | 3.45 | 4.53 | 6.74 |
| 30/128/int8 | 2.62 | 2.81 | 3.78 | 5.45 |
| 25/128/int8 | 2.17 | 2.24 | 3.19 | 4.41 |
| 20/192/int8 | 2.68 | 2.75 | 3.91 | 5.43 |
| 20/160/int8 | 2.25 | 2.36 | 3.38 | 4.62 |
| 20/128/int8 | 1.72 | 1.82 | 2.60 | **3.57** |
| 15/128/int8 | 1.29 | 1.39 | 1.96 | **2.67** |

The cap is read here in the stricter way: the second question's wait for the first is counted. Under that reading, 20/128/int8 and 15/128/int8 hold the cap. Counting the rerank alone, every setting except 40/128/fp32 and 20/192/fp32 holds it.

**Residual.** The API-only image (`requirements.api.lock.txt`) has no torch. If that image served the public search, the reranker would fail closed and show no studies.

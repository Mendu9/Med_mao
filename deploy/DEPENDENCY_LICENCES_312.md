# Dependency licences for the Python 3.12 Space image (D-11 / SR-12 / D-05)

Scope: every distribution in `requirements.lock.txt` (185 of them), the hash-locked
resolution the image installs. The project's own code is Apache-2.0 (`LICENSE`, `NOTICE`,
`LICENSES.md`); this file is about what the image installs beside it.

This is the set the **live** Space installs: `publish/medmao-space-evals` is `sdk: docker` with
`app_port: 8501`, and its root Dockerfile installs exactly `requirements.lock.txt` with
`pip install --require-hashes --only-binary :all:` (see `deploy/README.md`). The self-hosted API
image installs `requirements.api.lock.txt`, the same set plus `gunicorn`.

183 of the 185 come from PyPI. `torch` is the same 2.15.0 release, as the CPU wheel from
`download.pytorch.org`, by URL and sha256. `en-core-web-sm` is fetched from
`github.com/explosion/spacy-models` by URL and sha256; it is called out below because neither a
PyPI metadata read nor an OSV query covers it.

Method: the licence declared in each distribution's own PyPI metadata for the exact pinned version
(`license_expression`, then `license`, then the `License ::` classifiers). `pip-licenses` reads the
same metadata from an installed environment; the environment here is linux/cp312, which this host
cannot install, so the metadata was read for the pinned versions directly. Produced 2026-12-08.

## Flagged for the owner (not changed)

**Copyleft runtime dependency: 1.**

* `psycopg2-binary 2.9.13` - LGPL with exceptions. License :: OSI Approved :: GNU Library or Lesser General Public License (LGPL)

`psycopg2-binary` is LGPL *with the OpenSSL/libpq exceptions*: it is the SQLAlchemy DBAPI selected
only by a `postgresql://` URL, it is linked dynamically, and it is not modified. Under LGPL that is
distribution of an unmodified library alongside the application, which does not reach the project's
own Apache-2.0 code. **No GPL and no AGPL dependency is present.** Nothing here is changed: D-05
flags, it does not relicense.

**Licence not declared in metadata: 1.**

* `flagembedding 1.4.2`

The NVIDIA CUDA runtime libraries this section used to flag (proprietary EULA, several GB) are gone:
the owner ruled for CPU-only `torch` on 2026-12-10, and the lock pins the `+cpu` wheel by URL and hash.

## Vulnerability audit of the same set

`pip-audit` could not be run here (its tool-runner invocation was refused by this environment's
policy), so the identical question was asked of the OSV database directly - the same advisory
source pip-audit uses - for each pinned version. Audited every PyPI distribution and `torch` by release;
5 have advisories matching the pinned version:

| distribution | advisories | first fixed in | note |
|---|---|---|---|
| `transformers 4.57.6` | 11 (3 HIGH: arbitrary code execution) | 5.3.0 / 5.5.0 | the `transformers>=4.40,<5.0` ceiling in `requirements.txt` keeps them. Lifting it is a major bump across sentence-transformers and FlagEmbedding: owner decision, not a 3.12 fix |
| `pillow 11.3.0` | 96 | 12.1.1 - 13.0.0 | transitive (streamlit, reportlab). Mostly decoder DoS on untrusted images; the app decodes only an uploaded report page |
| `streamlit 1.40.0` | 4 (1 MODERATE SSRF, Windows-only) | 1.53.1 / 1.54.0 | 1.40.0 is the Space's `sdk_version` and the version the Evals tab is tested on. The SSRF advisory is Windows-only; the Space runs linux |
| `ragas 0.3.9` | 2 (LOW SSRF, multi-modal faithfulness) | no fix published | RAGAS scoring is off the chat request path (ADV16-3/4) |
| `diskcache 5.6.3` | 2 (MODERATE, unsafe pickle) | no fix published | transitive; the cache directory is inside the container |

None of these is a 3.12 compatibility problem, so none is bumped here (the step's rule is "bump
only what fails to install or import on 3.12"). They are the standing dependency-hygiene decision
the owner now has in front of them, and the `transformers` ceiling is the one with real severity.

**The `en-core-web-sm` distribution is not audited, and cannot be here.** `en-core-web-sm 3.8.0` is the spaCy
English pipeline, installed from
`https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl`,
pinned by URL and by
`sha256:1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85`. It is the only
distribution in the lock that is not a PyPI release (`torch` is one, as its CPU wheel), and **it has no OSV entry**: OSV's PyPI
ecosystem is keyed by PyPI project name, and this project is not published there, so a query
returns "no advisories" for the same reason it would for a name that does not exist. That is an
absence of coverage, not an absence of risk. What stands in its place: the wheel is pinned by
digest, so its bytes cannot change under us; it is a data/model package (serialised pipeline
artefacts plus a thin loader), not a compiled extension; and its licence is MIT, declared in the
package's own metadata. `tests/deploy/test_deployment_manifests.py` reconciles this table against
the lock, so another distribution cannot be added without a row here.

## Every pinned distribution

| name | version | licence |
|---|---|---|
| accelerate | 1.16.0 | Apache |
| aiohappyeyeballs | 2.7.1 | PSF-2.0 |
| aiohttp | 3.14.5 | Apache-2.0 AND MIT |
| aiosignal | 1.4.0 | Apache 2.0 |
| alembic | 1.20.1 | MIT |
| altair | 5.5.0 | Copyright (c) 2015-2023, Vega-Altair Developers ... |
| annotated-doc | 0.0.7 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| appdirs | 1.4.4 | MIT |
| attrs | 26.1.0 | MIT |
| blinker | 1.9.0 | MIT License |
| blis | 1.3.4 | BSD |
| cachetools | 5.5.2 | MIT |
| catalogue | 2.0.10 | MIT |
| certifi | 2026.11.20 | MPL-2.0 |
| chardet | 7.7.0 | 0BSD |
| charset-normalizer | 3.5.3 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| cloudpathlib | 0.26.0 | MIT License |
| cloudpickle | 3.1.3 | BSD-3-Clause |
| confection | 1.3.4 | MIT |
| cymem | 2.0.16 | MIT |
| datasets | 5.0.1 | Apache 2.0 |
| ddgs | 9.16.1 | MIT |
| defusedxml | 0.7.1 | PSFL |
| dill | 0.4.1 | BSD-3-Clause |
| diskcache | 5.6.3 | Apache 2.0 |
| distro | 1.9.0 | Apache License, Version 2.0 |
| docstring-parser | 0.18.0 | MIT |
| en-core-web-sm | 3.8.0 | MIT (spaCy model package metadata) |
| fastapi | 0.165.2 | MIT |
| fastobo | 0.14.2 | MIT License |
| filelock | 4.3.3 | MIT |
| flagembedding | 1.4.2 | UNKNOWN |
| frozenlist | 1.8.0 | Apache-2.0 |
| fsspec | 2026.6.0 | BSD-3-Clause |
| gitdb | 4.0.12 | BSD License |
| gitpython | 3.2.1 | BSD-3-Clause |
| greenlet | 3.5.6 | MIT AND PSF-2.0 |
| groq | 0.37.1 | Apache-2.0 |
| grpcio | 1.86.0 | Apache-2.0 |
| h11 | 0.16.0 | MIT |
| h2 | 4.4.1 | MIT |
| hf-xet | 1.8.0 | Apache-2.0 |
| hpack | 4.2.0 | MIT |
| httpcore | 1.0.9 | BSD-3-Clause |
| httpcore2 | 2.18.1 | BSD-3-Clause |
| httptools | 0.9.0 | MIT |
| httpx | 0.29.0 | BSD-3-Clause |
| httpx-sse | 0.4.3 | MIT |
| httpx2 | 2.18.1 | BSD-3-Clause |
| huggingface-hub | 0.36.2 | Apache |
| hyperframe | 6.1.0 | The MIT License (MIT)  Copyright (c) 2014 Cory Benfield  Per ... |
| idna | 3.21 | BSD-3-Clause |
| instructor | 1.18.0 | MIT |
| ir-datasets | 0.6.3 | MIT License |
| jinja2 | 3.1.6 | BSD License |
| jiter | 0.18.0 | MIT |
| joblib | 1.6.0 | BSD-3-Clause |
| jsonpatch | 1.48 | BSD-3-Clause |
| jsonpointer | 3.12 | BSD-3-Clause |
| jsonschema | 4.26.0 | MIT |
| jsonschema-specifications | 2025.9.1 | MIT |
| langchain | 1.5.2 | MIT |
| langchain-classic | 1.1.0 | MIT |
| langchain-community | 0.4.2 | MIT |
| langchain-core | 1.9.2 | MIT |
| langchain-groq | 1.2.1 | MIT |
| langchain-huggingface | 1.3.0 | MIT |
| langchain-openai | 1.8.8 | MIT |
| langchain-protocol | 0.0.22 | MIT |
| langchain-text-splitters | 1.2.0 | MIT |
| langgraph | 1.2.25 | MIT |
| langgraph-checkpoint | 4.3.2 | MIT |
| langgraph-prebuilt | 1.1.3 | MIT |
| langgraph-sdk | 0.4.14 | MIT |
| langsmith | 0.16.9 | MIT |
| lxml | 6.2.1 | BSD-3-Clause |
| lz4 | 4.4.5 | BSD License |
| mako | 1.4.3 | MIT |
| markdown-it-py | 4.3.0 | MIT License |
| markupsafe | 3.0.4 | BSD-3-Clause |
| mdurl | 0.1.2 | MIT License |
| mem0ai | 2.2.1 | Apache-2.0 |
| mpmath | 1.3.0 | BSD |
| multidict | 7.2.1 | Apache-2.0 |
| multiprocess | 0.70.19 | BSD-3-Clause |
| murmurhash | 1.0.16 | MIT |
| narwhals | 2.30.0 | MIT |
| nest-asyncio | 1.6.0 | BSD |
| networkx | 3.7 | BSD-3-Clause |
| nltk | 3.10.4 | Apache License, Version 2.0 |
| numexpr | 2.14.2 | MIT |
| numpy | 1.26.4 | Copyright (c) 2005-2023, NumPy Developers. All rights reserv ... |
| openai | 3.66.0 | Apache-2.0 |
| opentelemetry-api | 1.46.1 | Apache-2.0 |
| orjson | 3.13.0 | MPL-2.0 AND (Apache-2.0 OR MIT) |
| ormsgpack | 1.13.1 | Apache-2.0 OR MIT |
| packaging | 24.2 | Apache Software License |
| pandas | 2.3.3 | BSD 3-Clause License ... |
| peft | 0.22.0 | Apache |
| pillow | 11.3.0 | MIT-CMU |
| plotly | 7.2.0 | MIT |
| portalocker | 4.4.2 | BSD-3-Clause |
| posthog | 8.14.1 | MIT |
| preshed | 3.0.16 | MIT |
| primp | 2.0.2 | MIT License |
| prometheus-client | 0.26.0 | Apache-2.0 AND BSD-2-Clause |
| pronto | 2.7.4 | MIT License ... |
| propcache | 0.5.4 | Apache-2.0 |
| protobuf | 5.29.6 | 3-Clause BSD License |
| psutil | 7.2.2 | BSD-3-Clause |
| psycopg2-binary | 2.9.13 | LGPL with exceptions |
| pyarrow | 23.0.1 | Apache-2.0 |
| pydantic | 2.14.4 | MIT |
| pydantic-core | 2.50.5 | MIT |
| pydantic-settings | 2.16.4 | MIT |
| pydeck | 0.9.3 | Apache License 2.0 |
| pygments | 2.21.0 | BSD-2-Clause |
| pypdf | 7.3.0 | BSD-3-Clause |
| python-dateutil | 2.9.0.post0 | Dual License |
| python-dotenv | 1.2.4 | BSD-3-Clause |
| pytz | 2026.6 | MIT |
| pyyaml | 6.0.4 | MIT |
| qdrant-client | 1.20.0 | Apache-2.0 |
| ragas | 0.3.9 | Apache License ... |
| rank-bm25 | 0.2.2 | Apache2.0 |
| redis | 8.2.0 | MIT |
| referencing | 0.37.0 | MIT |
| regex | 2026.12.6 | Apache-2.0 AND CNRI-Python |
| reportlab | 4.5.1 | BSD license (see license.txt for details), Copyright (c) 200 ... |
| requests | 2.34.2 | Apache-2.0 |
| requests-toolbelt | 1.0.0 | Apache 2.0 |
| rich | 13.9.4 | MIT |
| rpds-py | 2026.9.1 | MIT |
| safetensors | 0.8.0 | Apache Software License |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| scikit-network | 0.33.5 | BSD License |
| scipy | 1.17.1 | Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Develope ... |
| sentence-transformers | 5.7.0 | Apache-2.0 |
| sentencepiece | 0.2.3 | Apache-2.0 |
| setuptools | 84.2.1 | MIT |
| shellingham | 1.5.4 | ISC License |
| six | 1.17.0 | MIT |
| smart-open | 10.0.3 | MIT |
| smmap | 5.0.3 | BSD-3-Clause |
| sniffio | 1.3.1 | MIT OR Apache-2.0 |
| spacy | 3.8.18 | MIT |
| spacy-legacy | 3.0.12 | MIT |
| spacy-loggers | 1.0.5 | MIT |
| sqlalchemy | 2.0.59 | MIT |
| srsly | 2.5.6 | MIT |
| starlette | 1.10.0 | BSD-3-Clause |
| streamlit | 1.40.0 | Apache License 2.0 |
| sympy | 1.14.0 | BSD |
| tenacity | 9.2.1 | Apache-2.0 |
| thinc | 8.3.14 | MIT |
| threadpoolctl | 3.8.0 | BSD-3-Clause |
| tiktoken | 0.14.0 | MIT License ... |
| tokenizers | 0.22.2 | Apache Software License |
| toml | 0.10.2 | MIT |
| torch | 2.15.0+cpu | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clau ... |
| tornado | 6.6.2 | Apache-2.0 |
| tqdm | 4.70.1 | MPL-2.0 AND MIT |
| transformers | 4.57.6 | Apache 2.0 License |
| truststore | 0.10.5 | MIT |
| typer | 0.29.3 | MIT |
| typing-extensions | 4.16.0 | PSF-2.0 |
| typing-inspection | 0.4.5 | MIT |
| tzdata | 2026.6 | Apache-2.0 |
| urllib3 | 2.8.0 | MIT |
| uuid-utils | 0.20.0 | BSD-3-Clause |
| uvicorn | 0.56.0 | BSD-3-Clause |
| uvloop | 0.23.0 | MIT License |
| wasabi | 1.1.3 | MIT |
| watchdog | 5.0.3 | Apache-2.0 |
| watchfiles | 1.3.0 | MIT |
| weasel | 1.0.1 | MIT |
| websockets | 17.4 | BSD-3-Clause |
| wikipedia-api | 0.17.0 | MIT |
| wrapt | 2.5.2 | BSD-2-Clause |
| xxhash | 4.1.0 | BSD-2-Clause |
| yarl | 1.25.1 | Apache-2.0 |
| zstandard | 0.26.0 | BSD-3-Clause |

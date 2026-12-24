# Licences in this repository

This file says which licence covers which part of the repository. Where a file carries its own licence notice,
that notice applies.

Provenance of the licence text (P04 step 7): the root `LICENSE` is the Apache License 2.0 text taken verbatim
from <https://www.apache.org/licenses/LICENSE-2.0.txt>, sha256
`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`.
`tests/deploy/test_licence_provenance.py` checks that digest against the committed file, so a record that drifts
from the bytes it describes fails.

| part | licence | notes |
|---|---|---|
| All original project code, the evaluation dashboard included | Apache License 2.0, see `LICENSE` and `NOTICE` | original project code; the owner is the sole author and copyright holder |
| Evaluation evidence summaries: `app/dashboard/data/evidence.json` and `app/dashboard/data/MANIFEST.json` | CC BY 4.0, see `app/dashboard/DATA_LICENSE.md` | the project's own numbers and wording about its own evaluations |
| Third-party models, datasets, ontologies and articles | their own licences | not relicensed by this repository |

## The reranker on the public search path

The public search ranks the PubMed studies it found with the MedCPT cross-encoder, `ncbi/MedCPT-Cross-Encoder`,
pinned at revision `71caf65d4927987813984f54c284405a13fcca49` (weights `pytorch_model.bin`, sha256
`61d5ccd48869e03500544525fc231641d7daa9ba267b202c82724750038dc1e0`). The image fetches that revision once at build
time and checks the digest (`deploy/fetch_rerank_model.py`); nothing is downloaded per request.

Its model card at that revision (`README.md`, sha256
`8ab1ceed3beea346789e0b9cd7e04d6373dcf8b738fb63b996c7d97bb25df2ec`) declares `license: other`,
`license_name: public-domain`, `license_link: LICENSE`. The `LICENSE` file it links is empty (0 bytes) at that
revision. The card states that the work was supported by the Intramural Research Programs of the National
Institutes of Health, National Library of Medicine, and carries NCBI's disclaimer that the tool's output is not
intended for direct diagnostic use or medical decision-making without review by a clinical professional. Cite it
as: Jin Q, Kim W, Chen Q, Comeau DC, Yeganova L, Wilbur WJ, Lu Z. MedCPT: Contrastive Pre-trained Transformers with
large-scale PubMed search logs for zero-shot biomedical information retrieval. Bioinformatics 39(11):btad651, 2023.
This repository does not relicense the model.

## PubMed Central articles

No part of this repository licenses any PubMed Central article. PMC article texts appear in some test fixtures
(for example under `tests/fixtures/corpus/`) and in earlier commits of this repository and of the Hugging Face
Space. Each keeps its own licence (CC BY, CC BY-NC, CC BY-NC-SA, CC BY-NC-ND or others, article by article), and
nothing in this repository grants any right in them. The Apache 2.0 and CC BY 4.0 grants above do not cover them.
The corpus used for retrieval is described by `manifests/corpus.manifest.json` and is not part of this repository.

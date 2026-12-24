"""
mao/rag/retrieval/graph.py
--------------------------
The ontology + graph retrieval leg: query expansion and entity search.

Query expansion lives here rather than in `pipeline.py` because it is
ontology-driven — it reads the entity graph and `ontology_loader`'s synonym
map — and the worktree that owns the ontology must be able to change it without
touching the orchestrator.

The vector-store clients are imported from `dense`, not re-opened here.

`extract_entities`, `expand_via_graph` and `load_graph` stay in
`mao/rag/graph_builder.py` where they already live.

Moved verbatim out of `mao/rag/retriever.py` (W3.5). Behaviour-preserving.
"""

from __future__ import annotations

import logging
from typing import Any

from mao.rag.contracts import COSINE, UNCALIBRATED
from mao.rag.embedder import embed_query
from mao.rag.graph_builder import load_graph
from mao.rag.retrieval.dense import (
    _get_collection,
    _get_qdrant_client,
    _vector_search_qdrant,
)
from mao.rag.retrieval.scales import (
    GRAPH_PAYLOAD_RETRIEVER_ID,
    GRAPH_VECTOR_RETRIEVER_ID,
    RETRIEVER_ID_KEY,
    SCORE_SCALE_KEY,
)
from mao.rag.vector_store import (
    PAYLOAD_CHUNK_ID,
    PAYLOAD_DOC_ID,
    PAYLOAD_SOURCE,
    PAYLOAD_TEXT,
    QDRANT,
    collection_name,
    resolve_backend,
)

logger = logging.getLogger(__name__)


def _entity_search(entities: list[str], limit: int) -> list[dict[str, Any]]:
    """Fetch chunks mentioning entities. Dispatches on the resolved backend.

    Same `resolve_backend()` as `_vector_search` and as the write path (B4).
    """
    if not entities:
        return []
    # A-4, same sink and same reasoning as `_vector_search`. Entity names are
    # extracted from the query, so an identifier the boundary missed arrives
    # here as an "entity" and is searched for by name.
    from mao.trust.egress.sinks import authorise_vector_query

    authorise_vector_query(entities)

    if resolve_backend() == QDRANT:
        return _entity_search_qdrant(entities, limit)
    return _entity_search_chroma(entities, limit)


def _entity_search_chroma(entities: list[str], limit: int) -> list[dict[str, Any]]:
    """ChromaDB entity search: vector search on entity name string.

    Uses entities as query text for vector search — the ChromaDB $contains
    operator is not supported in col.get(), so we use semantic search instead.
    """
    results: list[dict[str, Any]] = []
    try:
        col = _get_collection()
        entity_query = " ".join(entities[:5])
        query_embedding = embed_query(entity_query)
        res = col.query(
            query_embeddings=[query_embedding],
            n_results=min(limit, col.count() or 1),
        )
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        ids = res.get("ids", [[]])[0]
        distances = res.get("distances", [[]])[0]
        for doc, meta, cid, dist in zip(docs, metas, ids, distances, strict=False):
            meta = meta or {}
            source = meta.get(PAYLOAD_SOURCE, "")
            results.append({
                PAYLOAD_CHUNK_ID: meta.get(PAYLOAD_CHUNK_ID, cid),
                PAYLOAD_TEXT: doc,
                "score": 1.0 - dist,
                PAYLOAD_SOURCE: source,
                PAYLOAD_DOC_ID: meta.get(PAYLOAD_DOC_ID) or source,
                "metadata": meta,
                "retrieval_method": "graph_vector",
                SCORE_SCALE_KEY: COSINE,  # R-15: 1 - distance of a vector search
                RETRIEVER_ID_KEY: GRAPH_VECTOR_RETRIEVER_ID,
            })
        logger.debug("Entity search (vector): %d chunks for %d entities", len(results), len(entities))
    except Exception as exc:
        logger.error("Entity search vector failed: %s", exc)

    return results


def _entity_search_qdrant(entities: list[str], limit: int) -> list[dict[str, Any]]:
    """Qdrant entity search: payload filter with vector fallback."""
    try:
        from qdrant_client.models import Filter, FieldCondition, MatchText
        client = _get_qdrant_client()
        conditions = [
            FieldCondition(key="entities", match=MatchText(text=ent))
            for ent in entities[:5]
        ]
        hits = client.scroll(
            collection_name=collection_name(QDRANT),
            scroll_filter=Filter(should=conditions),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )[0]
        results: list[dict[str, Any]] = []
        for hit in hits:
            payload = hit.payload or {}
            source = payload.get(PAYLOAD_SOURCE, "")
            results.append({
                PAYLOAD_CHUNK_ID: payload.get(PAYLOAD_CHUNK_ID, str(hit.id)),
                PAYLOAD_TEXT: payload.get(PAYLOAD_TEXT, ""),
                "score": 0.5,
                PAYLOAD_SOURCE: source,
                PAYLOAD_DOC_ID: payload.get(PAYLOAD_DOC_ID) or source,
                "metadata": payload,
                "retrieval_method": "graph_metadata",
                # R-15: 0.5 is a placeholder every hit gets, not a similarity.
                SCORE_SCALE_KEY: UNCALIBRATED,
                RETRIEVER_ID_KEY: GRAPH_PAYLOAD_RETRIEVER_ID,
            })
        if results:
            logger.debug("Entity search Qdrant (payload filter): %d chunks", len(results))
            return results
    except Exception as exc:
        logger.debug("Qdrant entity payload filter failed (%s) — falling back to vector", exc)

    # Fallback: vector search on entity names
    return _vector_search_qdrant(" ".join(entities[:10]), limit)


def _expand_query_with_synonyms(query: str) -> str:
    """Add biomedical synonyms to query for better recall.

    Fast-path synonym expansion that runs regardless of graph availability.
    Covers the most common Alzheimer/stroke query terms with their canonical
    forms and abbreviations.  At most one synonym group is appended to avoid
    query-length bloat that degrades embedding quality.

    Args:
        query: Raw user query string.

    Returns:
        Query with one synonym group appended (or original if no match).
    """
    _SYNONYMS: dict[str, list[str]] = {
        # Alzheimer's disease cluster
        "alzheimer": ["alzheimer's disease", "AD", "senile dementia", "ADRD"],
        "memory loss": ["amnesia", "cognitive decline", "cognitive impairment", "dementia"],
        "amyloid": ["amyloid-beta", "Aβ", "beta-amyloid", "amyloid plaques", "Abeta"],
        "tau": ["tau protein", "neurofibrillary tangles", "NFT", "tauopathy"],
        "apoe": ["APOE4", "apolipoprotein E", "APOE epsilon4", "apoE"],
        "apoe4": ["APOE ε4", "apolipoprotein E4", "APOE epsilon4"],
        "neurodegeneration": ["neurodegeneration", "synaptic loss", "neuronal death"],
        "lecanemab": ["anti-amyloid antibody", "amyloid immunotherapy", "leqembi"],
        "aducanumab": ["anti-amyloid immunotherapy", "biogen antibody", "aduhelm"],
        # Stroke abbreviations
        "stroke": ["ischemic stroke", "cerebrovascular accident", "CVA", "brain infarction"],
        "ais": ["acute ischemic stroke", "ischaemic stroke", "acute stroke"],
        "tia": ["transient ischemic attack", "mini-stroke", "transient cerebral ischemia"],
        "ivt": ["intravenous thrombolysis", "IV alteplase", "tPA treatment"],
        "evt": ["endovascular thrombectomy", "mechanical thrombectomy", "thrombectomy"],
        "tpa": ["tissue plasminogen activator", "thrombolysis", "alteplase", "rt-PA"],
        "mcta": ["multiphase CTA", "multiphase computed tomography angiography", "CTA collaterals"],
        "cta": ["computed tomography angiography", "CT angiography", "vascular imaging"],
        "mrs": ["modified Rankin Scale", "functional outcome", "disability scale"],
        "nihss": ["NIH Stroke Scale", "stroke severity", "neurological deficit score"],
        "map": ["mean arterial pressure", "blood pressure", "arterial pressure"],
        "pp": ["pulse pressure", "systolic-diastolic difference"],
        # Pharmacology / treatment
        "donepezil": ["acetylcholinesterase inhibitor", "AChEI", "cholinesterase inhibitor"],
        "memantine": ["NMDA receptor antagonist", "glutamate antagonist"],
        "anti-hypertensive": ["antihypertensive", "blood pressure lowering", "hypertension treatment"],
        "inflammation": ["neuroinflammation", "microglia", "cytokine", "TNF-alpha"],
        "neuroprotection": ["neuroprotective", "brain protection", "ischemic preconditioning"],
        # Biomarkers / diagnostics
        "blood brain barrier": ["BBB", "blood-brain barrier", "cerebrovascular"],
        "csf": ["cerebrospinal fluid", "lumbar puncture", "CSF biomarker"],
        "pet": ["PET imaging", "positron emission tomography", "amyloid PET", "FDG-PET"],
        "mri": ["magnetic resonance imaging", "brain MRI", "neuroimaging"],
        "cognitive": ["cognition", "cognitive function", "executive function", "memory"],
        "dementia": ["neurodegenerative disease", "cognitive decline", "vascular dementia"],
        "biomarker": ["cerebrospinal fluid", "CSF biomarker", "plasma biomarker", "PET imaging"],
        # Clinical trial / study design terms
        "randomized": ["randomised controlled trial", "RCT", "clinical trial"],
        "cohort": ["prospective study", "observational study", "longitudinal study"],
        "meta-analysis": ["systematic review", "pooled analysis", "evidence synthesis"],
        "prevalence": ["incidence", "epidemiology", "disease frequency"],
        "odds ratio": ["OR", "relative risk", "hazard ratio", "risk estimate"],
        "confidence interval": ["CI", "95% CI", "statistical confidence"],
        "regression": ["logistic regression", "Cox regression", "multivariate analysis"],
        # Genetics
        "gwas": ["genome-wide association study", "genetic variant", "SNP"],
        "mutation": ["genetic variant", "polymorphism", "gene variant"],
    }
    query_lower = query.lower()
    for term, synonyms in _SYNONYMS.items():
        if term.lower() in query_lower:
            # Append first synonym only to avoid query-length bloat
            first_syn = synonyms[0]
            if first_syn.lower() not in query_lower:
                expanded = query + " " + first_syn
                # P11: no term is named; the term is a word of the visitor's question.
                logger.debug("Synonym expansion (fast-path): 1 synonym added")
                return expanded
            break
    return query


def _expand_query(query: str) -> str:
    """Expand query with ontology synonyms from the loaded entity graph.

    Runs the fast-path biomedical synonym expansion first, then augments
    further using the ontology graph's HPO/MONDO synonym map (up to 5
    additional canonical terms).

    Example:
        'memory loss' → 'memory loss amnesia cognitive impairment'

    Degrades gracefully when:
      - The graph file does not exist (returns synonym-expanded query)
      - pronto is not installed (build_synonym_map returns {} for ontology nodes)
      - The graph has no nodes (returns synonym-expanded query)

    Args:
        query: Raw user query string.

    Returns:
        Expanded query string (at minimum synonym-expanded).
    """
    # Fast-path: biomedical synonym expansion (graph-independent)
    query = _expand_query_with_synonyms(query)

    try:
        from mao.rag.ontology_loader import build_synonym_map

        G = load_graph()
        if G.number_of_nodes() == 0:
            return query

        synonym_map = build_synonym_map(G)
        if not synonym_map:
            return query

        extra_terms: list[str] = []
        query_lower = query.lower()
        for synonym, canonical in synonym_map.items():
            if synonym in query_lower and canonical.lower() not in query_lower:
                extra_terms.append(canonical)
                if len(extra_terms) >= 5:
                    break

        if extra_terms:
            expanded = query + " " + " ".join(extra_terms)
            logger.debug(
                "Query expanded: %d ontology synonym(s) added",
                len(extra_terms),
            )
            return expanded

        return query
    except Exception as exc:
        logger.debug("Ontology query expansion failed (%s) — using synonym-expanded query", exc)
        return query

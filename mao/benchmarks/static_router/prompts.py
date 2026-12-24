"""The w8.* benchmark prompt namespace (one prompt per role, identical across model arms).

Registered in a benchmark-only :class:`mao.prompts.PromptRegistry`, following
``mao.prompts`` conventions (name, version, declared variables, output
contract). The production registry is untouched.

ROUTE reuses the production ``router.classify`` system prompt and the
``router.user_turn`` template VERBATIM (read from the production registry at
import), so the incumbent arm reproduces today's routing call exactly.

Instructions go in the system message and the untrusted data (query, passage,
claim, sentence) in the user message (00_RULES safety-verifier boundary).
"""
from __future__ import annotations

from mao.prompts import get_prompt
from mao.prompts.registry import PromptRegistry, PromptSpec

_ROUTER = get_prompt("router.classify")
_ROUTER_USER = get_prompt("router.user_turn")

ROUTE = PromptSpec(
    name="w8.route.classify",
    version=f"1.0.0+{_ROUTER.trace_ref}",
    template=_ROUTER.template,
    required_variables=(),
    output_contract="one intent label from ALL_INTENTS (production router parser)",
    description="Production router.classify system prompt, verbatim.",
)

ROUTE_USER = PromptSpec(
    name="w8.route.user_turn",
    version=f"1.0.0+{_ROUTER_USER.trace_ref}",
    template=_ROUTER_USER.template,
    required_variables=_ROUTER_USER.required_variables,
    output_contract="text",
    description="Production router.user_turn, rendered with no memory and no history.",
)

REWRITE = PromptSpec(
    name="w8.rewrite.query",
    version="1.0.0",
    required_variables=(),
    output_contract='JSON only: {"query": "<search query>"}',
    description="Rewrite a biomedical question into one literature search query.",
    template=(
        "You rewrite a biomedical question into one search query for retrieving scientific passages "
        "from a literature index. Keep every gene, protein, drug, disease, process and other entity named "
        "in the question. You may add up to five well-known synonyms or expansions (for example the full "
        "name of an abbreviation). Drop filler words. Do not answer the question.\n"
        'Respond with JSON only, exactly: {"query": "<search query>"}'
    ),
)

EXTRACT = PromptSpec(
    name="w8.extract.entities",
    version="1.0.0",
    required_variables=(),
    output_contract='JSON only: {"entities": [{"text": "<verbatim>", "type": "<TYPE>"}]}',
    description="Biomedical entity mention extraction over one passage or question.",
    template=(
        "You extract biomedical entity mentions from a text. Entity types:\n"
        "  DISEASE - diseases, disorders, syndromes\n"
        "  CHEMICAL/DRUG - drugs, chemicals, metabolites\n"
        "  GENE/PROTEIN - genes, proteins, receptors, enzymes\n"
        "  PHENOTYPE - signs, symptoms, clinical findings\n"
        "  PATHWAY/BIOLOGICAL_PROCESS - pathways and biological processes\n"
        "List each distinct entity mention exactly as it is written in the text (same spelling and "
        "capitalisation; no paraphrase, no expansion of abbreviations).\n"
        'Respond with JSON only, exactly: {"entities": [{"text": "<exact text>", "type": "<TYPE>"}]}\n'
        'Use {"entities": []} if there are none.'
    ),
)

EVIDENCE = PromptSpec(
    name="w8.evidence.quotes",
    version="1.0.0",
    required_variables=(),
    output_contract='JSON only: {"quotes": ["<verbatim sentence>", ...]}',
    description="Verbatim supporting-sentence extraction for a question from one passage.",
    template=(
        "You extract evidence. Given a QUESTION and a PASSAGE, copy verbatim every sentence of the passage "
        "that states a fact needed to answer the question, fully or in part. Copy each sentence exactly as "
        "written. If no sentence of the passage helps answer the question, return an empty list.\n"
        'Respond with JSON only, exactly: {"quotes": ["<verbatim sentence>", ...]}'
    ),
)

VERIFY = PromptSpec(
    name="w8.verify.support",
    version="1.0.0",
    required_variables=(),
    output_contract='JSON only: {"supports": true} or {"supports": false}',
    description="Low-risk support check: does one sentence support one claim.",
    template=(
        "You check support. Decide whether the SENTENCE, on its own, supports the CLAIM: it states the "
        "claim, or states it in other words. A sentence that is merely on the same topic does not support it.\n"
        'Respond with JSON only, exactly: {"supports": true} or {"supports": false}'
    ),
)

_registry = PromptRegistry()
for _spec in (ROUTE, ROUTE_USER, REWRITE, EXTRACT, EVIDENCE, VERIFY):
    _registry.register(_spec)


def get(name: str) -> PromptSpec:
    return _registry.get(name)


def registry_version() -> str:
    return _registry.version_digest()


def messages_for(role: str, **data: str) -> list[dict]:
    """The chat messages one model arm sends for one item (system = instructions, user = data)."""
    if role == "ROUTE":
        user = ROUTE_USER.render(memory_context="", history="(none)", query=data["query"])
        return [{"role": "system", "content": ROUTE.template}, {"role": "user", "content": user}]
    if role == "REWRITE":
        return [{"role": "system", "content": REWRITE.template},
                {"role": "user", "content": f"Question:\n{data['question']}"}]
    if role == "EXTRACT":
        return [{"role": "system", "content": EXTRACT.template},
                {"role": "user", "content": f"Text:\n{data['text']}"}]
    if role == "EVIDENCE":
        return [{"role": "system", "content": EVIDENCE.template},
                {"role": "user", "content": f"QUESTION:\n{data['question']}\n\nPASSAGE:\n{data['passage']}"}]
    if role == "VERIFY":
        return [{"role": "system", "content": VERIFY.template},
                {"role": "user", "content": f"CLAIM:\n{data['claim']}\n\nSENTENCE:\n{data['sentence']}"}]
    raise KeyError(role)


__all__ = ["EVIDENCE", "EXTRACT", "REWRITE", "ROUTE", "ROUTE_USER", "VERIFY", "get", "messages_for",
           "registry_version"]

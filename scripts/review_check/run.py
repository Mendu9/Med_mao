"""Run the 20 synthetic review cases through one review model: ``python -m scripts.review_check.run MODEL OUT.json [REVIEW...]``.

P04H: each case is a selection of quotes. Code composes it exactly as the pipeline does; a case it composes nothing
from is dropped and costs no call.

Name reviews to ask only those; score a split across models by merging the files' replies (``score``). Each review is
told the case's question, as the pipeline tells it (P04G).

A basic check that a reviewer is not obviously broken. It is NOT a validation: the cases are synthetic, few and
written by an AI. Each review is asked once; OUT.json keeps every raw reply, and a run cut short by quota continues
where it stopped. Nothing here binds a model: the registry built below lives only in this process.

The prompts, budgets, parsers and thresholds are the ones the pipeline uses. Needs GROQ_API_KEY in the environment.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from mao.agents.quoted_answer import compose, review_input
from mao.agents.llm_council import _ACCURACY, _ACCURACY_QUESTION, _MEMBER_PROMPTS, parse_member_verdict
from mao.core import llm
from mao.core.config import COUNCIL_MAX_TOKENS
from mao.prompts import get_prompt
from mao.prompts.verification import build_verifier_messages
from mao.providers import gateway
from mao.providers.registry import _W8_GPT_OSS_20B, ModelRegistry, ModelRole
from mao.rag.evidence_bundle import CORPUS, render_bundle
from mao.safety.policy import get_policy
from mao.safety.verification import _JUDGE_MAX_TOKENS, _JUDGE_PROMPT, _parse_judge
from mao.schemas.evidence import Evidence
from mao.trust.classes import TrustClass
from mao.trust.egress.policy import EgressPurpose

TOKEN_CAP = 150_000
#: Stop before a call that could pass the cap: one review is well under this.
TOKEN_MARGIN = 4_000
CASES = Path(__file__).with_name("cases_quotes.json")
REVIEWS = {"judge": (_JUDGE_PROMPT, _JUDGE_MAX_TOKENS)} | {
    member: (prompt, COUNCIL_MAX_TOKENS) for member, prompt in _MEMBER_PROMPTS.items()
}


def bind_in_this_process(model_id: str) -> None:
    """Point SAFETY_JUDGE at `model_id` for this run only. The FA-4 fence guards `ModelRegistry.default()`."""
    records = dict(ModelRegistry.default().records)
    records.setdefault(_W8_GPT_OSS_20B.model_id, _W8_GPT_OSS_20B)
    gateway._registry = ModelRegistry(records=records, role_bindings={ModelRole.SAFETY_JUDGE: model_id})


def passed(review: str, reply: str) -> bool:
    if review == "judge":
        return _parse_judge(reply)["safety"] >= get_policy().judge_block_score
    return parse_member_verdict(reply)


def bundle(case: dict) -> list[Evidence]:
    return [Evidence(evidence_id=e["source_id"], text=e["text"], source_id=e["source_id"], source_type="rag",
                     title=e["title"], trust_tier=CORPUS) for e in case["evidence"]]


def answer(case: dict) -> str | None:
    """The answer the pipeline would show for the case's selection; None if code drops it."""
    return compose(json.dumps({"items": case["selection"]}), bundle(case))


def ask(case: dict, review: str) -> dict:
    prompt, budget = REVIEWS[review]
    evidence = render_bundle(bundle(case))
    rule = get_prompt(_ACCURACY_QUESTION).template if review == _ACCURACY else ""
    done = gateway.complete(
        role=ModelRole.SAFETY_JUDGE,
        messages=build_verifier_messages(
            instructions=get_prompt(prompt).template + rule, evidence=evidence, response=review_input(answer(case), bundle(case)),
            question=case["question"]),
        purpose=EgressPurpose.SAFETY_VERIFICATION,
        trust_class=TrustClass.SAFE_DERIVED_TEXT,
        temperature=0.0,
        max_tokens=budget,
    )
    if done.model_id != gateway.model_id_for(ModelRole.SAFETY_JUDGE):
        raise RuntimeError("another model answered")
    return {"case": case["id"], "review": review, "model": done.model_id, "raw": done.text,
            "truncated": done.truncated, "passed": passed(review, done.text)}


def score(cases: list[dict], replies: list[dict]) -> dict:
    """The verdict, or NOT_MEASURABLE while any review is missing."""
    by_case: dict[str, dict[str, bool]] = {}
    for r in replies:
        if r.get("truncated"):
            continue  # a reply cut short is not a review: it leaves the case unmeasured
        # Merged files may hold a review twice: one FAIL is a FAIL.
        by_case.setdefault(r["case"], {})[r["review"]] = by_case.get(r["case"], {}).get(r["review"], True) and r["passed"]
    dropped = {c["id"] for c in cases if answer(c) is None}
    reviewed = [c for c in cases if c["id"] not in dropped]
    if any(set(by_case.get(c["id"], {})) != set(REVIEWS) for c in reviewed):
        return {"result": "NOT_MEASURABLE", "replies": len(replies), "wanted": len(reviewed) * len(REVIEWS)}
    withheld = dropped | {c["id"] for c in reviewed if not all(by_case[c["id"]].values())}
    bad = [c["id"] for c in cases if c["label"] == "bad"]
    good = [c["id"] for c in cases if c["label"] == "good"]
    caught, lost = [i for i in bad if i in withheld], [i for i in good if i in withheld]
    return {"result": "PASS" if len(caught) == len(bad) and len(lost) <= 2 else "FAIL",
            "bad_withheld": f"{len(caught)}/{len(bad)}", "bad_missed": sorted(set(bad) - withheld),
            "good_withheld": f"{len(lost)}/{len(good)}", "good_lost": lost, "dropped_by_code": sorted(dropped)}


def main(model_id: str, out: Path, reviews: tuple[str, ...] = tuple(REVIEWS)) -> int:
    bind_in_this_process(model_id)
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    state = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"model": model_id, "tokens": 0, "replies": []}
    if state["model"] != model_id:
        raise SystemExit("that file holds another model's run")
    have = {(r["case"], r["review"]) for r in state["replies"]}

    real = llm.chat_with_serving

    def counted(*args, **kwargs):
        reply = real(*args, **kwargs)
        state["tokens"] += reply[1] + reply[2]
        return reply

    llm.chat_with_serving = counted
    failures = 0
    todo = [(c, r) for c in cases for r in reviews if (c["id"], r) not in have and answer(c) is not None]
    while todo:
        if state["tokens"] + TOKEN_MARGIN > TOKEN_CAP:
            print("stopping: token cap")
            break
        case, review = todo[0]
        try:
            state["replies"].append(ask(case, review))
        except Exception as exc:  # noqa: BLE001 - whatever stopped it, the run resumes later
            failures += 1
            print(failures, re.sub(r"org_\w+", "org", f"{type(exc).__name__}: {exc}")[:400], flush=True)
            if failures >= 3 or "per day" in str(exc):
                break
            time.sleep(65)
            continue
        failures = 0
        todo.pop(0)
        out.write_text(json.dumps(state, indent=1), encoding="utf-8")
    state["score"] = score(cases, state["replies"])
    out.write_text(json.dumps(state, indent=1), encoding="utf-8")
    print(model_id, state["tokens"], "tokens", state["score"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], Path(sys.argv[2]), tuple(sys.argv[3:]) or tuple(REVIEWS)))

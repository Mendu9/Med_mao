"""P3-CTX-F1 repair (owner directive "Close critical Phase-3 boundaries", s.2): a task handed to a thread pool on a
request path runs inside its OWN copy of the submitting request's context, so the request's `RequestProtection` (and
deadline) is bound wherever an egress sink is reached. Silent loss is also prevented structurally: a request-path
module may not hand work to a thread except through `submit_in_context` or an allowlisted, justified site.

Hermetic and synthetic: retrieval, the LLM and the web are stubbed; the offline guard must see 0 trips."""
from __future__ import annotations

import ast
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from mao.agents import graphrag_agent
from mao.core.context_pool import submit_in_context
from mao.trust.classes import InputChannel
from mao.trust.egress import sinks
from mao.trust.egress.gateway import (
    EgressRefused,
    PrivateIdentifier,
    RequestProtection,
    current_protection,
    protected_request,
)

ROOT = Path(__file__).resolve().parents[2]
SECRET = "Nkemdirim"


def _protection(trace: str) -> RequestProtection:
    protection = RequestProtection(trace_id=trace)
    protection.identifiers.append(PrivateIdentifier("NAME", f"Harold {SECRET}", InputChannel.STRUCTURED_FIELDS))
    return protection


def _hermetic(monkeypatch: pytest.MonkeyPatch, retrieve) -> None:
    monkeypatch.setattr(graphrag_agent, "retrieve", retrieve)
    monkeypatch.setattr(graphrag_agent, "_call_llm_from_messages", lambda *a, **k: "")
    monkeypatch.setattr(graphrag_agent, "_web_search", lambda *a, **k: "")


def _run_node(sub_queries: list[str]) -> None:
    state = {"user_query": "donepezil", "sub_queries": sub_queries, "domain": "", "memory_context": ""}
    try:
        graphrag_agent.graphrag_node(state)
    except Exception:  # noqa: BLE001 - only the retrieval seam is under test
        pass


# --- the helper ----------------------------------------------------------------------------------------------------


def test_a_task_runs_in_a_copy_of_the_submitting_context() -> None:
    protection = _protection("helper")
    with protected_request(protection), ThreadPoolExecutor(max_workers=1) as pool:
        assert submit_in_context(pool, current_protection).result() is protection


def test_each_task_gets_its_own_copy_so_one_task_cannot_rebind_another() -> None:
    first, second = _protection("a"), _protection("b")

    def rebind_and_report(own: RequestProtection) -> object:
        with protected_request(own):
            return current_protection()

    with protected_request(first), ThreadPoolExecutor(max_workers=1) as pool:
        assert submit_in_context(pool, rebind_and_report, second).result() is second
        assert submit_in_context(pool, current_protection).result() is first   # same worker thread, reused
    assert current_protection() is None


def test_a_nested_submission_carries_the_context_down() -> None:
    protection = _protection("nested")
    with protected_request(protection), ThreadPoolExecutor(max_workers=2) as outer, \
            ThreadPoolExecutor(max_workers=1) as inner:
        assert submit_in_context(outer, lambda: submit_in_context(inner, current_protection).result()).result() \
            is protection


def test_a_cancelled_task_never_runs() -> None:
    gate, ran = threading.Event(), []
    with protected_request(_protection("cancel")), ThreadPoolExecutor(max_workers=1) as pool:
        blocker = submit_in_context(pool, gate.wait, 5)
        queued = submit_in_context(pool, ran.append, "ran")
        assert queued.cancel()
        gate.set()
        blocker.result()
    assert ran == []


def test_an_exception_in_a_task_propagates_with_the_context_intact() -> None:
    protection = _protection("raise")

    def fail() -> None:
        assert current_protection() is protection
        raise ValueError("boom")

    with protected_request(protection), ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(ValueError):
            submit_in_context(pool, fail).result()


# --- graphrag: the repaired seam ------------------------------------------------------------------------------------


def test_every_sub_query_worker_sees_the_request_protection_even_with_reused_workers(monkeypatch) -> None:
    seen: list[object] = []
    _hermetic(monkeypatch, lambda q, top_k=5, domain=None: seen.append(current_protection()) or [])
    protection = _protection("reuse")
    with protected_request(protection):
        _run_node([f"donepezil sub-query {i}" for i in range(7)])          # 7 tasks, at most 3 workers
    assert len(seen) == 7 and all(p is protection for p in seen)


def test_concurrent_requests_each_see_only_their_own_protection(monkeypatch) -> None:
    seen: dict[str, list[str]] = {"one": [], "two": []}
    lock = threading.Lock()

    def record(query, top_k=5, domain=None):  # noqa: ANN001, ANN202
        with lock:
            seen[query.split()[0]].append(current_protection().trace_id)
        return []

    _hermetic(monkeypatch, record)

    def request(name: str) -> None:
        with protected_request(_protection(name)):
            _run_node([f"{name} a", f"{name} b", f"{name} c"])

    threads = [threading.Thread(target=request, args=(n,)) for n in ("one", "two")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == {"one": ["one"] * 3, "two": ["two"] * 3}


WORKER_SINKS = {"vector_store": lambda q: sinks.authorise_vector_query([q]),
                "web_search": sinks.authorise_web_search,
                "scholarly_api": sinks.authorise_scholarly}


@pytest.mark.parametrize("sink", sorted(WORKER_SINKS))
def test_every_sink_reachable_from_a_worker_enforces_the_request_protection(monkeypatch, sink: str) -> None:
    """retrieve() reaches the vector store and, on its fail-safe literature fallback, web and scholarly search."""
    refused: list[str] = []

    def guarded_retrieve(query, top_k=5, domain=None):  # noqa: ANN001, ANN202
        try:
            WORKER_SINKS[sink](query)
        except EgressRefused:
            refused.append("refused")
            raise
        return []

    _hermetic(monkeypatch, guarded_retrieve)
    with protected_request(_protection("sink")):
        _run_node(["donepezil dose", f"Harold {SECRET} bradycardia"])
    assert refused == ["refused"]


def test_a_failed_sub_query_is_logged_without_its_text(monkeypatch, caplog) -> None:
    def failing(query, top_k=5, domain=None):  # noqa: ANN001, ANN202
        raise RuntimeError(f"backend failed on {query}")

    _hermetic(monkeypatch, failing)
    caplog.set_level(logging.DEBUG)
    with protected_request(_protection("log")):
        _run_node([f"Harold {SECRET} one", f"Harold {SECRET} two"])
    assert SECRET not in caplog.text


# --- structural guard ------------------------------------------------------------------------------------------------

#: Calls that hand work to another thread, process or event loop. Constructors, the methods that schedule work, and
#: bound-method REFERENCES handed on (`submit=pool.submit`, `f(pool.submit)`). Found by AST, so a docstring or a
#: comment can never count.
#:
#: SR-16 (senior review 2026-12-07): the previous guard was COUNT-based per file, and its form list stopped at
#: `submit`, `map`, `starmap`, `run_in_executor`, `to_thread`, `apply_async` and `imap` as ATTRIBUTE calls. Three
#: consequences, each reproduced in tests/p3_privacy/test_egress_r3_findings.py before this rewrite:
#:
#:   * `asyncio.create_task`, `BackgroundTasks.add_task`, `loop.call_soon_threadsafe` and
#:     `asyncio.run_coroutine_threadsafe` were not forms at all, so `mao/api/routes/ingestion.py` (4 sites) and
#:     `mao/api/sse.py` (3 sites) were invisible to the guard and absent from its allowlist;
#:   * a bare-name alias (`submit(_produce)`, the injected scheduler of the SSE bridge) was not a form;
#:   * a count per file cannot see one hand-off replaced by another: swapping `pool.submit(work)` for
#:     `loop.run_in_executor(None, work)` in the same file keeps the count and changes the guarantee.
#:
#: So the unit is now the SIGNATURE of a site - file, enclosing function, call form - with its own justification,
#: and the count of identical signatures inside one function, so a second identical call is still a change.
CONSTRUCTORS = {"ThreadPoolExecutor", "ProcessPoolExecutor", "Thread", "Timer", "Process", "Pool"}
#: Scheduling methods, counted as `<expression>.<name>(...)` and as a reference handed on.
SCHEDULERS = {"submit", "map", "starmap", "imap", "imap_unordered", "apply_async", "apply", "run_in_executor",
              "to_thread", "create_task", "ensure_future", "add_task", "call_soon_threadsafe", "call_soon",
              "call_later", "run_coroutine_threadsafe"}
#: The same names as a BARE call, for an alias (`submit = pool.submit; submit(work)`). `map` and `apply` are left
#: out on purpose: as bare names they are the builtins, and flagging those would make the guard noise.
BARE_SCHEDULERS = SCHEDULERS - {"map", "apply"}

#: signature -> (how many identical sites that function holds, why the hand-off cannot lose a request's protection).
#: ALL of `mao/` and ALL of `app/` are scanned (SR-16), so a new hand-off anywhere must be added here with its
#: justification or go through `submit_in_context`.
ALLOWED: dict[str, tuple[int, str]] = {
    "mao/core/context_pool.py::submit_in_context::pool.submit()": (
        1, "the helper itself: submits `context.run` with a copy of the submitting request's context"),
    "mao/agents/graphrag_agent.py::_retrieve_evidence::ThreadPoolExecutor()": (
        1, "the sub-query pool's definition, moved out of graphrag_node by D-03 v1 (SR-01) so a package failure "
           "in any sub-query refuses the whole answer; every task still goes through submit_in_context"),
    "mao/agents/llm_council.py::_async_call_agent::asyncio.to_thread()": (
        1, "asyncio.to_thread copies the caller's context (Python >= 3.9)"),
    "mao/api/emergency.py::first::asyncio.to_thread()": (
        1, "P10-D2: the emergency check of the new message is pure text matching that reaches no egress sink; "
           "asyncio.to_thread copies the caller's context (Python >= 3.9)"),
    "mao/api/emergency.py::off_the_loop::asyncio.to_thread()": (
        1, "safety fix 2 (senior reviewer, 2026-12-24): builds the fixed emergency answer, pure text matching that "
           "reaches no egress sink; asyncio.to_thread copies the caller's context (Python >= 3.9)"),
    "mao/api/emergency.py::after_history::asyncio.to_thread()": (
        1, "P10-D2: the emergency check of the last 20 history turns is pure text matching that reaches no egress "
           "sink; asyncio.to_thread copies the caller's context (Python >= 3.9)"),
    "mao/medical_updates.py::start::threading.Thread()": (
        1, "the updates tab (2026-12-26): each thread is handed one entry of the fixed FEEDS, or HISTORY, and asks only that "
           "entry's own address; no request data and no visitor text is bound or read"),
    "mao/api/executor.py::<module>::ThreadPoolExecutor()": (1, "the shared pool's definition"),
    "mao/api/executor.py::restart_executor::ThreadPoolExecutor()": (1, "the shared pool, rebuilt after a fork"),
    "mao/api/executor.py::get_executor::ThreadPoolExecutor()": (
        1, "P04-F1: replaces a shared pool shut down by a previous lifespan, so get_executor always hands out one "
           "that accepts work. No request data is bound at construction; every submission still goes through a "
           "context copy at its own call site"),
    "mao/public_search/respond.py::<module>::ThreadPoolExecutor()": (
        1, "the second search's pool, its definition only: the one hand-off to it goes through submit_in_context, so "
           "the egress identifier assertion runs on every request it sends"),
    "mao/api/invocation.py::run_graph::loop.run_in_executor()": (
        1, "run_graph runs the graph through contextvars.copy_context().run"),
    "mao/api/main.py::lifespan::loop.run_in_executor()": (
        1, "startup warm-up; no request data and no patient to protect"),
    "mao/api/main.py::chat::_cache_loop.run_in_executor()": (
        1, "the local answer-cache read; no egress sink"),
    "mao/api/main.py::chat::loop.run_in_executor()": (
        2, "the local persistence write and the local cache write; no egress sink"),
    "mao/api/main.py::chat_stream_endpoint::get_executor().submit": (
        1, "the `submit=` reference handed to the raw token stream, whose producer re-binds protected_request "
           "(_protected_token_stream)"),
    "mao/api/sse.py::raw_token_stream::submit()": (
        1, "the injected scheduler of the token-stream bridge; the producer that reaches it is "
           "main._protected_token_stream, which re-binds this request's protection itself, and the call site that "
           "injects it is allowlisted above (SR-16: this site was invisible to the count-based guard)"),
    "mao/api/sse.py::raw_token_stream._produce::asyncio.run_coroutine_threadsafe()": (
        2, "puts one token, and then the terminal None, on the consumer's queue through the event loop. It hands no "
           "request work to a worker and reaches no egress sink; the producer thread it runs in was already bound "
           "by _protected_token_stream (SR-16: not a form the count-based guard knew)"),
    "mao/api/public_search_route.py::streamed::asyncio.create_task()": (
        1, "S9 (2026-12-26): the search beside its steps, created inside the request, whose context the task copies; the "
           "search itself is the same call as without steps"),
    "mao/api/public_search_route.py::streamed::loop.call_soon_threadsafe()": (
        1, "S9: puts the fixed key of a step on the reply's queue; no request data and no egress sink"),
    "mao/api/public_search_route.py::_with_steps::asyncio.ensure_future()": (
        1, "S9: waits for the next step's key on that queue; no request data and no egress sink"),
    "mao/api/tracing.py::stream_audit.audit::loop.run_in_executor()": (
        1, "F4-3: the streamed request's ChatSession write after the stream ends, run through the request's context "
           "copy (`context.run`); no egress sink"),
    "mao/api/routes/evaluation.py::eval_dashboard::loop.run_in_executor()": (
        1, "operator dashboard read; no egress sink"),
    "mao/api/routes/evaluation.py::eval_retrieval::loop.run_in_executor()": (
        1, "operator retrieval read; no egress sink"),
    "mao/api/routes/health.py::_check_groq::loop.run_in_executor()": (
        1, "liveness probe with no request data (trust_class None)"),
    "mao/api/routes/health.py::_check_vector_store::loop.run_in_executor()": (
        1, "liveness probe with no request data (trust_class None)"),
    "mao/api/routes/health.py::_check_redis::loop.run_in_executor()": (
        1, "liveness probe with no request data (trust_class None)"),
    "mao/api/routes/health.py::_check_postgres::loop.run_in_executor()": (
        1, "liveness probe with no request data (trust_class None)"),
    "mao/api/routes/records.py::post_feedback::loop.run_in_executor()": (
        1, "local record write; no egress sink"),
    "mao/api/routes/records.py::export_report::loop.run_in_executor()": (
        1, "local record read; no egress sink"),
    "mao/api/routes/ingestion.py::ingest::background_tasks.add_task()": (
        1, "corpus ingestion. The request carries topics and chunk sizes, never a patient channel, so it does not "
           "enter the protected input boundary and there is no RequestProtection to lose; the task's egress is "
           "CORPUS_ACQUISITION, whose policy row is reached with no protection bound (SR-16: `add_task` was not a "
           "form the count-based guard knew, so this file was absent from its allowlist)"),
    "mao/api/routes/ingestion.py::ingest_alzheimers::background_tasks.add_task()": (
        1, "corpus ingestion from the configured corpus directory; no patient channel, no protection to lose"),
    "mao/api/routes/ingestion.py::ingest_knowledge_bases::background_tasks.add_task()": (
        1, "pre-built knowledge-graph download; no request data at all"),
    "mao/api/routes/ingestion.py::ingest_pubmed::background_tasks.add_task()": (
        1, "PubMed abstract ingestion; no request data at all"),
    "mao/eval/nli_checker.py::async_check_all_claims::loop.run_in_executor()": (
        1, "offline evaluation; not on a request path"),
    "mao/eval/ragas_evaluator.py::score_response::asyncio.get_running_loop().run_in_executor()": (
        3, "offline evaluation; removed from the request path"),
    "mao/eval/ragas_evaluator.py::run_full_ragas_eval::loop.run_in_executor()": (
        1, "offline evaluation; not on a request path"),
    "mao/observability/sink.py::RunSink._ensure_thread::threading.Thread()": (
        1, "the run-record drain thread; writes local run records and reaches no egress sink"),
    "mao/observability/sink.py::emit_trace_run::target.submit()": (
        1, "RunSink.submit appends to the sink's own queue; the thread that drains it is the site above"),
    "mao/providers/serving_sink.py::ServingSink._ensure_thread::threading.Thread()": (
        1, "P07 T1: the serving-identity drain thread; writes content-free records to a local file and reaches no "
           "egress sink"),
    "mao/providers/serving_sink.py::record::default_sink().submit()": (
        1, "P07 T1: ServingSink.submit appends to the sink's own queue; the thread that drains it is the site above"),
}


def _sites(tree: ast.AST, path: str) -> list[str]:
    """Every hand-off site as `path::function::form`.

    An ANNOTATION is not a hand-off: `self._thread: threading.Thread | None = None` names a type, it does not start
    one, so annotation subtrees are skipped rather than allowlisted.
    """
    called = {id(node.func) for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    found: list[str] = []

    def annotations(node: ast.AST) -> list[ast.AST]:
        out = [getattr(node, "annotation", None), getattr(node, "returns", None)]
        return [a for a in out if a is not None]

    def walk(node: ast.AST, where: str) -> None:
        skip = {id(a) for a in annotations(node)}
        for child in ast.iter_child_nodes(node):
            if id(child) in skip:
                continue
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk(child, f"{where}.{child.name}" if where else child.name)
                continue
            if isinstance(child, ast.Call):
                func = child.func
                if isinstance(func, ast.Name) and (func.id in CONSTRUCTORS or func.id in BARE_SCHEDULERS):
                    found.append(f"{path}::{where or '<module>'}::{ast.unparse(func)}()")
                elif isinstance(func, ast.Attribute) and (func.attr in CONSTRUCTORS or func.attr in SCHEDULERS):
                    found.append(f"{path}::{where or '<module>'}::{ast.unparse(func)}()")
            elif isinstance(child, ast.Attribute) and id(child) not in called and (
                    child.attr in CONSTRUCTORS or child.attr in SCHEDULERS):
                found.append(f"{path}::{where or '<module>'}::{ast.unparse(child)}")
            walk(child, where)

    walk(tree, "")
    return found


def _handoffs(tree: ast.AST) -> int:
    """How many hand-off sites a parsed module holds. Kept as the count the form tests below assert."""
    return len(_sites(tree, "x.py"))


def _scan() -> dict[str, int]:
    found: dict[str, int] = {}
    for folder in ("mao", "app"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for signature in _sites(tree, path.relative_to(ROOT).as_posix()):
                found[signature] = found.get(signature, 0) + 1
    return found


def test_no_module_hands_work_to_a_thread_outside_the_helper_or_the_allowlist() -> None:
    assert _scan() == {signature: count for signature, (count, _) in ALLOWED.items()}


def test_every_allowlisted_site_carries_its_own_justification() -> None:
    """Non-vacuity: a site may not be admitted by an empty or shared reason (SR-16: re-justify each by name)."""
    for signature, (count, why) in ALLOWED.items():
        assert count >= 1 and len(why) > 20, signature
        assert signature.count("::") == 2, signature


@pytest.mark.parametrize("source", [
    "pool.submit(fn)", "pool.map(fn, xs)", "threading.Thread(target=fn)", "Thread(target=fn)", "Timer(1, fn)",
    "asyncio.to_thread(fn)", "loop.run_in_executor(None, fn)", "f(submit=pool.submit)", "f(pool.submit)",
    "submit(fn)", "asyncio.create_task(fn())", "background_tasks.add_task(fn)", "loop.call_soon_threadsafe(fn)",
    "asyncio.run_coroutine_threadsafe(c, loop)", "pool.apply_async(fn)", "pool.imap(fn, xs)",
    "asyncio.ensure_future(c)", "loop.call_later(1, fn)", "Pool(4)", "ProcessPoolExecutor()",
])
def test_the_guard_counts_every_hand_off_form(source: str) -> None:
    assert _handoffs(ast.parse(source)) == 1


def test_the_guard_ignores_prose() -> None:
    assert _handoffs(ast.parse('"""pool.submit(fn) in a docstring"""\n# Thread(target=fn)\n')) == 0


def test_a_type_annotation_is_not_a_hand_off() -> None:
    assert _handoffs(ast.parse("self._thread: threading.Thread | None = None\n")) == 0


def test_a_builtin_map_or_apply_is_not_a_hand_off() -> None:
    assert _handoffs(ast.parse("map(fn, xs)\napply(fn)\n")) == 0


def test_the_signature_names_the_file_the_function_and_the_form() -> None:
    source = "def outer():\n    def inner():\n        pool.submit(fn)\n"
    assert _sites(ast.parse(source), "mao/x.py") == ["mao/x.py::outer.inner::pool.submit()"]


def test_swapping_one_hand_off_form_for_another_is_visible() -> None:
    """What the count-based guard could not see (SR-16)."""
    before = _sites(ast.parse("def f():\n    pool.submit(work)\n"), "mao/x.py")
    after = _sites(ast.parse("def f():\n    loop.run_in_executor(None, work)\n"), "mao/x.py")
    assert len(before) == len(after) == 1 and before != after

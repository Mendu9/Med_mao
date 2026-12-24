"""W7-R5 (W10 / O1R): every run header records the thread counts, and a header without them is refused."""
from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from mao.observability import environment as env_module
from mao.observability.run_event import RunEventError
from mao.observability.validate import validate_header
from mao.observability.writer import RunWriter
from tests.observability.factories import environment, header_dict


class TestTheValidatorRequiresThreadCounts:
    @pytest.mark.parametrize("missing", ["omp_num_threads", "torch_num_threads"])
    @pytest.mark.parametrize("kind", ["request", "benchmark", "experiment", "evaluation", "replay"])
    def test_a_header_without_a_thread_count_is_refused(self, missing: str, kind: str) -> None:
        env = environment()
        del env[missing]
        with pytest.raises(RunEventError, match="W7-R5"):
            validate_header(header_dict(kind=kind, environment=env))

    def test_the_writer_refuses_it_before_writing_anything(self) -> None:
        env = environment()
        del env["torch_num_threads"]
        lines: list[str] = []
        with pytest.raises(RunEventError):
            RunWriter(header_dict(environment=env), lines.append)
        assert lines == []

    @pytest.mark.parametrize("value", [4, "unset", None, 1.5, True])
    def test_omp_is_the_setting_as_a_string(self, value: Any) -> None:
        ok = isinstance(value, str)
        env = environment(omp_num_threads=value)
        if ok:
            validate_header(header_dict(environment=env))
        else:
            with pytest.raises(RunEventError):
                validate_header(header_dict(environment=env))

    @pytest.mark.parametrize("kind", ["benchmark", "experiment", "evaluation", "replay"])
    def test_a_measuring_run_must_pin_torch_threads(self, kind: str) -> None:
        with pytest.raises(RunEventError, match="pinned thread count"):
            validate_header(header_dict(kind=kind, environment=environment(torch_num_threads=0)))

    def test_a_request_run_may_record_torch_not_loaded(self) -> None:
        validate_header(header_dict(kind="request", environment=environment(torch_num_threads=0)))

    @pytest.mark.parametrize("value", [-1, "4", 2.0, False])
    def test_torch_threads_is_a_non_negative_int(self, value: Any) -> None:
        with pytest.raises(RunEventError):
            validate_header(header_dict(environment=environment(torch_num_threads=value)))


class TestTheObservedEnvironment:
    def test_omp_as_set_or_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OMP_NUM_THREADS", "4")
        assert env_module.observed_environment()["omp_num_threads"] == "4"
        monkeypatch.delenv("OMP_NUM_THREADS")
        assert env_module.observed_environment()["omp_num_threads"] == "unset"

    def test_torch_threads_read_only_when_torch_is_loaded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(get_num_threads=lambda: 12,
                                                                 cuda=SimpleNamespace(is_available=lambda: False)))
        assert env_module.observed_environment()["torch_num_threads"] == 12
        monkeypatch.delitem(sys.modules, "torch")
        assert env_module.observed_environment()["torch_num_threads"] == 0
        assert "torch" not in sys.modules  # reading the environment never imports torch

    def test_every_observed_header_validates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OMP_NUM_THREADS", "8 threads please")  # sanitised to a token
        validate_header(header_dict(environment=env_module.observed_environment()))

    def test_code_identity_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        env_module.code_identity.cache_clear()
        monkeypatch.setenv("MAO_GIT_SHA", "A" * 40)
        monkeypatch.setenv("MAO_GIT_DIRTY", "0")
        try:
            assert env_module.code_identity() == {"git_sha": "a" * 40, "dirty": False}
        finally:
            env_module.code_identity.cache_clear()

    def test_code_identity_from_the_checkout_is_never_claimed_clean(self, monkeypatch: pytest.MonkeyPatch) -> None:
        env_module.code_identity.cache_clear()
        monkeypatch.delenv("MAO_GIT_SHA", raising=False)
        try:
            identity = env_module.code_identity()
            assert identity is not None and identity["dirty"] is True
            assert len(str(identity["git_sha"])) == 40
        finally:
            env_module.code_identity.cache_clear()

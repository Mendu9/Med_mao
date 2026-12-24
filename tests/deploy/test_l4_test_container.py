"""A26 (owner ruling, 2026-12-19): the release L4 runs in the lock-exact Linux test container, deploy/test_container.

The host suites ran on conda Python 3.10 on Windows, where most locked packages differ from the lock, so a defect
that only the locked versions show (Streamlit 1.40 refusing nested expanders) passed every host run. The container
is Python 3.12 with requirements.lock.txt; the test tools are installed in it alone, under the lock as a constraint;
git, the history and reports/ come in by mount for the tests only; and the run fails first if any installed version
differs from the lock.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "deploy" / "test_container"


def _instructions() -> str:
    lines = [line for line in (HERE / "Dockerfile").read_text(encoding="utf-8").splitlines()
             if not line.lstrip().startswith("#")]
    return re.sub(r"\\\n\s*", " ", "\n".join(lines))


def test_the_container_is_python_312_pinned_by_the_space_images_digest() -> None:
    space = (ROOT / "deploy" / "huggingface" / "Dockerfile").read_text(encoding="utf-8")
    base = re.findall(r"^FROM (\S+)", space, re.MULTILINE)[0]
    assert base.startswith("python:3.12.") and "@sha256:" in base
    assert re.findall(r"^FROM (\S+)", _instructions(), re.MULTILINE) == [base]


def test_the_runtime_is_installed_from_the_hash_locked_set() -> None:
    text = _instructions()
    assert "--require-hashes" in text and re.search(r"-r \S*requirements\.lock\.txt", text)


def _pins(path: Path) -> dict[str, tuple[str, list[str]]]:
    """name -> (version, its hashes), for a `uv pip compile --generate-hashes` file."""
    pins: dict[str, tuple[str, list[str]]] = {}
    name = None
    for line in path.read_text(encoding="utf-8").splitlines():
        pin = re.match(r"([A-Za-z0-9._-]+)==(\S+) \\$", line)
        if pin:
            name = pin.group(1).lower()
            pins[name] = (pin.group(2), [])
        elif name and (digest := re.match(r"\s+--hash=sha256:([0-9a-f]{64})", line)):
            pins[name][1].append(digest.group(1))
    return pins


def test_the_test_tools_are_hash_locked_and_constrained_by_the_lock() -> None:
    """Every test tool, chromadb included, and everything they pull in is pinned with its hashes
    (container-L4 ruling 2026-12-19), and is installed with the runtime lock as a constraint."""
    pins = _pins(HERE / "requirements-test.txt")
    pin_lines = [line for line in (HERE / "requirements-test.txt").read_text(encoding="utf-8").splitlines()
                 if "==" in line and not line.startswith("#")]
    assert len(pin_lines) == len(pins), "a pin without a hash continuation is not parsed, so not checked"
    assert {"pytest", "pytest-asyncio", "playwright", "chromadb"} <= set(pins)
    assert all(digests for _, digests in pins.values()), [name for name, (_, d) in pins.items() if not d]
    wanted = {re.split(r"[=<>]", line)[0].lower() for line in (HERE / "requirements-test.in").read_text(
        encoding="utf-8").splitlines() if line and not line.startswith("#")}
    assert wanted == {"pytest", "pytest-asyncio", "playwright", "chromadb"}
    for line in (HERE / "requirements-test.in").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.startswith("#"):
            name, version = line.split("==")
            assert pins[name.lower()][0] == version, (name, version, pins[name.lower()][0])
    locked = _pins(ROOT / "requirements.lock.txt")
    shared = set(pins) & set(locked)
    assert shared and all(pins[name][0] == locked[name][0] for name in shared), sorted(
        (name, pins[name][0], locked[name][0]) for name in shared if pins[name][0] != locked[name][0])
    text = _instructions()
    assert re.search(r"--require-hashes --only-binary :all: -c \S*constraints\.txt -r \S*requirements-test\.txt",
                     text)


def test_the_run_command_mounts_the_artifact_cache_read_only() -> None:
    """The chunking digests are re-derived from the pinned corpus artifact in the local cache."""
    readme = (ROOT / "deploy" / "README.md").read_text(encoding="utf-8")
    assert re.search(r"-v <artifacts>:/home/user/\.cache/mao/artifacts:ro", readme)


def test_git_is_in_the_test_container_and_no_source_is_baked_in() -> None:
    text = _instructions()
    assert "git" in re.search(r"apt-get install[^\n]*", text).group(0)
    copied = re.findall(r"^COPY (.+)$", text, re.MULTILINE)
    assert copied and all(". ." not in c and "mao" not in c and ".env" not in c for c in copied)


def test_the_run_checks_the_lock_before_any_test_and_keeps_the_guard_on() -> None:
    run = (HERE / "run_l4.sh").read_text(encoding="utf-8")
    check, pytest = run.index("scripts/check_lock_exact.py"), run.index("-m pytest")
    assert check < pytest
    assert "|| exit" in run[check:pytest]
    assert "-p scripts.w8_repro.pytest_guard" in run[pytest:] and "--junitxml" in run[pytest:]
    assert "git clone" in run and "git checkout" in run
    assert run.index("safe.directory /repo.git") < run.index("git clone")


def test_the_runbook_says_how_the_release_l4_is_run() -> None:
    readme = (ROOT / "deploy" / "README.md").read_text(encoding="utf-8")
    assert "deploy/test_container" in readme and "check_lock_exact" in readme

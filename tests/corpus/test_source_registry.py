"""R7: source text left Git, and the registry is what keeps the build verifiable.

`mao/rag/data/pmc/**/*.txt` was 900 files / 33 MB of PMC full text tracked as
ordinary source. Removing it is easy; removing it without losing anything is not,
because `scripts/build_corpus_v1.py` read its input from that tree. Git was
providing something real — a guarantee that those were the reviewed bytes — and
deleting the files deletes the guarantee along with them.

So these tests are about what replaced it. The one that matters most is
`test_text_that_is_not_the_registered_text_is_refused`: a re-fetch must be
CHECKED, not trusted. Everything else supports that.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from mao.corpus.registry import (
    DEFAULT_TEXT_ROOT_ENV,
    SOURCE_REGISTRY_PATH,
    SOURCE_REGISTRY_SCHEMA,
    SourceRegistryError,
    SourceTextMissing,
    load_source_registry,
    parse_source_registry,
    read_verified_source_text,
    resolve_source_texts,
    text_root,
)

REPO = Path(__file__).resolve().parents[2]
PMC_MANIFEST = REPO / "mao" / "data" / "pmc_manifest.json"


def _raw() -> dict[str, Any]:
    return json.loads(SOURCE_REGISTRY_PATH.read_text(encoding="utf-8"))


#: A committed two-row registry whose first document's TEXT is committed beside
#: it. The real 900-document text tree is untracked by this very commit, so a
#: test that reads it is a guard whose result depends on whether this machine
#: happens to hold the bytes — the R-23/R-24 defect class. 00_RULES: "CI and
#: normal unit tests use small deterministic fixtures."
FIXTURE_REGISTRY_PATH = REPO / "tests" / "fixtures" / "corpus" / "source_registry_fixture.json"
FIXTURE_TEXT_ROOT = REPO / "tests" / "fixtures" / "corpus" / "source_text"


@pytest.fixture()
def registry():
    return load_source_registry()


@pytest.fixture()
def fixture_registry():
    """The deterministic stand-in: parsed by the real parser, not hand-built."""
    return load_source_registry(FIXTURE_REGISTRY_PATH)


@pytest.fixture()
def fixture_record(fixture_registry):
    return fixture_registry.records["PMCFIXTURE0001"]


@pytest.fixture()
def fixture_text(fixture_record) -> bytes:
    return (FIXTURE_TEXT_ROOT / fixture_record.relative_path).read_bytes()


# ---------------------------------------------------------------------------
# The text really is out of Git, and the registry really describes all of it
# ---------------------------------------------------------------------------


class TestTheSourceTextIsNoLongerTracked:
    def test_no_pmc_full_text_is_tracked_by_git(self) -> None:
        """The R7 acceptance test. Asserted against TRACKED state, not the
        filesystem: the files remain on disk for whoever has them, and a local
        copy is not a repository defect."""
        tracked = subprocess.run(
            ["git", "ls-files", "mao/rag/data/pmc"],
            cwd=REPO, capture_output=True, text=True, timeout=120, check=False,
        ).stdout.split()
        assert tracked == [], f"{len(tracked)} PMC text file(s) still tracked"

    def test_the_path_is_gitignored_so_it_cannot_drift_back(self) -> None:
        check = subprocess.run(
            ["git", "check-ignore", "-q", "mao/rag/data/pmc/stroke/PMC6822887.txt"],
            cwd=REPO, capture_output=True, text=True, timeout=60, check=False,
        )
        assert check.returncode == 0, "the PMC text tree is not gitignored"

    def test_the_registry_itself_is_tracked(self) -> None:
        """It is the record that replaces the bytes; untracked it replaces nothing."""
        tracked = subprocess.run(
            ["git", "ls-files", "mao/data/source_registry.json"],
            cwd=REPO, capture_output=True, text=True, timeout=60, check=False,
        ).stdout.split()
        assert tracked == ["mao/data/source_registry.json"]

    def test_the_id_list_survived_and_still_agrees_with_the_registry(self, registry) -> None:
        """pmc_manifest.json is metadata, not source text — the brief keeps it
        unless it is shown dead. It is not dead: it is the registry's id list."""
        candidates = {entry["pmcid"] for entry in json.loads(
            PMC_MANIFEST.read_text(encoding="utf-8")
        )}
        assert len(candidates) == 900
        assert set(registry.records) == candidates


class TestTheRegistryDescribesEveryDocument:
    def test_every_document_carries_the_four_fields_a_refetch_needs(self, registry) -> None:
        for record in registry.records.values():
            assert record.doc_id
            assert record.source_url.startswith("https://")
            assert len(record.sha256) == 64
            assert record.license_id

    def test_an_unresolved_licence_is_named_rather_than_left_blank(self, registry) -> None:
        """194 of the 900 candidates have no positively-identified licence in the
        pinned provenance. That is a fact about PMC, not a defect — and it is
        exactly why they were excluded. What matters is that the registry says
        so: an empty string would read as "no restrictions", which is the one
        reading that must never be available by accident."""
        unknown = [r.doc_id for r in registry.records.values() if r.license_id == "UNKNOWN"]
        assert unknown, "expected the registry to carry the unlicensed candidates too"
        assert all(r.license_id.strip() for r in registry.records.values())

    def test_every_unlicensed_candidate_was_excluded_from_the_corpus(self, registry) -> None:
        """Fail-closed licensing, cross-checked against the shipped corpus manifest.

        The corpus manifest is in Git, so this holds without a network and
        without a warm artifact cache — the cache-dependence lesson of R-23/R-24.
        It proves the registry's unlicensed rows cannot outnumber the documents
        the build refused on licence grounds, i.e. that no unlicensed source
        reached the corpus.
        """
        corpus_manifest = json.loads(
            (REPO / "manifests" / "corpus.manifest.json").read_text(encoding="utf-8")
        )
        excluded_for_licence = corpus_manifest["counts"]["excluded_by_reason"]["license"]
        unknown = sum(1 for r in registry.records.values() if r.license_id == "UNKNOWN")
        assert unknown <= excluded_for_licence, (
            f"{unknown} registry documents have no resolved licence but only "
            f"{excluded_for_licence} were excluded on licence grounds — at least one "
            "unlicensed source reached the corpus"
        )
        assert len(registry) - unknown >= corpus_manifest["counts"]["admitted"]

    def test_the_categories_are_the_declared_domain_directories(self, registry) -> None:
        assert registry.categories == ("alzheimers", "general_health", "stroke")

    def test_the_layout_is_part_of_the_identity(self, registry) -> None:
        """The domain vocabulary derives from the category, so a flat re-fetch
        would be a different corpus."""
        record = next(iter(registry.records.values()))
        assert record.relative_path == f"{record.category}/{record.doc_id}.txt"

    def test_the_registry_is_small_enough_to_belong_in_git(self) -> None:
        """00_RULES admits 'small fixtures, manifests, and reproducibility
        metadata' — not 33 MB of corpus."""
        assert SOURCE_REGISTRY_PATH.stat().st_size < 1_000_000


# ---------------------------------------------------------------------------
# The guarantee: a re-fetch is verified, not trusted
# ---------------------------------------------------------------------------


class TestAReFetchIsVerified:
    @staticmethod
    def _root_with(tmp_path: Path, record, text: bytes) -> Path:
        location = tmp_path / record.relative_path
        location.parent.mkdir(parents=True, exist_ok=True)
        location.write_bytes(text)
        return tmp_path

    def test_text_that_is_not_the_registered_text_is_refused(
        self, tmp_path: Path, registry
    ) -> None:
        """THE R7 test. Git used to guarantee these were the reviewed bytes; the
        digest is what puts that guarantee back once Git is out of the loop."""
        record = registry.records["PMC10011814"]
        root = self._root_with(tmp_path, record, b"a plausible-looking replacement")
        with pytest.raises(SourceRegistryError, match="is not the source document"):
            read_verified_source_text(record, root)

    def test_the_registered_text_is_accepted(self, fixture_record, fixture_text) -> None:
        """THE CONTROL: the refusal is about the bytes, not about the mechanism.

        Without this every refusal above would also pass against a
        `read_verified_source_text` that raises unconditionally — strictly worse
        than the defect they guard. It therefore must not depend on the untracked
        text tree; it reads the committed fixture, in place, and so survives a
        fresh clone.
        """
        assert read_verified_source_text(fixture_record, FIXTURE_TEXT_ROOT) == (
            fixture_text.decode("utf-8")
        )

    def test_a_single_flipped_byte_is_caught(
        self, tmp_path: Path, fixture_record, fixture_text
    ) -> None:
        flipped = bytearray(fixture_text)
        flipped[0] ^= 0x01
        root = self._root_with(tmp_path, fixture_record, bytes(flipped))
        with pytest.raises(SourceRegistryError, match="is not the source document"):
            read_verified_source_text(fixture_record, root)

    def test_absent_text_is_missing_rather_than_corrupt(
        self, tmp_path: Path, registry
    ) -> None:
        """Different failures need different names: nothing fetched yet is not
        the same as fetched something else."""
        record = registry.records["PMC10011814"]
        with pytest.raises(SourceTextMissing, match="no source text at"):
            read_verified_source_text(record, tmp_path)

    def test_the_refusal_names_where_to_get_the_real_text(
        self, tmp_path: Path, registry
    ) -> None:
        record = registry.records["PMC10011814"]
        root = self._root_with(tmp_path, record, b"wrong")
        with pytest.raises(SourceRegistryError) as excinfo:
            read_verified_source_text(record, root)
        assert record.source_url in str(excinfo.value)

    def test_a_partial_refetch_reports_the_shortfall_rather_than_aborting(
        self, fixture_registry, fixture_record, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The fixture registry names two documents and ships one, so the
        shortfall is a property of the fixture rather than of this machine."""
        with caplog.at_level("WARNING"):
            texts = resolve_source_texts(fixture_registry, FIXTURE_TEXT_ROOT)
        assert list(texts) == [fixture_record.doc_id]
        assert "will be SMALLER" in caplog.text

    def test_a_tampered_document_still_raises_through_the_bulk_resolver(
        self, tmp_path: Path, registry
    ) -> None:
        """Absence is tolerated; a digest mismatch is not. Tolerating both would
        turn a different corpus into a smaller one."""
        record = registry.records["PMC10011814"]
        root = self._root_with(tmp_path, record, b"not the registered text")
        with pytest.raises(SourceRegistryError, match="is not the source document"):
            resolve_source_texts(registry, root)


# ---------------------------------------------------------------------------
# The parser refuses a registry that cannot do its job
# ---------------------------------------------------------------------------


class TestTheParserIsUnforgiving:
    def test_a_row_without_a_digest_is_refused(self) -> None:
        raw = _raw()
        raw["documents"][0]["sha256"] = ""
        with pytest.raises(SourceRegistryError, match="missing or not a non-empty string"):
            parse_source_registry(raw)

    def test_a_row_with_a_blank_licence_is_refused(self) -> None:
        """Found by mutation R16. Setting the generator's UNKNOWN_LICENSE to ""
        left every test green, because they all read the COMMITTED registry and
        never exercise the generator's constant. The real defence is here — the
        generator validates before it writes — and nothing was asserting it, so
        a blank licence could have been written and read as "no restrictions".
        """
        raw = _raw()
        raw["documents"][0]["license_id"] = ""
        with pytest.raises(SourceRegistryError, match="'license_id'"):
            parse_source_registry(raw)

    def test_a_row_with_a_whitespace_licence_is_refused(self) -> None:
        raw = _raw()
        raw["documents"][0]["license_id"] = "   "
        with pytest.raises(SourceRegistryError, match="'license_id'"):
            parse_source_registry(raw)

    def test_the_generator_validates_before_it_writes(self) -> None:
        """A generator that can emit an unparseable registry is a generator that
        can retire the parser's guarantees by accident."""
        import scripts.write_source_registry as generator

        blank = _raw()
        blank["documents"][0]["license_id"] = ""
        with pytest.raises(SourceRegistryError):
            generator.parse_source_registry(blank)

    def test_a_short_digest_is_refused(self) -> None:
        raw = _raw()
        raw["documents"][0]["sha256"] = "abc123"
        with pytest.raises(SourceRegistryError, match="64 hex characters"):
            parse_source_registry(raw)

    def test_a_traversing_doc_id_is_refused(self) -> None:
        """doc_id becomes a filename."""
        raw = _raw()
        raw["documents"][0]["doc_id"] = "../../etc/passwd"
        with pytest.raises(SourceRegistryError, match="not a safe identifier"):
            parse_source_registry(raw)

    def test_a_traversing_category_is_refused(self) -> None:
        raw = _raw()
        raw["documents"][0]["category"] = "../secrets"
        with pytest.raises(SourceRegistryError, match="single safe directory name"):
            parse_source_registry(raw)

    def test_a_duplicate_doc_id_is_refused(self) -> None:
        raw = _raw()
        raw["documents"].append(dict(raw["documents"][0]))
        with pytest.raises(SourceRegistryError, match="duplicate doc_id"):
            parse_source_registry(raw)

    def test_a_registry_written_to_another_schema_is_refused(self) -> None:
        raw = _raw()
        raw["schema"] = "mao.corpus.registry/9.9.9"
        with pytest.raises(SourceRegistryError, match="must not be read as if it were"):
            parse_source_registry(raw)

    def test_an_empty_registry_is_refused(self) -> None:
        """An empty registry makes the build produce an empty corpus and call it
        a result — the same shape B3 was about."""
        raw = _raw()
        raw["documents"] = []
        with pytest.raises(SourceRegistryError, match="non-empty 'documents' list"):
            parse_source_registry(raw)

    def test_a_missing_registry_is_an_error_not_a_default(self, tmp_path: Path) -> None:
        with pytest.raises(SourceRegistryError, match="not found"):
            load_source_registry(tmp_path / "absent.json")

    def test_the_shipped_registry_declares_the_current_schema(self) -> None:
        assert _raw()["schema"] == SOURCE_REGISTRY_SCHEMA


# ---------------------------------------------------------------------------
# The builder reads through the registry and refuses to guess a path
# ---------------------------------------------------------------------------


class TestTheBuilderNoLongerReadsTheGitTree:
    def test_the_builder_has_no_hardcoded_text_root(self) -> None:
        source = (REPO / "scripts" / "build_corpus_v1.py").read_text(encoding="utf-8")
        body = "\n".join(
            line for line in source.splitlines()
            if not line.lstrip().startswith("#")
        ).split('"""', 2)[-1]  # drop the module docstring, which explains the change
        assert 'REPO / "mao" / "rag" / "data" / "pmc"' not in body
        assert "rglob" not in body

    def test_the_builder_resolves_text_through_the_registry(self) -> None:
        source = (REPO / "scripts" / "build_corpus_v1.py").read_text(encoding="utf-8")
        assert "load_source_registry" in source
        assert "resolve_source_texts" in source

    def test_no_text_root_is_configured_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Guessing a path would let an absent corpus look like an empty one."""
        monkeypatch.delenv(DEFAULT_TEXT_ROOT_ENV, raising=False)
        assert text_root() is None

    def test_the_environment_variable_configures_the_root(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv(DEFAULT_TEXT_ROOT_ENV, str(tmp_path))
        assert text_root() == tmp_path

    def test_an_explicit_root_beats_the_environment(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv(DEFAULT_TEXT_ROOT_ENV, str(tmp_path / "from-env"))
        assert text_root(tmp_path / "explicit") == tmp_path / "explicit"

    def test_the_builder_exits_rather_than_building_an_empty_corpus(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A corpus built from an absent root would be empty and would not say so."""
        import importlib

        monkeypatch.delenv(DEFAULT_TEXT_ROOT_ENV, raising=False)
        builder = importlib.import_module("scripts.build_corpus_v1")
        monkeypatch.setattr(
            builder, "DocumentProvenance", builder.DocumentProvenance, raising=False
        )
        # The provenance read comes first; if it is absent this raises before the
        # root check, which is not what is under test, so only assert when it is
        # present.
        if not (builder.BUILD / "provenance.json").is_file():
            pytest.skip("build/corpus_v1/provenance.json not present on this machine")
        assert builder.main([]) == 2

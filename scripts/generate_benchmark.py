"""Derive the C5 retrieval benchmark from the pinned Corpus V1 artifact.

The explicit build/evaluation entry point audit B3 and standing ruling R-18
require. It is the only thing that turns the pinned corpus into
``mao/data/benchmark_v1.json``, it is invoked by a human or a job — never by a
query — and it is the only place in the benchmark path allowed to reach the
corpus resolver::

    python -m scripts.generate_benchmark --dry-run   # print the pin, fetch nothing
    python -m scripts.generate_benchmark             # derive and write the set
    python -m scripts.generate_benchmark --verify    # re-derive and compare

``--verify`` is the "reproduces the same set or fails loudly" half: it derives
the benchmark again from the pin and compares the result with the file on disk,
fingerprint first. A mismatch is a non-zero exit with the two fingerprints
printed, not a warning.

The generation rule, the thresholds and — importantly — the honest statement of
the derived set's weakness all live in :mod:`mao.eval.benchmark_generation`.
This file is only the boundary between a pinned artifact and a derived one.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from mao.artifacts import ArtifactManifest
from mao.corpus.source import (
    DOCUMENTS_FILE,
    CorpusSourceError,
    corpus_manifest,
    read_documents,
    resolve_corpus_artifact,
)
from mao.eval.benchmark_contract import (
    MIN_BENCHMARK_QUERIES,
    SPLIT_HELD_OUT,
    SPLIT_TUNING,
    BenchmarkError,
    BenchmarkSet,
    load_benchmark,
    write_benchmark,
)
from mao.eval.benchmark_generation import (
    BENCHMARK_PATH,
    GENERATOR_VERSION,
    derive_benchmark,
)

logger = logging.getLogger("generate_benchmark")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0] or None)
    parser.add_argument(
        "--manifest",
        default=None,
        help="corpus manifest to pin against (default: manifests/corpus.manifest.json)",
    )
    parser.add_argument(
        "--cache-root",
        default=None,
        help="where to materialize the corpus artifact (default: the artifact cache)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help=f"where to write the benchmark (default: {BENCHMARK_PATH})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the pin and exit without fetching or writing anything",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="re-derive from the pin and compare with the file on disk",
    )
    return parser.parse_args(argv)


def _report_the_pin(manifest: ArtifactManifest) -> None:
    logger.info("artifact_id : %s", manifest.artifact_id)
    logger.info("repo        : %s (%s)", manifest.repo, manifest.repo_type)
    logger.info("revision    : %s", manifest.revision)
    logger.info("generator   : %s", GENERATOR_VERSION)


def _describe(benchmark: BenchmarkSet) -> None:
    grades = benchmark.grade_distribution()
    logger.info("benchmark   : %s", benchmark.benchmark_id)
    logger.info("fingerprint : %s", benchmark.fingerprint())
    logger.info(
        "queries     : %d (%s=%d, %s=%d)",
        len(benchmark.queries),
        SPLIT_TUNING,
        len(benchmark.split(SPLIT_TUNING)),
        SPLIT_HELD_OUT,
        len(benchmark.split(SPLIT_HELD_OUT)),
    )
    logger.info(
        "judgments   : %s",
        ", ".join(f"grade {grade}={count}" for grade, count in sorted(grades.items())),
    )
    logger.info("domains     : %s", dict(benchmark.domain_distribution()))
    logger.info("provenance  : %s", benchmark.provenance_branch)
    for line in benchmark.known_bias.split(". "):
        if line.strip():
            logger.warning("KNOWN BIAS  : %s", line.strip())


def _derive(args: argparse.Namespace, manifest: ArtifactManifest) -> BenchmarkSet:
    resolved = resolve_corpus_artifact(manifest_path=args.manifest, cache_root=args.cache_root)
    documents = read_documents(resolved.file(DOCUMENTS_FILE))
    return derive_benchmark(documents, corpus_revision=manifest.revision)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    out = Path(args.out) if args.out else BENCHMARK_PATH

    manifest = corpus_manifest(args.manifest)
    _report_the_pin(manifest)

    if args.dry_run:
        logger.info("--dry-run: nothing fetched, nothing written")
        return 0

    try:
        benchmark = _derive(args, manifest)
    except (CorpusSourceError, BenchmarkError) as exc:
        logger.error("%s", exc)
        return 1

    if len(benchmark.queries) < MIN_BENCHMARK_QUERIES:
        logger.error(
            "derived only %d queries; audit §5.2 sets the floor at %d because 20 "
            "queries cannot separate two configurations",
            len(benchmark.queries),
            MIN_BENCHMARK_QUERIES,
        )
        return 1

    if args.verify:
        try:
            on_disk = load_benchmark(out)
        except BenchmarkError as exc:
            logger.error("%s", exc)
            return 1
        if on_disk.fingerprint() != benchmark.fingerprint():
            logger.error(
                "the benchmark on disk does not reproduce: %s has fingerprint %s, "
                "re-deriving from %s@%s gives %s",
                out,
                on_disk.fingerprint(),
                manifest.repo,
                manifest.revision,
                benchmark.fingerprint(),
            )
            return 1
        _describe(on_disk)
        logger.info("verified %s: re-derivation reproduces it exactly", out)
        return 0

    written = write_benchmark(out, benchmark)
    _describe(benchmark)
    logger.info("wrote %s", written)
    return 0


if __name__ == "__main__":
    sys.exit(main())

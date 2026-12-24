"""The dashboard bundle on disk: ``evidence.json`` plus ``MANIFEST.json`` (sha256 and size of every bundle file).

The page loads only through :func:`load`, which refuses a bundle whose files are missing, extra or changed, or
whose schema/audience is not the public one. A refused bundle is shown as an error, never partially.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.dashboard import policy

DATA_DIR = Path(__file__).resolve().parent / "data"
EVIDENCE = "evidence.json"
MANIFEST = "MANIFEST.json"
MANIFEST_SCHEMA = "mao.dashboard.bundle-manifest/1"
SCHEMA = "mao.dashboard.evidence/1"


class BundleError(RuntimeError):
    """The bundle on disk does not match its manifest or is not a public evidence bundle."""


def canonical(obj: Any) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(bundle: dict[str, Any], screen: dict[str, Any], directory: Path | None = None) -> dict[str, Any]:
    """Write the bundle and its manifest. *screen* records what the policy screen checked (counts only)."""
    directory = directory or DATA_DIR
    directory.mkdir(parents=True, exist_ok=True)
    data = canonical(bundle)
    (directory / EVIDENCE).write_bytes(data)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "allowlist": [EVIDENCE],
        "files": {EVIDENCE: {"sha256": sha256(data), "bytes": len(data)}},
        "source": bundle["source"],
        "screen": screen,
    }
    (directory / MANIFEST).write_bytes(canonical(manifest))
    return manifest


def load(directory: Path | None = None) -> dict[str, Any]:
    """The verified bundle, or :class:`BundleError`."""
    directory = directory or DATA_DIR
    try:
        manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        # the message names the file only, never the server path
        raise BundleError(f"no readable {MANIFEST} ({type(exc).__name__})") from exc
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise BundleError(f"manifest schema {manifest.get('schema')!r}")
    entries = list(directory.iterdir())
    if any(not p.is_file() for p in entries):
        raise BundleError("the bundle directory holds something other than files")
    present = sorted(p.name for p in entries if p.name != MANIFEST)
    if present != sorted(manifest.get("allowlist", [])) or sorted(manifest.get("files", {})) != present:
        raise BundleError(f"bundle files {present} differ from the manifest allowlist")
    for name, meta in manifest["files"].items():
        data = (directory / name).read_bytes()
        if sha256(data) != meta.get("sha256") or len(data) != meta.get("bytes"):
            raise BundleError(f"{name} does not match its manifest sha256")
    try:
        bundle = json.loads((directory / EVIDENCE).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise BundleError(f"{EVIDENCE} is not JSON") from exc
    if bundle.get("schema") != SCHEMA or bundle.get("audience") != "public":
        raise BundleError(f"not a public evidence bundle: {bundle.get('schema')!r} / {bundle.get('audience')!r}")
    if bundle.get("source") != manifest.get("source"):
        raise BundleError("bundle source identity differs from the manifest")
    if manifest.get("screen", {}).get("findings") != 0:
        raise BundleError("the manifest does not record a clean policy screen")
    findings = policy.screen(bundle, set())  # the manifest's own claim is not trusted alone
    if findings:
        raise BundleError(f"the bundle fails the public screen ({len(findings)} finding(s), first: "
                          f"{findings[0].rule} at {findings[0].where})")
    return bundle


__all__ = ["DATA_DIR", "BundleError", "canonical", "load", "sha256", "write"]

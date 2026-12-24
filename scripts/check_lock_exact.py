"""A26 (owner ruling, 2026-12-19): fail the release L4 before it starts if any installed version differs from the lock.

    python scripts/check_lock_exact.py [requirements.lock.txt]
    python scripts/check_lock_exact.py --constraints [requirements.lock.txt]   (print the lock as name==version lines)

Every package pinned in the lock must be installed at exactly its pinned version. Packages the lock does not name
(the test tools, which the test container alone carries) are listed but are not a difference. Exit 0 when the
install is lock-exact, 1 otherwise. Reads only package metadata; sends nothing.
"""
from __future__ import annotations

import importlib.metadata as metadata
import re
import sys
from pathlib import Path
from urllib.parse import unquote

_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(?!=)([0-9A-Za-z][^\s;\\]*)")
#: A package pinned by its wheel's URL (torch, the spaCy model): the version is the wheel name's second field.
_URL_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*) @ \S*/([^/\s]+?)-([^-/\s]+)-[^/\s]+\.whl")


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def read_lock(path: Path) -> dict[str, str]:
    """The lock's pins, by canonical name."""
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        found = _PIN.match(line)
        if found:
            pins[canonical(found.group(1))] = found.group(2)
            continue
        found = _URL_PIN.match(line)
        if found:
            pins[canonical(found.group(1))] = unquote(found.group(3))
            continue
        if line.strip() and not line[0].isspace() and not line.startswith("#"):
            # A package line in a form this does not read would be a package never checked: fail closed.
            raise ValueError(f"cannot read this lock line: {line.split()[0]}")
    return pins


def constraints(locked: dict[str, str]) -> str:
    """The lock as a pip constraints file: one name==version line per package, in the lock's order."""
    return "".join(f"{name}=={version}\n" for name, version in locked.items())


def installed() -> dict[str, str]:
    return {canonical(d.metadata["Name"]): d.version for d in metadata.distributions() if d.metadata["Name"]}


def differences(locked: dict[str, str], present: dict[str, str]) -> list[str]:
    """Each locked package that is missing or at another version, in the lock's order."""
    have = {canonical(k): v for k, v in present.items()}
    out = []
    for name, version in locked.items():
        if name not in have:
            out.append(f"{name}: locked {version}, not installed")
        elif have[name] != version:
            out.append(f"{name}: locked {version}, installed {have[name]}")
    return out


def main(argv: list[str]) -> int:
    args = argv[1:]
    as_constraints = bool(args) and args[0] == "--constraints"
    args = args[1:] if as_constraints else args
    lock = Path(args[0]) if args else Path(__file__).resolve().parents[1] / "requirements.lock.txt"
    if as_constraints:
        sys.stdout.write(constraints(read_lock(lock)))
        return 0
    locked, present = read_lock(lock), installed()
    found = differences(locked, present)
    extra = sorted(set(present) - set(locked))
    print(f"lock {lock.name}: {len(locked)} pins; installed {len(present)}; not in the lock: {', '.join(extra) or 'none'}")
    for line in found:
        print("DIFFERS", line)
    print("LOCK-EXACT" if not found else f"NOT LOCK-EXACT: {len(found)} difference(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

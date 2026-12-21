"""Load the git-ignored held-out instance definitions, when they are present."""

from __future__ import annotations

import importlib.util
from pathlib import Path

PRIVATE = Path(__file__).resolve().parent.parent / "private"


def merge_heldout(core: list[dict], relpath: str) -> list[dict]:
    """Return core + held-out instances in their original order, or core alone if absent."""
    path = PRIVATE / relpath
    if not path.exists():
        return core
    spec = importlib.util.spec_from_file_location("_qd_private_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    by_key = {i["key"]: i for i in core + list(mod.HELDOUT)}
    return [by_key[k] for k in mod.ORDER]


def has_private(relpath: str) -> bool:
    return (PRIVATE / relpath).exists()

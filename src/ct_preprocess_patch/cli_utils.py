"""CLI helpers for the foundation scripts."""

from __future__ import annotations

from pathlib import Path


def resolve_path(path_str: str) -> Path:
    """Resolve CLI path strings into absolute Path objects."""
    return Path(path_str).expanduser().resolve()

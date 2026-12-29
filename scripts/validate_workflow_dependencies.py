#!/usr/bin/env python3
"""Verify that every script referenced by a release workflow is present."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


REFERENCE = re.compile(r"\$\{PIPELINE_ROOT\}/(?P<path>(?:scripts|workflows)/[A-Za-z0-9_.-]+)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    missing: list[str] = []
    checked: set[str] = set()
    for workflow in sorted((root / "workflows").iterdir()):
        if not workflow.is_file():
            continue
        text = workflow.read_text(encoding="utf-8", errors="replace")
        for match in REFERENCE.finditer(text):
            relative = match.group("path")
            checked.add(relative)
            if not (root / relative).is_file():
                missing.append(f"{workflow.name}: {relative}")
    if missing:
        print("Workflow dependency validation failed:")
        for row in missing:
            print(f"- {row}")
        return 1
    print(f"Workflow dependencies passed: {len(checked)} referenced files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

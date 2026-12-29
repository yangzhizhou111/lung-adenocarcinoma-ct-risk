"""Filesystem helpers for cohort-oriented pipeline outputs."""

from __future__ import annotations

from pathlib import Path


def ensure_cohort_dirs(cohort_root: Path) -> dict[str, Path]:
    """Create the standard cohort directory layout and return paths."""
    root = cohort_root.resolve()
    paths = {
        "root": root,
        "config": root / "config",
        "metadata": root / "metadata",
        "raw_ct_curated": root / "raw_ct_curated",
        "series_selection": root / "series_selection",
        "nifti": root / "nifti",
        "qc": root / "qc",
        "lobe_masks": root / "lobe_masks",
        "roi_review": root / "roi_review",
        "patches": root / "patches",
        "reports": root / "reports",
        "logs": root / "logs",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths

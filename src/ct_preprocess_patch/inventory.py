"""Raw CT tree inventory helpers."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .constants import NON_CT_MODALITY_DIRS
from .models import FoundAccession


def iter_found_accessions(raw_ct_root: Path) -> list[FoundAccession]:
    """Scan raw CT root and find accession folders that contain CT subtrees."""
    rows: list[FoundAccession] = []
    for mrn_dir in sorted([p for p in raw_ct_root.iterdir() if p.is_dir()], key=lambda p: p.name):
        if mrn_dir.name.startswith("_"):
            continue
        for accession_dir in sorted([p for p in mrn_dir.iterdir() if p.is_dir()], key=lambda p: p.name):
            if accession_dir.name in NON_CT_MODALITY_DIRS:
                continue
            ct_dir = accession_dir / "CT"
            if not ct_dir.is_dir():
                continue
            series_dirs = [p for p in ct_dir.iterdir() if p.is_dir()]
            rows.append(
                FoundAccession(
                    raw_mrn_folder=mrn_dir.name,
                    accession=accession_dir.name,
                    raw_accession_path=accession_dir.resolve(),
                    raw_ct_path=ct_dir.resolve(),
                    n_series_dirs=len(series_dirs),
                )
            )
    return rows


def found_accessions_dataframe(raw_ct_root: Path) -> pd.DataFrame:
    """Return raw CT inventory as a dataframe."""
    rows = [asdict(item) for item in iter_found_accessions(raw_ct_root)]
    if not rows:
        return pd.DataFrame(
            columns=[
                "raw_mrn_folder",
                "accession",
                "raw_accession_path",
                "raw_ct_path",
                "n_series_dirs",
            ]
        )
    df = pd.DataFrame(rows)
    df["raw_accession_path"] = df["raw_accession_path"].map(str)
    df["raw_ct_path"] = df["raw_ct_path"].map(str)
    return df.sort_values(by=["accession", "raw_mrn_folder"]).reset_index(drop=True)

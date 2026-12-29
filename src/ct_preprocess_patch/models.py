"""Small dataclasses shared by foundation pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExpectedScan:
    patient_id: str
    mrn: str
    lesion_lobe: str
    date_of_surgery: str
    original_timepoint: str
    original_accession: str
    original_scan_date: str


@dataclass(frozen=True)
class FoundAccession:
    raw_mrn_folder: str
    accession: str
    raw_accession_path: Path
    raw_ct_path: Path
    n_series_dirs: int

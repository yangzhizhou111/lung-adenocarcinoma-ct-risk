"""Axial CT series selection helpers for curated accession trees."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

import pandas as pd
import pydicom


DEFAULT_EXCLUDE_KEYWORDS = (
    "scout",
    "topogram",
    "localizer",
    "locator",
    "mip",
    "cor",
    "sag",
    "report",
    "clearread",
)

PREFERRED_SERIES_TERMS = (
    "super_d",
    "super d",
    "thin",
    "thins",
    "hrct",
    "1x1",
    "1_0",
    "1.0",
    "1x0_8",
    "1x0.8",
    "lung",
    "b60",
    "b70",
)


def read_header(path: Path):
    """Read a DICOM header without pixel data."""
    return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)


def dcm_files(series_dir: Path) -> list[Path]:
    """Return all files in a series directory."""
    return sorted([p for p in series_dir.iterdir() if p.is_file()], key=lambda p: p.name)


def evenly_sample_files(files: list[Path], sample_n: int) -> list[Path]:
    """Return up to sample_n files distributed across the series."""
    if len(files) <= sample_n:
        return files
    if sample_n <= 1:
        return [files[len(files) // 2]]
    idxs = sorted({round(i * (len(files) - 1) / (sample_n - 1)) for i in range(sample_n)})
    return [files[i] for i in idxs]


def iop_key(iop) -> tuple[float, ...]:
    """Normalize ImageOrientationPatient into a stable rounded tuple."""
    return tuple(round(float(x), 4) for x in iop)


def axial_score_from_iop(iop6: tuple[float, ...]) -> float:
    """Heuristic axial-likeness score based on row/col directions."""
    r = iop6[:3]
    c = iop6[3:]
    nz = r[0] * c[1] - r[1] * c[0]
    return float((abs(r[0]) + abs(c[1]) + abs(nz)) / 3.0)


def first_nonempty_string(values: list[str]) -> str:
    """Return the first non-empty string from a list."""
    for value in values:
        text = str(value).strip()
        if text:
            return text
    return ""


def description_excluded(description: str, exclude_keywords: tuple[str, ...]) -> bool:
    """Return whether a series description matches exclusion keywords."""
    desc = str(description).strip().lower()
    if any(keyword in desc for keyword in exclude_keywords):
        return True

    # Exclude actual dose/report series, but do not exclude iterative
    # reconstruction labels such as "iDose".
    dose_report_terms = (
        "dose report",
        "dose_report",
        "patient protocol",
        "exam summary",
    )
    if any(term in desc for term in dose_report_terms):
        return True

    # Exclude derived post-processed thoracic series such as ClearRead
    # vessel-suppressed / enhancement outputs. These are not suitable as the
    # canonical native CT input for downstream preprocessing.
    derived_processed_terms = (
        "vessel suppressed",
        "vessel suppression",
        "vessel suppress",
        "suppressed vessel",
        "suppressed vessels",
        "cad lung",
        "clearread ct",
        "clearread",
    )
    if any(term in desc for term in derived_processed_terms):
        return True

    # Some sites abbreviate ClearRead as "CR". Match it as a standalone token
    # or prefix pattern so we do not accidentally exclude unrelated substrings.
    cr_patterns = (
        r"\bcr\b",
        r"\bcr[-_ ]",
        r"^cr[-_ ]",
    )
    if any(re.search(pattern, desc) for pattern in cr_patterns):
        return True

    return False


def series_dir_name_excluded(series_name: str, exclude_keywords: tuple[str, ...]) -> bool:
    """
    Fast prefilter using the directory name before any DICOM reads.

    In this dataset the series directory name already contains the series
    description, so this avoids unnecessary header reads for obvious scouts,
    MIPs, coronal/sagittal reformats, and dose/report folders.
    """
    return description_excluded(series_name, exclude_keywords)


def preferred_series_score(series_name: str, series_description: str) -> int:
    """
    Heuristic preference score for conventional thin-lung reconstructions.

    This is intentionally a preference, not an exclusion. Spectral/keV/iodine
    series remain eligible, but standard thin lung series should win when they
    are available and otherwise qualify.
    """
    text = f"{series_name} {series_description}".strip().lower()
    return sum(1 for term in PREFERRED_SERIES_TERMS if term in text)


def summarize_series(
    series_dir: Path,
    sample_n: int,
    axial_thresh: float,
    exclude_keywords: tuple[str, ...],
) -> dict[str, object]:
    """Summarize one candidate series using evenly sampled headers."""
    files = dcm_files(series_dir)
    total_files = len(files)

    if series_dir_name_excluded(series_dir.name, exclude_keywords):
        return {
            "series_dir": str(series_dir),
            "series_name": series_dir.name,
            "n_files": total_files,
            "n_sampled_files": 0,
            "n_checked_files": 0,
            "n_ct_checked_files": 0,
            "n_iop_missing": 0,
            "header_errors": 0,
            "modality": "",
            "series_description": series_dir.name,
            "desc_excluded": 1,
            "dominant_iop": "",
            "dominant_thickness_mm": "",
            "axial_score": 0.0,
            "is_axial": 0,
            "mixed_sample_flag": 0,
        }

    sampled_files = evenly_sample_files(files, sample_n)

    iops = Counter()
    thicks = Counter()
    descs: list[str] = []
    modalities = Counter()
    checked_files = 0
    ct_checked_files = 0
    n_iop_missing = 0
    header_errors = 0

    for file_path in sampled_files:
        checked_files += 1
        try:
            ds = read_header(file_path)
        except Exception:
            header_errors += 1
            continue

        modality = str(getattr(ds, "Modality", "")).strip()
        modalities[modality] += 1
        if modality != "CT":
            continue

        ct_checked_files += 1
        descs.append(str(getattr(ds, "SeriesDescription", "")).strip())

        iop = getattr(ds, "ImageOrientationPatient", None)
        if not iop or len(iop) != 6:
            n_iop_missing += 1
            continue
        iops[iop_key(iop)] += 1

        thick = getattr(ds, "SliceThickness", None)
        if thick is not None:
            try:
                thicks[round(float(thick), 3)] += 1
            except Exception:
                pass

    dominant_iop = ""
    axial_score = 0.0
    dominant_thickness = ""
    mixed_sample_flag = 0
    is_axial = 0

    if iops:
        dom_iop = iops.most_common(1)[0][0]
        dominant_iop = ",".join(map(str, dom_iop))
        axial_score = axial_score_from_iop(dom_iop)
        mixed_sample_flag = int(len(iops) > 1)
        is_axial = int(axial_score >= axial_thresh)

    if thicks:
        dominant_thickness = str(thicks.most_common(1)[0][0])

    description = first_nonempty_string(descs)
    modality = modalities.most_common(1)[0][0] if modalities else ""
    desc_excluded = int(description_excluded(description, exclude_keywords))
    preference_score = preferred_series_score(series_dir.name, description)

    return {
        "series_dir": str(series_dir),
        "series_name": series_dir.name,
        "n_files": total_files,
        "n_sampled_files": len(sampled_files),
        "n_checked_files": checked_files,
        "n_ct_checked_files": ct_checked_files,
        "n_iop_missing": n_iop_missing,
        "header_errors": header_errors,
        "modality": modality,
        "series_description": description,
        "desc_excluded": desc_excluded,
        "preference_score": preference_score,
        "dominant_iop": dominant_iop,
        "dominant_thickness_mm": dominant_thickness,
        "axial_score": axial_score,
        "is_axial": is_axial,
        "mixed_sample_flag": mixed_sample_flag,
    }


def ct_tree_has_any_files(ct_root: Path) -> bool:
    """
    Return whether an accession CT tree contains any immediate files in any series dir.

    This is intentionally cheaper than a full recursive file count and is used only
    to distinguish empty CT trees from real selection failures.
    """
    if not ct_root.exists() or not ct_root.is_dir():
        return False
    for series_dir in ct_root.iterdir():
        if not series_dir.is_dir():
            continue
        for child in series_dir.iterdir():
            if child.is_file():
                return True
    return False


def select_best_series(
    series_df: pd.DataFrame,
    max_thickness_mm: float,
    min_slices: int,
) -> tuple[pd.Series | None, str]:
    """Select the best axial series from a per-accession series summary table."""
    if series_df.empty:
        return None, "no_series_dirs"

    ct_df = series_df[series_df["modality"] == "CT"].copy()
    if ct_df.empty:
        return None, "no_ct_series"

    desc_df = ct_df[ct_df["desc_excluded"] != 1].copy()
    if desc_df.empty:
        return None, "description_excluded_only"

    axial_df = desc_df[desc_df["is_axial"] == 1].copy()
    if axial_df.empty:
        return None, "all_series_non_axial"

    axial_df["n_files_num"] = pd.to_numeric(axial_df["n_files"], errors="coerce")
    count_df = axial_df[axial_df["n_files_num"] >= float(min_slices)].copy()
    if count_df.empty:
        return None, "all_series_too_few_slices"

    count_df["thickness_num"] = pd.to_numeric(count_df["dominant_thickness_mm"], errors="coerce")
    thick_df = count_df[count_df["thickness_num"].notna()].copy()
    thick_df = thick_df[thick_df["thickness_num"] <= float(max_thickness_mm)].copy()
    if thick_df.empty:
        return None, "all_series_too_thick"

    thick_df["preference_score_num"] = pd.to_numeric(thick_df["preference_score"], errors="coerce").fillna(0)

    best = thick_df.sort_values(
        by=["preference_score_num", "thickness_num", "n_files_num", "axial_score", "series_name"],
        ascending=[False, True, False, False, True],
    ).iloc[0]
    return best, "selected"


def full_scan_mixture_metrics(series_dir: Path, dominant_iop_str: str) -> dict[str, int]:
    """Scan all files in the chosen series and measure non-dominant orientation burden."""
    files = dcm_files(series_dir)
    if not dominant_iop_str:
        return {"full_n_ct": 0, "full_n_iop_missing": 0, "full_nondom_iop": 0}

    dominant = tuple(float(x) for x in dominant_iop_str.split(","))
    full_n_ct = 0
    full_n_iop_missing = 0
    full_nondom_iop = 0

    for file_path in files:
        try:
            ds = read_header(file_path)
        except Exception:
            continue
        if str(getattr(ds, "Modality", "")).strip() != "CT":
            continue
        full_n_ct += 1
        iop = getattr(ds, "ImageOrientationPatient", None)
        if not iop or len(iop) != 6:
            full_n_iop_missing += 1
            continue
        if iop_key(iop) != tuple(round(x, 4) for x in dominant):
            full_nondom_iop += 1

    return {
        "full_n_ct": full_n_ct,
        "full_n_iop_missing": full_n_iop_missing,
        "full_nondom_iop": full_nondom_iop,
    }


def ensure_series_selection_columns(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Add Stage-04 manifest columns if they are missing."""
    defaults = {
        "selected_series_path": "",
        "selected_series_desc": "",
        "selected_series_thickness_mm": "",
        "selected_series_n_files": "",
        "selected_series_mixed_flag": "0",
        "selected_series_nondom_count": "",
        "series_selected": "0",
        "series_selection_status": "",
        "series_selection_reason": "",
    }
    out = manifest_df.copy()
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default
    return out

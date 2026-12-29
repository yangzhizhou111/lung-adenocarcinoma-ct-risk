"""Shared constants for the CT preprocess patch pipeline."""

EXPECTED_LOOKUP_COLUMNS = [
    "MIA",
    "MRN",
    "DateOfSurgery",
    "CT2_Accession",
    "CT2_Date",
    "CT2_Site",
    "CT1_Accession",
    "CT1_Date",
    "CT1_Site",
    "CT0_Accession",
    "CT0_Date",
    "CT_Site",
    "LesionLobe",
]

TIMEPOINTS = ("CT2", "CT1", "CT0")

NON_CT_MODALITY_DIRS = {"PR", "PT"}

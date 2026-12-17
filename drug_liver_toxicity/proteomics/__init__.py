"""Olink proteomics × liver-toxicity pipeline (data load, linkage, QC).

Implements ``PROTEOMICS_ANALYSIS_PLAN.md`` through §5 (quality control). Later
stages — covariates, panel, EDA/PCA (§6), association and signature modeling
(§7) — are not yet implemented.
"""

from .config import ManifestColumns, ProteomicsColumns, ProteomicsConfig
from .io import load_batch_parquet, load_manifest, load_npx_normalized
from .matrix import (
    assert_unique_participants,
    build_wide_matrix,
    collapse_duplicate_measurements,
    extract_sample_metadata,
    link_to_cohort,
)
from .qc import (
    QCResult,
    apply_assay_qc,
    apply_sample_qc,
    compute_sample_missingness,
    detection_filter,
    detection_rate,
    flag_missing_samples,
    handle_missing,
    qc_summary,
    run_qc,
)

__all__ = [
    "ManifestColumns",
    "ProteomicsColumns",
    "ProteomicsConfig",
    "load_batch_parquet",
    "load_manifest",
    "load_npx_normalized",
    "assert_unique_participants",
    "build_wide_matrix",
    "collapse_duplicate_measurements",
    "extract_sample_metadata",
    "link_to_cohort",
    "QCResult",
    "apply_assay_qc",
    "apply_sample_qc",
    "compute_sample_missingness",
    "detection_filter",
    "detection_rate",
    "flag_missing_samples",
    "handle_missing",
    "qc_summary",
    "run_qc",
]

"""Configuration for the Olink proteomics × liver-toxicity pipeline.

Mirrors the dataclass style of :mod:`drug_liver_toxicity.config`. All
All-of-Us-specific mounted paths live here (as ``mounted_path``) rather than in
code, so they can be overridden per workspace; nothing machine-local should be
committed. See ``PROTEOMICS_ANALYSIS_PLAN.md`` §3, §5, §8 for the rationale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class ProteomicsColumns:
    """Column names in the batch-normalized NPX matrix (``reps_removed``).

    Defaults match the All of Us v9 Olink release. Confirm the exact spellings
    against the real file header per workspace (§3) and override here if they
    differ. ``olink_id`` is the protein-assay identifier (a stable alias for
    ``assay``) — **not** a batch field (§5.3).
    """

    research_id: str = "ResearchID"
    assay: str = "Assay"
    npx: str = "NPX"
    panel: str = "Panel"
    sample_type: str = "SampleType"
    assay_qc: str = "AssayQC"
    sample_qc: str = "SampleQC"
    olink_id: str = "OlinkID"
    uniprot: str = "UniProt"
    # Plate-level batch strata that are present in `reps_removed` itself (§5.3).
    plate_id: str = "PlateID"
    well_id: str = "WellID"
    data_analysis_ref_id: str = "DataAnalysisRefID"
    # Optional below-LOD indicator and per-assay LOD column, if the file provides
    # them. When below_lod_col is None, a value counts as "missing" only when NPX
    # is NaN (§5.1). lod_col is required by below_lod_method="lod_sqrt2".
    below_lod_col: Optional[str] = None
    lod_col: Optional[str] = None


@dataclass
class ManifestColumns:
    """Column names in ``manifest.tsv`` (All of Us v9, verified — §5.3).

    Note there is **no** ``LCSET`` column and **no** timestamp column; the named
    LCSET batch and the acquisition date live only in the per-batch
    parquet/report filenames, which this workflow does not load.
    """

    research_id: str = "research_id"
    plate_id: str = "PlateID"
    rid_plate_id: str = "RID_PlateID"
    kit_type: str = "kit_type"
    software_version: str = "software_version"
    genome_type: str = "genome_type"
    sample_source: str = "sample_source"
    analysis_report_path: str = "analysis_report_path"
    npx_tsv_path: str = "npx_tsv_path_final"
    npx_explore_path: str = "npx_explore_path_final"


@dataclass
class ProteomicsConfig:
    """Paths, file names, column maps, and QC thresholds for the pipeline."""

    # --- Mounted layout (override per workspace; never commit a local path) ---
    mounted_path: Optional[str] = None
    manifest_file: str = "manifest.tsv"
    # The analysis-ready, cross-batch-harmonized matrix: 1 sample/participant.
    reps_removed_file: str = "npx/batch_normalized/Olink_10k_aou_v9_reps_removed.tsv.gz"
    # Same harmonization but with the 127 technical replicates retained.
    normalized_file: str = "npx/batch_normalized/Olink_10k_aou_v9_normalized.tsv.gz"
    parquet_dir: str = "npx/parquet"
    olink_report_dir: str = "olink_report"

    # --- Column maps ---
    columns: ProteomicsColumns = field(default_factory=ProteomicsColumns)
    manifest_columns: ManifestColumns = field(default_factory=ManifestColumns)

    # --- QC: sample level (§5.1) ---
    # Vendor sample QC flag value to keep.
    sample_qc_pass_value: str = "PASS"
    # SampleType values kept as analyzable plasma; controls/bridging dropped.
    keep_sample_types: Tuple[str, ...] = ("SAMPLE",)
    # Per-sample missingness: flag a sample above this fraction of below-LOD/NaN
    # assays (§5.1). Default at the conservative end of the 10–20% band.
    sample_missingness_threshold: float = 0.20

    # --- QC: assay level (§5.2) ---
    assay_qc_pass_value: str = "PASS"
    # Treat AssayQC == WARN as a sensitivity toggle (§5.2, §7.3).
    include_assay_qc_warn: bool = False
    assay_qc_warn_value: str = "WARN"
    # Drop proteins detected (valid NPX) in fewer than this fraction of samples.
    detection_rate_min: float = 0.50

    # --- QC: missing-value handling (§5.4) ---
    # Below-LOD fill for rows flagged below LOD whose NPX is missing. NPX is a
    # relative *log2* unit (§3), so halving the linear concentration subtracts
    # 1.0 and dividing LOD by sqrt(2) subtracts 0.5. Applying the linear forms
    # (0.5 * min, lod / sqrt(2)) to log2 NPX is wrong in general and inverts the
    # ordering outright whenever NPX is negative (0.5 * -2.0 = -1.0 > -2.0).
    #   "half_min"  -> min_detected_npx - 1.0
    #   "lod_sqrt2" -> lod_npx - 0.5   (needs ProteomicsColumns.lod_col)
    #   "keep"      -> leave below-LOD NPX missing for the sporadic imputer
    below_lod_method: str = "half_min"
    # sporadic NaN fill: "median" | "mean" | "knn". Median is more robust than
    # the column-mean used by the getting-started notebook.
    nan_impute_method: str = "median"
    knn_neighbors: int = 10

    def path_for(self, relative: str) -> str:
        """Join ``relative`` onto ``mounted_path`` (or return it unchanged)."""
        if not self.mounted_path:
            return relative
        return f"{self.mounted_path.rstrip('/')}/{relative}"

    @property
    def manifest_path(self) -> str:
        return self.path_for(self.manifest_file)

    @property
    def reps_removed_path(self) -> str:
        return self.path_for(self.reps_removed_file)

    @property
    def normalized_path(self) -> str:
        return self.path_for(self.normalized_file)

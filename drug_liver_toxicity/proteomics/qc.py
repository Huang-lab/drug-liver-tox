"""Quality control for the Olink NPX matrix (``PROTEOMICS_ANALYSIS_PLAN.md`` §5).

QC is layered and confirmatory: the vendor already did sample/assay QC and
cross-batch normalization, so we start from ``reps_removed`` and apply filters
rather than re-normalizing (§5). Functions operate on the long-format matrix
(one row per sample × assay, as loaded) and return ``(filtered_df, stats)`` so
counts can be logged at every step for the §5.5 acceptance gate.

Order (§5): sample QC (§5.1) → per-sample missingness flag (§5.1) → assay QC
(§5.2) → detection filter (§5.2) → pivot to wide → missing-value handling (§5.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .config import ProteomicsConfig
from .matrix import build_wide_matrix, extract_sample_metadata


def _valid_npx_mask(long_df: pd.DataFrame, config: ProteomicsConfig) -> pd.Series:
    """Boolean mask of rows with a usable NPX value.

    A value is unusable if NPX is NaN or (when a below-LOD column is configured)
    the row is flagged below LOD (§5.1).
    """
    cols = config.columns
    mask = long_df[cols.npx].notna()
    if cols.below_lod_col and cols.below_lod_col in long_df:
        below = long_df[cols.below_lod_col].astype("boolean").fillna(False)
        mask = mask & ~below.to_numpy()
    return mask


def apply_sample_qc(
    long_df: pd.DataFrame, config: Optional[ProteomicsConfig] = None
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Keep ``SampleQC == PASS`` plasma samples; drop FAIL and controls (§5.1)."""
    config = config or ProteomicsConfig()
    cols = config.columns
    df = long_df
    stats: Dict[str, int] = {"samples_in": int(df[cols.research_id].nunique())}

    if cols.sample_qc in df:
        keep = df[cols.sample_qc].astype(str).str.upper() == config.sample_qc_pass_value
        df = df[keep]
        stats["samples_after_sample_qc"] = int(df[cols.research_id].nunique())

    if config.keep_sample_types and cols.sample_type in df:
        wanted = {s.upper() for s in config.keep_sample_types}
        keep = df[cols.sample_type].astype(str).str.upper().isin(wanted)
        df = df[keep]
        stats["samples_after_sample_type"] = int(df[cols.research_id].nunique())

    return df.copy(), stats


def apply_assay_qc(
    long_df: pd.DataFrame, config: Optional[ProteomicsConfig] = None
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Keep ``AssayQC == PASS`` rows; optionally also keep WARN (§5.2, §7.3)."""
    config = config or ProteomicsConfig()
    cols = config.columns
    df = long_df
    stats: Dict[str, int] = {"assays_in": int(df[cols.assay].nunique())}

    if cols.assay_qc in df:
        flag = df[cols.assay_qc].astype(str).str.upper()
        accepted = {config.assay_qc_pass_value}
        if config.include_assay_qc_warn:
            accepted.add(config.assay_qc_warn_value)
        df = df[flag.isin(accepted)]
        stats["assays_after_assay_qc"] = int(df[cols.assay].nunique())

    return df.copy(), stats


def compute_sample_missingness(
    long_df: pd.DataFrame,
    config: Optional[ProteomicsConfig] = None,
    *,
    n_assays: Optional[int] = None,
) -> pd.Series:
    """Fraction of assays below LOD / NaN per sample (§5.1).

    Denominator is the number of distinct assays in ``long_df`` (or ``n_assays``
    if given). Returns a Series indexed by ResearchID in ``[0, 1]``; higher means
    a worse sample.

    Returns a series with index = ResearchID and values = missingness fraction. Missingness is defined as the fraction of assays for which the NPX value is either NaN or flagged as below
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    total_assays = n_assays if n_assays is not None else long_df[cols.assay].nunique()
    if total_assays == 0:
        return pd.Series(dtype=float)

    valid = _valid_npx_mask(long_df, config)
    valid_per_sample = valid.groupby(long_df[cols.research_id]).sum().astype(float)
    # Samples present at all are the index; absent assays count as missing.
    missingness = 1.0 - (valid_per_sample / total_assays)
    missingness.name = "missingness"
    return missingness.clip(lower=0.0, upper=1.0)


def flag_missing_samples(
    long_df: pd.DataFrame,
    config: Optional[ProteomicsConfig] = None,
    *,
    threshold: Optional[float] = None,
    n_assays: Optional[int] = None,
) -> pd.DataFrame:
    """Tabulate per-sample missingness and a ``sample_qc_fail`` flag (§5.1).

    Flagging is non-destructive by design: the drop-vs-keep decision is made by
    sensitivity analysis (§5.1, §7.3), not here.
    """
    config = config or ProteomicsConfig()
    thr = config.sample_missingness_threshold if threshold is None else threshold
    miss = compute_sample_missingness(long_df, config, n_assays=n_assays)
    out = miss.reset_index()
    out.columns = [config.columns.research_id, "missingness"]
    out["sample_qc_fail"] = out["missingness"] > thr
    return out


def detection_rate(
    long_df: pd.DataFrame,
    config: Optional[ProteomicsConfig] = None,
    *,
    n_samples: Optional[int] = None,
) -> pd.Series:
    """Per assay, fraction of samples with a valid NPX value (§5.2).

    Returns a Series indexed by ``Assay`` in ``[0, 1]``.
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    total_samples = (
        n_samples if n_samples is not None else long_df[cols.research_id].nunique()
    )
    if total_samples == 0:
        return pd.Series(dtype=float)
    valid = _valid_npx_mask(long_df, config)
    detected = valid.groupby(long_df[cols.assay]).sum().astype(float)
    rate = detected / total_samples
    rate.name = "detection_rate"
    return rate.clip(lower=0.0, upper=1.0)


def detection_filter(
    long_df: pd.DataFrame,
    config: Optional[ProteomicsConfig] = None,
) -> Tuple[pd.DataFrame, List[str], Dict[str, int]]:
    """Drop assays detected in fewer than ``detection_rate_min`` of samples (§5.2).
    Drop assays that had rows for fewer than the minimum detection rate of samples. The minimum detection rate is specified in the configuration.

    Returns ``(filtered_df, kept_assays, stats)``.
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    rate = detection_rate(long_df, config)
    kept = rate[rate >= config.detection_rate_min].index
    kept_assays = list(kept)
    filtered = long_df[long_df[cols.assay].isin(kept)].copy()
    stats = {
        "assays_before_detection_filter": int(rate.shape[0]),
        "assays_after_detection_filter": int(len(kept_assays)),
    }
    return filtered, kept_assays, stats


def handle_missing(
    wide_df: pd.DataFrame,
    config: Optional[ProteomicsConfig] = None,
) -> pd.DataFrame:
    """Impute remaining NaNs in the wide matrix (§5.4).

    ``nan_impute_method`` selects per-protein ``median``/``mean`` or ``knn``.
    This global fill is acceptable for EDA/PCA (§6); for the Q2 metric (§7.2) any
    imputation must instead be fit inside CV folds to avoid leakage.
    """
    config = config or ProteomicsConfig()
    method = config.nan_impute_method
    if method == "median":
        return wide_df.fillna(wide_df.median(numeric_only=True))
    if method == "mean":
        return wide_df.fillna(wide_df.mean(numeric_only=True))
    if method == "knn":
        from sklearn.impute import KNNImputer

        imputer = KNNImputer(n_neighbors=config.knn_neighbors)
        filled = imputer.fit_transform(wide_df)
        return pd.DataFrame(filled, index=wide_df.index, columns=wide_df.columns)
    raise ValueError(f"Unknown nan_impute_method: {method!r}")


@dataclass
class QCResult:
    """Outputs of the §5 QC sequence, including the §5.5 acceptance-gate inputs."""

    wide: pd.DataFrame  # QC'd, imputed participants × proteins matrix
    wide_raw: pd.DataFrame  # same, before missing-value imputation
    sample_metadata: pd.DataFrame  # one row per sample (plate/well/QC/ref), §6 batch meta
    sample_missingness: pd.DataFrame  # per-sample missingness + sample_qc_fail
    detection_rate: pd.Series  # per-assay detection rate (post sample/assay QC)
    kept_assays: List[str]
    stats: Dict[str, int] = field(default_factory=dict)

    @property
    def n_flagged_samples(self) -> int:
        return int(self.sample_missingness["sample_qc_fail"].sum())

    def summary_table(self) -> pd.DataFrame:
        """Tidy counts-at-each-filter table for the one-page QC summary (§5.5)."""
        return pd.DataFrame(
            {"step": list(self.stats.keys()), "value": list(self.stats.values())}
        )


def run_qc(
    long_df: pd.DataFrame,
    config: Optional[ProteomicsConfig] = None,
    *,
    drop_flagged_samples: bool = False,
) -> QCResult:
    """Run the full §5 QC sequence and return a :class:`QCResult`.

    By default, samples above the missingness threshold are **flagged but kept**
    (``drop_flagged_samples=False``); the drop-vs-keep call is a sensitivity
    analysis (§5.1, §7.3). Set ``drop_flagged_samples=True`` to exclude them.
    """
    config = config or ProteomicsConfig()
    cols = config.columns

    stats: Dict[str, int] = {
        "samples_initial": int(long_df[cols.research_id].nunique()),
        "assays_initial": int(long_df[cols.assay].nunique()),
    }

    # 5.1 sample QC
    df, s_sample = apply_sample_qc(long_df, config)
    stats.update(s_sample)

    # 5.1 per-sample missingness (over the full assay set still present)
    missingness = flag_missing_samples(df, config)
    stats["samples_flagged_missingness"] = int(missingness["sample_qc_fail"].sum())

    if drop_flagged_samples:
        failed_ids = set(
            missingness.loc[missingness["sample_qc_fail"], cols.research_id]
        )
        df = df[~df[cols.research_id].isin(failed_ids)].copy()
        stats["samples_after_missingness_drop"] = int(df[cols.research_id].nunique())

    # 5.2 assay QC
    df, s_assay = apply_assay_qc(df, config)
    stats.update(s_assay)

    # 5.2 detection filter
    df, kept_assays, s_det = detection_filter(df, config)
    stats.update(s_det)
    # assay, detection rate
    det = detection_rate(df, config)

    # pivot → wide, then 5.4 missing handling. build_wide_matrix also asserts the
    # 1-sample/participant invariant on `df`.
    wide_raw = build_wide_matrix(df, config)
    wide = handle_missing(wide_raw, config)

    # Per-sample factor table for §6 batch diagnostics. Collapsed from the *QC'd*
    # long frame (which just passed the uniqueness assertion above), so it is one
    # row per sample with no duplicate sample contexts — unlike the pre-QC frame,
    # which still carries FAIL/control draws and can map a ResearchID to several
    # contexts. Travels with the QCResult keyed by the same ResearchID as `wide`,
    # so the heavy long frame need not be passed on to build_batch_metadata.
    sample_metadata = extract_sample_metadata(df, config)

    stats["final_samples"] = int(wide.shape[0])
    stats["final_proteins"] = int(wide.shape[1])

    return QCResult(
        wide=wide,
        wide_raw=wide_raw,
        sample_metadata=sample_metadata,
        sample_missingness=missingness,
        detection_rate=det,
        kept_assays=kept_assays,
        stats=stats,
    )


def qc_summary(result: QCResult) -> pd.DataFrame:
    """Return the counts-at-each-filter table (alias of ``result.summary_table``)."""
    return result.summary_table()

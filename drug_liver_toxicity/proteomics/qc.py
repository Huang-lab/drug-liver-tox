"""Quality control for the Olink NPX matrix (``PROTEOMICS_ANALYSIS_PLAN.md`` §5).

QC is layered and confirmatory: the vendor already did sample/assay QC and
cross-batch normalization, so we start from ``reps_removed`` and apply filters
rather than re-normalizing (§5). Functions operate on the long-format matrix
(one row per sample × assay, as loaded) and return ``(filtered_df, stats)`` so
counts can be logged at every step for the §5.5 acceptance gate.

Order (§5): sample QC (§5.1) → per-sample missingness flag (§5.1) → assay QC
(§5.2) → detection filter (§5.2) → below-LOD fill (§5.4) → pivot to wide →
sporadic missing-value handling (§5.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
    long_df: pd.DataFrame, config: ProteomicsConfig | None = None
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep ``SampleQC == PASS`` plasma samples; drop FAIL and controls (§5.1)."""
    config = config or ProteomicsConfig()
    cols = config.columns
    df = long_df
    stats: dict[str, int] = {"samples_in": int(df[cols.research_id].nunique())}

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
    long_df: pd.DataFrame, config: ProteomicsConfig | None = None
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep ``AssayQC == PASS`` rows; optionally also keep WARN (§5.2, §7.3)."""
    config = config or ProteomicsConfig()
    cols = config.columns
    df = long_df
    stats: dict[str, int] = {"assays_in": int(df[cols.assay].nunique())}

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
    config: ProteomicsConfig | None = None,
    *,
    n_assays: int | None = None,
) -> pd.Series:
    """Fraction of assays below LOD / NaN per sample (§5.1).

    Denominator is the number of distinct assays in ``long_df`` (or ``n_assays``
    if given). Returns a Series indexed by ResearchID in ``[0, 1]``; higher means
    a worse sample.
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
    config: ProteomicsConfig | None = None,
    *,
    threshold: float | None = None,
    n_assays: int | None = None,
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
    config: ProteomicsConfig | None = None,
    *,
    n_samples: int | None = None,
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
    config: ProteomicsConfig | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Drop assays detected in fewer than ``detection_rate_min`` of samples (§5.2).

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
        "assays_after_detection_filter": len(kept_assays),
    }
    return filtered, kept_assays, stats


def apply_below_lod(
    long_df: pd.DataFrame,
    config: ProteomicsConfig | None = None,
) -> pd.DataFrame:
    """Fill missing NPX values on rows flagged below LOD before sporadic imputation (§5.4).

    NPX is a relative log2-scaled unit (§3), so dividing the linear concentration
    by 2 subtracts ``1.0`` in NPX space (``min_detected - 1.0``), and dividing LOD
    by ``sqrt(2)`` subtracts ``0.5`` in NPX space (``lod - 0.5``). Present vendor
    NPX values on below-LOD rows are preserved per §5.4.
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    method = config.below_lod_method
    if method not in {"half_min", "lod_sqrt2", "keep"}:
        raise ValueError(f"Unknown below_lod_method: {method!r}")

    df = long_df.copy()
    if method == "lod_sqrt2" and (not cols.lod_col or cols.lod_col not in df.columns):
        raise ValueError(
            "below_lod_method='lod_sqrt2' requires ProteomicsColumns.lod_col to be present in long_df."
        )

    if (
        not cols.below_lod_col
        or cols.below_lod_col not in df.columns
        or method == "keep"
    ):
        return df

    below_mask = df[cols.below_lod_col].astype("boolean").fillna(False)
    fill_mask = below_mask & df[cols.npx].isna()
    if not bool(fill_mask.any()):
        return df

    if method == "half_min":
        detected_mask = ~below_mask & df[cols.npx].notna()
        min_detected = df.loc[detected_mask].groupby(cols.assay)[cols.npx].min()
        fill_values = df.loc[fill_mask, cols.assay].map(min_detected - 1.0)
        df.loc[fill_mask, cols.npx] = fill_values.to_numpy(dtype=float)
    elif method == "lod_sqrt2":
        df.loc[fill_mask, cols.npx] = (
            df.loc[fill_mask, cols.lod_col].astype(float) - 0.5
        )
    return df


def handle_missing(
    wide_df: pd.DataFrame,
    config: ProteomicsConfig | None = None,
) -> pd.DataFrame:
    """Impute remaining sporadic NaNs in the wide matrix (§5.4).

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
        if wide_df.empty:
            return wide_df.copy()
        valid_cols = [c for c in wide_df.columns if wide_df[c].notna().any()]
        out = wide_df.copy()
        if valid_cols:
            from sklearn.impute import KNNImputer

            n_neighbors = max(1, min(config.knn_neighbors, len(wide_df)))
            imputer = KNNImputer(n_neighbors=n_neighbors)
            out[valid_cols] = imputer.fit_transform(wide_df[valid_cols])
        return out
    raise ValueError(f"Unknown nan_impute_method: {method!r}")


@dataclass
class QCResult:
    """Outputs of the §5 QC sequence, including the §5.5 acceptance-gate inputs."""

    wide: pd.DataFrame  # QC'd, imputed participants × proteins matrix
    wide_raw: pd.DataFrame  # same, before sporadic missing-value imputation
    sample_missingness: pd.DataFrame  # per-sample missingness + sample_qc_fail
    detection_rate: pd.Series  # per-assay detection rate (post sample/assay QC)
    kept_assays: list[str]
    stats: dict[str, int] = field(default_factory=dict)
    sample_metadata: pd.DataFrame = field(default_factory=pd.DataFrame)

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
    config: ProteomicsConfig | None = None,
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

    stats: dict[str, int] = {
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

    # Capture per-sample batch/plate metadata over retained samples before assay filtering
    sample_meta = extract_sample_metadata(df, config)

    # 5.2 assay QC
    df, s_assay = apply_assay_qc(df, config)
    stats.update(s_assay)

    # 5.2 detection filter
    df, kept_assays, s_det = detection_filter(df, config)
    stats.update(s_det)
    det = detection_rate(df, config)

    # 5.4 below-LOD fill before pivot + sporadic missing handling
    df = apply_below_lod(df, config)
    wide_raw = build_wide_matrix(df, config)
    # Ensure samples retained after sample QC whose kept assays were dropped remain present
    kept_sample_ids = pd.Index(
        sorted(sample_meta[cols.research_id].dropna().unique()),
        name=cols.research_id,
    )
    wide_raw = wide_raw.reindex(index=kept_sample_ids, columns=wide_raw.columns)
    wide = handle_missing(wide_raw, config)

    stats["final_samples"] = int(wide.shape[0])
    stats["final_proteins"] = int(wide.shape[1])

    return QCResult(
        wide=wide,
        wide_raw=wide_raw,
        sample_missingness=missingness,
        detection_rate=det,
        kept_assays=kept_assays,
        stats=stats,
        sample_metadata=sample_meta,
    )


def qc_summary(result: QCResult) -> pd.DataFrame:
    """Return the counts-at-each-filter table (alias of ``result.summary_table``)."""
    return result.summary_table()

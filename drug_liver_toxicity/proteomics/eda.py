"""Exploratory analysis & PCA for the QC'd NPX matrix (§6 of the plan doc).

Operates on the QC'd **wide matrix** (rows = ``ResearchID``, cols = ``Assay``,
values = NPX) produced by :mod:`drug_liver_toxicity.proteomics.qc` — after
missing-value handling, so the matrix is dense.

The plotting itself lives in the notebook; this module supplies the computable
backbone behind each §6 step so the diagnostics are reproducible and testable:

- ``standardize`` — z-score per protein (§6.1).
- ``run_pca`` — PCA + scree/cumulative-variance table (§6.2).
- ``pca_batch_diagnostics`` — quantify how strongly each PC tracks a technical or
  biological factor (§6.3/§6.4): the number behind the colored PC scatter.
- ``detect_outliers`` — flag samples on leading PCs by per-PC SD or Mahalanobis
  distance (§6.5).
- ``pc_outcome_association`` — logistic ``liver_toxicity ~ PC1..PCk + covariates``
  to test whether global proteomic variation tracks the outcome at all (§6.6).

This is EDA: standardization and imputation are fit on the whole matrix, which is
acceptable for §6 but **not** for the Q2 predictive metric (§7.2), where any such
fit must happen inside CV folds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import ProteomicsConfig


def build_batch_metadata(
    sample_metadata: pd.DataFrame,
    manifest_df: Optional[pd.DataFrame] = None,
    config: Optional[ProteomicsConfig] = None,
) -> pd.DataFrame:
    """Assemble the per-sample factor frame for §6.3/§6.4 diagnostics.

    ``sample_metadata`` is the one-row-per-sample table produced by QC —
    ``QCResult.sample_metadata`` (ResearchID + ``PlateID`` / ``WellID`` /
    ``SampleType`` / ``SampleQC`` and the collapsed ``DataAnalysisRefID``, all from
    ``reps_removed``). It is used as-is (ResearchID set as the index); when
    ``manifest_df`` is given, the manifest's ``kit_type`` / ``software_version``
    batch-like axes are left-joined on ResearchID (§5.3). The result is indexed by
    ResearchID and ready to pass straight to :func:`pca_batch_diagnostics` as
    ``metadata``.
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    meta = sample_metadata
    if meta.index.name != cols.research_id:
        meta = meta.set_index(cols.research_id)

    if manifest_df is not None:
        mcols = config.manifest_columns
        wanted = [mcols.kit_type, mcols.software_version]
        present = [c for c in wanted if c in manifest_df.columns]
        if mcols.research_id in manifest_df.columns and present:
            man = (
                manifest_df[[mcols.research_id, *present]]
                .drop_duplicates(subset=[mcols.research_id])
                .set_index(mcols.research_id)
            )
            meta = meta.join(man, how="left")
    meta.index.name = cols.research_id
    return meta


def standardize(
    wide_df: pd.DataFrame, *, ddof: int = 0
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Z-score each protein (column) to mean 0, unit variance (§6.1).

    NPX assays differ in scale/variance, so unstandardized PCA is dominated by a
    few high-variance proteins; standardizing per assay fixes that. Zero-variance
    columns (std == 0) are centered and left at 0 rather than producing NaN/inf.

    Returns ``(z_df, means, stds)``; the means/stds are kept so the same transform
    can be reapplied (e.g. to held-out samples) instead of refit.
    """
    means = wide_df.mean(axis=0)
    stds = wide_df.std(axis=0, ddof=ddof)
    safe_stds = stds.replace(0.0, 1.0)
    z = (wide_df - means) / safe_stds
    return z, means, stds


@dataclass
class PCAResult:
    """Outputs of :func:`run_pca` (§6.2)."""

    scores: pd.DataFrame  # samples × PCs (index = ResearchID)
    explained_variance_ratio: pd.Series  # per-PC fraction of variance
    loadings: pd.DataFrame  # proteins × PCs (components, transposed)
    model: object  # fitted sklearn PCA
    standardized: bool
    feature_means: pd.Series
    feature_stds: pd.Series

    @property
    def n_components(self) -> int:
        return self.scores.shape[1]

    @property
    def cumulative_variance(self) -> pd.Series:
        cum = self.explained_variance_ratio.cumsum()
        cum.name = "cumulative_variance"
        return cum

    def scree_table(self) -> pd.DataFrame:
        """Tidy scree / cumulative-variance table for the §6.2 plot."""
        return pd.DataFrame(
            {
                "pc": list(self.explained_variance_ratio.index),
                "explained_variance_ratio": self.explained_variance_ratio.to_numpy(),
                "cumulative_variance": self.cumulative_variance.to_numpy(),
            }
        )


def run_pca(
    wide_df: pd.DataFrame,
    *,
    n_components: int = 20,
    standardize_first: bool = True,
    random_state: int = 0,
) -> PCAResult:
    """Fit PCA on the wide matrix and return a :class:`PCAResult` (§6.2).

    By default proteins are z-scored first (§6.1). ``n_components`` is clamped to
    ``min(n_components, n_samples, n_features)``. The matrix must be dense — run
    :func:`~drug_liver_toxicity.proteomics.qc.handle_missing` first.
    """
    from sklearn.decomposition import PCA

    if wide_df.isna().any().any():
        raise ValueError(
            "run_pca requires a dense matrix; NaNs remain. Impute first via "
            "qc.handle_missing (§5.4)."
        )

    if standardize_first:
        X, means, stds = standardize(wide_df)
    else:
        X = wide_df
        means = wide_df.mean(axis=0)
        stds = wide_df.std(axis=0, ddof=0)

    max_k = min(wide_df.shape[0], wide_df.shape[1])
    k = max(1, min(n_components, max_k))

    model = PCA(n_components=k, random_state=random_state)
    scores_arr = model.fit_transform(X.to_numpy())

    pc_names = [f"PC{i + 1}" for i in range(k)]
    scores = pd.DataFrame(scores_arr, index=wide_df.index, columns=pc_names)
    evr = pd.Series(model.explained_variance_ratio_, index=pc_names, name="evr")
    loadings = pd.DataFrame(
        model.components_.T, index=wide_df.columns, columns=pc_names
    )

    return PCAResult(
        scores=scores,
        explained_variance_ratio=evr,
        loadings=loadings,
        model=model,
        standardized=standardize_first,
        feature_means=means,
        feature_stds=stds,
    )


def _align_metadata(
    scores: pd.DataFrame, metadata: pd.DataFrame, id_col: Optional[str]
) -> pd.DataFrame:
    """Align a metadata frame to the PCA sample index."""
    meta = metadata
    if id_col is not None and id_col in meta.columns:
        meta = meta.set_index(id_col)
    return meta.reindex(scores.index)


def pca_batch_diagnostics(
    pca_result: PCAResult,
    metadata: pd.DataFrame,
    *,
    factors: Optional[Sequence[str]] = None,
    id_col: Optional[str] = None,
    n_pcs: int = 5,
) -> pd.DataFrame:
    """Quantify how strongly each leading PC tracks each metadata factor (§6.3/§6.4).

    This is the number behind the colored PC scatter: for every ``(PC, factor)``
    pair it fits ``PC ~ factor`` (treating object/categorical factors with ``C()``)
    and reports the model ``r2`` — for a categorical factor this is eta² (the
    fraction of that PC's variance explained by group membership), for a numeric
    factor it is the squared correlation — plus the F-test p-value.

    Pass the technical axes available without a join (``PlateID``, ``WellID``,
    ``DataAnalysisRefID``) and, joined from the manifest, ``kit_type`` /
    ``software_version``; and the biology/confounder axes (``age``,
    ``sex_at_birth``, ancestry, ``bmi``, ``liver_toxicity``). Strong PC↔technical
    association ⇒ residual batch effect to correct before Q1/Q2 (§7.4); strong
    PC↔age/sex ⇒ a confounder to adjust.

    ``metadata`` is indexed by ResearchID (or pass ``id_col`` to set it). Returns a
    tidy frame sorted by ``r2`` descending: ``[pc, factor, kind, r2, pval, n]``.
    """
    import statsmodels.formula.api as smf

    scores = pca_result.scores
    meta = _align_metadata(scores, metadata, id_col)

    if factors is None:
        factors = [c for c in meta.columns]
    k = min(n_pcs, scores.shape[1])
    pcs = list(scores.columns[:k])

    rows: List[Dict[str, object]] = []
    for factor in factors:
        if factor not in meta.columns:
            continue
        fseries = meta[factor]
        is_categorical = fseries.dtype == object or isinstance(
            fseries.dtype, pd.CategoricalDtype
        )
        for pc in pcs:
            pair = pd.DataFrame({"y": scores[pc], "x": fseries}).dropna()
            n = len(pair)
            r2 = np.nan
            pval = np.nan
            # Need variation in both the PC and the factor to fit.
            if n >= 3 and pair["x"].nunique() >= 2:
                formula = "y ~ C(x)" if is_categorical else "y ~ x"
                try:
                    fit = smf.ols(formula, data=pair).fit()
                    r2 = float(fit.rsquared)
                    pval = float(fit.f_pvalue)
                except (ValueError, np.linalg.LinAlgError):
                    pass
            rows.append(
                {
                    "pc": pc,
                    "factor": factor,
                    "kind": "categorical" if is_categorical else "numeric",
                    "r2": r2,
                    "pval": pval,
                    "n": int(n),
                }
            )

    out = pd.DataFrame(rows, columns=["pc", "factor", "kind", "r2", "pval", "n"])
    return out.sort_values("r2", ascending=False, na_position="last").reset_index(
        drop=True
    )


def detect_outliers(
    pca_result: PCAResult,
    *,
    n_pcs: int = 5,
    method: str = "sd",
    n_sd: float = 5.0,
    mahalanobis_alpha: Optional[float] = None,
    mahalanobis_threshold: Optional[float] = None,
) -> pd.DataFrame:
    """Flag samples that sit far out on the leading PCs (§6.5).

    Two methods over the first ``n_pcs`` score dimensions:

    - ``"sd"`` (default) — flag a sample if **any** leading-PC score exceeds
      ``n_sd`` standard deviations from that PC's mean (PC scores are already
      mean-centered). No extra dependency.
    - ``"mahalanobis"`` — flag by Mahalanobis distance. Because PCs are orthogonal,
      the squared distance is ``sum_j score_j² / var_j`` over the leading PCs, which
      is ~χ² with ``n_pcs`` df under normality. The cutoff comes from
      ``mahalanobis_threshold`` if given, else from ``mahalanobis_alpha`` (needs
      SciPy for the χ² quantile; defaults to 0.001 when neither is set).

    Returns a frame indexed by ResearchID with the diagnostics and an ``outlier``
    column for the chosen ``method``. Cross-check these against the QC-warn samples
    (merge on ResearchID) before deciding exclusion (§6.5) — this function does not
    drop anything.
    """
    scores = pca_result.scores
    k = min(n_pcs, scores.shape[1])
    lead = scores.iloc[:, :k]

    sd = lead.std(axis=0, ddof=0).replace(0.0, 1.0)
    z = lead / sd
    max_abs_z = z.abs().max(axis=1)
    outlier_sd = max_abs_z > n_sd

    var = lead.var(axis=0, ddof=0).replace(0.0, 1.0)
    mahal2 = (lead.pow(2) / var).sum(axis=1)

    if mahalanobis_threshold is not None:
        m_thr = float(mahalanobis_threshold)
    else:
        alpha = 0.001 if mahalanobis_alpha is None else float(mahalanobis_alpha)
        try:
            from scipy.stats import chi2

            m_thr = float(chi2.ppf(1.0 - alpha, df=k))
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "method='mahalanobis' needs SciPy for the χ² cutoff; install scipy "
                "or pass an explicit mahalanobis_threshold."
            ) from exc
    outlier_mahalanobis = mahal2 > m_thr

    if method == "sd":
        outlier = outlier_sd
    elif method == "mahalanobis":
        outlier = outlier_mahalanobis
    else:
        raise ValueError(f"unknown method {method!r}; use 'sd' or 'mahalanobis'.")

    out = pd.DataFrame(
        {
            "max_abs_pc_z": max_abs_z,
            "mahalanobis2": mahal2,
            "outlier_sd": outlier_sd,
            "outlier_mahalanobis": outlier_mahalanobis,
            "outlier": outlier,
        }
    )
    out.index.name = scores.index.name
    return out


def pc_outcome_association(
    pca_result: PCAResult,
    outcome: pd.Series,
    *,
    covariates: Optional[pd.DataFrame] = None,
    n_pcs: int = 5,
) -> dict:
    """Logistic ``liver_toxicity ~ PC1..PCk (+ covariates)`` (§6.6).

    A quick global test of whether leading proteomic variation tracks the outcome
    at all — not a per-protein inference (that is §7). ``outcome`` is a binary
    Series indexed by ResearchID; ``covariates`` an optional frame indexed by
    ResearchID (object columns are dummy-encoded, numeric NaNs median-filled,
    mirroring :mod:`drug_liver_toxicity.analysis`). Everything is aligned on the
    PCA sample index.

    Returns a dict: ``model`` (fitted statsmodels Logit or None on failure),
    ``coef_table`` (coef/OR/pval per term), ``n``, ``n_pcs``, ``n_events``,
    ``llr_pvalue``, ``prsquared``.
    """
    import statsmodels.api as sm

    scores = pca_result.scores
    k = min(n_pcs, scores.shape[1])
    X = scores.iloc[:, :k].copy()

    if covariates is not None:
        cov = covariates.reindex(X.index)
        cat_cols = [c for c in cov.columns if cov[c].dtype == object]
        cov = pd.get_dummies(cov, columns=cat_cols, drop_first=True)
        num_cols = list(cov.select_dtypes(include="number").columns)
        for col in num_cols:
            cov[col] = cov[col].fillna(cov[col].median())
        X = X.join(cov, how="left")

    y = outcome.reindex(X.index)
    frame = X.join(y.rename("liver_toxicity"), how="left").dropna(
        subset=["liver_toxicity"]
    )
    y = frame["liver_toxicity"].astype(float)
    X = frame.drop(columns=["liver_toxicity"])

    # Drop non-numeric / constant / all-NaN columns, then rows with residual NaN.
    # Bool is included so get_dummies() indicator columns survive the select.
    X = X.select_dtypes(include=["number", "bool"]).astype(float)
    X = X.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    X = X.loc[:, X.nunique(dropna=True) > 1]
    X = X.dropna(axis=0)
    y = y.reindex(X.index)

    base = {
        "model": None,
        "coef_table": pd.DataFrame(),
        "n": int(len(y)),
        "n_pcs": int(k),
        "n_events": int(y.sum()),
        "llr_pvalue": float("nan"),
        "prsquared": float("nan"),
    }
    if y.nunique() < 2 or X.shape[1] == 0:
        return base

    Xc = sm.add_constant(X, has_constant="add")
    try:
        model = sm.Logit(y, Xc).fit(disp=False)
    except (ValueError, np.linalg.LinAlgError) as err:  # pragma: no cover - rare
        print(f"PC-outcome logistic fit failed: {err}")
        return base

    coef_table = pd.DataFrame(
        {
            "coef": model.params,
            "odds_ratio": np.exp(model.params),
            "pval": model.pvalues,
        }
    )
    base.update(
        {
            "model": model,
            "coef_table": coef_table,
            "llr_pvalue": float(model.llr_pvalue),
            "prsquared": float(model.prsquared),
        }
    )
    return base

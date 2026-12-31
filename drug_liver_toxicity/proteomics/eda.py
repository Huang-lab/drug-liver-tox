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

import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import ProteomicsConfig

# Technical axes that are *nominal* even when the source file stores them as
# integers or numeric-looking strings. A plate number is a label, not a
# quantity: fitting ``PC ~ plate_number`` as a linear term asks whether the PC
# trends monotonically with the plate index, which is not the batch question and
# reports ~0 r2 for a strong non-monotone plate effect. These are cast to
# ``category`` in :func:`build_batch_metadata` so the dtype check below cannot
# misread them whatever the loader inferred.
_NOMINAL_FACTOR_FIELDS = ("plate_id", "well_id", "data_analysis_ref_id")
_NOMINAL_MANIFEST_FIELDS = ("kit_type", "software_version")


def _is_categorical_factor(series: pd.Series) -> bool:
    """Should this factor enter a formula as ``C(x)`` rather than as a number?

    pandas 3 gives string columns the ``str`` dtype, which is **not** ``object``,
    so the historical ``dtype == object`` test silently misclassified every
    string factor as numeric. This accepts the whole family: object, the pandas
    string dtypes, categorical, and boolean.
    """
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return True
    if pd.api.types.is_bool_dtype(dtype):
        return True
    if pd.api.types.is_numeric_dtype(dtype):
        return False
    # object, str, string[python], string[pyarrow], ... but not datetimes.
    return not pd.api.types.is_datetime64_any_dtype(dtype)


# A logistic coefficient this large is not an effect size, it is the optimizer
# running away from a separating hyperplane: exp(25) is an odds ratio of 7.2e10.
_SEPARATION_COEF = 25.0


def _separation_suspected(converged: bool, params: np.ndarray) -> bool:
    """Is this Logit fit quasi-separated, and so not quotable as an estimate?

    Either the optimizer gave up, or it "succeeded" onto a runaway coefficient.
    """
    if not converged:
        return True
    finite = np.asarray(params, dtype=float)
    if not np.isfinite(finite).any():
        return True
    return bool(np.nanmax(np.abs(finite)) > _SEPARATION_COEF)


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """BH step-up q-values, NaN-safe (NaN p-values stay NaN)."""
    q = np.full(pvals.shape, np.nan, dtype=float)
    finite = np.isfinite(pvals)
    if not finite.any():
        return q
    p = pvals[finite]
    order = np.argsort(p)
    ranked = p[order]
    m = ranked.size
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    q[finite] = out
    return q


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

    The technical axes (``PlateID`` / ``WellID`` / ``DataAnalysisRefID`` /
    ``kit_type`` / ``software_version``) are cast to ``category`` before they are
    returned. They are nominal labels, and a loader that reads a numeric plate
    barcode as ``int64`` would otherwise make :func:`pca_batch_diagnostics` fit a
    *linear trend in plate number* instead of a group effect.
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    meta = sample_metadata
    if meta.index.name != cols.research_id:
        meta = meta.set_index(cols.research_id)
    else:
        meta = meta.copy()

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

    nominal = [getattr(cols, f) for f in _NOMINAL_FACTOR_FIELDS]
    nominal += [getattr(config.manifest_columns, f) for f in _NOMINAL_MANIFEST_FIELDS]
    for col in nominal:
        if col in meta.columns and not isinstance(meta[col].dtype, pd.CategoricalDtype):
            meta[col] = meta[col].astype("category")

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
    categorical: Optional[Iterable[str]] = None,
    id_col: Optional[str] = None,
    n_pcs: int = 5,
) -> pd.DataFrame:
    """Quantify how strongly each leading PC tracks each metadata factor (§6.3/§6.4).

    This is the number behind the colored PC scatter: for every ``(PC, factor)``
    pair it fits ``PC ~ factor`` (categorical factors with ``C()``) and reports
    both the raw ``r2`` and the degrees-of-freedom-adjusted ``r2_adj``, with the
    F-test ``pval`` and a Benjamini-Hochberg ``qval`` over the whole grid.

    **Read ``r2_adj``, not ``r2``.** Raw eta² grows with the number of levels for
    free: on a cohort of a few hundred samples spread over ~100 plates, a plate
    column drawn at random still takes r2 ≈ 0.3-0.5 while its adjusted r2 sits at
    ~0. Ranking by raw r2 therefore puts the highest-cardinality technical axis on
    top of the table whether or not it has any effect, and the §7.4 decision to
    batch-correct hangs on exactly that row. The frame is sorted by ``r2_adj``.

    Factor kind is taken from the dtype (object / string / categorical / boolean
    ⇒ categorical); pass ``categorical`` to force names that arrive as integer
    codes. :func:`build_batch_metadata` already casts the known technical axes.

    Pass the technical axes available without a join (``PlateID``, ``WellID``,
    ``DataAnalysisRefID``) and, joined from the manifest, ``kit_type`` /
    ``software_version``; and the biology/confounder axes (``age``,
    ``sex_at_birth``, ancestry, ``bmi``, ``liver_toxicity``). Strong PC↔technical
    association ⇒ residual batch effect to correct before Q1/Q2 (§7.4); strong
    PC↔age/sex ⇒ a confounder to adjust.

    ``metadata`` is indexed by ResearchID (or pass ``id_col`` to set it). Returns a
    tidy frame sorted by ``r2_adj`` descending:
    ``[pc, factor, kind, n_levels, df_model, r2, r2_adj, pval, qval, n]``.
    """
    import statsmodels.formula.api as smf

    scores = pca_result.scores
    meta = _align_metadata(scores, metadata, id_col)
    forced = set(categorical or ())

    if factors is None:
        factors = [c for c in meta.columns]
    k = min(n_pcs, scores.shape[1])
    pcs = list(scores.columns[:k])

    columns = [
        "pc",
        "factor",
        "kind",
        "n_levels",
        "df_model",
        "r2",
        "r2_adj",
        "pval",
        "qval",
        "n",
    ]
    rows: List[Dict[str, object]] = []
    for factor in factors:
        if factor not in meta.columns:
            continue
        fseries = meta[factor]
        is_categorical = factor in forced or _is_categorical_factor(fseries)
        for pc in pcs:
            pair = pd.DataFrame({"y": scores[pc], "x": fseries}).dropna()
            n = len(pair)
            n_levels = int(pair["x"].nunique()) if n else 0
            r2 = r2_adj = pval = np.nan
            df_model = np.nan
            # Need variation in both the PC and the factor to fit.
            if n >= 3 and n_levels >= 2:
                formula = "y ~ C(x)" if is_categorical else "y ~ x"
                try:
                    fit = smf.ols(formula, data=pair).fit()
                    r2 = float(fit.rsquared)
                    r2_adj = float(fit.rsquared_adj)
                    pval = float(fit.f_pvalue)
                    df_model = float(fit.df_model)
                except (ValueError, np.linalg.LinAlgError):
                    pass
            rows.append(
                {
                    "pc": pc,
                    "factor": factor,
                    "kind": "categorical" if is_categorical else "numeric",
                    "n_levels": n_levels,
                    "df_model": df_model,
                    "r2": r2,
                    "r2_adj": r2_adj,
                    "pval": pval,
                    "qval": np.nan,
                    "n": int(n),
                }
            )

    out = pd.DataFrame(rows, columns=columns)
    if not out.empty:
        out["qval"] = _benjamini_hochberg(out["pval"].to_numpy(dtype=float))
    return out.sort_values("r2_adj", ascending=False, na_position="last").reset_index(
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
    if method not in ("sd", "mahalanobis"):
        raise ValueError(f"unknown method {method!r}; use 'sd' or 'mahalanobis'.")

    scores = pca_result.scores
    k = min(n_pcs, scores.shape[1])
    lead = scores.iloc[:, :k]

    sd = lead.std(axis=0, ddof=0).replace(0.0, 1.0)
    z = lead / sd
    max_abs_z = z.abs().max(axis=1)
    outlier_sd = max_abs_z > n_sd

    var = lead.var(axis=0, ddof=0).replace(0.0, 1.0)
    mahal2 = (lead.pow(2) / var).sum(axis=1)

    # Only the Mahalanobis arm needs the chi2 quantile. Computing it up front
    # made the documented "no extra dependency" sd arm fail without SciPy.
    outlier_mahalanobis = pd.Series(pd.NA, index=lead.index, dtype="boolean")
    if method == "mahalanobis":
        if mahalanobis_threshold is not None:
            m_thr = float(mahalanobis_threshold)
        else:
            alpha = 0.001 if mahalanobis_alpha is None else float(mahalanobis_alpha)
            try:
                from scipy.stats import chi2

                m_thr = float(chi2.ppf(1.0 - alpha, df=k))
            except ImportError as exc:  # pragma: no cover - depends on env
                raise ImportError(
                    "method='mahalanobis' needs SciPy for the χ² cutoff; install "
                    "scipy or pass an explicit mahalanobis_threshold."
                ) from exc
        outlier_mahalanobis = mahal2 > m_thr

    outlier = outlier_sd if method == "sd" else outlier_mahalanobis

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
    ``llr_pvalue``, ``prsquared``, ``converged``, ``separation_suspected``, and
    ``dropped_covariates`` (covariate columns that did not reach the model).

    Two guard rails, because this is a rare-outcome model and §6.6's printed
    line is quotable:

    - **Covariates are never dropped silently.** Any covariate column that does
      not reach the design matrix is listed in ``dropped_covariates`` and warned
      about.
    - **A non-converged fit is not reported as an estimate.** With a handful of
      events and k PCs, perfect separation is routine; statsmodels then returns
      huge coefficients, per-term p-values near 1, ``prsquared`` ≈ 1 and a tiny
      ``llr_pvalue``. When ``converged`` is False those two summary numbers are
      returned as NaN (the fitted ``model`` is still handed back for inspection)
      so an artifact cannot be read off as a result.
    """
    import statsmodels.api as sm

    scores = pca_result.scores
    k = min(n_pcs, scores.shape[1])
    X = scores.iloc[:, :k].copy()

    requested_covariates: List[str] = []
    if covariates is not None:
        requested_covariates = [str(c) for c in covariates.columns]
        cov = covariates.reindex(X.index)
        # pandas 3 string columns are dtype `str`, not `object`; the old
        # `dtype == object` test matched nothing, so every string covariate
        # went un-encoded and was then silently discarded by the numeric
        # select below. The model looked adjusted and was not.
        cat_cols = [c for c in cov.columns if _is_categorical_factor(cov[c])]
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

    kept = set(X.columns)
    dropped_covariates = [
        c
        for c in requested_covariates
        if c not in kept and not any(str(t).startswith(f"{c}_") for t in kept)
    ]
    if dropped_covariates:
        warnings.warn(
            "pc_outcome_association: these covariates did not reach the model, "
            f"so the fit is NOT adjusted for them: {dropped_covariates}.",
            stacklevel=2,
        )

    base: Dict[str, object] = {
        "model": None,
        "coef_table": pd.DataFrame(),
        "n": len(y),
        "n_pcs": int(k),
        "n_events": int(y.sum()),
        "llr_pvalue": float("nan"),
        "prsquared": float("nan"),
        "converged": False,
        "separation_suspected": False,
        "dropped_covariates": dropped_covariates,
    }
    if y.nunique() < 2 or X.shape[1] == 0:
        return base

    Xc = sm.add_constant(X, has_constant="add")
    try:
        model = sm.Logit(y, Xc).fit(disp=False)
    except (ValueError, np.linalg.LinAlgError) as err:  # pragma: no cover - rare
        print(f"PC-outcome logistic fit failed: {err}")
        return base

    converged = bool(getattr(model, "mle_retvals", {}).get("converged", False))
    params = np.asarray(model.params, dtype=float)
    separation = _separation_suspected(converged, params)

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
            "converged": converged,
            "separation_suspected": separation,
            "llr_pvalue": float(model.llr_pvalue) if converged else float("nan"),
            "prsquared": float(model.prsquared) if converged else float("nan"),
        }
    )
    if not converged:
        warnings.warn(
            "pc_outcome_association: the logistic fit did not converge "
            f"(n={len(y)}, events={int(y.sum())}, terms={X.shape[1]}); this is "
            "what perfect separation looks like in a rare-outcome model. "
            "llr_pvalue and prsquared are returned as NaN because they are not "
            "estimates. Use a penalized (Firth) fit or fewer PCs.",
            stacklevel=2,
        )
    return base

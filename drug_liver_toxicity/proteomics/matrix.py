"""Reshape long NPX to a wide matrix and link it to the drug cohort.

See ``PROTEOMICS_ANALYSIS_PLAN.md`` §3 (linkage), §4 (pipeline), §5.1.
"""

from __future__ import annotations

import warnings
from typing import Callable, Dict, Optional, Tuple

import pandas as pd

from .config import ProteomicsConfig

# Per-sample metadata carried in `reps_removed` alongside the NPX values. These
# fields are constant within a ResearchID (a sample sits in one physical well on
# one plate with one QC verdict), so they define the sample's identity and
# collapse to one row per sample. PlateID/WellID are the in-matrix batch strata
# (§5.3).
_SAMPLE_ID_FIELDS = (
    "sample_type",
    "sample_qc",
    "plate_id",
    "well_id",
)

# `DataAnalysisRefID` is the analysis-batch reference. On Explore HT/10K a single
# sample's assays are split across multiple analysis blocks, so it is NOT constant
# within a ResearchID (it varies along the protein axis). It is therefore finer
# than sample identity: it must be excluded from the uniqueness key and collapsed
# (not fanned out) when building a one-row-per-sample metadata table (§5.3/§6).
_BATCH_FIELDS = ("data_analysis_ref_id",)

# §6 EDA/PCA: batch-effect *discovery* colors the PCs by the technical axes PlateID,
# WellID, DataAnalysisRefID (all from reps_removed, surfaced here by
# extract_sample_metadata) plus kit_type and software_version (joined from the
# manifest). The manifest join lives in proteomics.eda.build_batch_metadata, which
# wraps this function; the resulting factor frame feeds eda.pca_batch_diagnostics.
# WellID/kit_type/software_version are diagnostic-only and do not enter the model
# (§7.4 keeps batch to a single low-df flag).


def assert_unique_participants(
    long_df: pd.DataFrame, config: Optional[ProteomicsConfig] = None
) -> None:
    """Fail loudly if a ResearchID appears under more than one sample context.

    ``reps_removed`` is already 1 sample/participant; this asserts that invariant
    after load (§5.1). Uniqueness is checked over the sample-identity fields only
    (plate/well/type/QC), not the long rows (which legitimately repeat ResearchID
    once per assay) and not ``DataAnalysisRefID`` (which is finer than the sample
    and so varies within a valid single-sample participant).
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    present = [
        getattr(cols, f) for f in _SAMPLE_ID_FIELDS if getattr(cols, f) in long_df
    ]
    key = [cols.research_id, *present]
    dupes = long_df[key].drop_duplicates()
    counts = dupes.groupby(cols.research_id).size()
    offenders = counts[counts > 1]
    if not offenders.empty:
        raise ValueError(
            f"{len(offenders)} ResearchID(s) map to multiple sample contexts "
            f"(expected 1/participant in reps_removed), e.g. "
            f"{list(offenders.index[:5])}."
        )


def extract_sample_metadata(
    long_df: pd.DataFrame, config: Optional[ProteomicsConfig] = None
) -> pd.DataFrame:
    """Return one row per sample with its metadata (ResearchID + plate/QC).

    Sample-identity fields (plate/well/type/QC) collapse cleanly to one row per
    ResearchID. ``DataAnalysisRefID`` is finer than the sample, so it is collapsed
    into a sorted, comma-joined set of the analysis-refs the sample spans rather
    than fanned out into multiple rows (§5.3/§6 batch diagnostics).
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    id_present = [
        getattr(cols, f) for f in _SAMPLE_ID_FIELDS if getattr(cols, f) in long_df
    ]
    meta = (
        long_df[[cols.research_id, *id_present]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    batch_present = [
        getattr(cols, f) for f in _BATCH_FIELDS if getattr(cols, f) in long_df
    ]
    for col in batch_present:
        collapsed = (
            long_df.groupby(cols.research_id)[col]
            .agg(lambda s: ",".join(map(str, sorted(s.dropna().unique()))))
            .rename(col)
        )
        meta = meta.merge(collapsed, on=cols.research_id, how="left")
    return meta


def collapse_duplicate_measurements(
    long_df: pd.DataFrame,
    config: Optional[ProteomicsConfig] = None,
    *,
    policy: str = "mean",
    ref_rank: Optional[Callable[[object], object]] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Reduce repeated ``(ResearchID, Assay)`` rows to one, by an explicit policy.

    ``reps_removed`` is *mostly* 1 row per (sample, assay) but not entirely: some
    assays are re-analyzed for the same physical sample (same ``PlateID``/``WellID``,
    differing only in ``DataAnalysisRefID`` and ``NPX``) — e.g. reprocessing
    versions. Those extra rows would otherwise be silently averaged by the pivot's
    ``aggfunc``; this makes the reduction a named, logged decision instead (§5.1).

    Policies:

    - ``"mean"`` — average the duplicate NPX values (same physical sample, so this
      treats them as technical re-measures). The surviving row's
      ``DataAnalysisRefID`` becomes the sorted, comma-joined set of the collapsed
      refs so the provenance is not lost.
    - ``"prefer_latest_ref"`` — keep the single row whose ``DataAnalysisRefID`` ranks
      highest (use when a later reprocessing *supersedes* an earlier one rather than
      being a comparable replicate). ``ref_rank`` maps a ref id to a sortable key;
      the default ranks by the raw ref id (lexical). Requires ``DataAnalysisRefID``.

    Returns the de-duplicated long frame (original column order preserved) and a
    small stats dict (rows/groups collapsed).

    Observed in the AoU v9 10k ``reps_removed`` extract (2026-12): exactly two
    assays — **GBP1** and **MAP2K1** — are affected, each measured in three
    analysis blocks (``DataAnalysisRefID`` D3/D4/D5, same version family) for
    ~1,083 participants apiece. These are cross-block *overlap* assays, not
    reprocessing waves, and the three blocks disagree non-trivially (median NPX
    spread ~0.68 ≈ 1.6x linear). Default ``"mean"`` is kept, but GBP1 is a
    plausible inflammation-panel member, so when the §7.5 targeted panel is frozen,
    revisit mean-vs-single-block for any affected assay that lands in the panel and
    run the alternative as a §7 sensitivity (the block choice shifts every affected
    participant's value systematically).
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    key = [cols.research_id, cols.assay]

    dup_mask = long_df.duplicated(key, keep=False)
    n_dup_rows = int(dup_mask.sum())
    stats: Dict[str, int] = {
        "rows_before": len(long_df),
        "duplicate_rows": n_dup_rows,
        "duplicate_groups": 0,
    }
    if n_dup_rows == 0:
        stats["rows_after"] = len(long_df)
        return long_df.copy(), stats

    dup = long_df[dup_mask]
    uniq = long_df[~dup_mask]
    stats["duplicate_groups"] = int(dup.groupby(key, sort=False).ngroups)

    if policy == "mean":
        collapsed = _collapse_by_mean(dup, cols, key)
    elif policy == "prefer_latest_ref":
        collapsed = _collapse_by_latest_ref(dup, cols, key, ref_rank)
    else:
        raise ValueError(
            f"unknown collapse policy {policy!r}; use 'mean' or 'prefer_latest_ref'."
        )

    out = pd.concat([uniq, collapsed[long_df.columns]], ignore_index=True)
    stats["rows_after"] = len(out)
    return out, stats


def _collapse_by_mean(dup: pd.DataFrame, cols, key: list) -> pd.DataFrame:
    rep = dup.groupby(key, as_index=False, sort=False).first()
    npx_mean = dup.groupby(key, sort=False)[cols.npx].mean().reset_index()
    rep = rep.drop(columns=[cols.npx]).merge(npx_mean, on=key)
    ref_col = cols.data_analysis_ref_id
    if ref_col in dup.columns:
        refs = (
            dup.groupby(key, sort=False)[ref_col]
            .agg(lambda s: ",".join(map(str, sorted(s.dropna().unique()))))
            .reset_index()
        )
        rep = rep.drop(columns=[ref_col]).merge(refs, on=key)
    return rep


def _collapse_by_latest_ref(
    dup: pd.DataFrame,
    cols,
    key: list,
    ref_rank: Optional[Callable[[object], object]],
) -> pd.DataFrame:
    ref_col = cols.data_analysis_ref_id
    if ref_col not in dup.columns:
        raise ValueError(
            "policy 'prefer_latest_ref' needs the DataAnalysisRefID column to rank "
            "duplicate measurements; it is absent from the frame."
        )
    rank = dup[ref_col].map(ref_rank) if ref_rank is not None else dup[ref_col]
    tmp = dup.assign(__rank=rank)
    kept = (
        tmp.sort_values([*key, "__rank"])
        .drop_duplicates(subset=key, keep="last")
        .drop(columns="__rank")
    )
    return kept


def build_wide_matrix(
    long_df: pd.DataFrame,
    config: Optional[ProteomicsConfig] = None,
    *,
    assert_unique: bool = True,
    collapse_policy: Optional[str] = "mean",
) -> pd.DataFrame:
    """Pivot long NPX to participants (rows) × proteins (cols).

    Index is ResearchID, columns are ``Assay``, values are NPX. Repeated
    ``(ResearchID, Assay)`` rows (re-analyses of the same physical sample; present
    even in ``reps_removed``) are reduced beforehand by
    :func:`collapse_duplicate_measurements` under ``collapse_policy`` (default
    ``"mean"``), and a warning reports how many were collapsed. Pass
    ``collapse_policy=None`` to skip the explicit step (the pivot still averages
    any residual duplicates via ``aggfunc="mean"``).
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    if assert_unique:
        assert_unique_participants(long_df, config)
    if collapse_policy is not None:
        long_df, cstats = collapse_duplicate_measurements(
            long_df, config, policy=collapse_policy
        )
        if cstats["duplicate_groups"]:
            warnings.warn(
                f"collapsed {cstats['duplicate_rows']} rows in "
                f"{cstats['duplicate_groups']} duplicate (ResearchID, Assay) groups "
                f"via policy {collapse_policy!r} before pivot.",
                stacklevel=2,
            )
    # pivot_table drops any sample (or assay) whose remaining values are all
    # NaN. A SampleQC == PASS participant whose only measured assay was removed
    # by the detection filter would therefore vanish from the matrix without
    # appearing in any stats line. Reindex over everything that reached here.
    all_ids = pd.Index(
        sorted(long_df[cols.research_id].dropna().unique()), name=cols.research_id
    )
    all_assays = pd.Index(sorted(long_df[cols.assay].dropna().unique()))
    wide = long_df.pivot_table(
        index=cols.research_id,
        columns=cols.assay,
        values=cols.npx,
        aggfunc="mean",
    )
    wide = wide.reindex(index=all_ids, columns=all_assays)
    wide.columns.name = None
    return wide


def link_to_cohort(
    cohort_df: pd.DataFrame,
    wide_df: pd.DataFrame,
    config: Optional[ProteomicsConfig] = None,
    *,
    person_id_col: str = "person_id",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Join the cohort to the protein matrix on ``person_id == ResearchID``.

    Returns the inner-joined analysis frame (cohort columns + one column per
    protein) and a linkage funnel (§3): exposed → has-proteomics, with
    case/control counts where a ``liver_toxicity`` column is present.
    """
    config = config or ProteomicsConfig()

    proteomics_ids = set(wide_df.index)
    linked_mask = cohort_df[person_id_col].isin(proteomics_ids)
    linked_cohort = cohort_df[linked_mask].copy()

    analysis = linked_cohort.merge(
        wide_df,
        left_on=person_id_col,
        right_index=True,
        how="inner",
    )

    funnel: Dict[str, int] = {
        "exposed": int(len(cohort_df)),
        "has_proteomics": int(len(linked_cohort)),
        "proteomics_samples_total": int(len(wide_df)),
        "n_proteins": int(wide_df.shape[1]),
    }
    if "liver_toxicity" in linked_cohort:
        tox = linked_cohort["liver_toxicity"]
        funnel["exposed_cases"] = int((cohort_df.get("liver_toxicity") == 1).sum())
        funnel["linked_cases"] = int((tox == 1).sum())
        funnel["linked_controls"] = int((tox == 0).sum())

    return analysis.reset_index(drop=True), funnel

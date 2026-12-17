"""Reshape long NPX to a wide matrix and link it to the drug cohort.

See ``PROTEOMICS_ANALYSIS_PLAN.md`` §3 (linkage), §4 (pipeline), §5.1.
"""

from __future__ import annotations

import pandas as pd

from .config import ProteomicsConfig

# Per-sample metadata carried in `reps_removed` alongside the NPX values. These
# are constant within a ResearchID, so they collapse to one row per sample. The
# plate-level fields are the in-matrix batch strata (§5.3).
_SAMPLE_META_FIELDS = (
    "sample_type",
    "sample_qc",
    "plate_id",
    "well_id",
    "data_analysis_ref_id",
)


def assert_unique_participants(
    long_df: pd.DataFrame, config: ProteomicsConfig | None = None
) -> None:
    """Fail loudly if a ResearchID appears under more than one sample context.

    ``reps_removed`` is already 1 sample/participant; this asserts that invariant
    after load (§5.1). Uniqueness is checked over the per-sample metadata, not
    the long rows (which legitimately repeat ResearchID once per assay).
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    present = [
        getattr(cols, f) for f in _SAMPLE_META_FIELDS if getattr(cols, f) in long_df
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
    long_df: pd.DataFrame, config: ProteomicsConfig | None = None
) -> pd.DataFrame:
    """Return one row per sample with its metadata (ResearchID + plate/QC)."""
    config = config or ProteomicsConfig()
    cols = config.columns
    present = [
        getattr(cols, f) for f in _SAMPLE_META_FIELDS if getattr(cols, f) in long_df
    ]
    meta = (
        long_df[[cols.research_id, *present]].drop_duplicates().reset_index(drop=True)
    )
    return meta


def build_wide_matrix(
    long_df: pd.DataFrame,
    config: ProteomicsConfig | None = None,
    *,
    assert_unique: bool = True,
) -> pd.DataFrame:
    """Pivot long NPX to participants (rows) × proteins (cols).

    Index is ResearchID, columns are ``Assay``, values are NPX. Duplicate
    (sample, assay) pairs are averaged (should not occur in ``reps_removed``).
    Reindexes over all unique ResearchID and Assay values in ``long_df`` so
    participants or assays whose remaining entries are all NaN are never
    silently dropped during pivoting.
    """
    config = config or ProteomicsConfig()
    cols = config.columns
    if assert_unique:
        assert_unique_participants(long_df, config)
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
    config: ProteomicsConfig | None = None,
    *,
    person_id_col: str = "person_id",
    sample_metadata: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Join the cohort to the protein matrix on ``person_id == ResearchID``.

    Returns the inner-joined analysis frame (cohort columns + optional sample
    batch metadata + one column per protein) and a linkage funnel (§3).
    """
    config = config or ProteomicsConfig()
    cols = config.columns

    if cohort_df[person_id_col].duplicated().any():
        raise ValueError(
            f"cohort_df contains duplicate {person_id_col!r} rows; deduplicate to 1 row/person before linking."
        )

    if len(cohort_df) > 0 and len(wide_df) > 0:
        cohort_is_num = pd.api.types.is_numeric_dtype(cohort_df[person_id_col])
        wide_is_num = pd.api.types.is_numeric_dtype(wide_df.index)
        if cohort_is_num != wide_is_num:
            raise TypeError(
                f"Incompatible identifier dtypes for linkage: cohort_df[{person_id_col!r}] "
                f"has dtype {cohort_df[person_id_col].dtype} while wide_df.index has dtype {wide_df.index.dtype}."
            )

    proteomics_ids = set(wide_df.index)
    linked_mask = cohort_df[person_id_col].isin(proteomics_ids)
    linked_cohort = cohort_df[linked_mask].copy()

    if sample_metadata is not None and not sample_metadata.empty:
        meta_cols = [
            c
            for c in sample_metadata.columns
            if c == cols.research_id or c not in linked_cohort.columns
        ]
        meta_dedup = sample_metadata[meta_cols].drop_duplicates(
            subset=[cols.research_id]
        )
        linked_cohort = linked_cohort.merge(
            meta_dedup,
            left_on=person_id_col,
            right_on=cols.research_id,
            how="left",
        )
        if cols.research_id != person_id_col and cols.research_id in linked_cohort:
            linked_cohort = linked_cohort.drop(columns=[cols.research_id])

    analysis = linked_cohort.merge(
        wide_df,
        left_on=person_id_col,
        right_index=True,
        how="inner",
    )

    funnel: dict[str, int] = {
        "exposed": len(cohort_df),
        "has_proteomics": len(linked_cohort),
        "proteomics_samples_total": len(wide_df),
        "n_proteins": int(wide_df.shape[1]),
    }
    if "liver_toxicity" in linked_cohort:
        tox = linked_cohort["liver_toxicity"]
        funnel["exposed_cases"] = int((cohort_df.get("liver_toxicity") == 1).sum())
        funnel["linked_cases"] = int((tox == 1).sum())
        funnel["linked_controls"] = int((tox == 0).sum())

    return analysis.reset_index(drop=True), funnel

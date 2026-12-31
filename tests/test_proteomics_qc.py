import os
import sys

import numpy as np
import pandas as pd

# Ensure repo root is on sys.path for imports when running pytest from tests/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from drug_liver_toxicity.proteomics import config as pconfig  # noqa: E402
from drug_liver_toxicity.proteomics import io as pio  # noqa: E402
from drug_liver_toxicity.proteomics import matrix as pmatrix  # noqa: E402
from drug_liver_toxicity.proteomics import qc as pqc  # noqa: E402

NA = np.nan


def _long_df():
    """Synthetic long NPX frame: 4 analyzable samples + 1 control + 1 fail.

    NPX layout for R1–R4 over assays A1–A4 (A4 is AssayQC=WARN):
        R1: A1,A2,A3,A4 all present      -> 0/4 missing
        R2: A1,A2 present; A3,A4 NaN     -> 2/4 = 0.50
        R3: A1,A2 present; A3,A4 NaN     -> 2/4 = 0.50
        R4: A1 present; A2,A3,A4 NaN     -> 3/4 = 0.75
    """
    npx = {
        "R1": {"A1": 1.0, "A2": 2.0, "A3": 3.0, "A4": 4.0},
        "R2": {"A1": 1.0, "A2": 2.0, "A3": NA, "A4": NA},
        "R3": {"A1": 1.0, "A2": 2.0, "A3": NA, "A4": NA},
        "R4": {"A1": 1.0, "A2": NA, "A3": NA, "A4": NA},
        "R5": {"A1": 9.0, "A2": 9.0, "A3": 9.0, "A4": 9.0},  # control
        "R6": {"A1": 5.0, "A2": 5.0, "A3": 5.0, "A4": 5.0},  # SampleQC FAIL
    }
    sample_qc = {r: "PASS" for r in npx}
    sample_qc["R6"] = "FAIL"
    sample_type = {r: "SAMPLE" for r in npx}
    sample_type["R5"] = "CONTROL"
    assay_qc = {"A1": "PASS", "A2": "PASS", "A3": "PASS", "A4": "WARN"}

    rows = []
    for rid, assays in npx.items():
        for assay, value in assays.items():
            rows.append(
                {
                    "ResearchID": rid,
                    "Assay": assay,
                    "NPX": value,
                    "SampleType": sample_type[rid],
                    "SampleQC": sample_qc[rid],
                    "AssayQC": assay_qc[assay],
                    "PlateID": "P1",
                    "WellID": f"W_{rid}",
                    "DataAnalysisRefID": "D1",
                }
            )
    return pd.DataFrame(rows)


def test_apply_sample_qc_drops_fail_and_controls():
    df, stats = pqc.apply_sample_qc(_long_df())
    kept = set(df["ResearchID"].unique())
    assert kept == {"R1", "R2", "R3", "R4"}
    assert stats["samples_in"] == 6
    assert stats["samples_after_sample_qc"] == 5  # R6 (FAIL) dropped
    assert stats["samples_after_sample_type"] == 4  # R5 (control) dropped


def test_apply_assay_qc_drops_warn_by_default():
    df, stats = pqc.apply_assay_qc(_long_df())
    assert "A4" not in set(df["Assay"].unique())
    assert stats["assays_in"] == 4
    assert stats["assays_after_assay_qc"] == 3


def test_apply_assay_qc_warn_toggle_keeps_warn():
    cfg = pconfig.ProteomicsConfig(include_assay_qc_warn=True)
    df, _ = pqc.apply_assay_qc(_long_df(), cfg)
    assert "A4" in set(df["Assay"].unique())


def test_sample_missingness_values():
    df, _ = pqc.apply_sample_qc(_long_df())
    miss = pqc.compute_sample_missingness(df)
    assert miss["R1"] == 0.0
    assert miss["R2"] == 0.5
    assert miss["R3"] == 0.5
    assert miss["R4"] == 0.75


def test_flag_missing_samples_threshold():
    df, _ = pqc.apply_sample_qc(_long_df())
    flagged = pqc.flag_missing_samples(df, threshold=0.5)
    failed = set(flagged.loc[flagged["sample_qc_fail"], "ResearchID"])
    assert failed == {"R4"}  # 0.75 > 0.5; the 0.50 samples are not > 0.5


def test_detection_rate_and_filter():
    df, _ = pqc.apply_sample_qc(_long_df())
    df, _ = pqc.apply_assay_qc(df)  # drops A4
    rate = pqc.detection_rate(df)
    assert rate["A1"] == 1.0
    assert rate["A2"] == 0.75
    assert rate["A3"] == 0.25
    filtered, kept, stats = pqc.detection_filter(df)
    assert set(kept) == {"A1", "A2"}  # A3 at 0.25 < 0.50 dropped
    assert stats["assays_after_detection_filter"] == 2


def test_build_wide_matrix_shape_and_values():
    df, _ = pqc.apply_sample_qc(_long_df())
    wide = pmatrix.build_wide_matrix(df)
    assert wide.shape == (4, 4)
    assert wide.loc["R1", "A3"] == 3.0
    assert np.isnan(wide.loc["R4", "A2"])


def test_assert_unique_participants_raises_on_split_plate():
    df = _long_df()
    # Give R1 a second PlateID -> violates 1 sample/participant.
    extra = df[df["ResearchID"] == "R1"].copy()
    extra["PlateID"] = "P2"
    bad = pd.concat([df, extra], ignore_index=True)
    try:
        pmatrix.assert_unique_participants(bad)
    except ValueError as err:
        assert "multiple sample contexts" in str(err)
    else:
        raise AssertionError("expected ValueError for split-plate ResearchID")


def test_assert_unique_participants_allows_multiple_analysis_refs():
    # DataAnalysisRefID is finer than the sample (assays split across analysis
    # blocks), so a single sample legitimately spans >1 ref -> must NOT raise.
    df = _long_df()
    df.loc[df["ResearchID"] == "R1", "DataAnalysisRefID"] = ["D1", "D2", "D1", "D2"]
    pmatrix.assert_unique_participants(df)  # should not raise


def test_extract_sample_metadata_collapses_analysis_refs():
    df = _long_df()
    df.loc[df["ResearchID"] == "R1", "DataAnalysisRefID"] = ["D2", "D1", "D2", "D1"]
    meta = pmatrix.extract_sample_metadata(df)
    assert (meta["ResearchID"] == "R1").sum() == 1  # one row per sample
    r1 = meta.loc[meta["ResearchID"] == "R1", "DataAnalysisRefID"].iloc[0]
    assert r1 == "D1,D2"  # sorted, comma-joined unique refs


def _triplicated_df():
    """_long_df with (R1, A1) re-analyzed 3x: same plate/well, different ref/NPX."""
    base = _long_df()
    extra = base[(base["ResearchID"] == "R1") & (base["Assay"] == "A1")]
    r2 = extra.copy()
    r2["DataAnalysisRefID"] = "D2"
    r2["NPX"] = 3.0
    r3 = extra.copy()
    r3["DataAnalysisRefID"] = "D3"
    r3["NPX"] = 5.0
    return pd.concat([base, r2, r3], ignore_index=True)


def test_collapse_duplicate_measurements_noop_when_unique():
    df = _long_df()
    out, stats = pmatrix.collapse_duplicate_measurements(df)
    assert stats["duplicate_groups"] == 0
    assert stats["duplicate_rows"] == 0
    assert len(out) == len(df)


def test_collapse_duplicate_measurements_mean():
    df = _triplicated_df()
    out, stats = pmatrix.collapse_duplicate_measurements(df, policy="mean")
    assert stats["duplicate_groups"] == 1
    assert stats["duplicate_rows"] == 3
    assert len(out) == len(df) - 2  # 3 rows -> 1
    row = out[(out["ResearchID"] == "R1") & (out["Assay"] == "A1")]
    assert len(row) == 1
    assert row["NPX"].iloc[0] == 3.0  # mean of 1, 3, 5
    assert row["DataAnalysisRefID"].iloc[0] == "D1,D2,D3"  # provenance preserved


def test_collapse_duplicate_measurements_prefer_latest_ref():
    df = _triplicated_df()
    out, stats = pmatrix.collapse_duplicate_measurements(df, policy="prefer_latest_ref")
    assert stats["duplicate_groups"] == 1
    row = out[(out["ResearchID"] == "R1") & (out["Assay"] == "A1")]
    assert len(row) == 1
    assert row["NPX"].iloc[0] == 5.0  # kept the highest-ranked ref D3
    assert row["DataAnalysisRefID"].iloc[0] == "D3"


def test_collapse_prefer_latest_ref_requires_ref_column():
    df = _triplicated_df().drop(columns="DataAnalysisRefID")
    try:
        pmatrix.collapse_duplicate_measurements(df, policy="prefer_latest_ref")
    except ValueError as err:
        assert "DataAnalysisRefID" in str(err)
    else:
        raise AssertionError("expected ValueError without DataAnalysisRefID")


def test_collapse_unknown_policy_raises():
    try:
        pmatrix.collapse_duplicate_measurements(_triplicated_df(), policy="nope")
    except ValueError as err:
        assert "unknown collapse policy" in str(err)
    else:
        raise AssertionError("expected ValueError for unknown policy")


def test_build_wide_matrix_collapses_and_warns():
    import warnings

    df = _triplicated_df()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wide = pmatrix.build_wide_matrix(df)
    assert wide.loc["R1", "A1"] == 3.0  # mean of 1, 3, 5
    assert any("duplicate (ResearchID, Assay)" in str(w.message) for w in caught)


def test_handle_missing_median_fill():
    df, _ = pqc.apply_sample_qc(_long_df())
    df, _ = pqc.apply_assay_qc(df)
    df, _, _ = pqc.detection_filter(df)
    wide = pmatrix.build_wide_matrix(df)
    filled = pqc.handle_missing(wide)
    assert not filled.isna().any().any()
    # A2 missing only for R4; median of [2,2,2] = 2.
    assert filled.loc["R4", "A2"] == 2.0


def test_link_to_cohort_funnel():
    df, _ = pqc.apply_sample_qc(_long_df())
    wide = pmatrix.build_wide_matrix(df)
    cohort = pd.DataFrame(
        {
            "person_id": ["R1", "R2", "R7"],
            "liver_toxicity": [1, 0, 1],
        }
    )
    analysis, funnel = pmatrix.link_to_cohort(cohort, wide)
    assert set(analysis["person_id"]) == {"R1", "R2"}
    assert funnel["exposed"] == 3
    assert funnel["has_proteomics"] == 2
    assert funnel["linked_cases"] == 1
    assert funnel["linked_controls"] == 1
    # protein columns were merged in
    assert "A1" in analysis.columns


def test_run_qc_end_to_end():
    result = pqc.run_qc(_long_df())
    assert result.stats["samples_initial"] == 6
    assert result.stats["assays_initial"] == 4
    assert result.stats["samples_flagged_missingness"] == 3  # R2,R3,R4 > 0.20
    assert result.stats["final_samples"] == 4
    assert result.stats["final_proteins"] == 2  # A4 (WARN) + A3 (low detection) gone
    assert not result.wide.isna().any().any()
    assert result.n_flagged_samples == 3
    summary = pqc.qc_summary(result)
    assert set(summary["step"]) >= {"samples_initial", "final_proteins"}


def test_run_qc_drop_flagged_samples():
    result = pqc.run_qc(_long_df(), drop_flagged_samples=True)
    # R2,R3,R4 flagged at the 0.20 default and dropped, leaving R1.
    assert result.stats["samples_after_missingness_drop"] == 1
    assert result.stats["final_samples"] == 1


def test_load_npx_normalized_from_path(tmp_path):
    long_df = _long_df()
    f = tmp_path / "reps.tsv"
    long_df.to_csv(f, sep="\t", index=False)
    loaded = pio.load_npx_normalized(
        path=str(f), usecols=["ResearchID", "Assay", "NPX"]
    )
    assert list(loaded.columns) == ["ResearchID", "Assay", "NPX"]
    assert len(loaded) == len(long_df)


# --------------------------------------------------------------------------
# §5 counts must describe samples, not rows.
# --------------------------------------------------------------------------


def _row(rid, assay, npx, ref="D3", below=None):
    row = {
        "ResearchID": rid,
        "Assay": assay,
        "NPX": npx,
        "SampleQC": "PASS",
        "AssayQC": "PASS",
        "SampleType": "SAMPLE",
        "PlateID": "P1",
        "WellID": "A1",
        "DataAnalysisRefID": ref,
    }
    if below is not None:
        row["BelowLOD"] = below
    return row


def _cross_block_df():
    """4 samples. GBP1 is measured for ONE of them, in three analysis blocks.

    True detection rate for GBP1 is 1/4 = 0.25, below the 0.50 default. Counted
    over rows instead of samples it reads 3/4 = 0.75 and survives §5.2.
    """
    rows = []
    for rid in ("R1", "R2", "R3", "R4"):
        rows.append(_row(rid, "A1", 5.0))
        rows.append(_row(rid, "A2", 6.0))
    for ref, npx in (("D3", 3.0), ("D4", 3.6), ("D5", 4.2)):
        rows.append(_row("R1", "GBP1", npx, ref=ref))
    return pd.DataFrame(rows)


def test_detection_rate_counts_samples_not_rows():
    df = _cross_block_df()
    collapsed, _ = pmatrix.collapse_duplicate_measurements(df)
    assert pqc.detection_rate(collapsed)["GBP1"] == 0.25


def test_cross_block_assay_does_not_survive_the_detection_filter():
    """The §5.2 decision must be made on the collapsed frame."""
    df = _cross_block_df()
    # Counted over rows, GBP1 reads 0.75 and clears the 0.50 cutoff.
    assert pqc.detection_rate(df)["GBP1"] == 0.75
    result = pqc.run_qc(df)
    assert "GBP1" not in result.kept_assays
    assert "GBP1" not in result.wide.columns
    assert "GBP1" not in result.detection_rate.index
    assert result.stats["assays_before_detection_filter"] == 3
    assert result.stats["final_proteins"] == 2
    assert result.stats["duplicate_groups_collapsed"] == 1
    assert result.stats["duplicate_rows_collapsed"] == 3


def test_qc_result_detection_rate_describes_the_matrix_it_ships():
    result = pqc.run_qc(_cross_block_df())
    kept = {
        a
        for a, r in result.detection_rate.items()
        if r >= pconfig.ProteomicsConfig().detection_rate_min
    }
    assert kept == set(result.wide.columns)


def test_detection_rate_above_one_is_not_silently_clipped():
    import warnings

    rows = [_row("R1", "X", 1.0, ref=f"D{i}") for i in range(6)]
    rows += [_row(r, "Y", 1.0) for r in ("R1", "R2", "R3", "R4")]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pqc.detection_rate(pd.DataFrame(rows))
    assert any("exceeded 1.0" in str(w.message) for w in caught), [
        str(w.message) for w in caught
    ]


# --------------------------------------------------------------------------
# A QC run that keeps nothing must say so.
# --------------------------------------------------------------------------


def test_run_qc_warns_when_it_keeps_no_samples():
    import warnings

    rows = []
    for rid in ("R1", "R2"):
        r = _row(rid, "A1", 5.0)
        r["SampleType"] = "PLASMA"  # not the configured "SAMPLE"
        rows.append(r)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = pqc.run_qc(pd.DataFrame(rows))
    assert result.stats["final_samples"] == 0
    msgs = [str(w.message) for w in caught]
    assert any("kept 0 of 2 samples" in m and "keep_sample_types" in m for m in msgs), (
        msgs
    )


# --------------------------------------------------------------------------
# §5.4 below-LOD handling.
# --------------------------------------------------------------------------


def _lod_config(method="half_min"):
    cols = pconfig.ProteomicsColumns(below_lod_col="BelowLOD", lod_col="LOD")
    return pconfig.ProteomicsConfig(columns=cols, below_lod_method=method)


def _below_lod_df():
    rows = [
        _row("R1", "A1", 4.0, below=False),
        _row("R2", "A1", 5.0, below=False),
        _row("R3", "A1", 6.0, below=False),
        _row("R4", "A1", NA, below=True),
    ]
    for r in rows:
        r["LOD"] = 3.0
    return pd.DataFrame(rows)


def test_below_lod_method_is_actually_read():
    """It was declared and never referenced; all methods gave one matrix."""
    df = _below_lod_df()
    half = pqc.apply_below_lod(df, _lod_config("half_min"))
    sqrt2 = pqc.apply_below_lod(df, _lod_config("lod_sqrt2"))
    keep = pqc.apply_below_lod(df, _lod_config("keep"))
    v_half = float(half.loc[half["ResearchID"] == "R4", "NPX"].iloc[0])
    v_sqrt2 = float(sqrt2.loc[sqrt2["ResearchID"] == "R4", "NPX"].iloc[0])
    assert v_half != v_sqrt2
    assert np.isnan(keep.loc[keep["ResearchID"] == "R4", "NPX"].iloc[0])


def test_below_lod_fill_is_on_the_log2_scale_and_below_every_detected_value():
    df = _below_lod_df()
    filled = pqc.apply_below_lod(df, _lod_config("half_min"))
    v = float(filled.loc[filled["ResearchID"] == "R4", "NPX"].iloc[0])
    assert v == 4.0 - 1.0  # min detected minus 1 on the log2 scale
    assert v < 4.0  # below every detected sample, not at their median
    filled2 = pqc.apply_below_lod(df, _lod_config("lod_sqrt2"))
    assert float(filled2.loc[filled2["ResearchID"] == "R4", "NPX"].iloc[0]) == 2.5


def test_below_lod_fill_stays_below_minimum_for_negative_npx():
    """Linear 0.5*min inverts the ordering when log2 NPX is negative."""
    rows = [
        _row("R1", "A1", -2.0, below=False),
        _row("R2", "A1", -1.0, below=False),
        _row("R3", "A1", 0.5, below=False),
        _row("R4", "A1", NA, below=True),
    ]
    for r in rows:
        r["LOD"] = -2.0
    filled = pqc.apply_below_lod(pd.DataFrame(rows), _lod_config("half_min"))
    v = float(filled.loc[filled["ResearchID"] == "R4", "NPX"].iloc[0])
    assert v == -3.0
    assert v < -2.0  # the linear form would give -1.0, ABOVE the minimum


def test_unknown_below_lod_method_is_rejected():
    try:
        pqc.apply_below_lod(_below_lod_df(), _lod_config("NOT_A_METHOD"))
    except ValueError as err:
        assert "NOT_A_METHOD" in str(err)
    else:
        raise AssertionError("expected ValueError on unknown below_lod_method")


def test_lod_sqrt2_requires_the_lod_column():
    cfg = pconfig.ProteomicsConfig(
        columns=pconfig.ProteomicsColumns(below_lod_col="BelowLOD"),
        below_lod_method="lod_sqrt2",
    )
    try:
        pqc.apply_below_lod(_below_lod_df(), cfg)
    except ValueError as err:
        assert "lod_col" in str(err)
    else:
        raise AssertionError("expected ValueError when lod_col is absent")


def test_present_vendor_npx_on_a_below_lod_row_is_preserved():
    df = _below_lod_df()
    df.loc[df["ResearchID"] == "R4", "NPX"] = 3.9  # vendor reported a value
    filled = pqc.apply_below_lod(df, _lod_config("half_min"))
    assert float(filled.loc[filled["ResearchID"] == "R4", "NPX"].iloc[0]) == 3.9


# --------------------------------------------------------------------------
# Nothing that passed sample QC may vanish without a count saying so.
# --------------------------------------------------------------------------


def test_pass_sample_with_no_kept_assay_is_not_dropped_by_the_pivot():
    rows = []
    for rid in ("R1", "R2", "R3"):
        rows += [_row(rid, "A1", 5.0), _row(rid, "A2", 6.0), _row(rid, "A3", NA)]
    rows += [_row("R4", "A1", NA), _row("R4", "A2", NA), _row("R4", "A3", 7.0)]
    result = pqc.run_qc(pd.DataFrame(rows), drop_flagged_samples=False)
    assert "R4" in result.wide.index
    assert result.stats["final_samples"] == result.stats["samples_after_sample_qc"]


def test_knn_imputation_survives_an_all_nan_assay():
    wide = pd.DataFrame(
        {"A1": [1.0, 2.0, 3.0], "A2": [NA, NA, NA]},
        index=pd.Index(["R1", "R2", "R3"], name="ResearchID"),
    )
    out = pqc.handle_missing(wide, pconfig.ProteomicsConfig(nan_impute_method="knn"))
    assert list(out.columns) == ["A1", "A2"]
    assert out["A2"].isna().all()
    assert not out["A1"].isna().any()


def test_run_qc_collapses_duplicates_exactly_once():
    """run_qc owns the collapse; the pivot must not repeat it."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pqc.run_qc(_cross_block_df())
    collapse_warnings = [
        str(w.message)
        for w in caught
        if "duplicate (ResearchID, Assay)" in str(w.message)
    ]
    assert len(collapse_warnings) == 1, collapse_warnings
    assert "before QC counting" in collapse_warnings[0]


def test_run_qc_applies_the_below_lod_fill_before_the_pivot():
    """End to end: the below-LOD sample must not land on the detected median."""
    rows = [
        _row("R1", "A1", 4.0, below=False),
        _row("R2", "A1", 5.0, below=False),
        _row("R3", "A1", 6.0, below=False),
        _row("R4", "A1", NA, below=True),
    ]
    for rid in ("R1", "R2", "R3", "R4"):
        rows.append(_row(rid, "A2", 1.0, below=False))
    for r in rows:
        r["LOD"] = 3.0
    result = pqc.run_qc(pd.DataFrame(rows), _lod_config("half_min"))
    v = float(result.wide.loc["R4", "A1"])
    assert v == 3.0  # min detected (4.0) minus 1.0 on the log2 scale
    assert v != 5.0  # NOT the median of the detected samples


def test_half_min_uses_detected_values_only():
    """A below-LOD row carrying a low vendor NPX must not define the minimum."""
    rows = [
        _row("R1", "A1", 4.0, below=False),
        _row("R2", "A1", 5.0, below=False),
        _row("R3", "A1", 0.5, below=True),  # below LOD, value present
        _row("R4", "A1", NA, below=True),  # below LOD, value missing -> filled
    ]
    for r in rows:
        r["LOD"] = 3.0
    filled = pqc.apply_below_lod(pd.DataFrame(rows), _lod_config("half_min"))
    v = float(filled.loc[filled["ResearchID"] == "R4", "NPX"].iloc[0])
    assert v == 3.0  # 4.0 - 1.0, from the DETECTED minimum
    assert v != -0.5  # not 0.5 - 1.0, which would come from the below-LOD row
    # the present below-LOD value is left alone
    assert float(filled.loc[filled["ResearchID"] == "R3", "NPX"].iloc[0]) == 0.5

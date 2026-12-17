import os
import sys

import numpy as np
import pandas as pd

# Ensure repo root is on sys.path for imports when running pytest from tests/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from drug_liver_toxicity.proteomics import config as pconfig
from drug_liver_toxicity.proteomics import io as pio
from drug_liver_toxicity.proteomics import matrix as pmatrix
from drug_liver_toxicity.proteomics import qc as pqc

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
    _filtered, kept, stats = pqc.detection_filter(df)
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


def test_below_lod_half_min_on_log2_npx_including_negative_values():
    """NPX is log2-scaled, so half of linear min is min_npx - 1.0 (even when min_npx < 0)."""
    rows = []
    # Detected values on A2 are [-2.0, 0.0, 2.0] -> min=-2.0, log2 half-min = -3.0, whereas median=0.0
    detected_a2 = {"R1": -2.0, "R2": 0.0, "R3": 2.0}
    for rid in ["R1", "R2", "R3", "R4", "R5"]:
        rows.append(
            {
                "ResearchID": rid,
                "Assay": "A1",
                "NPX": 1.0,
                "SampleType": "SAMPLE",
                "SampleQC": "PASS",
                "AssayQC": "PASS",
                "BelowLOD": False,
            }
        )
        is_blod = rid in {"R4", "R5"}
        rows.append(
            {
                "ResearchID": rid,
                "Assay": "A2",
                "NPX": NA if is_blod else detected_a2[rid],
                "SampleType": "SAMPLE",
                "SampleQC": "PASS",
                "AssayQC": "PASS",
                "BelowLOD": is_blod,
            }
        )
    cfg = pconfig.ProteomicsConfig(
        columns=pconfig.ProteomicsColumns(below_lod_col="BelowLOD"),
        below_lod_method="half_min",
    )
    res = pqc.run_qc(pd.DataFrame(rows), cfg)
    assert res.wide.loc["R4", "A2"] == -3.0
    assert res.wide.loc["R4", "A2"] < detected_a2["R1"]


def test_below_lod_sqrt2_on_log2_npx_including_negative_lod():
    """In log2 NPX units, LOD / sqrt(2) on the linear scale equals LOD_npx - 0.5."""
    rows = []
    for i, rid in enumerate(["R1", "R2", "R3", "R4"]):
        is_blod = rid == "R4"
        rows.append(
            {
                "ResearchID": rid,
                "Assay": "A1",
                "NPX": NA if is_blod else float(i),
                "LOD": -1.0,
                "BelowLOD": is_blod,
                "SampleType": "SAMPLE",
                "SampleQC": "PASS",
                "AssayQC": "PASS",
            }
        )
    cfg = pconfig.ProteomicsConfig(
        columns=pconfig.ProteomicsColumns(below_lod_col="BelowLOD", lod_col="LOD"),
        below_lod_method="lod_sqrt2",
    )
    res = pqc.run_qc(pd.DataFrame(rows), cfg)
    assert res.wide.loc["R4", "A1"] == -1.5


def test_below_lod_preserves_present_vendor_npx_values():
    """Section 5.4: keep vendor NPX when present on a below-LOD row; only fill missing NPX."""
    rows = []
    for i, rid in enumerate(["R1", "R2", "R3", "R4"]):
        is_blod = rid == "R4"
        rows.append(
            {
                "ResearchID": rid,
                "Assay": "A1",
                "NPX": -2.25 if is_blod else float(1 + i),
                "BelowLOD": is_blod,
                "SampleType": "SAMPLE",
                "SampleQC": "PASS",
                "AssayQC": "PASS",
            }
        )
    cfg = pconfig.ProteomicsConfig(
        columns=pconfig.ProteomicsColumns(below_lod_col="BelowLOD"),
        below_lod_method="half_min",
    )
    res = pqc.run_qc(pd.DataFrame(rows), cfg)
    assert res.wide.loc["R4", "A1"] == -2.25


def test_unknown_below_lod_method_or_missing_lod_col_raises():
    import pytest

    df = _long_df()
    df["BelowLOD"] = False
    bad_cfg = pconfig.ProteomicsConfig(
        columns=pconfig.ProteomicsColumns(below_lod_col="BelowLOD"),
        below_lod_method="bogus_method",
    )
    with pytest.raises(ValueError, match="Unknown below_lod_method"):
        pqc.run_qc(df, bad_cfg)

    no_lod_cfg = pconfig.ProteomicsConfig(
        columns=pconfig.ProteomicsColumns(below_lod_col="BelowLOD", lod_col=None),
        below_lod_method="lod_sqrt2",
    )
    with pytest.raises(ValueError, match="lod_col"):
        pqc.run_qc(df, no_lod_cfg)


def test_build_wide_matrix_retains_all_nan_samples_and_assays():
    """build_wide_matrix itself must preserve rows and columns whose NPX entries are all NaN."""
    long_df = pd.DataFrame(
        [
            {"ResearchID": "R1", "Assay": "A1", "NPX": 1.0},
            {"ResearchID": "R1", "Assay": "A2", "NPX": NA},
            {"ResearchID": "R2", "Assay": "A1", "NPX": NA},
            {"ResearchID": "R2", "Assay": "A2", "NPX": NA},
        ]
    )
    wide = pmatrix.build_wide_matrix(long_df)
    assert list(wide.index) == ["R1", "R2"]
    assert list(wide.columns) == ["A1", "A2"]
    assert wide.loc["R2"].isna().all()
    assert wide["A2"].isna().all()


def test_run_qc_keeps_flagged_sample_even_when_kept_assays_are_all_nan():
    """drop_flagged_samples=False must not silently lose samples during wide pivot."""
    rows = []
    for rid in ["R1", "R2", "R3", "R4"]:
        rows.append(
            {
                "ResearchID": rid,
                "Assay": "A1",
                "NPX": NA if rid == "R4" else 1.0,
                "SampleType": "SAMPLE",
                "SampleQC": "PASS",
                "AssayQC": "PASS",
            }
        )
        rows.append(
            {
                "ResearchID": rid,
                "Assay": "A2",
                "NPX": NA if rid == "R4" else 2.0,
                "SampleType": "SAMPLE",
                "SampleQC": "PASS",
                "AssayQC": "PASS",
            }
        )
        rows.append(
            {
                "ResearchID": rid,
                "Assay": "A3",
                "NPX": 3.0 if rid == "R4" else NA,
                "SampleType": "SAMPLE",
                "SampleQC": "PASS",
                "AssayQC": "PASS",
            }
        )
    res = pqc.run_qc(pd.DataFrame(rows), drop_flagged_samples=False)
    assert res.stats["final_samples"] == 4
    assert "R4" in res.wide.index
    assert res.wide.loc["R4", "A1"] == 1.0


def test_handle_missing_knn_handles_all_nan_column_without_shape_crash():
    wide = pd.DataFrame(
        {"A1": [1.0, 2.0, NA, 3.0], "A2": [NA, NA, NA, NA]},
        index=["R1", "R2", "R3", "R4"],
    )
    cfg = pconfig.ProteomicsConfig(nan_impute_method="knn", knn_neighbors=2)
    filled = pqc.handle_missing(wide, cfg)
    assert list(filled.columns) == ["A1", "A2"]
    assert filled["A1"].notna().all()
    assert filled["A2"].isna().all()


def test_qc_result_retains_sample_metadata_and_links_batch_columns():
    res = pqc.run_qc(_long_df())
    assert not res.sample_metadata.empty
    assert {"ResearchID", "PlateID", "WellID", "DataAnalysisRefID"} <= set(
        res.sample_metadata.columns
    )
    cohort = pd.DataFrame({"person_id": ["R1", "R2"], "liver_toxicity": [1, 0]})
    analysis, _ = pmatrix.link_to_cohort(
        cohort, res.wide, sample_metadata=res.sample_metadata
    )
    assert "PlateID" in analysis.columns
    assert list(analysis["PlateID"]) == ["P1", "P1"]


def test_link_to_cohort_rejects_duplicate_cohort_person_ids():
    import pytest

    wide = pd.DataFrame({"P1": [1.5, 2.5]}, index=["R1", "R2"])
    cohort_dup = pd.DataFrame(
        {"person_id": ["R1", "R1", "R2"], "liver_toxicity": [1, 1, 0]}
    )
    with pytest.raises(ValueError, match="duplicate"):
        pmatrix.link_to_cohort(cohort_dup, wide)


def test_link_to_cohort_rejects_numeric_vs_string_id_mismatch():
    import pytest

    wide = pd.DataFrame({"P1": [1.5, 2.5]}, index=["101", "102"])
    cohort_int = pd.DataFrame({"person_id": [101, 102], "liver_toxicity": [1, 0]})
    with pytest.raises(TypeError, match="dtype"):
        pmatrix.link_to_cohort(cohort_int, wide)


def test_gitignore_anchors_data_and_allows_frozen_panels():
    import subprocess

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    hyg = subprocess.run(
        ["bash", "scripts/check_hygiene.sh", ".gitignore"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert hyg.returncode == 0, hyg.stdout + hyg.stderr

    raw_ignored = subprocess.run(
        ["git", "check-ignore", "-q", "data/raw_olink_npx.tsv"],
        cwd=repo_root,
        check=False,
    )
    assert raw_ignored.returncode == 0

    panel_ignored = subprocess.run(
        ["git", "check-ignore", "-q", "data/panel_dili_core_v1.tsv"],
        cwd=repo_root,
        check=False,
    )
    assert panel_ignored.returncode == 1

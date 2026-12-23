import os
import sys

import numpy as np
import pandas as pd

# Ensure repo root is on sys.path for imports when running pytest from tests/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from drug_liver_toxicity.proteomics import eda as peda  # noqa: E402


def _wide_df(n=60, p=8, seed=0):
    """Synthetic QC'd wide matrix with a strong PC1 batch structure.

    Half the samples ("B1") get a constant offset added across every protein, so
    PC1 should separate the two batches cleanly. Proteins also have very different
    scales so standardization matters.
    """
    rng = np.random.default_rng(seed)
    scale = np.array([0.1, 1.0, 5.0, 20.0, 0.5, 2.0, 10.0, 50.0])[:p]
    base = rng.normal(size=(n, p)) * scale
    batch = np.array(["B1"] * (n // 2) + ["B2"] * (n - n // 2))
    offset = np.where(batch == "B1", 1.0, -1.0)[:, None] * scale * 3.0
    mat = base + offset
    ids = [f"R{i:03d}" for i in range(n)]
    wide = pd.DataFrame(mat, index=ids, columns=[f"A{j}" for j in range(p)])
    wide.index.name = "ResearchID"
    return wide, pd.Series(batch, index=ids, name="batch")


def test_standardize_zero_mean_unit_var():
    wide, _ = _wide_df()
    z, means, stds = peda.standardize(wide)
    assert np.allclose(z.mean(axis=0).to_numpy(), 0.0, atol=1e-9)
    assert np.allclose(z.std(axis=0, ddof=0).to_numpy(), 1.0, atol=1e-9)
    assert list(means.index) == list(wide.columns)
    assert list(stds.index) == list(wide.columns)


def test_standardize_constant_column_no_nan():
    wide, _ = _wide_df()
    wide["A0"] = 7.0  # zero-variance column
    z, _, stds = peda.standardize(wide)
    assert not z.isna().any().any()
    assert (z["A0"] == 0.0).all()  # centered, not divided by zero
    assert stds["A0"] == 0.0  # true std reported, not the safe 1.0


def test_run_pca_shapes_and_variance():
    wide, _ = _wide_df(n=60, p=8)
    res = peda.run_pca(wide, n_components=5)
    assert res.scores.shape == (60, 5)
    assert list(res.scores.index) == list(wide.index)
    assert res.loadings.shape == (8, 5)
    assert res.n_components == 5
    # Explained variance is a descending, <=1 cumulative fraction.
    evr = res.explained_variance_ratio.to_numpy()
    assert (np.diff(evr) <= 1e-9).all()
    assert res.cumulative_variance.iloc[-1] <= 1.0 + 1e-9
    scree = res.scree_table()
    assert list(scree["pc"]) == list(res.scores.columns)


def test_run_pca_clamps_components():
    wide, _ = _wide_df(n=6, p=4)
    res = peda.run_pca(wide, n_components=20)
    assert res.n_components == min(6, 4)


def test_run_pca_rejects_nan():
    wide, _ = _wide_df()
    wide.iloc[0, 0] = np.nan
    try:
        peda.run_pca(wide)
    except ValueError as err:
        assert "dense" in str(err)
    else:
        raise AssertionError("expected ValueError on NaN input")


def test_pca_batch_diagnostics_detects_batch():
    wide, batch = _wide_df()
    res = peda.run_pca(wide, n_components=5)
    noise = np.random.default_rng(7).normal(size=len(batch))
    meta = pd.DataFrame({"batch": batch, "noise": noise}, index=batch.index)
    diag = peda.pca_batch_diagnostics(res, meta, n_pcs=5)
    # The batch factor should explain almost all of PC1's variance.
    pc1_batch = diag[(diag["pc"] == "PC1") & (diag["factor"] == "batch")]
    assert pc1_batch["kind"].iloc[0] == "categorical"
    assert pc1_batch["r2"].iloc[0] > 0.9
    assert pc1_batch["pval"].iloc[0] < 1e-6
    # The unrelated integer axis is treated as numeric and explains little of PC1.
    pc1_noise = diag[(diag["pc"] == "PC1") & (diag["factor"] == "noise")]
    assert pc1_noise["kind"].iloc[0] == "numeric"
    assert pc1_noise["r2"].iloc[0] < 0.2


def test_pca_batch_diagnostics_respects_id_col():
    wide, batch = _wide_df()
    res = peda.run_pca(wide, n_components=3)
    meta = pd.DataFrame({"ResearchID": batch.index, "batch": batch.to_numpy()})
    diag = peda.pca_batch_diagnostics(res, meta, id_col="ResearchID", n_pcs=3)
    assert set(diag["pc"]) == {"PC1", "PC2", "PC3"}
    assert (diag["n"] == len(wide)).all()


def test_detect_outliers_sd_flags_extreme_sample():
    wide, _ = _wide_df(n=40, p=6, seed=1)
    res = peda.run_pca(wide, n_components=5)
    # Push one sample far out along PC1 after the fact.
    res.scores.iloc[0, 0] = res.scores["PC1"].std(ddof=0) * 12
    out = peda.detect_outliers(res, n_pcs=5, method="sd", n_sd=5.0)
    assert out["outlier"].iloc[0]
    assert out["outlier"].sum() == 1
    assert out.index.name == "ResearchID"


def test_detect_outliers_mahalanobis_threshold():
    wide, _ = _wide_df(n=40, p=6, seed=2)
    res = peda.run_pca(wide, n_components=4)
    out = peda.detect_outliers(
        res, n_pcs=4, method="mahalanobis", mahalanobis_threshold=0.0
    )
    # A zero threshold flags everything (all distances > 0).
    assert out["outlier"].all()
    assert "mahalanobis2" in out.columns


def test_detect_outliers_unknown_method():
    wide, _ = _wide_df()
    res = peda.run_pca(wide, n_components=3)
    try:
        peda.detect_outliers(res, method="nope")
    except ValueError as err:
        assert "unknown method" in str(err)
    else:
        raise AssertionError("expected ValueError for unknown method")


def test_pc_outcome_association_recovers_signal():
    wide, batch = _wide_df(n=80, p=8, seed=3)
    res = peda.run_pca(wide, n_components=5)
    # Outcome strongly (not perfectly) driven by PC1 => association significant.
    pc1 = res.scores["PC1"]
    labels = (pc1 > pc1.median()).astype(int).to_numpy()
    flip = np.random.default_rng(9).random(len(labels)) < 0.1
    labels = np.where(flip, 1 - labels, labels)
    outcome = pd.Series(labels, index=res.scores.index)
    result = peda.pc_outcome_association(res, outcome, n_pcs=5)
    assert result["model"] is not None
    assert result["n"] == 80
    assert result["n_events"] == int(outcome.sum())
    assert result["llr_pvalue"] < 0.01
    assert "PC1" in result["coef_table"].index


def test_pc_outcome_association_with_covariates():
    wide, batch = _wide_df(n=80, p=8, seed=4)
    res = peda.run_pca(wide, n_components=3)
    rng = np.random.default_rng(5)
    outcome = pd.Series(
        rng.integers(0, 2, size=len(res.scores)), index=res.scores.index
    )
    covs = pd.DataFrame(
        {
            "age": rng.normal(60, 10, size=len(res.scores)),
            "sex_at_birth": rng.choice(["M", "F"], size=len(res.scores)),
        },
        index=res.scores.index,
    )
    result = peda.pc_outcome_association(res, outcome, covariates=covs, n_pcs=3)
    assert result["model"] is not None
    idx = set(result["coef_table"].index)
    assert "age" in idx  # numeric covariate retained
    assert any(c.startswith("sex_at_birth") for c in idx)  # dummy-encoded


def test_pc_outcome_association_single_class_returns_base():
    wide, _ = _wide_df(n=30, p=5, seed=6)
    res = peda.run_pca(wide, n_components=3)
    outcome = pd.Series(0, index=res.scores.index)  # no events
    result = peda.pc_outcome_association(res, outcome, n_pcs=3)
    assert result["model"] is None
    assert result["coef_table"].empty
    assert result["n_events"] == 0


def test_build_batch_metadata_joins_manifest():
    rows = []
    for rid in ["R1", "R2"]:
        for assay in ["A1", "A2"]:
            rows.append(
                {
                    "ResearchID": rid,
                    "Assay": assay,
                    "NPX": 1.0,
                    "SampleType": "SAMPLE",
                    "SampleQC": "PASS",
                    "PlateID": f"P_{rid}",
                    "WellID": f"W_{rid}",
                    "DataAnalysisRefID": "D1",
                }
            )
    long_df = pd.DataFrame(rows)
    manifest = pd.DataFrame(
        {
            "research_id": ["R1", "R2"],
            "PlateID": ["P_R1", "P_R2"],
            "kit_type": ["HT", "10K"],
            "software_version": ["v1", "v2"],
        }
    )
    meta = peda.build_batch_metadata(long_df, manifest)
    assert meta.index.name == "ResearchID"
    assert set(meta.index) == {"R1", "R2"}
    assert meta.loc["R1", "kit_type"] == "HT"
    assert meta.loc["R2", "software_version"] == "v2"
    assert meta.loc["R1", "WellID"] == "W_R1"


def test_build_batch_metadata_without_manifest():
    long_df = pd.DataFrame(
        {
            "ResearchID": ["R1", "R1"],
            "Assay": ["A1", "A2"],
            "NPX": [1.0, 2.0],
            "SampleType": ["SAMPLE", "SAMPLE"],
            "SampleQC": ["PASS", "PASS"],
            "PlateID": ["P1", "P1"],
            "WellID": ["W1", "W1"],
            "DataAnalysisRefID": ["D1", "D2"],
        }
    )
    meta = peda.build_batch_metadata(long_df)
    assert meta.loc["R1", "DataAnalysisRefID"] == "D1,D2"  # collapsed
    assert "kit_type" not in meta.columns

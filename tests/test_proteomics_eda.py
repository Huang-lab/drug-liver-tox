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
    # One row per sample, as produced by QCResult.sample_metadata.
    sample_metadata = pd.DataFrame(
        {
            "ResearchID": ["R1", "R2"],
            "SampleType": ["SAMPLE", "SAMPLE"],
            "SampleQC": ["PASS", "PASS"],
            "PlateID": ["P_R1", "P_R2"],
            "WellID": ["W_R1", "W_R2"],
            "DataAnalysisRefID": ["D1", "D1"],
        }
    )
    manifest = pd.DataFrame(
        {
            "research_id": ["R1", "R2"],
            "PlateID": ["P_R1", "P_R2"],
            "kit_type": ["HT", "10K"],
            "software_version": ["v1", "v2"],
        }
    )
    meta = peda.build_batch_metadata(sample_metadata, manifest)
    assert meta.index.name == "ResearchID"
    assert set(meta.index) == {"R1", "R2"}
    assert meta.loc["R1", "kit_type"] == "HT"
    assert meta.loc["R2", "software_version"] == "v2"
    assert meta.loc["R1", "WellID"] == "W_R1"


def test_build_batch_metadata_without_manifest():
    # DataAnalysisRefID already collapsed upstream by extract_sample_metadata.
    sample_metadata = pd.DataFrame(
        {
            "ResearchID": ["R1"],
            "SampleType": ["SAMPLE"],
            "SampleQC": ["PASS"],
            "PlateID": ["P1"],
            "WellID": ["W1"],
            "DataAnalysisRefID": ["D1,D2"],
        }
    )
    meta = peda.build_batch_metadata(sample_metadata)
    assert meta.index.name == "ResearchID"
    assert meta.loc["R1", "DataAnalysisRefID"] == "D1,D2"
    assert "kit_type" not in meta.columns


# --------------------------------------------------------------------------
# Validity of the §6 diagnostics: what the numbers are allowed to claim.
# --------------------------------------------------------------------------


def _null_cohort(n=300, p=120, n_plates=80, seed=2026):
    """A deliberately NULL cohort: random NPX, random plate, random outcome."""
    rng = np.random.default_rng(seed)
    ids = pd.Index([f"R{i:05d}" for i in range(n)], name="ResearchID")
    wide = pd.DataFrame(
        rng.normal(size=(n, p)), index=ids, columns=[f"A{j:03d}" for j in range(p)]
    )
    plate = pd.Series(
        [f"PLATE_{int(v)}" for v in rng.integers(0, n_plates, size=n)],
        index=ids,
        name="PlateID",
    )
    return wide, plate


def test_string_factor_is_reported_as_categorical_on_pandas_3():
    """pandas 3 gives string columns dtype `str`, which is not `object`."""
    wide, plate = _null_cohort(n=120, p=30, n_plates=4)
    res = peda.run_pca(wide, n_components=3)
    meta = pd.DataFrame({"PlateID": plate}, index=wide.index)
    assert meta["PlateID"].dtype != object  # the dtype the old check looked for
    diag = peda.pca_batch_diagnostics(res, meta, n_pcs=1)
    assert diag.iloc[0]["kind"] == "categorical"


def test_integer_coded_plate_is_not_fit_as_a_linear_trend():
    """A numeric plate barcode is a label. Casting it must not lose the effect."""
    rng = np.random.default_rng(5)
    n, p, n_plates = 200, 30, 8
    plate_i = rng.integers(0, n_plates, size=n)
    # strong but NON-monotone offset in plate number
    shift = np.array([0.0, 6.0, -6.0, 6.0, -6.0, 6.0, -6.0, 0.0])
    mat = rng.normal(size=(n, p))
    mat[:, :8] += shift[plate_i][:, None]
    ids = pd.Index([f"R{i:04d}" for i in range(n)], name="ResearchID")
    wide = pd.DataFrame(mat, index=ids, columns=[f"A{j}" for j in range(p)])
    res = peda.run_pca(wide, n_components=3)

    raw = pd.DataFrame({"ResearchID": ids, "PlateID": plate_i})
    meta = peda.build_batch_metadata(raw, None)
    # build_batch_metadata must make the nominal axis categorical...
    assert isinstance(meta["PlateID"].dtype, pd.CategoricalDtype)
    diag = peda.pca_batch_diagnostics(res, meta, n_pcs=1)
    row = diag[diag["factor"] == "PlateID"].iloc[0]
    assert row["kind"] == "categorical"
    # ...so the real plate effect is recovered, not reported as ~0.03.
    assert row["r2"] > 0.9
    # and the explicit override works even without build_batch_metadata.
    forced = peda.pca_batch_diagnostics(
        res,
        pd.DataFrame({"PlateID": plate_i}, index=ids),
        categorical=["PlateID"],
        n_pcs=1,
    )
    assert forced.iloc[0]["r2"] > 0.9


def test_batch_diagnostics_reports_adjusted_r2_and_sorts_by_it():
    """Raw eta2 grows with level count for free; the table must not rank on it."""
    wide, plate = _null_cohort()
    res = peda.run_pca(wide, n_components=3)
    rng = np.random.default_rng(1)
    # a real, low-df effect on PC1 of modest size
    pc1 = res.scores["PC1"]
    sex = pd.Series(
        np.where(pc1 + rng.normal(0, pc1.std() * 2.5, len(pc1)) > 0, "Male", "Female"),
        index=wide.index,
    )
    meta = peda.build_batch_metadata(
        pd.DataFrame({"ResearchID": wide.index, "PlateID": plate.to_numpy()}), None
    ).join(pd.DataFrame({"sex_at_birth": sex}))

    diag = peda.pca_batch_diagnostics(res, meta, n_pcs=1)
    assert {"r2_adj", "qval", "n_levels", "df_model"} <= set(diag.columns)

    plate_row = diag[diag["factor"] == "PlateID"].iloc[0]
    sex_row = diag[diag["factor"] == "sex_at_birth"].iloc[0]
    # plate is random: raw r2 is inflated by df, adjusted r2 is not.
    assert plate_row["r2"] > 0.15
    assert plate_row["r2_adj"] < plate_row["r2"] / 3
    assert plate_row["n_levels"] > 10
    # the table is ranked by the honest number, so random plate is not on top.
    assert diag.iloc[0]["factor"] == "sex_at_birth"
    assert sex_row["r2_adj"] > plate_row["r2_adj"]


def test_batch_diagnostics_adds_bh_qvalues_over_the_grid():
    wide, plate = _null_cohort(n=150, p=40, n_plates=5)
    res = peda.run_pca(wide, n_components=5)
    meta = pd.DataFrame({"PlateID": plate}, index=wide.index)
    diag = peda.pca_batch_diagnostics(res, meta, n_pcs=5)
    assert "qval" in diag.columns
    ok = diag.dropna(subset=["pval", "qval"])
    assert len(ok) == 5
    assert (ok["qval"] >= ok["pval"] - 1e-12).all()
    assert (ok["qval"] <= 1.0).all()


def test_pc_outcome_association_does_not_drop_string_covariates_silently():
    wide, _ = _null_cohort(n=200, p=40)
    res = peda.run_pca(wide, n_components=3)
    rng = np.random.default_rng(11)
    outcome = pd.Series(rng.binomial(1, 0.3, size=len(wide)), index=wide.index)
    covs = pd.DataFrame(
        {
            "age": rng.normal(60, 10, size=len(wide)),
            "sex_at_birth": rng.choice(["Male", "Female"], size=len(wide)),
        },
        index=wide.index,
    )
    assert covs["sex_at_birth"].dtype != object  # pandas 3 `str`
    out = peda.pc_outcome_association(res, outcome, covariates=covs, n_pcs=3)
    terms = [str(t) for t in out["coef_table"].index]
    assert any(t.startswith("sex_at_birth") for t in terms)
    assert out["dropped_covariates"] == []


def test_pc_outcome_association_reports_what_it_dropped():
    wide, _ = _null_cohort(n=120, p=30)
    res = peda.run_pca(wide, n_components=2)
    rng = np.random.default_rng(4)
    outcome = pd.Series(rng.binomial(1, 0.3, size=len(wide)), index=wide.index)
    covs = pd.DataFrame(
        {"age": rng.normal(60, 10, size=len(wide)), "bmi": np.nan},
        index=wide.index,
    )
    out = peda.pc_outcome_association(res, outcome, covariates=covs, n_pcs=2)
    assert out["dropped_covariates"] == ["bmi"]


def test_nonconverged_separated_fit_is_not_reported_as_an_estimate():
    """Perfect separation must not surface as pseudo-R2 = 1.000 and a tiny LLR p."""
    wide, _ = _null_cohort(n=400, p=100)
    res = peda.run_pca(wide, n_components=5)
    # 8 cases, all at the extreme of PC1 -> separable
    sep = pd.Series(0, index=wide.index)
    sep.iloc[np.argsort(res.scores["PC1"].to_numpy())[-8:]] = 1
    out = peda.pc_outcome_association(res, sep, n_pcs=5)
    assert out["converged"] is False
    assert out["separation_suspected"] is True
    assert np.isnan(out["llr_pvalue"])
    assert np.isnan(out["prsquared"])
    assert out["model"] is not None  # still inspectable


def test_converged_fit_still_reports_its_summary_numbers():
    wide, _ = _null_cohort(n=300, p=60)
    res = peda.run_pca(wide, n_components=3)
    rng = np.random.default_rng(9)
    outcome = pd.Series(rng.binomial(1, 0.4, size=len(wide)), index=wide.index)
    out = peda.pc_outcome_association(res, outcome, n_pcs=3)
    assert out["converged"] is True
    assert out["separation_suspected"] is False
    assert np.isfinite(out["llr_pvalue"])
    assert np.isfinite(out["prsquared"])


def test_detect_outliers_sd_arm_does_not_need_the_chi2_quantile():
    """The sd arm is documented as dependency-free; it must not call SciPy."""
    import builtins

    wide, _ = _null_cohort(n=80, p=20)
    res = peda.run_pca(wide, n_components=3)
    real_import = builtins.__import__

    def no_scipy(name, *args, **kwargs):
        if name.startswith("scipy"):
            raise ImportError("scipy blocked for this test")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = no_scipy
    try:
        out = peda.detect_outliers(res, n_pcs=3, method="sd", n_sd=5.0)
    finally:
        builtins.__import__ = real_import
    assert "outlier" in out.columns
    assert len(out) == len(wide)


def test_detect_outliers_rejects_unknown_method_before_any_work():
    wide, _ = _null_cohort(n=50, p=10)
    res = peda.run_pca(wide, n_components=2)
    try:
        peda.detect_outliers(res, method="bogus")
    except ValueError as err:
        assert "bogus" in str(err)
    else:
        raise AssertionError("expected ValueError on unknown method")


# --------------------------------------------------------------------------
# Unit-level guarantees behind the §6 numbers.
# --------------------------------------------------------------------------


def test_is_categorical_factor_covers_the_whole_string_family():
    assert peda._is_categorical_factor(pd.Series(["a", "b"], dtype=object))
    assert peda._is_categorical_factor(pd.Series(["a", "b"]))  # pandas 3 `str`
    assert peda._is_categorical_factor(pd.Series(["a", "b"], dtype="string"))
    assert peda._is_categorical_factor(pd.Series(["a", "b"], dtype="category"))
    assert peda._is_categorical_factor(pd.Series([True, False]))  # boolean
    assert not peda._is_categorical_factor(pd.Series([1.0, 2.0]))
    assert not peda._is_categorical_factor(pd.Series([1, 2]))
    assert not peda._is_categorical_factor(pd.to_datetime(pd.Series(["2026-01-01"])))


def test_benjamini_hochberg_matches_statsmodels():
    """Oracle test: our BH must equal statsmodels' fdr_bh on every case."""
    from statsmodels.stats.multitest import multipletests

    cases = [
        [0.001, 0.008, 0.039, 0.041, 0.042],
        [0.01],
        [0.01, 0.9],
        [0.01] * 20,
        [0.9, 0.95],
        [0.2, 0.04, 0.6, 0.004, 0.5, 0.0001],
    ]
    for case in cases:
        arr = np.array(case, dtype=float)
        mine = peda._benjamini_hochberg(arr)
        ref = multipletests(arr, method="fdr_bh")[1]
        assert np.allclose(mine, ref), (case, mine, ref)
        # step-up monotonicity in p-value order
        order = np.argsort(arr)
        assert (np.diff(mine[order]) >= -1e-12).all()


def test_benjamini_hochberg_applies_the_multiplicity_factor():
    """One test at p=0.01 stays 0.01; the same p among 2 tests becomes 0.02."""
    assert np.isclose(peda._benjamini_hochberg(np.array([0.01]))[0], 0.01)
    assert np.isclose(peda._benjamini_hochberg(np.array([0.01, 0.9]))[0], 0.02)
    assert np.isclose(peda._benjamini_hochberg(np.array([0.001, 0.4, 0.8]))[0], 0.003)


def test_benjamini_hochberg_keeps_nan_and_clips_at_one():
    q = peda._benjamini_hochberg(np.array([np.nan, 0.9, 0.95]))
    assert np.isnan(q[0])
    assert (q[1:] <= 1.0).all()
    assert peda._benjamini_hochberg(np.array([np.nan, np.nan])).shape == (2,)


def test_separation_suspected_flags_nonconvergence_independently_of_coef_size():
    small = np.array([0.1, -0.2, 0.3])
    assert peda._separation_suspected(False, small) is True  # not converged
    assert peda._separation_suspected(True, small) is False
    assert peda._separation_suspected(True, np.array([0.1, 300.0])) is True
    assert peda._separation_suspected(True, np.array([np.nan, np.nan])) is True


def test_dropped_covariates_emit_a_warning():
    import warnings as _w

    wide, _ = _null_cohort(n=120, p=30)
    res = peda.run_pca(wide, n_components=2)
    rng = np.random.default_rng(4)
    outcome = pd.Series(rng.binomial(1, 0.3, size=len(wide)), index=wide.index)
    covs = pd.DataFrame({"bmi": np.nan}, index=wide.index)
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        peda.pc_outcome_association(res, outcome, covariates=covs, n_pcs=2)
    msgs = [str(x.message) for x in caught]
    assert any("NOT adjusted" in m and "bmi" in m for m in msgs), msgs


def test_nonconvergence_emits_a_warning():
    import warnings as _w

    wide, _ = _null_cohort(n=400, p=100)
    res = peda.run_pca(wide, n_components=5)
    sep = pd.Series(0, index=wide.index)
    sep.iloc[np.argsort(res.scores["PC1"].to_numpy())[-8:]] = 1
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        peda.pc_outcome_association(res, sep, n_pcs=5)
    msgs = [str(x.message) for x in caught]
    assert any("did not converge" in m for m in msgs), msgs

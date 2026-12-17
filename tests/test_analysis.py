"""Regression tests for covariate restriction and leakage prevention in analysis.py."""

import numpy as np
import pandas as pd
import pytest

from drug_liver_toxicity.analysis import prepare_analysis_dataset, run_baseline_model
from drug_liver_toxicity.phenotype import define_liver_toxicity_outcome


def noise_cohort(
    n: int = 600, seed: int = 7, string_dtype: bool = False
) -> pd.DataFrame:
    """Covariates are drawn independently of liver_toxicity while pre/post lab maxima determine it."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.08).astype(int)
    pre_alt = rng.uniform(15.0, 35.0, n)
    post_alt = np.where(
        y == 1, rng.uniform(150.0, 400.0, n), rng.uniform(15.0, 38.0, n)
    )
    sex = rng.choice(["F", "M"], n)
    return pd.DataFrame(
        {
            "person_id": np.arange(1, n + 1) * 7 + 10000,
            "index_date": pd.Timestamp("2020-01-01"),
            "year_of_birth": rng.integers(1940, 2001, n),
            "sex_at_birth": pd.Series(sex, dtype="string" if string_dtype else object),
            "has_proteomics_data": rng.random(n) < 0.15,
            "pre_max_alt": pre_alt,
            "post_max_alt": post_alt,
            "max_alt": post_alt,
            "liver_toxicity": y,
        }
    )


def test_the_model_sees_only_the_named_covariates():
    out = run_baseline_model(
        noise_cohort(), covariates=["year_of_birth", "sex_at_birth"]
    )
    assert list(out["model"].params.index) == [
        "const",
        "year_of_birth",
        "sex_at_birth_M",
    ]


def test_noise_covariates_do_not_beat_chance_when_outcome_lab_columns_are_in_the_frame():
    out = run_baseline_model(
        noise_cohort(), covariates=["year_of_birth", "sex_at_birth"]
    )
    assert out["auc"] < 0.75


@pytest.mark.parametrize(
    "forbidden_col",
    [
        "post_max_alt",
        "post_max_ast",
        "post_max_bilirubin",
        "post_max_alp",
        "pre_max_alt",
        "max_alt",
        "max_ast",
        "max_bilirubin",
        "max_alp",
        "first_alt_event_date",
        "first_ast_event_date",
        "first_bili_event_date",
        "first_alp_event_date",
    ],
)
def test_a_covariate_derived_from_the_outcome_is_refused(forbidden_col):
    frame = noise_cohort()
    if forbidden_col not in frame.columns:
        frame[forbidden_col] = 1.0
    with pytest.raises(ValueError, match="derived from the outcome"):
        run_baseline_model(frame, covariates=["year_of_birth", forbidden_col])


@pytest.mark.parametrize("id_or_date_col", ["person_id", "index_date"])
def test_identifier_and_index_date_are_refused_as_covariates(id_or_date_col):
    with pytest.raises(ValueError, match="identifying a person"):
        prepare_analysis_dataset(noise_cohort(), ["year_of_birth", id_or_date_col])


def test_a_covariate_missing_in_later_position_is_an_error():
    with pytest.raises(ValueError, match="not in the cohort frame"):
        prepare_analysis_dataset(noise_cohort(), ["year_of_birth", "ethnicity"])


def test_duplicate_covariates_are_refused():
    with pytest.raises(ValueError, match="Duplicate covariates"):
        prepare_analysis_dataset(noise_cohort(), ["year_of_birth", "year_of_birth"])


def test_missing_liver_toxicity_column_is_an_error():
    frame = noise_cohort().drop(columns=["liver_toxicity"])
    with pytest.raises(ValueError, match="liver_toxicity"):
        prepare_analysis_dataset(frame, ["year_of_birth"])


def test_no_covariates_is_an_error_not_a_model_of_nothing():
    with pytest.raises(ValueError, match="at least one covariate"):
        run_baseline_model(noise_cohort(), covariates=[])


@pytest.mark.parametrize("string_dtype", [False, True])
def test_text_covariates_are_encoded_whatever_their_dtype(string_dtype):
    df = prepare_analysis_dataset(
        noise_cohort(string_dtype=string_dtype), ["year_of_birth", "sex_at_birth"]
    )
    assert "sex_at_birth_M" in df.columns
    assert "sex_at_birth" not in df.columns
    assert list(df.columns) == ["liver_toxicity", "year_of_birth", "sex_at_birth_M"]


def test_boolean_covariates_are_preserved_as_numeric():
    df = prepare_analysis_dataset(
        noise_cohort(), ["year_of_birth", "has_proteomics_data"]
    )
    assert list(df.columns) == [
        "liver_toxicity",
        "year_of_birth",
        "has_proteomics_data",
    ]
    assert pd.api.types.is_numeric_dtype(df["has_proteomics_data"])


def test_missing_numeric_covariates_are_imputed_with_the_median():
    frame = noise_cohort()
    frame.loc[0, "year_of_birth"] = np.nan
    df = prepare_analysis_dataset(frame, ["year_of_birth"])
    assert df["year_of_birth"].notna().all()
    assert df.loc[0, "year_of_birth"] == frame["year_of_birth"].median()


def test_run_baseline_model_imputes_from_train_split_only():
    """Extreme test-fold values must not shift the median imputed into missing training rows."""
    rng = np.random.default_rng(11)
    n = 100
    y = np.array([0, 1] * (n // 2))
    x = np.full(n, np.nan, dtype=float)
    frame = pd.DataFrame({"liver_toxicity": y, "x": x, "noise": rng.normal(0, 1, n)})
    # Determine which indices fall into train vs test for random_state=42, test_size=0.3
    from sklearn.model_selection import train_test_split

    idx_train, idx_test = train_test_split(
        np.arange(n), test_size=0.3, random_state=42, stratify=y
    )
    # Observed train values have median 10.0; observed test values are all 1_000_000.0
    # Make more than half of rows test-like if pooled by leaving most train rows NaN!
    frame.loc[idx_train[:5], "x"] = 10.0
    frame.loc[idx_test, "x"] = 1_000_000.0
    # Pooled median across non-null x (5 at 10.0, 30 at 1e6) would be 1_000_000.0!
    # Train-only median across non-null train x (5 at 10.0) is 10.0 -> train x becomes constant 10.0 and is dropped!
    res = run_baseline_model(
        frame, covariates=["x", "noise"], test_size=0.3, random_state=42
    )
    assert res["model"] is not None
    assert "x" not in res["model"].params.index


def test_single_class_outcome_returns_nan_metrics_without_crashing():
    frame = noise_cohort(n=40)
    frame["liver_toxicity"] = 0
    res = run_baseline_model(frame, covariates=["year_of_birth", "sex_at_birth"])
    assert np.isnan(res["auc"])
    assert np.isnan(res["average_precision"])
    assert res["model"] is None


def test_single_positive_case_returns_nan_metrics_without_stratify_crash():
    frame = noise_cohort(n=40)
    frame["liver_toxicity"] = 0
    frame.loc[0, "liver_toxicity"] = 1
    res = run_baseline_model(frame, covariates=["year_of_birth", "sex_at_birth"])
    assert np.isnan(res["auc"])
    assert np.isnan(res["average_precision"])
    assert res["model"] is None


def test_rows_without_an_outcome_are_dropped():
    frame = noise_cohort()
    frame["liver_toxicity"] = frame["liver_toxicity"].astype(float)
    frame.loc[:9, "liver_toxicity"] = np.nan
    assert len(prepare_analysis_dataset(frame, ["year_of_birth"])) == len(frame) - 10


def test_every_column_the_outcome_step_adds_is_refused_as_a_covariate():
    """Tie NOT_COVARIATES to every column define_liver_toxicity_outcome adds at 1e8626d."""
    index = pd.Timestamp("2020-01-01")
    cohort = pd.DataFrame(
        {"person_id": [1, 2], "index_date": index, "year_of_birth": [1970, 1980]}
    )
    labs = pd.DataFrame(
        {
            "person_id": [1, 1, 1, 1, 2, 2, 2, 2] * 2,
            "index_date": index,
            "measurement_datetime": (
                [index - pd.Timedelta(days=15)] * 8
                + [index + pd.Timedelta(days=30)] * 8
            ),
            "lab_name": ["alt", "ast", "bilirubin", "alp"] * 4,
            "value_as_number": (
                [20.0, 20.0, 0.5, 70.0, 22.0, 21.0, 0.5, 75.0]
                + [250.0, 200.0, 3.0, 400.0, 24.0, 22.0, 0.6, 80.0]
            ),
        }
    )
    out = define_liver_toxicity_outcome(cohort, labs, outcome_window_days=365)
    added = [col for col in out.columns if col not in cohort.columns]
    assert {
        "liver_toxicity",
        "outcome_date",
        "pre_max_alt",
        "post_max_alt",
        "pre_first_alt_event_date",
        "post_first_alt_event_date",
    } <= set(added)
    for name in added:
        with pytest.raises(ValueError, match="derived from the outcome"):
            prepare_analysis_dataset(out, ["year_of_birth", name])

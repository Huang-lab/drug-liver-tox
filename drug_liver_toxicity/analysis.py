"""Baseline analysis for a drug-specific liver toxicity cohort."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

# Columns derived from the outcome step (current pre_/post_ and legacy summary names),
# or identifying a person or index date. Including any of these in covariates turns the
# baseline model into a restatement of the outcome definition or an identifier lookup.
NOT_COVARIATES = frozenset(
    {
        "liver_toxicity",
        "outcome_date",
        "person_id",
        "index_date",
        "pre_max_alt",
        "pre_max_ast",
        "pre_max_bilirubin",
        "pre_max_alp",
        "pre_first_alt_event_date",
        "pre_first_ast_event_date",
        "pre_first_bili_event_date",
        "pre_first_alp_event_date",
        "post_max_alt",
        "post_max_ast",
        "post_max_bilirubin",
        "post_max_alp",
        "post_first_alt_event_date",
        "post_first_ast_event_date",
        "post_first_bili_event_date",
        "post_first_alp_event_date",
        "max_alt",
        "max_ast",
        "max_bilirubin",
        "max_alp",
        "first_alt_event_date",
        "first_ast_event_date",
        "first_bili_event_date",
        "first_alp_event_date",
    }
)


def prepare_analysis_dataset(
    cohort: pd.DataFrame,
    covariates: list[str],
    *,
    impute: bool = True,
) -> pd.DataFrame:
    """Prepare the outcome and declared covariate table for modeling.

    Only ``liver_toxicity`` and the named ``covariates`` are kept so no undeclared
    lab summary or identifier column can leak into the design matrix.
    """
    if "liver_toxicity" not in cohort.columns:
        raise ValueError("Cohort frame must contain a 'liver_toxicity' column.")
    if len(set(covariates)) != len(covariates):
        raise ValueError("Duplicate covariates are not allowed.")

    missing = [col for col in covariates if col not in cohort.columns]
    if missing:
        raise ValueError(f"Covariates not in the cohort frame: {missing}")

    forbidden = sorted(set(covariates) & NOT_COVARIATES)
    if forbidden:
        raise ValueError(
            f"Covariates derived from the outcome or identifying a person: {forbidden}"
        )

    df = (
        cohort[["liver_toxicity", *covariates]].dropna(subset=["liver_toxicity"]).copy()
    )

    categorical_cols = []
    for col in covariates:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            raise ValueError(
                f"Datetime covariate {col!r} cannot be passed directly; derive a numeric feature first."
            )
        if pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].astype(float)
        elif not pd.api.types.is_numeric_dtype(df[col]):
            categorical_cols.append(col)

    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=float)

    if impute:
        for col in df.columns:
            if col != "liver_toxicity":
                df[col] = df[col].fillna(df[col].median())

    return df


def run_baseline_model(
    cohort: pd.DataFrame,
    covariates: list[str],
    test_size: float = 0.3,
    random_state: int = 42,
) -> dict:
    """Run a logistic regression model restricted strictly to declared covariates."""
    if not covariates:
        raise ValueError("run_baseline_model needs at least one covariate.")

    df = prepare_analysis_dataset(cohort, covariates, impute=False)
    y = df["liver_toxicity"]
    X = df.drop(columns=["liver_toxicity"])

    class_counts = y.value_counts()
    if len(class_counts) < 2 or int(class_counts.min()) < 2:
        return {
            "auc": float("nan"),
            "average_precision": float("nan"),
            "model": None,
        }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    # Fit median imputation on the training split only to prevent test-fold leakage.
    train_medians = X_train.median(numeric_only=True)
    X_train = X_train.fillna(train_medians)
    X_test = X_test.fillna(train_medians)

    # Drop columns that are all-NaN or constant on the training split.
    keep_cols = [
        c
        for c in X_train.columns
        if X_train[c].notna().all() and X_train[c].nunique(dropna=True) > 1
    ]
    if not keep_cols:
        return {
            "auc": float("nan"),
            "average_precision": float("nan"),
            "model": None,
        }
    X_train = X_train[keep_cols].astype(float)
    X_test = X_test[keep_cols].astype(float)

    if X_train.isnull().any().any() or X_test.isnull().any().any():
        raise ValueError("Model matrix still contains missing values.")

    X_train = sm.add_constant(X_train, has_constant="add")
    X_test = sm.add_constant(X_test, has_constant="add")

    try:
        model = sm.Logit(y_train, X_train).fit(disp=False)
    except ValueError as verr:
        print(f"Model fitting failed due to value error: {verr}")
        return {
            "auc": float("nan"),
            "average_precision": float("nan"),
            "model": None,
        }
    except np.linalg.LinAlgError as linalg_err:
        print(f"Model fitting failed due to linear algebra error: {linalg_err}")
        return {
            "auc": float("nan"),
            "average_precision": float("nan"),
            "model": None,
        }

    preds = model.predict(X_test)

    metrics = {
        "auc": roc_auc_score(y_test, preds),
        "average_precision": average_precision_score(y_test, preds),
        "model": model,
    }
    return metrics

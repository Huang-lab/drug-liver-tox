"""The package and proteomics subpackage must import, and config's module-level tables must build."""

import importlib

import pandas as pd


def test_package_imports_and_exports_resolve():
    pkg = importlib.import_module("drug_liver_toxicity")
    expected_top = {
        "build_drug_cohort",
        "define_liver_toxicity_outcome",
        "resolve_drug_concept_ids",
        "resolve_drug_concept_ids_for_name",
        "resolve_lab_measurement_concept_ids",
        "resolve_lab_measurement_concept_ids_for_name",
        "resolve_liver_condition_concept_ids",
        "resolve_liver_condition_concept_ids_for_name",
        "run_baseline_model",
    }
    assert set(pkg.__all__) >= expected_top
    for name in pkg.__all__:
        assert hasattr(pkg, name), name

    prot = importlib.import_module("drug_liver_toxicity.proteomics")
    expected_prot = {
        "ProteomicsConfig",
        "ProteomicsColumns",
        "ManifestColumns",
        "load_npx_normalized",
        "load_manifest",
        "load_batch_parquet",
        "build_wide_matrix",
        "link_to_cohort",
        "run_qc",
        "qc_summary",
    }
    assert set(prot.__all__) >= expected_prot
    for name in prot.__all__:
        assert hasattr(prot, name), name


def test_measurement_units_table_has_one_unit_per_row():
    config = importlib.import_module("drug_liver_toxicity.config")
    df = config.MEASUREMENT_UNITS_DF
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["lab_name", "unit_name"]
    assert set(df["lab_name"]) == {"alt", "ast", "bilirubin", "alp", "ggt"}
    assert set(df["lab_name"]) == set(config.NEASUREMENT_UNITS)
    assert all(isinstance(unit, str) for unit in df["unit_name"])
    assert len(df) == sum(len(units) for units in config.NEASUREMENT_UNITS.values())

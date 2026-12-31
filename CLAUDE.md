# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`drug_liver_toxicity` is a reusable Python package for building a drug-exposure cohort from
OMOP-CDM data and testing whether liver toxicity is associated with a target drug (default:
duloxetine). The pipeline resolves concept IDs, builds an exposed cohort, defines a liver
toxicity outcome from lab values, and fits a baseline logistic model. It is written to run
against BigQuery (All of Us / ResearchAllOfUs OMOP extracts) but the SQL helpers also accept
SQLAlchemy and sqlite connections.

## Environment

- Python 3.10 virtualenv in `venv_lt/`. Activate with `source venv_lt/bin/activate` or
  `source ve`.
- Install editable with dependencies: `pip install -e .` (deps: pandas, numpy, statsmodels,
  scikit-learn, pyarrow, declared in `pyproject.toml`). `pyarrow` is needed to read the
  per-batch Olink parquet files in the proteomics subpackage.
- Dev tooling (ruff, pre-commit, nbstripout, pytest) is referenced by `.pre-commit-config.yaml`
  but there is no `[dev]` extra in `pyproject.toml` yet — install those tools manually.

## Commands

- Run tests: `pytest` (config in `.vscode/settings.json` points pytest at `tests/`).
- Lint/format: `ruff check --fix` and `ruff format` (also wired as pre-commit hooks).
- Repo hygiene: `./scripts/check_hygiene.sh` (secrets, large files, machine-local paths,
  notebook output, bad filenames). History scan: `./scripts/scan_history.sh`.
- Install git hooks: `pre-commit install`.

## Architecture

The package is a layered pipeline. Data flows: concept resolution → cohort → phenotype → analysis.

- `config.py` — study/cohort configuration. `StudyConfig`/`STUDY` (drug name, concept IDs,
  follow-up window) and `CohortConfig` (table names, schema/project/dataset, OMOP concept
  filters). Also holds concept-ID maps, LOINC measurement codes, lab unit aliases, and
  `LAB_ULN` (upper limits of normal). Placeholder concept IDs are meant to be replaced per study.
- `sql_runner.py` — DB-agnostic SQL layer. `execute_sql` dispatches across BigQuery clients,
  SQLAlchemy, and sqlite, returning DataFrames. `resolve_concept_ids` turns concept names into
  OMOP concept IDs (optionally including descendants via `concept_ancestor`) with vocabulary/
  domain/standard-concept filters. Plus table-name resolution and concept-mapping helpers used
  across the package.
- `drug_concepts.py` / `study_concepts.py` — build and run the concept-resolution SQL for drugs,
  liver conditions, and lab measurements (the `resolve_*_concept_ids*` functions exported from
  `__init__.py`). Combination drugs are special-cased: `amoxicillin-clavulanate` resolves via
  `_two_part_drug_sql_template`, which intersects the RxNorm ingredient-descendant graphs of both
  active ingredients instead of matching a single ingredient name.
- `cohort.py` — `build_drug_cohort` is the main entry point: resolves concepts, builds the
  exposed cohort, and applies exclusions (prior liver disease, baseline abnormal liver tests).
  Returns `(cohort_df, events_df, stats)`. `build_drug_cohort_from_dataframes` /
  `build_cohort_from_sql_tables` are alternate entry points. The baseline abnormal-liver-test
  exclusion now triggers on any value above the ULN (`> LAB_ULN[...]`) rather than the previous
  3×/2× ULN multiples.
- `phenotype.py` — `define_liver_toxicity_outcome` derives the binary outcome and outcome date
  from lab values. It now summarizes labs separately for the pre-index (baseline) and post-index
  follow-up windows (`_summarize_lab_values(group, "pre"|"post")`, prefixed `pre_*`/`post_*`
  columns) and, in non-strict mode, flags toxicity by the post-vs-pre *rise* in ALT/AST/bilirubin/ALP
  rather than by post-index absolute ULN multiples. The outcome date comes from the post-index
  threshold-crossing dates. (The old absolute-ULN rule is kept commented out for reference.)
- `analysis.py` — `prepare_analysis_dataset` (dummy-encode, impute) and `run_baseline_model`
  (statsmodels logistic regression, returns AUC / average precision / fitted model).

`sql/` holds standalone SQL templates (`01_build_exposure_cohort`, `02_define_liver_toxicity`,
`03_baseline_covariates`) for OMOP extraction, adaptable to a specific schema.

`drug_liver_toxicity/junk.py` is a scratch/experiment file, not part of the pipeline.

## Proteomics subpackage

`drug_liver_toxicity/proteomics/` implements `PROTEOMICS_ANALYSIS_PLAN.md` through **§6 (exploratory
analysis & PCA)** — associating Olink plasma proteomics (All of Us v9 NPX data) with the
`liver_toxicity` outcome. Data flow: load → link to cohort → QC → EDA/PCA. Later stages (covariates,
panel selection, per-protein association + FDR and multivariate signature §7) are **not yet
implemented**.

- `config.py` — dataclasses `ProteomicsConfig`, `ProteomicsColumns`, `ManifestColumns`. Holds the
  mounted-path layout (never commit a local path — it lives in `mounted_path`), file names for the
  harmonized NPX matrices, column maps (matching the AoU v9 release), and QC thresholds
  (sample/assay QC pass values, missingness and detection-rate cutoffs, below-LOD and NaN
  imputation methods). Section references (§5.1 etc.) point into the plan doc.
- `io.py` — pandas loaders: `load_npx_normalized` (primary input; the cross-batch harmonized
  `reps_removed` long-format matrix, one sample/participant, or the replicate-retaining
  `normalized` file), `load_manifest`, and `load_batch_parquet` (single per-LCSET-batch raw file,
  only for columns the harmonized matrix lacks, e.g. `IntraCV`/`InterCV`). All accept a `path`
  override for tests/local files.
- `matrix.py` — reshape and linkage: `build_wide_matrix` (pivot long→participants×proteins),
  `extract_sample_metadata`, `assert_unique_participants` (enforces the 1-sample/participant
  invariant), and `link_to_cohort` (inner-join cohort to protein matrix on
  `person_id == ResearchID`, returns the analysis frame plus a linkage funnel).
- `qc.py` — the §5 QC sequence: `apply_sample_qc` → `flag_missing_samples` /
  `compute_sample_missingness` → `apply_assay_qc` → `detection_filter` / `detection_rate` → pivot
  → `handle_missing` (median/mean/KNN imputation). `run_qc` orchestrates the whole sequence and
  returns a `QCResult` (QC'd wide matrix, pre-impute matrix, per-sample missingness, detection
  rates, kept assays, counts-at-each-step stats). Sample missingness is flagged but kept by default
  (drop vs keep is a sensitivity analysis); `qc_summary` / `QCResult.summary_table` give the §5.5
  counts table.
- `eda.py` — the §6 exploratory layer, operating on the QC'd wide matrix: `standardize` (per-protein
  z-score, §6.1), `run_pca` (sklearn PCA → `PCAResult` with scores/loadings/explained-variance and a
  `scree_table`, §6.2), `pca_batch_diagnostics` (per-(PC, factor) OLS quantifying how strongly each
  PC tracks a technical or biological factor — the number behind the colored PC scatter, §6.3/§6.4;
  **read `r2_adj`, not `r2`** — raw eta² rises with level count for free, so a random ~100-level
  plate column scores r2 ≈ 0.3-0.5 on a few-hundred-sample cohort; the table is sorted by `r2_adj`
  and carries BH `qval` over the whole (PC × factor) grid), `build_batch_metadata` (assembles that
  factor frame: in-matrix plate/well/analysis-ref + `kit_type`/`software_version` joined from the
  manifest, casting the nominal technical axes to `category` so a numeric plate barcode is never fit
  as a linear trend), `detect_outliers`
  (per-PC SD or Mahalanobis flagging, §6.5), and `pc_outcome_association` (logistic
  `liver_toxicity ~ PC1..PCk + covariates`, §6.6; returns `converged`, `separation_suspected` and
  `dropped_covariates`, and withholds `llr_pvalue`/`prsquared` as NaN when the fit did not converge,
  because a separated rare-outcome fit otherwise reports pseudo-R² ≈ 1 with every term at p ≈ 1).
  EDA-grade: standardization/imputation are fit on the whole matrix, not leakage-safe for the §7.2
  Q2 metric. Plotting stays in the notebook.

Tests: `tests/test_proteomics_qc.py` covers the QC/matrix/io layer and `tests/test_proteomics_eda.py`
the §6 EDA/PCA layer, both with synthetic long NPX frames.

## Notebooks

Five notebooks at the repo root are the interactive entry points: `drug_liver_toxicity_notebook`
(generic), `duloxetine_liver_toxicity_notebook` (worked example), `explore_liver_toxicity_notebook`,
`eval_liver_toxicity_notebook`, and `proteomics_liver_toxicity_notebook` (proteomics QC walkthrough).
Notebook output is stripped on commit (nbstripout + hygiene check), so commit notebooks without
stored output.

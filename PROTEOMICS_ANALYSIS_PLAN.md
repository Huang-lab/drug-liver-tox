# Proteomics × Liver Toxicity Analysis Plan

Plan for testing associations between plasma protein expression (Olink NPX) and
drug-induced liver toxicity, building on the existing `drug_liver_toxicity`
cohort/phenotype pipeline. Target data source: **All of Us (ResearchAllOfUs)
Controlled Tier Olink proteomics release (v9)**.

Status: planning document. Nothing here is implemented yet. Code lands under
`drug_liver_toxicity/proteomics/` (see [Module layout](#8-module-layout--integration)).

---

## 1. Objective

Given the cohort of drug-exposed participants already labeled with a binary
`liver_toxicity` outcome (from `cohort.py` + `phenotype.py`), identify plasma
proteins whose expression is associated with liver toxicity, and assess whether a
multi-protein signature improves prediction over baseline clinical covariates.

Two questions, kept distinct:

- **Q1 (inference):** Which individual proteins differ between
  `liver_toxicity == 1` and `== 0`, after adjusting for confounders? Per-protein
  models + multiple-testing control.
- **Q2 (prediction):** How well does a regularized multi-protein signature predict
  liver toxicity? Nested cross-validation, report AUC / average precision with CIs.

---

## 2. Critical design constraint: temporality

The All of Us Olink release is **cross-sectional** — one plasma sample per
participant (the `reps_removed` matrix), drawn at a single timepoint (enrollment
biobank sample), **not** timed to drug exposure or the toxicity event.

Consequences that must be stated in any writeup:

- This is **not** a longitudinal "protein changed after the drug" design. The
  measurable signal is a **baseline / trait-level protein profile** correlated with
  (predisposition to, or long-run presence of) liver toxicity.
- Record, per participant, the sign of `measurement_datetime(proteomics_draw)`
  relative to `index_date` (drug start) and `outcome_date` (toxicity). Expect most
  draws to precede exposure. **Stratify / sensitivity-analyze** on draw-before-vs-
  after-event; do not pool blindly.
- Reverse causation and the proteome reflecting prevalent liver disease are live
  threats — hence the prior-liver-disease and baseline-abnormal-LFT exclusions
  already in `CohortConfig` matter here and should stay on.
- Frame conclusions as **association / biomarker**, not causal effect of the drug
  on the proteome.

**Decision (made): Option A** — Q1 is the pooled "baseline proteomic signature of
participants who go on to develop (or carry) liver toxicity," using all linked
participants regardless of draw timing, with draw timing entered as a covariate and
before-vs-after windows examined only as sensitivity checks (§10.1). Chosen for power
(~50 cases, §10.2). Conclusions are framed as association/biomarker, and the sensitivity
splits guard the reverse-causation / prevalent-disease threats above.

---

## 3. Data source map (All of Us v9 Olink)

Mounted at (verify per workspace — path differs by runtime):
`…/Data from All of Us Controlled Tier/vwb-aou-datasets-controlled-v9/v9/multiomics/proteomics/`

| Path | Contents | Use here |
|---|---|---|
| `manifest.tsv` | sample → `research_id`, `PlateID`, `kit_type`, `software_version`, `genome_type`, `sample_source`, and path fields (`analysis_report_path`, `npx_tsv_path_final`, `npx_explore_path_final`). **No `LCSET` or timestamp column** (§5.3) | Link samples to `PlateID`/kit/software; locate per-plate QC PDFs |
| `npx/parquet/` | per-LCSET-batch long-format NPX + assay metrics + per-plate QC flags; **filenames** carry `LCSET-<id>` + date | Only if we need raw per-batch QC detail (`IntraCV`/`InterCV`) or to recover LCSET/date; **not** the primary analysis input |
| `npx/tsv/` | TSV mirror of parquet | CLI inspection only |
| `npx/batch_normalized/Olink_10k_aou_v9_reps_removed.tsv.gz` | cross-batch harmonized NPX, **1 sample/participant**, 127 technical replicates removed | **Primary analysis matrix** |
| `npx/batch_normalized/Olink_10k_aou_v9_normalized.tsv.gz` | harmonized NPX **with** replicates | Replicate-based reproducibility/CV checks only |
| `olink_report/*.pdf` | per-batch Olink QC reports (controls, plate maps, versions) | Manual QC review; batch-exclusion decisions |
| `pqtl/` | cis-pQTL + SuSiE credible sets | Optional: MR / causal-anchor follow-up, not core |

Platform facts to carry into methods text: Olink Explore HT/10K (~5,000 proteins);
NPX is a **relative log₂-scaled** unit (already log-space — do **not** re-log);
~10,096 samples / ~9,969 participants; 61 LCSET batches across two timepoints
(Jan–May 2024; Apr 2025 extension). Relevant NPX columns: `ResearchID`, `Assay`
(gene/protein target), `OlinkID`, `UniProt`, `Panel`, `NPX`, `SampleType`,
`AssayQC` (PASS/WARN), `SampleQC` (PASS/FAIL), plus `PlateID`/`WellID`/
`DataAnalysisRefID` and `IntraCV`/`InterCV` in the per-batch parquet files.

### Linkage to the cohort

`ResearchID` in the proteomics files == OMOP `person_id` in the cohort tables.
Join `cohort_df` (from `build_drug_cohort`) to the wide NPX matrix on
`person_id == ResearchID`. Expect a substantial drop: only ~10k of all AoU
participants have proteomics, and only a subset of those are drug-exposed. **Report
the linkage funnel** (exposed cohort → has proteomics → passes QC → analyzable) and
power accordingly — the toxicity-positive count after linkage is the binding
constraint.

---

## 4. Pipeline overview

```
build_drug_cohort ──► cohort_df (person_id, index_date, liver_toxicity,
                                  outcome_date, age, sex_at_birth, race)
                                        │
load Olink NPX ──► QC ──► wide matrix ──┤  join on person_id == ResearchID
                                        ▼
                        analysis frame (outcome + proteins + covariates + batch)
                                        │
        ┌───────────────────────────────┼───────────────────────────────┐
        ▼                               ▼                               ▼
  QC / EDA / PCA               Q1: per-protein assoc            Q2: multivariate
  (batch effects, outliers)    (FDR-controlled)                 (penalized, nested CV)
                                        │
                                        ▼
                          enrichment / pathway, sensitivity, report
```

---

## 5. Quality control

QC is layered: the vendor already did sample/assay QC and cross-batch
normalization, so **start from `reps_removed`** and apply confirmatory filters
rather than re-normalizing.

### 5.1 Sample level
- Keep `SampleQC == "PASS"`; drop `FAIL`. Log counts dropped.
- **Per-sample protein missingness.** For each sample, compute the fraction of its
  protein assays that are unusable — i.e. **below LOD** (assay ran but signal is
  indistinguishable from background; Olink flags these) **or NaN** (assay failed,
  QC-dropped, or not reported):
  `missingness(sample) = (# assays below LOD or NaN) / (total # assays)`.
  High per-sample missingness usually signals a **bad sample** (degraded plasma,
  handling/pipetting error, low input, failed plate well) rather than biology, so it
  is a sample-quality filter, distinct from the per-protein detectability filter in
  §5.2 (which is column-wise — a protein undetected across most samples).
  - Plot the per-sample missingness distribution (histogram) to see whether the
    cutoff is natural or arbitrary; carry it into the §5.5 QC summary.
  - **Flag** samples above a threshold (e.g. **>10–20%**) with a boolean
    `sample_qc_fail` column rather than deleting them outright.
  - **Decide drop vs. keep by sensitivity:** run the downstream analysis (§7)
    **both** excluding and keeping the flagged samples. If Q1 hits / Q2 performance
    are essentially unchanged, keep the samples for power; if results shift, the
    flagged samples are influential — drop them (or impute, §5.4) and **document the
    decision**. This parallels the §7.3 sensitivity set.
  - Check whether flagged samples cluster by LCSET batch / plate / timepoint (ties
    into the §5.3 batch diagnostics) — clustering points to a technical, not random,
    cause.
- Deduplicate: `reps_removed` is already 1/participant, but **assert** uniqueness of
  `ResearchID` after load — fail loudly if violated.
- Sample-type sanity: keep plasma `SampleType`; exclude controls/bridging samples.

### 5.2 Assay (protein) level
- Keep `AssayQC == "PASS"` (treat `WARN` as a sensitivity toggle).
- **Detectability filter:** drop proteins detected (above LOD) in too few samples
  (e.g. <50% detection). Below-LOD handling: keep vendor NPX if provided, else
  impute (see 5.4). Document the rule — it changes the testable protein set.
- **CV filter (optional):** using per-batch `IntraCV`/`InterCV` from the parquet
  files, flag high-variability assays.

### 5.3 Batch / technical effects
- Replicates are already removed and data cross-batch normalized, but **do not
  assume batch is gone.** Plate-level batch strata (`PlateID`/`WellID`/
  `DataAnalysisRefID`) are already in the `reps_removed` matrix (`kit_type`/
  `software_version` add more via the manifest); the named LCSET batch and the calendar
  date/wave are **not available** in `reps_removed` or the manifest — they appear only in
  the per-batch parquet/report filenames this workflow doesn't load (details in the next
  bullet). Test for residual batch structure in PCA (§6) and as a covariate (§7).
- **Where the batch-identifying fields live** (verified against the getting-started
  notebook + the `reps_removed` header; confirm exact spellings per workspace, §3):
  - **Plate-level batch strata are present in the `reps_removed` matrix itself.** The
    combined analysis TSV carries **`PlateID`** (physical plate), **`WellID`**
    (well position within the plate), and **`DataAnalysisRefID`** (analysis-batch
    reference) — in addition to the 7 columns the getting-started notebook happens to
    read. So **batch-effect diagnostics (§6) can run directly off `reps_removed`, with
    no `manifest.tsv` join required.** `PlateID`/`DataAnalysisRefID` are technical batch
    strata at a granularity **equal to or finer than** the LCSET (plate is often the
    truer unit of technical variation), which is what PCA batch-coloring and
    outlier/batch-cluster detection actually need.
  - **`OlinkID` is *not* a batch field** — it is the protein-assay identifier (a stable
    alias for `Assay`), i.e. a column-axis ID. Do not treat it as sample/run metadata.
  - **The named LCSET batch and the acquisition date/wave are *not* available in the
    files this workflow uses.** `manifest.tsv` columns (verified) are: `RID_PlateID`
    (composite sample key = `research_id`×`PlateID`), `research_id`, `PlateID`,
    `kit_type`, `software_version`, `genome_type`, `sample_source`, and three path
    fields — `analysis_report_path`, `npx_tsv_path_final`, `npx_explore_path_final`.
    There is **no `LCSET` column, no timestamp column, and the path-field *values* do
    not expose a usable LCSET/date** either. The `LCSET-<id>_..._<YYYY-MM-DD>` string
    appears only in the **per-batch parquet/report filenames** — which this workflow
    does **not** load (§5.2, §6). So treat **LCSET name and calendar date/wave as
    unavailable** unless you deliberately go read those filenames.
  - **What you *do* have for batch/technical structure** (sufficient for §6 diagnostics):
    `PlateID`, `WellID`, `DataAnalysisRefID` from `reps_removed`, plus `kit_type`
    (Explore HT vs 10K) and `software_version` from the manifest. **`DataAnalysisRefID`
    is the natural in-matrix batch grouping key**; `kit_type`/`software_version` are
    extra batch-like axes (mixed kits or pipeline versions are classic residual-batch
    sources). Color PCs by these in §6.
  - **Consequence for §7.4 — the "2024 vs 2025 wave" flag is not directly constructible**
    from `reps_removed` + manifest, because the date isn't there. Options: (a) use
    `DataAnalysisRefID` (or a coarsening of it) as the batch term instead of a calendar
    wave; or (b) if the calendar wave is genuinely needed, recover it as a **metadata-only**
    step — list the `npx/parquet/` (or `olink_report/`) filenames and parse
    `LCSET-(\d+)` / `(\d{4}-\d{2}-\d{2})` from them, then map to samples via whatever
    plate↔file crosswalk exists. **This crosswalk is unverified — do not assume the
    manifest path fields provide it; confirm in the workbench before relying on it.**
  - **`manifest.tsv` still locates the per-plate QC PDF** for the §5.3 run-level review:
    `analysis_report_path` is a pointer to that plate's `olink_report/*.pdf` (usable as a
    path even though its string may not embed LCSET/date). Group your cohort's `PlateID`s,
    look up `analysis_report_path`, and that is the set of reports to read for "batches
    contributing many cohort members."
  - **Join key = `PlateID` (or `research_id` / the `RID_PlateID` composite).**
    `reps_removed` and the manifest share `PlateID`.
  - **Granularity ≠ what you can adjust for (§7.4).** Having `PlateID`/`DataAnalysisRefID`
    does **not** license plate- or run-level dummies in the model: with ~50 cases over
    many plates/batches that means separation and huge df. These fine IDs are for PCA
    diagnostics and batch-cluster/outlier detection only; the actual model batch term stays
    a single low-df flag (§7.4) — `DataAnalysisRefID`-derived if no calendar wave is recovered.
  - Summary: plate/well/analysis-ref ⇐ **in `reps_removed`** (batch diagnostics need no
    join); `kit_type`/`software_version` ⇐ manifest; **named LCSET + date/wave are only in
    the per-batch parquet/report filenames** (not loaded here) and otherwise unavailable;
    per-plate QC PDF ⇐ manifest `analysis_report_path`; `IntraCV`/`InterCV` (§5.2) ⇐
    per-batch parquet. `OlinkID` is a protein ID, not a batch field.
- Check the two release timepoints (2024 vs 2025 wave) explicitly — reprocessing
  waves are a classic residual-batch source.
- Review a sample of `olink_report/` PDFs for batches contributing many cohort
  members; exclude any batch flagged at the run level.

### 5.4 Missing-value handling
- Decide and document one rule, applied **after** QC filtering and **before** PCA/
  modeling:
  - below-LOD → vendor value if present, else LOD/√2 or half-min per assay;
  - sporadic NaN → per-protein median/mean (the getting-started notebook uses
    column mean; median is more robust) **or** KNN impute.
- Fit any imputation on training folds only inside CV (§7.2) to avoid leakage;
  the simple global-mean fill is acceptable for EDA/PCA but not for the Q2 metric.

### 5.5 QC acceptance gate
Produce a one-page QC summary (counts at each filter, missingness histograms,
detection-rate distribution, final #samples × #proteins) and a go/no-go on sample
size for the toxicity-positive group before modeling.

---

## 6. Exploratory analysis & PCA

Operates on the QC'd **wide matrix** (rows = `ResearchID`, cols = `Assay`,
values = NPX), after missing-value handling.

1. **Standardize** proteins (z-score per assay) before PCA — NPX assays differ in
   scale/variance; unstandardized PCA is dominated by high-variance proteins.
2. **PCA** (e.g. 20 PCs). Scree / cumulative variance plot.
3. **Technical-effect diagnosis — the main point of PCA here:** color PC1–PC5
   scatter by the batch/technical axes that are actually available: **`PlateID`,
   `WellID`, `DataAnalysisRefID` straight from the `reps_removed` matrix (no join), plus
   `kit_type` and `software_version` from the manifest** (§5.3). The named LCSET batch
   and calendar date/wave are **not** in these files (they live only in the per-batch
   parquet/report filenames we don't load), so `DataAnalysisRefID` is the working
   batch-grouping key. Also overlay the per-sample SampleQC/AssayQC-warn fraction. Strong
   separation ⇒ residual batch effect ⇒ add batch covariates or apply additional
   correction (e.g. ComBat / limma `removeBatchEffect`) before Q1/Q2 — subject to the
   §7.4 limits (plate/run IDs are too high-cardinality to enter the model as dummies; the
   model term stays a single low-df batch/time flag).
4. **Biology / confounder check:** color PCs by `age`, `sex_at_birth`, genetic
   ancestry, BMI, and the `liver_toxicity` label. A visible toxicity gradient is
   encouraging but not a test; a strong age/sex gradient flags confounders to adjust.
5. **Outlier detection:** flag samples beyond e.g. ±5 SD on leading PCs or by
   Mahalanobis distance; cross-check against QC-warn samples; decide exclusion.
6. **Association of PCs with outcome:** quick logistic `liver_toxicity ~ PC1..PCk +
   covariates` to see whether global proteomic variation tracks the outcome at all.
7. Optional: UMAP/t-SNE for visualization only (not for inference).

---

## 7. Association & predictive modeling

### 7.1 Q1 — per-protein association (inference)
- **Primary testing set (given ~50 cases, see §10.2): an a-priori targeted panel**
  of hepatic-expressed / inflammation / DILI-marker proteins (~150–250 assays),
  frozen before testing — full definition in §7.5. The full ~5,000-protein scan runs
  only as a **secondary, hypothesis-generating** pass.
- Model, for each protein *p* (NPX standardized):
  `logit(P(liver_toxicity)) ~ NPX_p + age + sex_at_birth + BMI + ancestry_PC1..PC2
   (+ draw-timing binary)`.
  (Equivalently a linear model `NPX_p ~ liver_toxicity + covariates`; logistic with
  outcome as response is cleaner given the binary phenotype and rare positives.)
- **Lean adjustment set (decided, Q3) — forced by the ~50-case EPV budget (§10.2):**
  keep the protein + ~5–6 covariates so events-per-variable stays ≳7 under Firth.
  Primary set: `age`, `sex_at_birth`, **`BMI`**, and **ancestry `PC1–PC2`** (optionally
  `PC3`). Specific choices:
  - **BMI is in the primary model** — it drives both liver risk (NAFLD) and the
    inflammatory/metabolic proteins that dominate the targeted panel, so omitting it
    confounds most hits. Pull from the `measurement` table nearest `index_date` within
    a window; median-impute missing + a missingness indicator; run a no-BMI sensitivity.
  - **Use AoU genetic ancestry PCs, not self-reported `race`.** Self-reported race is a
    weak proxy for the population structure that actually confounds protein levels.
    `race` is kept for the Table 1 / descriptive summary only, not as a model term.
  - **Do not spend df on batch dummies.** Handle batch per §7.4; the default model adds
    at most a single low-df batch/time flag (the 2024-vs-2025 wave if recovered from the
    per-batch filenames, else `DataAnalysisRefID`-derived; §5.3), and only if PCA shows
    residual structure.
  - **Draw-timing** enters as one coarse binary (draw before vs. after `index_date`)
    per Option A (§10.1); if the df budget is tight, drop it from the primary model and
    rely on the §7.3 timing-split sensitivity analysis instead.
- Scaffolding note: the pipeline may be built first with the `age`/`sex_at_birth`/`race`
  already in `cohort_df`, but the **reported primary model must include BMI + ancestry
  PCs** — these are pulled from AoU, not deferred.
- **Multiple testing:** Benjamini–Hochberg FDR over the primary panel; the full-scan
  secondary pass is FDR-corrected across all ~5,000 assays and reported separately.
  Bonferroni as a conservative check. Report q-values, effect sizes (OR per SD of
  NPX), CIs.
- **Rare-outcome robustness (default in the low-case regime, §10.2):** Firth penalized
  logistic regression (bias reduction / separation) instead of plain MLE; keep
  covariate count low to hold events-per-variable ≳10. Screen every protein for
  quasi-separation. For a drug with abundant cases, plain MLE logistic is fine — decide
  per drug from the actual case count.
- Volcano plot (effect size vs −log₁₀ q). Table of FDR-significant hits.

### 7.2 Q2 — multivariate signature (prediction) — *exploratory at this sample size*
- **Explicitly exploratory (§10.2):** ~50 cases over thousands of features gives wide
  AUC/AP intervals and unstable selection; report as hypothesis-generating, not
  validated.
- Penalized logistic regression (**elastic net**; lasso as special case). **Restrict
  features to the same a-priori panel** as §7.1 (or a leakage-safe in-fold screen) to
  tame p≫n; add clinical covariates. Tree ensembles are likely to overfit here —
  include only as a secondary comparison, not the primary model.
- **Nested cross-validation:** inner loop tunes penalty (λ, α); outer loop estimates
  AUC / average precision with CIs (bootstrap / DeLong). **All preprocessing (impute,
  standardize, any batch correction) fit inside the training fold only.**
- Optionally include the clinical covariates (`age`, `sex_at_birth`, ancestry PCs,
  BMI) in the signature model as forced-in terms, so the proteins are evaluated on
  top of them. (The existing `analysis.run_baseline_model` is a separate
  cohort-level baseline and is **not** used as the comparator here.)
- Stability selection / bootstrap the elastic-net to report how often each protein
  is selected — more trustworthy than a single fit under p≫n.
- Class imbalance: use `average_precision` as primary metric (already in
  `analysis.py`), class weights, stratified folds; avoid naive oversampling leakage.

### 7.3 Sensitivity analyses
- Draw-timing strata (proteomics before vs after index / outcome).
- `AssayQC == WARN` included vs excluded; strict vs lenient detection threshold.
- Alternate `liver_toxicity` definitions (`strict_mode` in `phenotype.py`; the
  delta-vs-baseline rule currently active vs the commented ULN-multiple rule).
- With vs without batch correction; self-reported race vs genetic ancestry PCs.
- Exclusion of PCA outliers.

### 7.4 Batch correction (decided, Q4) — PCA-gated, minimal
The vendor already cross-batch-normalized `reps_removed`, and the sample structure
makes aggressive correction risky, so use the lightest touch the diagnostics justify:

1. **Diagnose first.** In the §6 PCA, quantify the variance in leading PCs explained by
   the available batch axes — `DataAnalysisRefID`/`PlateID` (in `reps_removed`) and
   `kit_type`/`software_version` (manifest). The named LCSET and the calendar 2024-vs-2025
   wave are **not** in these files (§5.3), so use them here only if you've recovered them
   from the per-batch filenames. Negligible residual structure after vendor normalization
   (the expected case) ⇒ do nothing beyond step 2.
2. **Default correction = one low-df batch flag**, ~1 df — the most plausible
   residual-batch axis. **Preferred form is the binary 2024-vs-2025 wave**, but that
   requires recovering the date from the per-batch parquet/report filenames (§5.3,
   metadata-only); **if the calendar wave isn't recovered, derive the flag from
   `DataAnalysisRefID`** (e.g. collapse run IDs into ≤2–3 groups). This is the batch term
   in the §7.1 model.
3. **Check batch–outcome confounding before correcting.** Tabulate case/control counts
   per `DataAnalysisRefID`/`PlateID` (and per wave if recovered). With ~50 cases over many
   batches (≈0–2 cases/batch), **never** adjust for the full set of batch levels
   (separation, huge df). If cases cluster in particular batches, do **not** apply
   model-based correction — report it as a limitation and lean on the low-df flag + a
   drop-imbalanced-batch sensitivity.
4. **Escalate to ComBat / limma `removeBatchEffect` only if** PCA shows material
   residual structure that is *not* outcome-confounded. Then run it **outcome-protected**
   (include `liver_toxicity` + key covariates in the model matrix so biology is
   preserved), and **inside CV folds** for Q2 to avoid leakage.

Expected landing point: vendor normalization + a single low-df batch/time flag (the
2024-vs-2025 wave if recovered from the per-batch filenames, else `DataAnalysisRefID`-
derived), no ComBat. "With vs without batch correction" stays in the §7.3 sensitivity set.

### 7.5 A-priori panel definition (decided, §10.2)
This package is **drug-agnostic** — duloxetine is only the default example
(`StudyConfig.drug_name`). The panel is therefore split into a **drug-independent core**
(reused for every drug) plus an **optional per-drug mechanistic extension** (configured
per study). Primary Q1 (and the Q2 feature set) is restricted to the resulting
pre-registered, frozen panel, **each member intersected with the actual AoU Olink
manifest** so it is confirmed on-platform. Target size **~150–250 assays**.

**Core panel (drug-independent) — `data/panel_dili_core_v1.tsv`:**
- **Liver-enriched / liver-secreted proteins** — Human Protein Atlas liver
  tissue-enriched + liver-elevated genes ∩ Olink assays. The hepatocellular core.
- **General inflammation panel** — the Olink Inflammation panel. Idiosyncratic DILI is
  frequently immune-mediated *across drugs*, so immune activation is a general prior.
- **Curated DILI / liver-injury & stress biomarkers** from the literature present on
  Olink Explore HT/10K — e.g. CK18/apoptosis, CHI3L1 (YKL-40), osteopontin (SPP1), HGF,
  FGF21, GDF15 — markers of hepatocellular injury, apoptosis, and metabolic/mitochondrial
  stress that are not specific to any one drug. Curated, then intersected with the manifest.
  (ALT/AST are enzymes, not Olink targets — they stay in the phenotype, not the panel.)

**Optional per-drug extension — `data/panel_<drug>_v1.tsv` (configured in
`ProteomicsConfig`):** proteins reflecting the *specific* drug's known/suspected
hepatotoxicity mechanism, added on top of the core when the mechanism is characterized.
Keep the union ≤ ~250 assays. Examples:
- *Duloxetine* (the default example): emphasize immune-mediated + mitochondrial stress
  markers — already largely covered by the core, so its extension is small/empty.
- Other drugs: e.g. a cholestatic-injury drug → bile-transport / cholangiocyte markers;
  a steatosis-inducing drug → NAFLD/lipid-metabolism proteins. Decided per study from
  the drug's DILI literature, **not** hardcoded here.

Process:
- **Freeze before any association testing**, per drug. The analysis panel is
  `core ∪ drug-extension`, written to a versioned file (e.g. `data/panel_<drug>_v1.tsv`
  recording the union actually used; columns: gene, `OlinkID`/`UniProt`, source,
  rationale), committed so the primary analysis stays confirmatory.
- With no characterized mechanism for a drug, the **core panel alone** is a valid,
  sensible default — the pipeline must not require a per-drug extension to run.
- Report how many panel members survive the §5 detectability/QC filter — that count is
  the effective tested set and the FDR denominator.
- The full ~5,000-protein scan remains the labeled secondary pass (§7.1).

### 7.6 Biological interpretation
- Pathway / gene-set enrichment on FDR-significant proteins (Reactome / GO / KEGG)
  via the `Assay`→`UniProt` mapping in the NPX files.
- Cross-reference hits with known DILI / hepatocellular markers (ALT/AST are enzymes,
  not Olink targets, but e.g. hepatocyte-derived and inflammation-panel proteins are
  prior-plausible).
- Optional causal anchoring with the `pqtl/` cis-pQTL + SuSiE credible sets
  (two-sample MR) to probe whether a hit is upstream vs. a consequence.

---

## 8. Module layout & integration

Follow existing package conventions (snake_case, small focused modules, config-driven,
DB-agnostic helpers, functions exported via `__init__.py`). Proposed new subpackage:

```
drug_liver_toxicity/proteomics/
  __init__.py
  config.py        # ProteomicsConfig: mounted paths, file names, QC thresholds,
                   #   covariate list, FDR alpha, core + per-drug panel paths
                   #   (drug taken from StudyConfig; mirror CohortConfig dataclass style)
  io.py            # load_manifest(), load_npx_normalized(), load_batch_parquet()
  qc.py            # apply_sample_qc(), apply_assay_qc(), detection_filter(),
                   #   handle_missing(), qc_summary()
  matrix.py        # build_wide_matrix(long_df) -> participants × proteins
                   #   link_to_cohort(cohort_df, wide_df)  (person_id == ResearchID)
  covariates.py    # pull BMI (measurement, nearest index_date) + AoU ancestry PCs
  panel.py         # load_panel(core + optional per-drug file), intersect with manifest
  eda.py           # standardize(), run_pca(), pca_batch_diagnostics(), detect_outliers()
  association.py   # per_protein_models() (Firth default) + BH/Bonferroni correction
  signature.py     # nested-CV elastic net; AUC/AP of the multi-protein signature
  enrichment.py    # optional pathway/gene-set enrichment
```

- Frozen panel artifacts (§7.5): a drug-independent `data/panel_dili_core_v1.tsv` plus,
  per study, the union actually used `data/panel_<drug>_v1.tsv` — version-bumped
  (`_v2`, …) if revised; the primary analysis cites a specific version.

- Reuse `cohort_df` from `build_drug_cohort` as the outcome/covariate source — do
  not re-derive the phenotype here.
- Keep All-of-Us-specific mounted paths out of code: put them in
  `ProteomicsConfig` (as `config.py` already isolates `index_dataset`), overrideable
  per workspace. **No machine-local absolute paths committed** (`check_hygiene.sh`
  will flag them).
- New deps likely needed, add to `pyproject.toml`: `pyarrow` (parquet),
  `scikit-learn` (already used), `statsmodels` (already used); optional
  `firthlogist`/equivalent for Firth, a Python Combat (`combat`/`neuroCombat`) if
  batch correction is adopted, and a gene-set tool (`gseapy`) for enrichment.
- A worked notebook at repo root, e.g. `proteomics_liver_toxicity_notebook.ipynb`,
  mirroring the existing notebooks; **commit stripped of output** (nbstripout +
  hygiene check).

---

## 9. Reproducibility & deliverables

- Pin: Olink release version (v9), NPX file names, QC thresholds, random seeds,
  package versions, the **drug name**, and the **frozen panel file version(s)**
  (`data/panel_dili_core_v1.tsv` + any `data/panel_<drug>_v1.tsv`, §7.5). Record the
  AoU CDR / dataset version alongside `index_dataset`.
- Deterministic seeds for PCA, CV splits, bootstrap.
- Outputs: QC summary table, PCA diagnostic figures, Q1 results table + volcano,
  Q2 ΔAUC/ΔAP table + stability-selection frequencies, enrichment table, and a
  methods writeup covering the §2 temporality caveats.
- **Controlled Tier compliance:** All of Us Controlled Tier rules apply — no raw
  participant-level proteomic/EHR data leaves the workbench; apply AoU small-cell
  suppression (counts <20) in any exported table or figure.

---

## 10. Open questions for the user

1. ~~Q1 framing~~ — **resolved: Option A (pooled).** All linked participants enter
   the per-protein association regardless of draw timing, with timing as a covariate
   and window splits as sensitivity only. Rationale and the other options in §10.1.
2. ~~Expected toxicity-positive count after linkage~~ — **resolved: ~50 cases vs.
   ~1,200 controls.** Implications worked through in §10.2; short version: genome-wide
   (~5,000-protein) FDR testing is underpowered, so **pre-filter to a targeted
   hepatic/inflammation/DILI panel** for the primary Q1, and treat Q2 as exploratory.
3. ~~Genetic ancestry PCs + BMI~~ — **resolved: pull both from AoU; they are in the
   primary model.** Lean EPV-budgeted adjustment set = `age` + `sex_at_birth` + `BMI`
   + ancestry `PC1–PC2`; self-reported `race` is descriptive-only (replaced by ancestry
   PCs). Details in §7.1.
4. ~~Batch correction appetite~~ — **resolved: PCA-gated minimal correction.** Default
   is vendor normalization + a single low-df batch/time flag (2024-vs-2025 wave if
   recovered from the per-batch filenames, else `DataAnalysisRefID`-derived; §5.3);
   escalate to outcome-protected ComBat only if PCA shows outcome-independent residual
   structure; never high-cardinality batch dummies. Full logic in §7.4.

### 10.1 Elaboration of Q1 — which draw-timing window defines the analysis set

> **Decided: Option A (pooled).** The options and trade-offs below are retained as the
> rationale; A is the primary analysis, B and C are descriptive sensitivity checks.


The AoU Olink release is one plasma sample per participant at a single timepoint
(typically the enrollment biobank draw), **not** timed to drug exposure or the
toxicity event (§2). For every linked participant we can place that draw on the
timeline relative to `index_date` (drug start) and `outcome_date` (toxicity), giving
three windows:

- **W1 — before index:** draw precedes any exposure to the drug (and therefore the
  event).
- **W2 — between index and outcome:** on-drug, before toxicity is recorded.
- **W3 — at/after outcome:** draw taken after the toxicity event (or, for controls,
  after the equivalent follow-up).

The framing choice is *which windows are eligible* for the per-protein models in
§7.1, and it trades interpretability against power.

**Prerequisite (do this before choosing):** compute the distribution of
`draw_date − index_date` and `draw_date − outcome_date` across the linked cohort,
**broken out by `liver_toxicity`**. The number of *positives* in each window is the
binding constraint and is currently unknown. In AoU the draw is usually enrollment,
so which window a person lands in is driven by whether their drug era predates or
postdates enrollment — this must be measured, not assumed.

**Options:**

- **A — Pooled "trait / baseline signature" (W1+W2+W3, timing as a covariate or
  stratum).** Maximum N and power. But it mixes causal directions: a hit may mark
  predisposition (W1), active injury (W3), or on-drug physiology (W2), and is open to
  reverse causation and to reflecting prevalent liver disease. The existing
  prior-liver-disease and baseline-abnormal-LFT exclusions in `CohortConfig` partly
  guard this, but not W3 injury effects. Requires a draw-timing covariate and a
  timing-stratified sensitivity analysis to interpret.
- **B — Pre-exposure biomarker (W1 only).** Cleanest and most clinically useful
  framing: "measurable before the drug is prescribed → who is at risk." Reverse
  causation from the event is excluded by construction. Cost is power — W1 positives
  may be few. Choose as *primary* only if W1 retains an adequate positive count.
- **C — Injury / mechanistic signature (W3, or W2+W3).** Reads out proteins tracking
  active or recent hepatic injury. Confounded by the injury itself, so it is a
  diagnostic/mechanistic lens, not a predictive biomarker. Lower priority unless the
  goal is mechanism rather than risk prediction.

**Chosen: A (pooled).** Primary analysis is the pooled "broad proteomic correlate of
toxicity" framing, with draw timing entered as a covariate and reported. Still
**compute the W1/W2/W3 timing distribution** (split by case/control) and run the
before-vs-after split as the §7.3 draw-timing sensitivity analysis — as a descriptive
robustness check on A, not a competing primary. B and C are **not** run as primary.

**Why A over B/C here:** with only ~50 cases total (§10.2), splitting by draw-timing
window leaves too few cases per window to power B or C on their own (and AoU
small-cell suppression bites below 20). Pooling preserves power; the covariate +
sensitivity split is what guards interpretation of the residual timing confound.

### 10.2 Power & sample size (per-drug; duloxetine example ~50 cases / ~1,200 controls)

**Case/control counts are per drug** and must be recomputed for each study after
linkage — the numbers below are the **duloxetine example** (`StudyConfig.drug_name`),
not fixed pipeline constants. A drug with many more cases can justify a larger (or
genome-wide) testing set and plain logistic regression; a rarer one needs the posture
below (or may be underpowered). **Re-read the case count at linkage and set the testing
set and model accordingly** — the guidance here is the default for the rare-outcome
regime, not a hardcoded choice.

For the duloxetine example — expected linked set **~50 cases, ~1,200 controls**
(~4% prevalence) — this is a rare-outcome, p≫n regime (~5,000 proteins ≫ 50 events) and
it reshapes both analyses:

- **Per-protein Q1 is the realistic analysis; the multivariate Q2 is exploratory.**
  With ~50 events, a per-protein logistic model has ~7–10 events per variable once
  covariates are included — borderline, so **Firth penalized logistic is the default,
  not an option** (§7.1), and quasi-separation must be screened.
- **Testing ~5,000 proteins is underpowered.** At ~50 cases, FDR/Bonferroni control
  across 5,000 assays only clears very large standardized effects (OR per SD roughly
  ≳3–4), which are uncommon for circulating proteins. **Primary Q1 should pre-filter
  to a targeted panel** — hepatic-expressed / inflammation-panel / prior DILI-marker
  proteins (order tens to a few hundred assays). Cutting tests ~20–50× lowers the
  detectable effect to the OR-per-SD ≈ 2 range, which strong hepatic markers can
  reach. The full ~5,000-protein scan still runs as a **secondary, hypothesis-
  generating** pass, reported as such.
- **Define the panel a priori and freeze it** before testing — **decided; full spec in
  §7.5** (union of HPA liver-enriched + Olink Inflammation + curated DILI/stress markers,
  ∩ Olink manifest, ~150–250 assays; drug-independent core + optional per-drug extension,
  frozen to `data/panel_dili_core_v1.tsv` (+ `data/panel_<drug>_v1.tsv`)).
- **Q2 (multivariate signature)** under 50 cases and thousands of features will be
  unstable: wide AUC/AP confidence intervals and high selection variance. Keep it
  **explicitly exploratory** — restrict features to the same a-priori panel (or a
  leakage-safe in-fold screen), use strong regularization, **repeated** nested CV,
  and **stability selection** to report selection frequencies rather than a single
  "signature." Do not present Q2 performance as validated.
- **Reporting/compliance:** 50 cases total is above the AoU suppression floor, but any
  stratification (timing window, sex, ancestry) can push a cell <20 and trigger
  suppression — pre-check subgroup counts before producing stratified tables (§9).

Decisions (made): (a) the targeted panel (§7.5) is the **primary** Q1 analysis set, and
(b) its definition/source is fixed up front and frozen (`data/panel_dili_core_v1.tsv` +
optional per-drug `data/panel_<drug>_v1.tsv`). The
genome-wide scan and Q2 remain in the plan but clearly labeled exploratory.

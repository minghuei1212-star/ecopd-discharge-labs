# ECOPD discharge prediction study — analysis code

**[Candidate version `v1.0.0-rc.2`](https://github.com/minghuei1212-star/ecopd-discharge-labs/releases/tag/v1.0.0-rc.2).** This repository accompanies the MIMIC-IV v3.1 study of discharge laboratory tests and 30-day return requiring admission to the same hospital after hospitalisation for code-defined COPD exacerbation. It contains source code, method specifications, code dictionaries and manufactured test fixtures. The original research data and derived individual records remain in the controlled analysis environment.

This manuscript-review revision clarifies the study endpoint and model comparisons. The analysis code and specifications are identical to those in `v1.0.0-rc.1`.

## Start with the synthetic checks

Use Python 3.11 or newer. The historical model-fitting environment used Python 3.11.17, NumPy 2.4.6 and pandas 3.0.6. The separate reporting runtime is described in `02_protocol/software_versions.json`. From the repository root:

```sh
python -m venv .venv
# Activate the venv for your shell before installing dependencies.
python -m pip install -r requirements.txt
python -B tools/check_synthetic.py
```

The test runner starts each suite in a separate interpreter so that historical modules with the same filename resolve to the correct pipeline stage. Synthetic tests cover index and label rules, temporal eligibility, fold isolation, model fitting, calibration and paired uncertainty calculations. They can run without MIMIC access. A passing test suite validates the implementation on the supplied fixtures.

## Data and analysis stages

An analyst who will use the clinical data must obtain independent authorised access to [MIMIC-IV v3.1 through PhysioNet](https://physionet.org/content/mimiciv/3.1/). Use a separate controlled working directory for **all** run folders, specifications bound to an input, verification reports, models, probabilities, bootstrap draws and intermediate or output tables. Follow each stage's input contract for compressed CSVs and manifests.

| Stage | Code | Input → output |
| --- | --- | --- |
| Eligibility and observation status | `08_upstream_sources/coverage_v001`, `endpoint_v001`, `obs_status_v002` | S1 diagnostic branches, discharge eligibility, historical ED coverage, 30-day return and linked death, and inpatient-order evidence → index and outcome audit. The index admission rule and the return definition are distinct. |
| Predictors and original partition | `08_upstream_sources/lace_baseline_v001`, `feature_extension_v001`, `training_cv_v001` | LACE-related components, laboratory values, medication and respiratory-care feasibility, and the prespecified patient partition → private training-row snapshot. The four LACE components enter the regression as separate predictors. |
| Amended cohort | `01_cohort/enrich_publication_cohort.py` | Original training-only rows, producing manifest and MIMIC hospital metadata → symmetric release-interior and first-index indicators and enriched training rows. |
| Internal evaluation | `03_src/run_publication_validation.py` | Enriched rows and frozen specification → patient-grouped out-of-fold predictions, fold-level models, census and paired patient-level refits. The principal augmented model uses creatinine, haemoglobin and bicarbonate with missingness indicators. |
| Independent checks and reference fits | `05_verification/verify_publication_results.py`, `06_release/fit_reference_models.py` | Cohort, raw metadata, fitted run and frozen specifications → independent checks of predictions, draws and aggregation. Reference fits create private fitted artifacts and use the full eligible development sample for each outcome. |
| Reporting | `06_report/` | Controlled aggregate inputs → cohort and calibration figures, descriptive tables, sensitivity contrasts and tail-count inputs to S7. |
| S6–S8 | `12_lung_revision_v004_20261128/`, `20_lung_presubmission_20261201/` | Principal-diagnosis subgroups, grouped tail counts and sensitivity contrasts. The subgroup Brier interval resamples people with fixed out-of-fold predictions. The separate numeric-values contrast uses matched model-refit draws. |

An individual can contribute several eligible index discharges. All discharges from a patient stay together during fold assignment and patient-level resampling. The recorded outcome captures a qualifying non-observation admission to the index hospital more than 0 and up to 720 hours after discharge. Observation-only encounters do not count. Admissions elsewhere are unobserved.

The primary comparison adds three laboratory values and their missingness indicators to the four-component baseline. For each test, use the latest eligible numeric result in the final 48 hours of the index stay, with both the event and storage time no later than discharge. The paired Brier difference is the augmented model's score minus the baseline score on the same eligible out-of-fold discharges. A negative difference indicates lower mean squared prediction error for the augmented model.

The historical training stage checks a trusted private refinement-run manifest. A newly computed run can have a different run identifier, timestamps or file digests. Exact historical reproduction requires the matching authorised snapshot and its manifest, or an independently reconciled reconstruction with its own documented provenance. An arbitrary raw MIMIC installation alone does not provide that historical manifest. Upstream command dependencies are documented in `08_upstream_sources/`.

## Continue from the controlled training snapshot

The commands below use POSIX shell variables for readability. Set `TRAIN_RUN` to the completed original training run, `RAW` to the MIMIC-IV v3.1 root containing `hosp`, and `WORK` to a private working directory outside this repository. Each execution creates a named run folder. Set `COHORT_RUN` and `MODEL_RUN` to the completed folder produced by the corresponding step.

```sh
python 01_cohort/enrich_publication_cohort.py \
  --source-run "$TRAIN_RUN" --raw-root "$RAW" --output-root "$WORK/cohort-runs"

python tools/bind_private_spec.py --cohort-run "$COHORT_RUN" --private-dir "$WORK/specs"
SPEC="$WORK/specs/publication_analysis_spec.json"
ENRICHED="$COHORT_RUN/private/enriched_training_rows.jsonl"
INPUT_SHA=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["expected_enriched_training_sha256"])' "$SPEC")
python 03_src/run_publication_validation.py \
  --input-jsonl "$ENRICHED" --expected-input-sha256 "$INPUT_SHA" \
  --spec "$SPEC" --output-root "$WORK/model-runs"

python 05_verification/verify_publication_results.py \
  --model-run "$MODEL_RUN" --cohort-run "$COHORT_RUN" \
  --source-train-jsonl "$TRAIN_RUN/private/train_only_source_rows.jsonl" \
  --raw-root "$RAW" --spec "$SPEC" --output "$WORK/verification.json"

# Optional full-development reference fits, after successful independent verification.
python 06_release/fit_reference_models.py \
  --input-jsonl "$ENRICHED" --expected-input-sha256 "$INPUT_SHA" \
  --analysis-spec "$SPEC" --reference-plan "$WORK/specs/reference_fit_plan.json" \
  --output-root "$WORK/reference-runs"
```

The binding step verifies the bytes of the enriched rows against two fingerprints written by their producing run. It then binds both templates to that input, pins the released model code and checks the prescribed row count. This records the provenance of the local run. To test byte identity with the authors' historical inputs, separately compare against their trusted private original manifest. Preserve the reference manifests privately. Use a new specifications directory for each run.

## Aggregate reports

After independent verification, render the aggregate tables and both figures in a fresh controlled directory:

```sh
python 06_report/build_publication_report.py \
  --cohort-dir "$COHORT_RUN" --model-dir "$MODEL_RUN" \
  --verification "$WORK/verification.json" --spec "$SPEC" --output-dir "$WORK/report"
```

Use the following command for the sample-size assumptions and first-index comparisons (S5):

```sh
python 06_report/sample_size_adequacy.py \
  --sample-summary "$WORK/report/independent_samples.json" --output-dir "$WORK/sample_size"
```

The detailed aggregate outputs include exact small-cell and threshold counts and belong in the controlled workspace. Use the S6/S7 script's disclosure-controlled tables when preparing the supplement. Manuscript-ready ordering, labels and footnotes still belong to the submitted article and supplement.

## Supplementary analyses

Use the aggregate reporting command to create `prediction_tail_diagnostics.csv` from a successful independent verification. The code uses the original primary return predictions, first-index membership, paired refit metrics and raw hospital diagnosis tables. Run these commands in this order:

```sh
export ECOPD_MIMIC_ROOT="$RAW"
export ECOPD_PUBLICATION_RUN="$MODEL_RUN"
export ECOPD_TAILS_CSV="$WORK/report/prediction_tail_diagnostics.csv"
export ECOPD_SUPPLEMENT_DIR="$WORK/supplement"
python 12_lung_revision_v004_20261128/go16_phenotype_tail.py
python 20_lung_presubmission_20261201/phenotype_performance.py
python 20_lung_presubmission_20261201/values_only_refit_contrast.py
```

The scripts write to `s6_s7/` and `s8/` beneath the controlled supplementary directory. The phenotype check verifies that the diagnostic source and original out-of-fold predictions agree with the S6 audit. For the S8 subgroup with an explicit principal exacerbation code, use the original out-of-fold risks from the four-component baseline and the model with all three values and their missingness indicators. Hold those risks fixed while resampling patients within the subgroup. Each eligible discharge contributes one squared prediction error. The full-sample S8 values-only comparison uses matched scores from the valid patient-level model refits. It compares adding the three numeric results to the baseline with the baseline alone.

## Verification of the analysis code

The export was checked using Python 3.12.16, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8. Fourteen isolated fabricated-data suites cover both historical and amended stages; several historical suites share test implementations. The six tagged primary-model source files match the historical code fingerprints. Using the released S6–S8 scripts, the authorised controlled rerun reproduced the original S6/S7 tables byte-for-byte and both S8 numerical analyses from the frozen predictions and refit draws. The S6 script fingerprint changed with the paths, as expected. A fresh refit from the original raw tables was outside this candidate verification.

## Source attribution and version

The Charlson SQL and mapping are derived from the MIT-LCP `mimic-code` project. The original MIT notice, public source URL, pinned commit and SQL fingerprint accompany the source in `08_upstream_sources/lace_baseline_v001/01_reference/`. Consult that notice for the terms applicable to those components. This candidate introduces no project-wide software licence. The tag identifies the exact repository tree. Use the release link at the top of this file to cite this review version.

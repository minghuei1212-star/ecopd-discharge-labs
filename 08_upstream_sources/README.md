# Upstream extraction and historical development

These stage-specific copies supply the inputs to the amended manuscript analysis. Run each command in an authorized environment from this directory. Use protected locations outside the checkout for the MIMIC-IV v3.1 hospital and ICU module files, run outputs, pins and manifests. Run products include clinical rows, identifiers, model predictions, local paths, timestamps and integrity metadata. Keep the complete run tree private. The original target environment and the tested source-only environment are described in the repository README.

## Build order

Each output root can contain multiple runs. Record the exact run directory for each completed step and use that directory in the next command. In the examples, variables beginning with a dollar sign refer to local shell variables the analyst sets to those directories. `RAW` contains the `hosp` and `icu` directories. `OUT` is a new or existing private work directory. Run the scripts with ordinary Python settings so historical assertions execute.

| Stage | Command (after `python -B`) | Product and checks |
| --- | --- | --- |
| Coverage | `coverage_v001/03_src/run_coverage.py --root "$RAW" --output-root "$OUT"` | Checks source follow-up and ED observations. The optional `--edstays` input is separate from the completed ED transfer episodes used for the LACE predictor. |
| Endpoints | `endpoint_v001/03_src/run_endpoints.py --root "$RAW" --coverage-run "$COVERAGE" --output-root "$OUT"` | Uses the completed coverage run to assess same-hospital return and linked death. |
| Index admission status | `obs_status_v002/03_src/run_obs_status.py --root "$RAW" --endpoint-run "$ENDPOINT" --output-root "$OUT" --mode full` | Checks hospital orders for observation-class index encounters. The full run is required for the downstream bridge. |
| Cohort and label bridge | `obs_status_v002/03_src/audit_cohort_labels.py --root "$RAW" --full-run "$OBS" --output-root "$OUT"` | Verifies frozen source and output fingerprints and creates a protected encounter-to-status checkpoint. Set the private order-count pin described below first. |
| ED-source audit | `obs_status_v002/03_src/audit_ed_discrepancies.py --root "$RAW" --bridge-run "$BRIDGE" --output-root "$OUT"` | Reconciles transfers and ED-registration proxies. This diagnostic uses the same order-count pin. |
| Four-component baseline | `lace_baseline_v001/03_src/run_lace_baseline.py --root "$RAW" --bridge-run "$BRIDGE" --output-root "$OUT"` | Writes the private frozen features, outcomes and original split for the next stage. Uses `lace_baseline_v001/02_protocol/analysis_spec.json` and the bundled Charlson source and mapping. |
| Discharge feature extraction | `feature_extension_v001/03_src/run_feature_extension.py --root "$RAW" --baseline-run "$BASELINE" --output-root "$OUT" --spec feature_extension_v001/02_protocol/extension_spec.json` | Checks laboratory, medication and ICU respiratory data availability and computes candidate features. |
| Medication refinement | `feature_extension_v001/07_med_review/run_medication_refinement.py --root "$RAW" --parent-run "$EXTENSION" --baseline-run "$BASELINE" --output-root "$OUT" --spec feature_extension_v001/02_protocol/extension_spec.json --refinement-spec feature_extension_v001/02_protocol/medication_refinement_spec.json` | Verifies the parent outputs and links eMAR and pharmacy records. Produces the private refined feature table. |
| Independent feature review | `feature_extension_v001/06_report/audit_private_outputs.py --run "$REFINED" --baseline-run "$BASELINE"` | Checks every registered output digest, reconciles feature rows with the baseline and three checkpoints, and checks discharge-time evidence for selected measurements and medications. It writes the protected review consumed in the next step. |
| Historical training CV | `training_cv_v001/03_src/run_training_cv.py --source-run "$REFINED" --spec "$CV_SPEC" --input-provenance "$CV_PIN" --output-root "$OUT"` | Requires an independently reviewed feature run and a trusted input pin. Uses only the original training partition and writes the source rows used by `../01_cohort/enrich_publication_cohort.py`. |

## Private reproducibility inputs

**Order counts.** Set the environment variable `ECOPD_POE_COUNTS` to a trusted, separately frozen JSON document with a `status_counts` object. Its four keys are `inpatient_order_supported`, `confirmed_observation_only`, `unknown` and `conflict`. Values must be nonnegative integers totaling the frozen observation-admit denominator. The original independently retained `02_poe_evidence.json` provides this schema. The bridge compares these private expectations with a full audit and recalculated encounter-level classifications. The published-package configuration omits descriptive outcome counts from the historical LACE specification. These fields are unused by the fitting code.

**Training run pin.** Copy the CV specification to a controlled location, set the shell variable `CV_SPEC` to this copy and populate `source_feature_run` with the run identifier from the independently retained private record. The release template uses a required-value marker. `CV_PIN` is the approved private feature-source provenance JSON. Its required fields are `source_run_id`, `source_feature_sha256`, `source_run_status_sha256` and `expected_all_index_rows`. A run ID alone cannot verify the file contents. The driver verifies the feature and status digests against this pin, validates the prescribed row count, and rechecks by the end of fitting. Existing private deployments can also keep the pin beside their private specification under `input_provenance.json`.

**Independent feature review.** The historical CV driver reads `06_independent_quality_review.json` inside the authorized refined run. It requires a passing independent review of the original labels, splits, cohorts and features. Run the bundled independent audit command on the protected baseline and refined tables before releasing a run for CV. Its procedure-event checks rely on the extraction rules and synthetic tests rather than a second full raw-table scan. A missing review or trusted pin blocks verification of the historical run. Preserve separately archived records when checking the original analysis. For a newly authorized extraction, prospectively record its own review, private pins and the actual run IDs in a private copy of `training_cv_v001/02_protocol/cv_analysis_spec.json`; retain the new run lineage separately. Keep the actual run identifiers with the controlled records.

**Source integrity.** Some stages verify the exact source bytes of their parent run. Keep a preexisting run with its original code snapshot, or regenerate successive stages consistently using this distribution. Running a modified stage against an old manifest can legitimately fail its provenance check. The historical LACE mapping and original third-party MIT license are in `lace_baseline_v001/01_reference/`. The two digests in the solver provenance file are reproducible from the two bundled solver source files.

## Test without real data

From this directory run `python -B -m unittest discover -s DIRECTORY -p 'test_*.py'` in a separate Python process for each directory below. The modules share some historical import names, so separate processes matter. The tests use fabricated records or public code dictionaries.

| Directory | Tests |
| --- | ---: |
| `coverage_v001/03_src` | 1 |
| `endpoint_v001/03_src` | 5 |
| `obs_status_v002/03_src` | 29 |
| `lace_baseline_v001/03_src` | 55 |
| `feature_extension_v001/03_src` | 70 |
| `feature_extension_v001/07_med_review` | 27 |
| `training_cv_v001/03_src` | 65 |

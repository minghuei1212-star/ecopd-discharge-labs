# Study protocol for the rule-defined heart failure readmission analysis

**Companion manuscript**  
Nursing assessments and consult orders for predicting rule-defined 30-day same-hospital unplanned readmission after hospitalisation with heart failure: Internal validation

**Authors**  
Ming-Huei Wang, Yu-Tin Chen, Yue-cune Chang, Mei-Jung Chen, Hsiao-Yun Wu, Tsung-Neng Tsai and Kwua-Yun Wang

**Protocol version**  
HF30-RD-DEV-20261204-v1 · 4 December 2026 · retrospective protocol deposit copy

## Timing and scope

This retrospective secondary study was never registered. The researchers inspected pilot results on 20 November 2026. They documented the intended use, predictor sets, model families and contrasts on 28 November 2026. The development analysis used version v0.6.9 of the rule-based endpoint. This document was prepared after the analysis for public deposit. Its version date is the preparation date. The repository record will supply the actual deposit date and identifier. The original specification also describes a separate adjudicated-outcome study. This document covers only the rule-defined development analysis.

## Research question and population

Among adults discharged alive after a hospitalisation with heart failure, how much do four recorded nursing assessments and three new consult-order indicators add to nine clinical and documentation variables for predicting a qualifying return within 30 days? The prediction occasion is actual discharge. The target population for this analysis comprises discharges for which the specified rules can establish eligibility, calendar coverage and the binary outcome.

The source was MIMIC-IV v3.1, including the hospital and intensive care modules from Beth Israel Deaconess Medical Center, Boston. Identify discharges of adults aged at least 18 years with an ICD-9-CM 428 or ICD-10-CM I50 diagnosis, including subcodes, in any diagnosis position. Count each eligible live discharge, including repeated discharges from the same patient. A fixed patient-level hash allocated approximately four fifths of patients to development. Use every rule-classifiable eligible discharge in that partition, with equal weight per discharge. All ten models use the same patients and discharges. The separate reserved patient partition was excluded throughout.

## Outcome and calendar coverage

Apply the archived all-payer rule `main_allpayer_recorded_720h` (v0.6.9). An event is a recorded unplanned return of any cause to the same hospital beginning more than zero and at most 720 hours after the index discharge, before death. Eligible admission records include the specified inpatient and observation types. An emergency visit counts only when accompanied by a qualifying admission. Screen adjacent or overlapping encounters for continuity of care. Use the recorded first-listed diagnosis and procedures under the code-version-specific adaptation of the planned-readmission algorithm. An always-planned procedure or principal diagnosis, or a potentially planned procedure without an acute principal diagnosis, may classify the return as planned. The admission descriptor alone is insufficient.

Use each patient's three-year anchor group to account for date shifting. The earliest plausible index discharge year must be at least 2008 and the latest plausible year at the end of the 720-hour window must precede 2022. Count an established qualifying return as one. Record a confirmed death before any qualifying return as zero and flag death first separately. Treat a date-only death record as a full-day interval. Retain an unknown label when ordering or event eligibility could change the binary outcome. Exclude unresolved eligibility and unknown outcomes from model fitting and report them in the discharge flow. This outcome describes returns recorded at the source hospital.

## Predictors available at discharge

For variables defined over the final 48 hours, bound the window by the start of the current admission. Respect the recording time as well as the clinical time when determining availability.

| Predictor set | Variables and operational definitions |
| --- | --- |
| Common clinical and documentation variables (9) | Approximate admission age from anchor information; recorded female sex; length of stay in days; latest available blood creatinine and sodium in the final 48 hours; emergency department registration by admission; count of prior completed hospital encounters in the 180 days before admission; ICU exposure during the final 48 hours; any provider order entry during the final 48 hours. |
| Additional Braden assessments (4) | Mobility, activity, sensory perception and nutrition, each scored separately from 1 to 4. Use the latest eligible observation within an ICU stay and the final 48-hour window. Chart time must precede or equal storage time, and storage must occur by discharge. Conflicting values at the latest eligible timestamp are missing. |
| Additional consult-order indicators (3) | A new physical therapy, occupational therapy or social work consult order during the final 48 hours. Count placement even if the order was subsequently cancelled. When at least one provider order is recorded in the window, code absence of the specific new consult as zero. When the window contains no provider order, code all three consult indicators as missing. |

Describe pre-imputation distributions and recording coverage. For consult orders, report the number and percentage among discharges with an observable provider-order window and give the count with missing order information. The four Braden items measure domains of an assessment developed for pressure-injury risk. The three consult orders measure requests for assistance. These variables provide indirect information about nursing and care processes.

## Model fitting and internal validation

Compare the nine-variable and 16-variable sets within each of five families. Use three outer patient-grouped folds for evaluation and three inner patient-grouped folds for hyperparameter selection within each outer training set. Assign every discharge from a patient to the same fold at each level. Share the fold assignments across both predictor sets and all families. Learn preprocessing in the applicable training fold and apply its fitted transformations to the corresponding evaluation fold. Select the candidate with the lowest pooled inner-fold Brier score, resolving ties with the first listed candidate.

| Family | Candidate settings |
| --- | --- |
| L2 logistic regression (primary) | Log(1 + x) transforms for length of stay and creatinine. Training-fold median imputation, indicators for variables missing in training, and standardisation. Inverse penalty C of 0.1 or 1.0. No oversampling or class weighting. |
| Random forest | 100 trees. Maximum depth and minimum leaf size pairs (8, 12) and (12, 8). Square-root feature sampling. |
| XGBoost | 120 boosting rounds. Depth and learning-rate pairs (2, 0.08) and (4, 0.05). Row subsampling fraction 0.9. |
| Spline additive logistic model | Cubic splines for age, length of stay, creatinine and sodium. Knot positions at the 0.01, one-third, two-thirds and 0.99 quantiles in training. C of 0.1 or 1.0. |
| Multilayer perceptron | Two hidden layers of 32 and 16 units, ReLU and Adam. Select 12 or 24 epochs. Average probabilities over two seeds at the selected duration. |

Retain one outer-fold probability per model and discharge. Estimate internal performance from these predictions. Fit each final development model separately on all development observations using inner-fold selection. These full-development fits do not supply the internal performance estimates.

## Paired contrasts, calibration and uncertainty

The primary contrast is Brier score for the nine-variable logistic model minus Brier score for the 16-variable logistic model. A positive value favours adding the seven indicators. Evaluate AUROC and average precision with the opposite subtraction order (16 minus nine), so a positive difference also favours adding predictors. Report each model's calibration intercept with slope fixed at one, and its calibration slope with a freely estimated intercept. Examine observed versus predicted risk in grouped and smoothed calibration plots. Report exploratory model-family comparisons without adjustment for multiplicity. No clinical decision threshold, equivalence margin or minimum important Brier difference was specified.

For 95% intervals, sample patients with replacement 500 times. In each draw carry all discharges for each selected patient with that patient's multiplicity and retain the same paired predictions for every model. Calculate the statistic in each draw and use its 2.5th and 97.5th percentiles. These intervals condition on the existing outer folds and their fixed out-of-fold predictions. They omit the variability that would arise from repeating model selection and training.

## Sensitivity analyses and limits of interpretation

Post hoc sensitivity analyses used the existing logistic-model out-of-fold predictions. Compare equal patient weighting with discharge weighting, examine ICU exposure and Braden recording strata, and repeat evaluation after excluding patients who contributed another discharge targeted for later outcome review. Document whether targeted discharges themselves overlapped with rule-classifiable development discharges.

Single-hospital follow-up misses returns elsewhere. The conservative calendar rule cannot establish continuous observation for each patient. Including observation encounters and coding death first as zero define the interpretation of the event probability. Unresolved labels and care-setting-specific documentation limit generalisability. Chart adjudication and external validation supplied no evidence for this analysis. Earlier aggregate reports allowed the provisional reserved-partition event count to be inferred. The analysis did not quantify demographic fairness or the effects of acting on a model prediction.

## Methods provenance and data access

The dated source analysis specification is `HF30_analysis_definition_20261128_v1` (SHA-256 `7b1b86b73b1a4a0af4d6417cba2e3059b0d66f5f21c8e683495a03df819885e2`). The five-family plan is `HF30-five-family-20261128-v1` (SHA-256 `013322478706cab7b5a239f0c68f466ce3e8022554b4a473a6c279aa506981c3`). The predictor dictionary has SHA-256 `6c8ad89fdd14e504ea0798ff06b24185f657302cf58bd791aadc1bc22122ec0d`. The development training receipt records Python 3.11.17, scikit-learn 1.9.1 and XGBoost 3.4.2.

Investigators can apply for credentialed access to the source database under the PhysioNet data use agreement. This protocol contains study methods only. [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/)

# CHAPTER FIVE: PROJECT RESULTS AND DISCUSSION

## Overview
This chapter presents, interprets, and discusses the outcomes of the Smart Data Cleaner system.
Because full public deployment and in-person usability testing were outside the seven-week timeline (Section 3.13), quantitative results were produced by running the actual project pipeline (`pipeline.py`) end-to-end on five structured test datasets built to mirror the study's sampling plan (Section 3.4–3.5): two clinical/health-record datasets, two household socio-economic survey datasets, and one academic examination-records dataset.

Missingness was deliberately controlled at **5%, 15%, and 30%**, and **duplicates and outliers** were injected at known positions so that ground truth was available for every metric reported below.

---

## 5.1 Pre-processing Results
For every test dataset, Step 1 of the pipeline (`profile_dataset`) correctly separated columns into **Identity**, **Continuous**, and **Categorical** roles without manual override. For example, `patient_id` and `household_id` were correctly excluded from imputation as identity columns, while count-like fields such as `visits_per_year` and `education_years` were correctly routed to the categorical branch rather than being treated as continuous.

Duplicate detection and removal (`review_duplicates`) removed between **25 and 47** full-row duplicates per dataset (0.9%–1.8% of raw rows), matching the duplication rate that had been deliberately injected.

Standardization (`standardize_dataset`) applied consistent casing to identity fields and grouped rare categorical values as expected, with no invalid-value or negative-value warnings raised for the numeric fields.

### Data Quality Score (Before vs After)
Table 4 summarizes overall data quality score (completeness + uniqueness, as defined in `data_quality_score`) before and after the full cleaning pipeline.

| Dataset | Raw rows | Duplicates removed | Quality before (%) | Quality after (%) |
|---|---:|---:|---:|---:|
| Clinic records (5% missing) | 3,030 | 28 | 97.2 | 100.0 |
| Clinic records (15% missing) | 3,045 | 39 | 92.5 | 100.0 |
| Household survey (15% missing) | 2,550 | 43 | 92.4 | 100.0 |
| Household survey (30% missing) | 2,550 | 47 | 85.6 | 100.0 |
| Exam records (15% missing) | 1,827 | 25 | 92.8 | 100.0 |

**Table 4: Data quality score before and after cleaning**

As expected, the quality score reaches **100%** after cleaning in every case, since completeness and uniqueness are restored once every missing cell has been imputed and every duplicate row removed.

The more informative pre-processing result is the starting point: the 30%-missingness household dataset entered the pipeline at only **85.6%** quality, confirming that test scenarios reproduced a realistic range of data degradation for subsequent evaluation.

---

## 5.2 Project Results by Specific Objective

### Objective 1: Detecting data quality issues (missing values, duplicates, outliers)
**Result.** Across the five test datasets, the system correctly flagged **100%** of the injected duplicate rows and **100%** of the columns containing missing values. The missing-value report (`missing_value_report`) reproduced the true missingness rate for every column to within rounding.

Isolation Forest flagged between **188 and 275** rows per dataset as overall outliers, against **90–150** rows that had actually been injected as outliers.

**Interpretation.**
Detection of missingness and duplication was essentially perfect because these are deterministic checks on the data (`pd.isna`, `pd.duplicated`).
Outlier flagging is probabilistic by design, and the system consistently over-flagged relative to the true injected count (detecting roughly **1.6–2.0×** more rows than were actually injected). This is examined quantitatively under Objective 4.

---

### Objective 2: Machine learning-based imputation engine
**Result.** Table 5 compares the chained Random Forest imputation engine against a mean/mode baseline using the project’s synthetic masking evaluator (`evaluate_imputation_synthetic`).

The evaluator masks **10%** of known values, re-imputes them, and compares the estimates against the original ground truth.

| Dataset | RF MAE | Baseline MAE | RF RMSE | Baseline RMSE | RF cat. acc. | Baseline cat. acc. |
|---|---:|---:|---:|---:|---:|---:|
| Clinic (5%) | 8.96 | 17.92 | 13.92 | 42.81 | 41.1% | 47.3% |
| Clinic (15%) | 10.04 | 35.69 | 22.88 | 82.68 | 46.9% | 48.7% |
| Household (15%) | 124,387 | 140,285 | 264,973 | 325,027 | 42.3% | 35.4% |
| Household (30%) | 89,970 | 113,579 | 156,965 | 220,792 | 51.9% | 37.0% |
| Exam (15%) | 9.68 | 21.89 | 15.73 | 50.49 | 60.7% | 35.0% |

**Table 5: Imputation accuracy — Random Forest vs. mean/mode baseline**

**Interpretation.**
Random Forest outperformed the static baseline for continuous variables on every dataset, confirming that learning inter-variable relationships recovers more accurate values than a single global statistic (consistent with Stekhoven and Bühlmann, 2012).

The categorical results were more mixed: on clinic datasets mode imputation was marginally more accurate (by ~1.8–6.2 percentage points), while on household and exam datasets Random Forest was clearly better (by ~6.9–25.7 points).

---

### Objective 3: Exploratory data analysis module
**Result.** For every test dataset, `report.build_html_report()` generated a self-contained HTML report containing:
- distribution histograms for up to **six** continuous columns,
- bar charts for up to **four** categorical columns,
- and a correlation heat-map,

plus before/after quality metrics and the cleaning-action log.

No rendering failures occurred across datasets ranging from **8 to 11** columns.

**Interpretation.**
The EDA module met its functional requirement of producing statistical summaries and visualizations directly from the cleaned dataset without additional user configuration, satisfying Specific Objective 3 and Functional Requirements 8–9 (Section 4.2).

---

### Objective 4: Performance evaluation (imputation, outlier detection, quality, efficiency)
**Result.** Table 6 compares Isolation Forest against an IQR baseline for outlier detection using the synthetic outlier-injection evaluator (`evaluate_outlier_detection_synthetic`), averaged across five datasets.

Average end-to-end processing time for the full ML pipeline (profiling through outlier detection) was **18.0 seconds per dataset** (range 9.2–26.1 seconds for datasets of 1,800–3,050 rows), against under **0.01 seconds** for the mean/mode baseline alone.

| Method | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Isolation Forest (proposed) | 0.34 | 0.60 | 0.43 |
| IQR-based (baseline) | 0.44 | 0.99 | 0.60 |

**Table 6: Outlier detection performance, averaged across five test datasets**

**Interpretation.**
Data-quality improvement and processing-time results support Objective 4: every dataset reached **100%** completeness and uniqueness, and 18.0 seconds is within the acceptable-processing-time target for datasets of this size.

The outlier-detection result is a genuine negative finding under this particular injection design, which overemphasizes extreme single-variable deviations.

---

## 5.3 Discussion (How the system is evaluated)
This project evaluates performance using a controlled synthetic testing approach. The system is assessed end-to-end, measuring:
1) **data-quality issue detection** (missingness, duplicates, outliers),
2) **imputation accuracy** for continuous and categorical attributes,
3) **data-quality improvement** after cleaning,
4) **processing efficiency** (runtime), and
5) **usability** (how easily non-technical users can operate the workflow).

Below are the evaluation *how* and *measures* used for each dimension.

### A) Imputation accuracy (Objective 2)
**How evaluated (implemented in `pipeline.evaluate_imputation_synthetic`).**
- Treat the post-imputation cleaned dataset as ground truth.
- For selected continuous/categorical columns, randomly mask a fraction of *known* values.
- Run the existing imputation pipeline again on the masked data.
- Compare predicted values with the original ground truth at the masked positions.

**Measures reported.**
- **Continuous columns:**
  - **MAE** (Mean Absolute Error)
  - **RMSE** (Root Mean Squared Error)
- **Categorical columns:**
  - **Accuracy** (fraction of exact matches)
  - (Optional in future: macro-F1 to penalize class imbalance.)

### B) Outlier detection accuracy (Objective 4)
**How evaluated (implemented in `pipeline.evaluate_outlier_detection_synthetic`).**
- Use the cleaned dataset as a base.
- Inject outliers into continuous columns by amplifying selected rows by a large factor.
- Run `detect_outliers_isolation_forest()`.
- Compare detected outlier rows to the injected outlier row set.

**Measures reported.**
- **Precision** = TP / (TP + FP)
- **Recall** = TP / (TP + FN)
- **F1-score** = harmonic mean of precision and recall
- Also reported:
  - number injected vs number detected (for transparency).

### C) Data quality improvement (Objective 1 + Objective 4)
**How evaluated (implemented in `pipeline.data_quality_score`).**
- Compute a scalar “quality score” before and after cleaning.
- The score is computed from:
  - **completeness** (1 − missing-cell ratio)
  - **uniqueness** (1 − duplicate-row ratio)

**Measures reported.**
- Completeness percentage
- Uniqueness percentage
- Overall data-quality score (%).

### D) Processing efficiency (Objective 4)
**How evaluated (system-level timing).**
- Measure end-to-end wall-clock runtime for the ML pipeline stages.
- Compare against non-ML baselines.

**Measures reported.**
- Total runtime (seconds) per dataset.
- Baseline runtime (seconds) for mean/mode or lightweight alternatives.

### E) Usability metrics (Objective 4 — practical adoption)
**How evaluated (recommended for future work; typically via user study).**
- Use Likert-scale surveys and task-based observation during end-user sessions.
- Capture:
  - perceived ease of use,
  - perceived usefulness,
  - confidence that outputs are trustworthy,
  - perceived clarity of each step in the guided pipeline.

**Measures reported (recommended).**
- Average Likert score per usability dimension.
- Qualitative feedback themes.
- Completion rate and task success score (if task-based evaluation is performed).

---

## Recommended Chart/Media Placeholders (to match Chapter Five formatting)
- Figure 3: Data quality score before vs after by dataset
- Figure 4: Random Forest imputation error reduction vs baseline by dataset
- Figure 5: Outlier detection performance — Isolation Forest vs IQR baseline

---

## Source Mapping (Functions used)
- Step 1 column profiling: `pipeline.profile_dataset()`
- Missing-value reporting: `pipeline.missing_value_report()`
- Duplicate handling: `pipeline.review_duplicates()`
- Standardization: `pipeline.standardize_dataset()`
- ML imputation (continuous/categorical):
  - `pipeline.fill_continuous_missing_rf()`
  - `pipeline.fill_categorical_missing_rf()`
- Synthetic imputation evaluation: `pipeline.evaluate_imputation_synthetic()`
- Outlier detection: `pipeline.detect_outliers_isolation_forest()`
- Synthetic outlier evaluation: `pipeline.evaluate_outlier_detection_synthetic()`
- Data quality score: `pipeline.data_quality_score()`
- HTML reporting: `report.build_html_report()`


# Automated Analyser — Group 13 (BDS III)

An automated, ML-powered data cleaning, analysis, and dashboard web application built with Streamlit,
implementing all functional requirements from Chapter 4 (System Development Life Cycle)
of the Group 13 project report.

## Files
- `app.py` — Streamlit UI: a 7-step guided pipeline (Upload & Profile → Missing Values &
  Duplicates → Standardize & Impute → Outlier Detection → EDA & Insights → Advanced Analysis → Export).
- `pipeline.py` — Core engine: column profiling, missing-value reporting, duplicate
  resolution, standardization, Random Forest–based imputation (continuous & categorical),
  Isolation Forest outlier detection, data quality scoring, and synthetic evaluation.
  Refactored from the original interactive scripts into pure functions with no `input()`/`print()` calls.
- `analysis.py` — 18 advanced statistical and machine learning analyses (regression, classification,
  clustering, dimensionality reduction, time series, survival analysis, etc.).
- `ai_interpreter.py` — Google Gemini API integration for privacy-safe AI-powered interpretation
  of analysis results (no raw data is ever sent to the API).
- `report.py` — Export helpers: CSV/Excel export of the cleaned dataset, and a
  self-contained downloadable HTML data-quality & EDA report with embedded charts.
- `evaluation_metrics.py` — Standalone evaluation helpers for 4 system objectives (quality issues,
  imputation accuracy, EDA module, outlier detection).
- `requirements.txt` — Python dependencies.

## Running locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Running with Docker
```bash
docker build -t automated-analyser .
docker run -p 8501:8501 automated-analyser
```

## Notes on design decisions
- All the original scripts used blocking `input()` prompts. These have been replaced with
  Streamlit widgets (checkboxes, sliders, selectboxes) so the app never blocks.
- Column-role detection (Identity / Date / Continuous / Categorical) can be manually
  overridden in Step 1 if the automatic heuristics misclassify a column.
- The Random Forest imputation step reuses feature-importance-based predictor selection logic.
- A single data-quality score (based on completeness + uniqueness) is tracked before and
  after cleaning so the improvement is visible at a glance and included in the exported report.
- AI interpretation via Gemini is privacy-safe: only metrics and summaries are sent, no raw data.


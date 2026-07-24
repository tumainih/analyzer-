"""evaluation_metrics.py

Standalone evaluation helpers for Smart Data Cleaner.

Goal:
- Produce objective-aligned metrics for the four system objectives.
- Return JSON-serializable dicts so the app (or tests) can embed the results
  into the final HTML report.

This module does NOT perform any Streamlit UI work.

Usage (example):
    import evaluation_metrics as em
    results = em.evaluate_all_objects(raw_df, cleaned_df, profile, timing={...})

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

import pipeline as pl


def _safe_float(x: Any) -> float:
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, (int, float)):
        return float(x)
    return float("nan")


def evaluate_objective_1_quality_issues(
    df_raw: pd.DataFrame,
    df_after: pd.DataFrame,
    profile: dict,
    identity_duplicates_report: dict | None = None,
    outlier_report: dict | None = None,
) -> dict:
    """Objective 1: detect data quality issues.

    Metrics returned:
    - missingness report summary
    - duplicates summary (from report if provided)
    - outlier summary (from report if provided)
    - data quality score before/after (completeness + uniqueness)

    Note:
    This function focuses on metrics that can be computed reliably from
    the provided dataframes and/or existing pipeline reports.
    """
    q_before = pl.data_quality_score(df_raw)
    q_after = pl.data_quality_score(df_after)

    col_report_raw, row_summary_raw = pl.missing_value_report(df_raw)
    col_report_after, row_summary_after = pl.missing_value_report(df_after)

    # Missing values.
    missing_before_total = int(df_raw.isna().sum().sum())
    missing_after_total = int(df_after.isna().sum().sum())

    # Duplicates.
    full_row_dups_raw = int(df_raw.duplicated().sum())
    full_row_dups_after = int(df_after.duplicated().sum())

    duplicates_summary = {
        "full_row_duplicates_raw": full_row_dups_raw,
        "full_row_duplicates_after": full_row_dups_after,
    }
    if identity_duplicates_report:
        duplicates_summary.update({
            "full_row_duplicates_removed": identity_duplicates_report.get(
                "full_row_duplicates_removed"
            ),
            "identity_duplicates_found": identity_duplicates_report.get(
                "identity_duplicates_found"
            ),
            "identity_duplicates_resolved": identity_duplicates_report.get(
                "identity_duplicates_resolved"
            ),
        })

    # Outliers.
    outlier_summary = {
        "overall_outliers_flagged": None,
    }
    if outlier_report:
        outlier_summary.update(outlier_report)

    return {
        "objective": 1,
        "missing_values": {
            "total_missing_before": missing_before_total,
            "total_missing_after": missing_after_total,
            "missing_values_per_column_before": col_report_raw.to_dict(orient="records"),
            "missing_values_per_column_after": col_report_after.to_dict(orient="records"),
        },
        "duplicates": duplicates_summary,
        "outliers": outlier_summary,
        "data_quality_score": {
            "before": q_before,
            "after": q_after,
            "delta_overall_score": _safe_float(q_after.get("overall_score")) - _safe_float(q_before.get("overall_score")),
        },
    }


def evaluate_objective_2_imputation(
    df_raw: pd.DataFrame,
    df_after_imputation: pd.DataFrame,
    profile: dict,
    mask_fraction: float = 0.10,
    seed: int = 42,
    min_samples: int = 10,
) -> dict:
    """Objective 2: imputation accuracy.

    Uses pipeline's synthetic masking evaluator.

    Returns:
    - continuous metrics (MAE/RMSE per column and overall)
    - categorical metrics (accuracy per column and overall)
    - html_block_imputation for embedding into final HTML report
    """
    results = pl.evaluate_imputation_synthetic(
        df_before_imputation=df_raw,
        df_after_imputation=df_after_imputation,
        identity_cols=profile.get("Identity", []),
        date_cols=profile.get("Date", []),
        continuous_cols=profile.get("Continuous", []),
        categorical_cols=profile.get("Categorical", []),
        mask_fraction=mask_fraction,
        seed=seed,
        min_samples=min_samples,
    )

    # Keep only JSON-serializable pieces.
    return {
        "objective": 2,
        "metrics": {k: v for k, v in results.items() if k != "html_block"},
        "html_block": results.get("html_block"),
    }


def evaluate_objective_3_eda_module(
    profile: dict,
    df_after: pd.DataFrame,
) -> dict:
    """Objective 3: EDA module.

    Since EDA is rendered via report.build_html_report(), this function provides
    measurable artifacts that can be shown/validated in the report.

    Metrics returned:
    - number of candidate continuous/categorical columns
    - actual availability of charts inputs (non-empty subsets)

    Rendering success itself is best validated by attempting HTML generation.
    The app can do that and include a boolean flag.
    """
    cont_cols = [c for c in profile.get("Continuous", []) if c in df_after.columns]
    cat_cols = [c for c in profile.get("Categorical", []) if c in df_after.columns]

    cont_nonempty = [c for c in cont_cols if df_after[c].dropna().shape[0] > 0]
    cat_nonempty = [c for c in cat_cols if df_after[c].dropna().shape[0] > 0]

    return {
        "objective": 3,
        "eda_inputs": {
            "continuous_candidate_columns": len(cont_cols),
            "categorical_candidate_columns": len(cat_cols),
            "continuous_nonempty_columns": len(cont_nonempty),
            "categorical_nonempty_columns": len(cat_nonempty),
            "continuous_columns_list": cont_cols,
            "categorical_columns_list": cat_cols,
        },
        "eda_chart_limits_used_by_report": {
            "continuous_histograms_max": 6,
            "categorical_bars_max": 4,
        },
    }


def evaluate_objective_4_outlier_and_efficiency(
    df_after_imputation: pd.DataFrame,
    profile: dict,
    contamination: float = 0.05,
    outlier_fraction: float = 0.05,
    seed: int = 42,
    min_injected: int = 5,
    timing_seconds: float | None = None,
) -> dict:
    """Objective 4: outlier detection accuracy + efficiency.

    Uses pipeline's synthetic outlier evaluation.

    Returns:
    - precision/recall/F1
    - counts injected/detected
    - html_block_outlier for embedding
    - optional timing_seconds
    """
    results = pl.evaluate_outlier_detection_synthetic(
        df_after_imputation=df_after_imputation,
        identity_cols=profile.get("Identity", []),
        date_cols=profile.get("Date", []),
        continuous_cols=profile.get("Continuous", []),
        categorical_cols=profile.get("Categorical", []),
        contamination=contamination,
        outlier_fraction=outlier_fraction,
        seed=seed,
        min_injected=min_injected,
    )

    return {
        "objective": 4,
        "outlier_metrics": results,
        "timing": {
            "end_to_end_seconds": timing_seconds,
            "notes": "Provide total runtime measured externally in app.py (recommended).",
        },
        "html_block": results.get("html_block"),
    }


def evaluate_all_objects(
    df_raw: pd.DataFrame,
    df_after_imputation_and_outlier: pd.DataFrame,
    profile: dict,
    # Optional reports from the app (more precise than recomputation).
    outlier_report: dict | None = None,
    duplicates_report: dict | None = None,
    # Synthetic evaluation knobs
    mask_fraction: float = 0.10,
    contamination: float = 0.05,
    outlier_fraction: float = 0.05,
    seed: int = 42,
    min_samples: int = 10,
    min_injected: int = 5,
    timing_seconds: float | None = None,
) -> dict:
    """Convenience wrapper producing all Objective metrics."""

    obj1 = evaluate_objective_1_quality_issues(
        df_raw=df_raw,
        df_after=df_after_imputation_and_outlier,
        profile=profile,
        identity_duplicates_report=duplicates_report,
        outlier_report=outlier_report,
    )

    obj2 = evaluate_objective_2_imputation(
        df_raw=df_raw,
        df_after_imputation=df_after_imputation_and_outlier,
        profile=profile,
        mask_fraction=mask_fraction,
        seed=seed,
        min_samples=min_samples,
    )

    obj3 = evaluate_objective_3_eda_module(
        profile=profile,
        df_after=df_after_imputation_and_outlier,
    )

    obj4 = evaluate_objective_4_outlier_and_efficiency(
        df_after_imputation=df_after_imputation_and_outlier,
        profile=profile,
        contamination=contamination,
        outlier_fraction=outlier_fraction,
        seed=seed,
        min_injected=min_injected,
        timing_seconds=timing_seconds,
    )

    return {
        "objectives": {
            "objective_1": obj1,
            "objective_2": obj2,
            "objective_3": obj3,
            "objective_4": obj4,
        },
    }


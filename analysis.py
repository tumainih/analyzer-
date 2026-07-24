"""
analysis.py
Advanced statistical and machine learning analyses for the Automated Analyser platform.

Provides implementations for 18 analysis types (regression, classification, clustering,
dimensionality reduction, time series, etc.) that operate on the cleaned dataset.
Each analysis returns a structured dict with:
  - 'type': the analysis name
  - 'summary': human-readable summary string
  - 'details': dict with numeric metrics
  - 'html_block': optional HTML rendering for the report
  - 'chart_data': optional dict with data for plotting

Dependencies: numpy, pandas, scipy, sklearn, statsmodels
Optional: lifelines (for survival analysis)
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

# ---------------------------------------------------------------------------
# Scikit-learn imports
# ---------------------------------------------------------------------------
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, classification_report,
)

# ---------------------------------------------------------------------------
# Statsmodels imports (try/except for environments where not installed)
# ---------------------------------------------------------------------------
try:
    import statsmodels.api as sm
    from statsmodels.formula.api import ols as sm_ols
    from statsmodels.multivariate.manova import MANOVA
    from statsmodels.tsa.stattools import adfuller, acf, pacf
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    from statsmodels.stats.anova import anova_lm
    _HAS_STATSMODELS = True
except ImportError:
    _HAS_STATSMODELS = False

# ---------------------------------------------------------------------------
# Lifelines imports (optional)
# ---------------------------------------------------------------------------
try:
    from lifelines import KaplanMeierFitter, CoxPHFitter
    _HAS_LIFELINES = True
except ImportError:
    _HAS_LIFELINES = False

warnings.filterwarnings("ignore")


# ===================================================================
#  UTILITY HELPERS
# ===================================================================

def _check_enough_data(df: pd.DataFrame, min_rows: int = 10) -> str | None:
    if len(df) < min_rows:
        return f"Dataset too small ({len(df)} rows). Need at least {min_rows} rows."
    return None


def _check_target_column(df: pd.DataFrame, target: str, allow_cat: bool = True, allow_cont: bool = True, min_samples_per_class: int = 2) -> str | None:
    if target not in df.columns:
        return f"Target column '{target}' not found in dataset."
    s = df[target].dropna()
    if len(s) == 0:
        return f"Target column '{target}' has no non-null values."
    if not allow_cat and s.dtype.name == "category":
        return f"Target column '{target}' is categorical but this analysis requires a continuous target."
    if not allow_cont and s.dtype.name != "category":
        try:
            pd.to_numeric(s, errors="coerce")
            return f"Target column '{target}' is numeric but this analysis requires a categorical target."
        except Exception:
            return f"Target column '{target}' is not suitable for this analysis."
    if s.dtype.name == "category" and s.nunique() < min_samples_per_class:
        return f"Target column '{target}' has fewer than {min_samples_per_class} unique classes."
    return None


def _check_predictors(df: pd.DataFrame, predictors: list) -> str | None:
    missing = [c for c in predictors if c not in df.columns]
    if missing:
        return f"Predictor columns not found: {', '.join(missing)}"
    valid = []
    for c in predictors:
        s = df[c].dropna()
        if len(s) == 0:
            continue
        valid.append(c)
    if len(valid) == 0:
        return "No valid predictor columns with non-null data."
    return None


def _prepare_xy(df: pd.DataFrame, target: str, predictors: list) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Extract X (predictors) and y (target) with appropriate dtype handling.
    Returns (X, y, error)."""
    sub = df[predictors + [target]].dropna().copy()
    if len(sub) < 5:
        return None, None, "Not enough complete cases after dropping missing values."

    # Prepare y
    if sub[target].dtype.name == "category":
        try:
            y = sub[target].cat.codes.values.astype(float)
        except Exception:
            y = pd.factorize(sub[target].astype(str))[0].astype(float)
    else:
        y = pd.to_numeric(sub[target], errors="coerce").values
    y = y.ravel()

    # Prepare X — ensure numeric dtype to prevent PCA/FactorAnalysis "no Dtype" errors
    X = sub[predictors].copy()
    for col in X.columns:
        if X[col].dtype.name == "category":
            try:
                X[col] = X[col].cat.codes
            except Exception:
                X[col] = pd.factorize(X[col].astype(str))[0]
    X = X.select_dtypes(include=np.number).fillna(0).astype(float).values

    if X.shape[0] < 5:
        return None, None, "Not enough complete cases after encoding."
    if X.shape[1] == 0:
        return None, None, "No numeric predictors available."

    return X, y, None


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except (ValueError, TypeError):
        return float("nan")


def _safe_int(x: Any) -> int:
    try:
        return int(x)
    except (ValueError, TypeError):
        return 0


# ===================================================================
#  ANALYSIS REGISTRY
# ===================================================================

ANALYSIS_REGISTRY = {
    "Linear Regression": {
        "description": "Predict a continuous value using one predictor",
        "requires_target": True,
        "target_type": "continuous",
        "predictor_type": "continuous",
        "multiple_predictors": False,
        "function": None,  # filled below
    },
    "Logistic Regression": {
        "description": "Predict a binary categorical outcome",
        "requires_target": True,
        "target_type": "categorical",
        "predictor_type": "any",
        "multiple_predictors": True,
        "function": None,
    },
    "ANOVA (Analysis of Variance)": {
        "description": "Compare means of 3+ groups",
        "requires_target": True,
        "target_type": "continuous",
        "predictor_type": "categorical",
        "multiple_predictors": False,
        "function": None,
    },
    "MANOVA (Multivariate ANOVA)": {
        "description": "Compare groups using multiple continuous outcomes",
        "requires_target": False,
        "target_type": "continuous_multi",
        "predictor_type": "categorical",
        "multiple_predictors": False,
        "function": None,
    },
    "Time Series Analysis": {
        "description": "Analyze and forecast data over time",
        "requires_target": True,
        "target_type": "continuous",
        "predictor_type": "date",
        "multiple_predictors": False,
        "function": None,
    },
    "Multiple Linear Regression": {
        "description": "Predict one continuous outcome using several predictors",
        "requires_target": True,
        "target_type": "continuous",
        "predictor_type": "any",
        "multiple_predictors": True,
        "function": None,
    },
    "Generalized Linear Models (GLMs)": {
        "description": "Extend linear regression to non-normal outcomes",
        "requires_target": True,
        "target_type": "any",
        "predictor_type": "any",
        "multiple_predictors": True,
        "function": None,
    },
    "Mixed Effects Models": {
        "description": "Analyze repeated or hierarchical data",
        "requires_target": True,
        "target_type": "continuous",
        "predictor_type": "any",
        "multiple_predictors": True,
        "function": None,
    },
    "Survival Analysis": {
        "description": "Analyze time until an event occurs",
        "requires_target": False,
        "target_type": "special",
        "predictor_type": "any",
        "multiple_predictors": True,
        "function": None,
    },
    "Cluster Analysis (K-Means)": {
        "description": "Group similar observations",
        "requires_target": False,
        "target_type": None,
        "predictor_type": "any",
        "multiple_predictors": True,
        "function": None,
    },
    "Principal Component Analysis (PCA)": {
        "description": "Reduce the number of variables",
        "requires_target": False,
        "target_type": None,
        "predictor_type": "continuous",
        "multiple_predictors": True,
        "function": None,
    },
    "Factor Analysis (EFA)": {
        "description": "Identify latent factors",
        "requires_target": False,
        "target_type": None,
        "predictor_type": "continuous",
        "multiple_predictors": True,
        "function": None,
    },
    "Discriminant Analysis": {
        "description": "Classify observations into known groups",
        "requires_target": True,
        "target_type": "categorical",
        "predictor_type": "continuous",
        "multiple_predictors": True,
        "function": None,
    },
    "Decision Trees": {
        "description": "Classification or regression tree",
        "requires_target": True,
        "target_type": "any",
        "predictor_type": "any",
        "multiple_predictors": True,
        "function": None,
    },
    "Random Forest": {
        "description": "Ensemble prediction model",
        "requires_target": True,
        "target_type": "any",
        "predictor_type": "any",
        "multiple_predictors": True,
        "function": None,
    },
    "Support Vector Machine (SVM)": {
        "description": "Classification or regression with kernel trick",
        "requires_target": True,
        "target_type": "any",
        "predictor_type": "any",
        "multiple_predictors": True,
        "function": None,
    },
    "Neural Networks / MLP": {
        "description": "Multi-layer perceptron for complex tasks",
        "requires_target": True,
        "target_type": "any",
        "predictor_type": "any",
        "multiple_predictors": True,
        "function": None,
    },
    "ARIMA / SARIMA": {
        "description": "Time-series forecasting",
        "requires_target": True,
        "target_type": "continuous",
        "predictor_type": "date",
        "multiple_predictors": False,
        "function": None,
    },
}


# ===================================================================
#  ANALYSIS IMPLEMENTATIONS
# ===================================================================

def run_linear_regression(
    df: pd.DataFrame, target: str, predictor: str, **kwargs
) -> dict:
    """Simple linear regression: one continuous predictor, one continuous target."""
    err = _check_enough_data(df)
    if err:
        return {"type": "Linear Regression", "error": err}
    err_c = _check_target_column(df, target, allow_cat=False)
    if err_c:
        return {"type": "Linear Regression", "error": err_c}
    if predictor not in df.columns:
        return {"type": "Linear Regression", "error": f"Predictor '{predictor}' not found."}

    X, y, err_xy = _prepare_xy(df, target, [predictor])
    if err_xy:
        return {"type": "Linear Regression", "error": err_xy}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    gradient = float(model.coef_[0])
    intercept = float(model.intercept_)

    summary = (
        f"Linear Regression: {target} ~ {predictor}\n"
        f"Coefficient (slope): {gradient:.4f}, Intercept: {intercept:.4f}\n"
        f"R² = {r2:.4f}, MAE = {mae:.4f}, RMSE = {rmse:.4f}"
    )
    html = f"""
    <p><b>Linear Regression: {target} ~ {predictor}</b></p>
    <p>Coefficient (slope): {gradient:.4f} | Intercept: {intercept:.4f}</p>
    <p>R² = {r2:.4f} | MAE = {mae:.4f} | RMSE = {rmse:.4f}</p>
    """
    return {
        "type": "Linear Regression",
        "summary": summary,
        "details": {
            "coefficient": gradient,
            "intercept": intercept,
            "r2": r2,
            "mae": mae,
            "rmse": rmse,
            "n_train": len(X_train),
            "n_test": len(X_test),
        },
        "html_block": html,
        "chart_data": {
            "chart_type": "scatter",
            "x_label": predictor,
            "y_label": target,
        },
    }


def run_logistic_regression(
    df: pd.DataFrame, target: str, predictors: list, **kwargs
) -> dict:
    """Binary logistic regression."""
    err = _check_enough_data(df)
    if err:
        return {"type": "Logistic Regression", "error": err}
    err_c = _check_target_column(df, target, allow_cat=True, allow_cont=False)
    if err_c:
        return {"type": "Logistic Regression", "error": err_c}

    target_series = df[target].dropna()
    nunique = target_series.nunique()
    if nunique != 2:
        return {"type": "Logistic Regression", "error": f"Target must be binary (2 classes), found {nunique}."}

    err_p = _check_predictors(df, predictors)
    if err_p:
        return {"type": "Logistic Regression", "error": err_p}

    X, y, err_xy = _prepare_xy(df, target, predictors)
    if err_xy:
        return {"type": "Logistic Regression", "error": err_xy}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()

    summary = (
        f"Logistic Regression: {target} ~ {len(predictors)} predictors\n"
        f"Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}"
    )
    html = f"""
    <p><b>Logistic Regression: {target}</b></p>
    <p>Predictors: {', '.join(predictors)}</p>
    <p>Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}</p>
    <p>Confusion Matrix: {cm}</p>
    """
    return {
        "type": "Logistic Regression",
        "summary": summary,
        "details": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "num_classes": nunique,
        },
        "html_block": html,
    }


def run_anova(
    df: pd.DataFrame, target: str, group_col: str, **kwargs
) -> dict:
    """One-way ANOVA comparing means across groups."""
    err = _check_enough_data(df)
    if err:
        return {"type": "ANOVA", "error": err}
    err_c = _check_target_column(df, target, allow_cat=False)
    if err_c:
        return {"type": "ANOVA", "error": err_c}

    sub = df[[target, group_col]].dropna()
    if sub[group_col].nunique() < 2:
        return {"type": "ANOVA", "error": "Group column must have at least 2 unique groups."}

    groups = [sub.loc[sub[group_col] == g, target].values for g in sub[group_col].unique()]
    groups = [g for g in groups if len(g) > 1]
    if len(groups) < 2:
        return {"type": "ANOVA", "error": "Not enough groups with >1 observation."}

    f_stat, p_val = scipy_stats.f_oneway(*groups)
    means = {str(g): float(sub.loc[sub[group_col] == g, target].mean()) for g in sub[group_col].unique()}
    dof_between = len(groups) - 1
    dof_within = sum(len(g) for g in groups) - len(groups)

    summary = (
        f"One-way ANOVA: {target} by {group_col}\n"
        f"F({dof_between}, {dof_within}) = {f_stat:.4f}, p = {p_val:.6f}\n"
        f"Group means: {means}"
    )
    html = f"""
    <p><b>One-way ANOVA: {target} ~ {group_col}</b></p>
    <p>F({dof_between}, {dof_within}) = {f_stat:.4f}, p = {p_val:.6f}</p>
    <p>Group means: {means}</p>
    """
    return {
        "type": "ANOVA",
        "summary": summary,
        "details": {
            "f_statistic": float(f_stat),
            "p_value": float(p_val),
            "dof_between": dof_between,
            "dof_within": dof_within,
            "group_means": means,
        },
        "html_block": html,
    }


def run_manova(
    df: pd.DataFrame, dep_vars: list, group_col: str, **kwargs
) -> dict:
    """MANOVA using statsmodels."""
    if not _HAS_STATSMODELS:
        return {"type": "MANOVA", "error": "statsmodels is required for MANOVA. Install with: pip install statsmodels"}
    err = _check_enough_data(df)
    if err:
        return {"type": "MANOVA", "error": err}

    sub = df[dep_vars + [group_col]].dropna()
    if sub[group_col].nunique() < 2:
        return {"type": "MANOVA", "error": "Group column must have at least 2 unique groups."}
    if len(dep_vars) < 2:
        return {"type": "MANOVA", "error": "Need at least 2 dependent variables."}

    # Build formula
    dep_str = "+".join(dep_vars)
    formula = f"{dep_str} ~ C({group_col})"
    try:
        mva = MANOVA.from_formula(formula, data=sub)
        result = mva.mv_test()
        html = f"<p><b>MANOVA: {dep_vars} ~ {group_col}</b></p><pre>{result}</pre>"
        return {
            "type": "MANOVA",
            "summary": f"MANOVA completed for {len(dep_vars)} dependent variables by {group_col}.",
            "details": {"dep_vars": dep_vars, "group_col": group_col},
            "html_block": html,
        }
    except Exception as e:
        return {"type": "MANOVA", "error": f"MANOVA failed: {str(e)}"}


def run_time_series_analysis(
    df: pd.DataFrame, target: str, date_col: str, **kwargs
) -> dict:
    """Basic time series analysis: trend, seasonality, stationarity test."""
    if not _HAS_STATSMODELS:
        return {"type": "Time Series Analysis", "error": "statsmodels required."}
    err = _check_enough_data(df, min_rows=20)
    if err:
        return {"type": "Time Series Analysis", "error": err}
    err_c = _check_target_column(df, target, allow_cat=False)
    if err_c:
        return {"type": "Time Series Analysis", "error": err_c}

    sub = df[[target, date_col]].dropna().copy()
    if len(sub) < 20:
        return {"type": "Time Series Analysis", "error": "Need at least 20 complete observations."}

    try:
        sub[date_col] = pd.to_datetime(sub[date_col], errors="coerce")
        sub = sub.dropna().sort_values(date_col)
        sub.set_index(date_col, inplace=True)
        ts = sub[target].asfreq(pd.infer_freq(sub.index) or "D")
        ts = ts.fillna(method="ffill").fillna(method="bfill")
    except Exception as e:
        return {"type": "Time Series Analysis", "error": f"Date processing error: {str(e)}"}

    # Stationarity test
    adf_result = adfuller(ts.dropna(), autolag="AIC")
    adf_stat, adf_pval = float(adf_result[0]), float(adf_result[1])
    is_stationary = adf_pval < 0.05

    # Basic stats
    result = seasonal_decompose(ts.dropna(), model="additive", period=min(12, len(ts) // 2))
    trend = result.trend.dropna()
    seasonal = result.seasonal.dropna()

    summary = (
        f"Time Series Analysis: {target}\n"
        f"Observations: {len(ts)}, Frequency: {ts.index.inferred_freq or 'unknown'}\n"
        f"ADF Statistic: {adf_stat:.4f}, p-value: {adf_pval:.6f}\n"
        f"Stationary: {is_stationary}\n"
        f"Mean: {ts.mean():.4f}, Std: {ts.std():.4f}"
    )
    html = f"""
    <p><b>Time Series Analysis: {target}</b></p>
    <p>Observations: {len(ts)} | Frequency: {ts.index.inferred_freq or 'unknown'}</p>
    <p>ADF Test: statistic={adf_stat:.4f}, p-value={adf_pval:.6f}</p>
    <p><b>Series is {'stationary' if is_stationary else 'non-stationary'}</b></p>
    <p>Mean: {ts.mean():.4f} | Std: {ts.std():.4f}</p>
    """
    return {
        "type": "Time Series Analysis",
        "summary": summary,
        "details": {
            "n_obs": len(ts),
            "frequency": str(ts.index.inferred_freq),
            "adf_statistic": adf_stat,
            "adf_pvalue": adf_pval,
            "is_stationary": bool(is_stationary),
            "mean": float(ts.mean()),
            "std": float(ts.std()),
        },
        "html_block": html,
        "chart_data": {
            "chart_type": "line",
            "x_label": date_col,
            "y_label": target,
        },
    }


def run_multiple_linear_regression(
    df: pd.DataFrame, target: str, predictors: list, **kwargs
) -> dict:
    """Multiple linear regression with several predictors."""
    err = _check_enough_data(df)
    if err:
        return {"type": "Multiple Linear Regression", "error": err}
    err_c = _check_target_column(df, target, allow_cat=False)
    if err_c:
        return {"type": "Multiple Linear Regression", "error": err_c}
    err_p = _check_predictors(df, predictors)
    if err_p:
        return {"type": "Multiple Linear Regression", "error": err_p}
    if len(predictors) < 2:
        return {"type": "Multiple Linear Regression", "error": "Need at least 2 predictors."}

    X, y, err_xy = _prepare_xy(df, target, predictors)
    if err_xy:
        return {"type": "Multiple Linear Regression", "error": err_xy}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    coefs = {predictors[i]: float(model.coef_[i]) for i in range(len(predictors))}
    intercept = float(model.intercept_)

    summary = (
        f"Multiple Linear Regression: {target} ~ {', '.join(predictors)}\n"
        f"Coefficients: {coefs}\n"
        f"Intercept: {intercept:.4f}\n"
        f"R² = {r2:.4f}, Adj. R² = NA (use with caution)\n"
        f"MAE = {mae:.4f}, RMSE = {rmse:.4f}"
    )
    html = f"""
    <p><b>Multiple Linear Regression: {target}</b></p>
    <p>Predictors: {', '.join(predictors)}</p>
    <p>R² = {r2:.4f} | MAE = {mae:.4f} | RMSE = {rmse:.4f}</p>
    <p>Intercept: {intercept:.4f}</p>
    <p>Coefficients: {coefs}</p>
    """
    return {
        "type": "Multiple Linear Regression",
        "summary": summary,
        "details": {
            "coefficients": coefs,
            "intercept": intercept,
            "r2": r2,
            "mae": mae,
            "rmse": rmse,
            "n_train": len(X_train),
            "n_test": len(X_test),
        },
        "html_block": html,
    }


def run_glm(
    df: pd.DataFrame, target: str, predictors: list, family: str = "gaussian", **kwargs
) -> dict:
    """Generalized Linear Model using statsmodels."""
    if not _HAS_STATSMODELS:
        return {"type": "GLM", "error": "statsmodels is required for GLM."}
    err = _check_enough_data(df)
    if err:
        return {"type": "GLM", "error": err}
    err_p = _check_predictors(df, predictors)
    if err_p:
        return {"type": "GLM", "error": err_p}
    if target not in df.columns:
        return {"type": "GLM", "error": f"Target '{target}' not found."}

    from statsmodels.genmod.families import Binomial, Gaussian, Poisson

    family_map = {
        "gaussian": Gaussian(),
        "binomial": Binomial(),
        "poisson": Poisson(),
    }
    glm_family = family_map.get(family, Gaussian())

    sub = df[predictors + [target]].dropna().copy()
    if len(sub) < 10:
        return {"type": "GLM", "error": "Not enough complete cases."}

    X = sub[predictors].copy()
    for col in X.columns:
        if X[col].dtype.name == "category":
            X[col] = X[col].cat.codes
    X = sm.add_constant(X.select_dtypes(include=np.number).fillna(0))
    y = sub[target]

    if family == "binomial":
        y = (pd.to_numeric(y, errors="coerce") > y.median()).astype(int)

    try:
        model = sm.GLM(y, X, family=glm_family).fit()
        html = f"<p><b>GLM ({family} family): {target}</b></p><pre>{model.summary()}</pre>"
        return {
            "type": "GLM",
            "summary": f"GLM ({family} family): {target} ~ {len(predictors)} predictors. AIC={model.aic:.2f}",
            "details": {
                "family": family,
                "aic": float(model.aic),
                "bic": float(model.bic),
                "nobs": int(model.nobs),
                "params": {k: float(v) for k, v in model.params.items()},
            },
            "html_block": html,
        }
    except Exception as e:
        return {"type": "GLM", "error": f"GLM failed: {str(e)}"}


def run_mixed_effects(
    df: pd.DataFrame, target: str, predictors: list, group_col: str = None, **kwargs
) -> dict:
    """Mixed effects model using statsmodels MixedLM."""
    if not _HAS_STATSMODELS:
        return {"type": "Mixed Effects", "error": "statsmodels required."}
    err = _check_enough_data(df, min_rows=20)
    if err:
        return {"type": "Mixed Effects", "error": err}
    err_c = _check_target_column(df, target, allow_cat=False)
    if err_c:
        return {"type": "Mixed Effects", "error": err_c}

    if not group_col or group_col not in df.columns:
        return {"type": "Mixed Effects", "error": "A group/random-effects column is required."}

    sub = df[predictors + [target, group_col]].dropna().copy()
    if len(sub) < 20:
        return {"type": "Mixed Effects", "error": "Not enough complete cases."}
    if sub[group_col].nunique() < 3:
        return {"type": "Mixed Effects", "error": "Need at least 3 groups for mixed effects."}

    X = sub[predictors].copy()
    for col in X.columns:
        if X[col].dtype.name == "category":
            X[col] = X[col].cat.codes
    X = sm.add_constant(X.select_dtypes(include=np.number).fillna(0))
    y = sub[target]
    groups = sub[group_col]

    try:
        model = sm.MixedLM(y, X, groups=groups).fit()
        html = f"<p><b>Mixed Effects Model: {target}</b></p><pre>{model.summary()}</pre>"
        return {
            "type": "Mixed Effects",
            "summary": f"Mixed effects model: {target}. Fixed effects: {len(predictors)} predictors.",
            "details": {
                "nobs": int(model.nobs),
                "n_groups": int(model.groups),
                "aic": float(model.aic),
                "params": {k: float(v) for k, v in model.fe_params.items()},
            },
            "html_block": html,
        }
    except Exception as e:
        return {"type": "Mixed Effects", "error": f"MixedLM failed: {str(e)}"}


def run_survival_analysis(
    df: pd.DataFrame, duration_col: str, event_col: str, predictors: list = None, **kwargs
) -> dict:
    """Survival analysis using lifelines (Kaplan-Meier + optional Cox PH)."""
    if not _HAS_LIFELINES:
        return {"type": "Survival Analysis", "error": "lifelines required: pip install lifelines"}
    err = _check_enough_data(df, min_rows=15)
    if err:
        return {"type": "Survival Analysis", "error": err}
    if duration_col not in df.columns:
        return {"type": "Survival Analysis", "error": f"Duration column '{duration_col}' not found."}
    if event_col not in df.columns:
        return {"type": "Survival Analysis", "error": f"Event column '{event_col}' not found."}

    sub = df[[duration_col, event_col] + (predictors or [])].dropna().copy()
    if len(sub) < 15:
        return {"type": "Survival Analysis", "error": "Not enough complete cases."}

    duration = pd.to_numeric(sub[duration_col], errors="coerce").values
    event = pd.to_numeric(sub[event_col], errors="coerce").values

    # Kaplan-Meier
    kmf = KaplanMeierFitter()
    kmf.fit(duration, event_observed=event)
    median_survival = float(kmf.median_survival_time_) if hasattr(kmf, "median_survival_time_") else None

    html = f"<p><b>Survival Analysis</b></p>"
    html += f"<p>Observations: {len(sub)} | Events: {int(event.sum())}</p>"
    html += f"<p>Median survival time: {median_survival if median_survival else 'N/A'}</p>"

    # Cox PH if predictors provided
    cox_details = {}
    if predictors:
        try:
            df_cox = sub[[duration_col, event_col] + predictors].copy()
            for col in predictors:
                if df_cox[col].dtype.name == "category":
                    df_cox[col] = df_cox[col].cat.codes
            cph = CoxPHFitter()
            cph.fit(df_cox, duration_col=duration_col, event_col=event_col)
            html += f"<pre>{cph.summary}</pre>"
            cox_details = {"hazard_ratios": {k: float(v) for k, v in cph.hazard_ratios_.items()}}
        except Exception as e:
            html += f"<p>Cox PH failed: {str(e)}</p>"

    summary = f"Survival Analysis: {duration_col} (event: {event_col}). Median survival: {median_survival}"
    return {
        "type": "Survival Analysis",
        "summary": summary,
        "details": {
            "n_obs": len(sub),
            "n_events": int(event.sum()),
            "median_survival_time": median_survival,
            **cox_details,
        },
        "html_block": html,
    }


def run_cluster_analysis(
    df: pd.DataFrame, predictors: list, n_clusters: int = 3, **kwargs
) -> dict:
    """K-Means clustering."""
    err = _check_enough_data(df)
    if err:
        return {"type": "Cluster Analysis", "error": err}
    err_p = _check_predictors(df, predictors)
    if err_p:
        return {"type": "Cluster Analysis", "error": err_p}
    if len(predictors) < 1:
        return {"type": "Cluster Analysis", "error": "Need at least 1 predictor."}

    X, _, err_xy = _prepare_xy(df, predictors[0], predictors)
    if err_xy:
        return {"type": "Cluster Analysis", "error": err_xy}

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = model.fit_predict(X)
    inertia = float(model.inertia_)
    cluster_sizes = {int(i): int((labels == i).sum()) for i in range(n_clusters)}

    summary = (
        f"K-Means Clustering: {n_clusters} clusters from {len(predictors)} features\n"
        f"Inertia: {inertia:.2f}\n"
        f"Cluster sizes: {cluster_sizes}"
    )
    html = f"""
    <p><b>K-Means Clustering</b></p>
    <p>Clusters: {n_clusters} | Features: {len(predictors)} | Inertia: {inertia:.2f}</p>
    <p>Cluster sizes: {cluster_sizes}</p>
    """
    return {
        "type": "Cluster Analysis",
        "summary": summary,
        "details": {
            "n_clusters": n_clusters,
            "inertia": inertia,
            "cluster_sizes": cluster_sizes,
            "n_features": len(predictors),
        },
        "html_block": html,
        "chart_data": {
            "chart_type": "cluster",
            "labels": labels.tolist(),
            "n_clusters": n_clusters,
        },
    }


def run_pca(
    df: pd.DataFrame, predictors: list, n_components: int = 2, **kwargs
) -> dict:
    """Principal Component Analysis."""
    err = _check_enough_data(df)
    if err:
        return {"type": "PCA", "error": err}
    err_p = _check_predictors(df, predictors)
    if err_p:
        return {"type": "PCA", "error": err_p}
    if len(predictors) < 2:
        return {"type": "PCA", "error": "Need at least 2 predictors."}

    X, _, err_xy = _prepare_xy(df, predictors[0], predictors)
    if err_xy:
        return {"type": "PCA", "error": err_xy}

    n_comp = min(n_components, X.shape[1], X.shape[0])
    pca = PCA(n_components=n_comp, random_state=42)
    X_pca = pca.fit_transform(X)

    explained_variance = pca.explained_variance_ratio_.tolist()
    cum_variance = np.cumsum(pca.explained_variance_ratio_).tolist()
    loadings = pca.components_.tolist()

    summary = (
        f"PCA: reduced {len(predictors)} features to {n_comp} components\n"
        f"Total variance explained: {cum_variance[-1]:.2%}\n"
        f"Per-component variance: {explained_variance}"
    )
    html = f"""
    <p><b>Principal Component Analysis</b></p>
    <p>Original features: {len(predictors)} → Components: {n_comp}</p>
    <p>Explained variance per component: {[f'{v:.2%}' for v in explained_variance]}</p>
    <p>Cumulative variance: {cum_variance[-1]:.2%}</p>
    """
    return {
        "type": "PCA",
        "summary": summary,
        "details": {
            "n_components": n_comp,
            "explained_variance_ratio": explained_variance,
            "cumulative_variance": cum_variance,
            "loadings": loadings,
        },
        "html_block": html,
        "chart_data": {
            "chart_type": "scree",
            "explained_variance": explained_variance,
        },
    }


def run_factor_analysis(
    df: pd.DataFrame, predictors: list, n_factors: int = 2, **kwargs
) -> dict:
    """Factor Analysis (EFA)."""
    err = _check_enough_data(df)
    if err:
        return {"type": "Factor Analysis", "error": err}
    err_p = _check_predictors(df, predictors)
    if err_p:
        return {"type": "Factor Analysis", "error": err_p}
    if len(predictors) < 3:
        return {"type": "Factor Analysis", "error": "Need at least 3 predictors."}

    X, _, err_xy = _prepare_xy(df, predictors[0], predictors)
    if err_xy:
        return {"type": "Factor Analysis", "error": err_xy}

    n_fac = min(n_factors, X.shape[1], X.shape[0] - 1)
    fa = FactorAnalysis(n_components=n_fac, random_state=42)
    X_fa = fa.fit_transform(X)
    loadings = fa.components_.tolist()
    noise_variance = fa.noise_variance_.tolist()

    summary = (
        f"Factor Analysis: extracted {n_fac} factors from {len(predictors)} features\n"
        f"Noise variances (uniqueness): {[f'{v:.4f}' for v in noise_variance]}"
    )
    html = f"""
    <p><b>Factor Analysis (EFA)</b></p>
    <p>Features: {len(predictors)} → Factors: {n_fac}</p>
    <p>Uniquenesses (noise variance): {[f'{v:.4f}' for v in noise_variance]}</p>
    """
    return {
        "type": "Factor Analysis",
        "summary": summary,
        "details": {
            "n_factors": n_fac,
            "loadings": loadings,
            "noise_variance": noise_variance,
        },
        "html_block": html,
    }


def run_discriminant_analysis(
    df: pd.DataFrame, target: str, predictors: list, **kwargs
) -> dict:
    """Linear Discriminant Analysis."""
    err = _check_enough_data(df)
    if err:
        return {"type": "Discriminant Analysis", "error": err}
    err_c = _check_target_column(df, target, allow_cat=True, allow_cont=False, min_samples_per_class=2)
    if err_c:
        return {"type": "Discriminant Analysis", "error": err_c}
    err_p = _check_predictors(df, predictors)
    if err_p:
        return {"type": "Discriminant Analysis", "error": err_p}

    X, y, err_xy = _prepare_xy(df, target, predictors)
    if err_xy:
        return {"type": "Discriminant Analysis", "error": err_xy}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = LinearDiscriminantAnalysis()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)

    summary = (
        f"Discriminant Analysis: classifying {target}\n"
        f"Accuracy: {acc:.4f}, F1: {f1:.4f}"
    )
    html = f"""
    <p><b>Linear Discriminant Analysis</b></p>
    <p>Target: {target} | Predictors: {', '.join(predictors)}</p>
    <p>Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}</p>
    """
    return {
        "type": "Discriminant Analysis",
        "summary": summary,
        "details": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "n_train": len(X_train),
            "n_test": len(X_test),
        },
        "html_block": html,
    }


def run_decision_tree(
    df: pd.DataFrame, target: str, predictors: list, **kwargs
) -> dict:
    """Decision Tree (classifier or regressor based on target type)."""
    err = _check_enough_data(df)
    if err:
        return {"type": "Decision Tree", "error": err}
    err_p = _check_predictors(df, predictors)
    if err_p:
        return {"type": "Decision Tree", "error": err_p}

    X, y, err_xy = _prepare_xy(df, target, predictors)
    if err_xy:
        return {"type": "Decision Tree", "error": err_xy}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    is_classification = df[target].dtype.name == "category"

    if is_classification:
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        metric_str = f"Accuracy: {acc:.4f}, F1: {f1:.4f}"
        main_metric = "accuracy"
        main_value = acc
    else:
        model = DecisionTreeRegressor(random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        metric_str = f"R²: {r2:.4f}, MAE: {mae:.4f}"
        main_metric = "r2"
        main_value = r2

    n_features = X.shape[1]
    feature_importance = dict(zip([c for c in predictors if c in df.columns][:n_features],
                                  [float(v) for v in model.feature_importances_]))

    summary = f"Decision Tree ({'classification' if is_classification else 'regression'}): {target}\n{metric_str}"
    html = f"""
    <p><b>Decision Tree ({'Classification' if is_classification else 'Regression'})</b></p>
    <p>Target: {target} | Predictors: {len(predictors)} | Depth: {model.get_depth()}</p>
    <p>{metric_str}</p>
    """
    return {
        "type": "Decision Tree",
        "summary": summary,
        "details": {
            "model_type": "classification" if is_classification else "regression",
            main_metric: float(main_value),
            "n_features": n_features,
            "tree_depth": int(model.get_depth()),
            "n_leaves": int(model.get_n_leaves()),
            "feature_importance": feature_importance,
        },
        "html_block": html,
    }


def run_random_forest(
    df: pd.DataFrame, target: str, predictors: list, **kwargs
) -> dict:
    """Random Forest (classifier or regressor)."""
    err = _check_enough_data(df)
    if err:
        return {"type": "Random Forest", "error": err}
    err_p = _check_predictors(df, predictors)
    if err_p:
        return {"type": "Random Forest", "error": err_p}

    X, y, err_xy = _prepare_xy(df, target, predictors)
    if err_xy:
        return {"type": "Random Forest", "error": err_xy}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    is_classification = df[target].dtype.name == "category"

    if is_classification:
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        metric_str = f"Accuracy: {acc:.4f}, F1: {f1:.4f}"
        main_metric = "accuracy"
        main_value = acc
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        metric_str = f"R²: {r2:.4f}, MAE: {mae:.4f}"
        main_metric = "r2"
        main_value = r2

    feature_importance = dict(zip(predictors[:X.shape[1]],
                                  [float(v) for v in model.feature_importances_]))

    summary = f"Random Forest ({'classification' if is_classification else 'regression'}): {target}\n{metric_str}"
    html = f"""
    <p><b>Random Forest ({'Classification' if is_classification else 'Regression'})</b></p>
    <p>Target: {target} | Predictors: {len(predictors)} | Trees: 100</p>
    <p>{metric_str}</p>
    """
    return {
        "type": "Random Forest",
        "summary": summary,
        "details": {
            "model_type": "classification" if is_classification else "regression",
            main_metric: float(main_value),
            "n_features": X.shape[1],
            "n_estimators": 100,
            "feature_importance": feature_importance,
        },
        "html_block": html,
    }


def run_svm(
    df: pd.DataFrame, target: str, predictors: list, **kwargs
) -> dict:
    """Support Vector Machine (SVC or SVR)."""
    err = _check_enough_data(df)
    if err:
        return {"type": "SVM", "error": err}
    err_p = _check_predictors(df, predictors)
    if err_p:
        return {"type": "SVM", "error": err_p}

    X, y, err_xy = _prepare_xy(df, target, predictors)
    if err_xy:
        return {"type": "SVM", "error": err_xy}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    is_classification = df[target].dtype.name == "category"

    if is_classification:
        model = SVC(kernel="rbf", random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        metric_str = f"Accuracy: {acc:.4f}, F1: {f1:.4f}"
        main_metric = "accuracy"
        main_value = acc
    else:
        model = SVR(kernel="rbf")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        metric_str = f"R²: {r2:.4f}, MAE: {mae:.4f}"
        main_metric = "r2"
        main_value = r2

    summary = f"SVM ({'classification' if is_classification else 'regression'}): {target}\n{metric_str}"
    n_support_vectors = int(len(getattr(model, 'support_', [])))
    html = f"""
    <p><b>Support Vector Machine ({'Classification' if is_classification else 'Regression'})</b></p>
    <p>Target: {target} | Predictors: {len(predictors)} | Kernel: RBF</p>
    <p>{metric_str}</p>
    <p>Support vectors: {n_support_vectors}</p>
    """
    return {
        "type": "SVM",
        "summary": summary,
        "details": {
            "model_type": "classification" if is_classification else "regression",
            "kernel": "rbf",
            "n_support_vectors": n_support_vectors,
            main_metric: float(main_value),
        },
        "html_block": html,
    }


def run_neural_network(
    df: pd.DataFrame, target: str, predictors: list, **kwargs
) -> dict:
    """Neural Network (MLP classifier or regressor)."""
    err = _check_enough_data(df, min_rows=30)
    if err:
        return {"type": "Neural Network", "error": err}
    err_p = _check_predictors(df, predictors)
    if err_p:
        return {"type": "Neural Network", "error": err_p}

    X, y, err_xy = _prepare_xy(df, target, predictors)
    if err_xy:
        return {"type": "Neural Network", "error": err_xy}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    is_classification = df[target].dtype.name == "category"

    if is_classification:
        model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        metric_str = f"Accuracy: {acc:.4f}, F1: {f1:.4f}"
        main_metric = "accuracy"
        main_value = acc
    else:
        model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        metric_str = f"R²: {r2:.4f}, MAE: {mae:.4f}"
        main_metric = "r2"
        main_value = r2

    summary = (
        f"Neural Network (MLP, {'classification' if is_classification else 'regression'}): {target}\n"
        f"Layers: (64, 32) | {metric_str}\n"
        f"Iterations: {model.n_iter_}"
    )
    html = f"""
    <p><b>Neural Network / MLP ({'Classification' if is_classification else 'Regression'})</b></p>
    <p>Target: {target} | Predictors: {len(predictors)}</p>
    <p>Hidden layers: (64, 32) | Activation: ReLU</p>
    <p>{metric_str} | Iterations: {model.n_iter_}</p>
    """
    return {
        "type": "Neural Network",
        "summary": summary,
        "details": {
            "model_type": "classification" if is_classification else "regression",
            "hidden_layers": "(64, 32)",
            "iterations": int(model.n_iter_),
            "loss": float(model.loss_) if hasattr(model, "loss_") else None,
            main_metric: float(main_value),
        },
        "html_block": html,
    }


def run_arima(
    df: pd.DataFrame, target: str, date_col: str, order: tuple = (1, 1, 1), **kwargs
) -> dict:
    """ARIMA time series forecasting."""
    if not _HAS_STATSMODELS:
        return {"type": "ARIMA", "error": "statsmodels required for ARIMA."}
    err = _check_enough_data(df, min_rows=30)
    if err:
        return {"type": "ARIMA", "error": err}
    err_c = _check_target_column(df, target, allow_cat=False)
    if err_c:
        return {"type": "ARIMA", "error": err_c}

    sub = df[[target, date_col]].dropna().copy()
    if len(sub) < 30:
        return {"type": "ARIMA", "error": "Need at least 30 observations."}

    try:
        sub[date_col] = pd.to_datetime(sub[date_col], errors="coerce")
        sub = sub.dropna().sort_values(date_col)
        sub.set_index(date_col, inplace=True)
        ts = sub[target].asfreq(pd.infer_freq(sub.index) or "D")
        ts = ts.fillna(method="ffill").fillna(method="bfill")
    except Exception as e:
        return {"type": "ARIMA", "error": f"Date processing: {str(e)}"}

    n_train = max(20, int(len(ts) * 0.8))
    train, test = ts[:n_train], ts[n_train:]
    if len(test) < 2:
        return {"type": "ARIMA", "error": "Not enough data for a test set."}

    try:
        model = ARIMA(train, order=order)
        fitted = model.fit()
        forecast = fitted.forecast(steps=len(test))
        mae = float(np.mean(np.abs(forecast - test)))
        rmse = float(np.sqrt(np.mean((forecast - test) ** 2)))

        summary = (
            f"ARIMA{order}: {target}\n"
            f"Train: {len(train)}, Test: {len(test)}\n"
            f"MAE: {mae:.4f}, RMSE: {rmse:.4f}\n"
            f"AIC: {fitted.aic:.2f}"
        )
        html = f"""
        <p><b>ARIMA{order}: {target}</b></p>
        <p>Train: {len(train)} | Test: {len(test)} | AIC: {fitted.aic:.2f}</p>
        <p>Forecast MAE: {mae:.4f} | RMSE: {rmse:.4f}</p>
        """
        return {
            "type": "ARIMA",
            "summary": summary,
            "details": {
                "order": list(order),
                "aic": float(fitted.aic),
                "bic": float(fitted.bic),
                "mae": mae,
                "rmse": rmse,
                "n_train": len(train),
                "n_test": len(test),
            },
            "html_block": html,
        }
    except Exception as e:
        return {"type": "ARIMA", "error": f"ARIMA failed: {str(e)}"}


# ===================================================================
#  DISPATCHER
# ===================================================================

# Map analysis names to functions
ANALYSIS_FUNCTIONS = {
    "Linear Regression": run_linear_regression,
    "Logistic Regression": run_logistic_regression,
    "ANOVA (Analysis of Variance)": run_anova,
    "MANOVA (Multivariate ANOVA)": run_manova,
    "Time Series Analysis": run_time_series_analysis,
    "Multiple Linear Regression": run_multiple_linear_regression,
    "Generalized Linear Models (GLMs)": run_glm,
    "Mixed Effects Models": run_mixed_effects,
    "Survival Analysis": run_survival_analysis,
    "Cluster Analysis (K-Means)": run_cluster_analysis,
    "Principal Component Analysis (PCA)": run_pca,
    "Factor Analysis (EFA)": run_factor_analysis,
    "Discriminant Analysis": run_discriminant_analysis,
    "Decision Trees": run_decision_tree,
    "Random Forest": run_random_forest,
    "Support Vector Machine (SVM)": run_svm,
    "Neural Networks / MLP": run_neural_network,
    "ARIMA / SARIMA": run_arima,
}


def run_analysis(analysis_type: str, df: pd.DataFrame, **kwargs) -> dict:
    """Dispatch to the appropriate analysis function."""
    fn = ANALYSIS_FUNCTIONS.get(analysis_type)
    if fn is None:
        available = list(ANALYSIS_FUNCTIONS.keys())
        return {
            "type": analysis_type,
            "error": f"Unknown analysis type '{analysis_type}'. Available: {available}",
        }
    try:
        return fn(df, **kwargs)
    except Exception as e:
        return {
            "type": analysis_type,
            "error": f"Analysis failed with error: {str(e)}",
        }


def get_analysis_info(analysis_type: str) -> dict | None:
    """Get metadata about an analysis type from the registry."""
    return ANALYSIS_REGISTRY.get(analysis_type)


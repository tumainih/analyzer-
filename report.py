"""
report.py
Export helpers: cleaned dataset export (CSV/Excel) and a self-contained
HTML EDA/quality report the user can download and share.
"""

import base64
import io
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def export_dataframe(df: pd.DataFrame, file_type: str) -> bytes:
    if file_type == "csv":
        return df.to_csv(index=False).encode("utf-8")
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Cleaned_Data")
    return output.getvalue()


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def build_html_report(
    project_name: str,
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    column_roles: dict,
    quality_before: dict,
    quality_after: dict,
    action_log: list,
    evaluation_results: dict | None = None,
    analysis_history: list | None = None,
) -> str:

    numeric_cols = column_roles.get("Continuous", [])
    categorical_cols = column_roles.get("Categorical", [])

    charts_html = ""

    for col in numeric_cols[:6]:
        fig, ax = plt.subplots(figsize=(5, 3))
        df_after[col].dropna().hist(bins=25, ax=ax, color="#1976D2", alpha=0.7)
        ax.set_title(f"Distribution: {col}", color="#1565C0", fontweight="bold")
        img = _fig_to_base64(fig)
        charts_html += f'<div class="chart"><img src="data:image/png;base64,{img}"/></div>'

    for col in categorical_cols[:4]:
        counts = df_after[col].value_counts().head(10)
        if counts.empty:
            continue
        fig, ax = plt.subplots(figsize=(5, 3))
        counts.plot(kind="bar", ax=ax, color="#42A5F5", edgecolor="#1565C0", linewidth=0.5)
        ax.set_title(f"Top categories: {col}", color="#1565C0", fontweight="bold")
        plt.xticks(rotation=45, ha="right")
        img = _fig_to_base64(fig)
        charts_html += f'<div class="chart"><img src="data:image/png;base64,{img}"/></div>'

    if len(numeric_cols) > 1:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        corr = df_after[numeric_cols].corr(numeric_only=True)
        cax = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90)
        ax.set_yticks(range(len(corr.columns)))
        ax.set_yticklabels(corr.columns)
        fig.colorbar(cax)
        ax.set_title("Correlation matrix")
        img = _fig_to_base64(fig)
        charts_html += f'<div class="chart"><img src="data:image/png;base64,{img}"/></div>'

    log_items = "".join(f"<li>{entry}</li>" for entry in action_log) or "<li>No changes logged.</li>"

    roles_html = "".join(
        f"<tr><td>{role}</td><td>{', '.join(cols) if cols else '—'}</td></tr>"
        for role, cols in column_roles.items() if role != "Data"
    )

    # Build analysis history HTML section
    analysis_html = ""
    if analysis_history:
        analysis_html = "<h2>Advanced Analysis Results</h2>"
        for i, entry in enumerate(analysis_history):
            res = entry.get("result", {})
            analysis_type = entry.get("type", "Unknown")
            error = res.get("error")
            summary = res.get("summary", "")
            details = res.get("details", {})
            html_block = res.get("html_block", "")

            analysis_html += f"<h3>{i+1}. {analysis_type}</h3>"
            if error:
                analysis_html += f'<div class="metric-box" style="background:#fef2f2;border:1px solid #fecaca;"><p style="color:#991b1b;">{error}</p></div>'
            else:
                if html_block:
                    analysis_html += html_block
                elif summary:
                    analysis_html += f"<pre style='background:#f8fafc;padding:0.8rem;border-radius:8px;'>{summary}</pre>"
                if details:
                    analysis_html += "<table><tr><th>Metric</th><th>Value</th></tr>"
                    for key, value in details.items():
                        if isinstance(value, (int, float, str)):
                            analysis_html += f"<tr><td>{key.replace('_', ' ').title()}</td><td>{value}</td></tr>"
                        elif isinstance(value, dict):
                            analysis_html += f"<tr><td>{key}</td><td>{str(value)[:100]}</td></tr>"
                    analysis_html += "</table>"
            analysis_html += "<hr/>"

    html = f"""
    <html>
    <head>
    <meta charset="utf-8"/>
    <title>{project_name} — Data Quality Report</title>
    <style>
        body {{ font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 2rem; color: #1A237E; background: linear-gradient(180deg,#F5F9FF,#E3F2FD); }}
        h1 {{ color: #1565C0; }}
        h2 {{ color: #1976D2; border-bottom: 2px solid #E3F2FD; padding-bottom: 4px; margin-top: 2rem; }}
        table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
        th, td {{ border: 1px solid #B0BEC5; padding: 8px 12px; text-align: left; font-size: 14px; }}
        th {{ background: #E3F2FD; color: #1565C0; }}
        .metrics {{ display: flex; gap: 1rem; flex-wrap: wrap; }}
        .metric-box {{ background: #EBF5FF; border-radius: 10px; padding: 1rem 1.5rem; min-width: 160px; border: 1px solid #B0BEC5; }}
        .metric-box .value {{ font-size: 1.6rem; font-weight: 700; color: #1565C0; }}
        .metric-box .label {{ font-size: 0.85rem; color: #546E7A; }}
        .chart {{ display: inline-block; margin: 0.5rem; }}
        .chart img {{ max-width: 100%; border-radius: 8px; border: 1px solid #B0BEC5; }}
        footer {{ margin-top: 3rem; font-size: 0.8rem; color: #546E7A; }}
        hr {{ border: none; border-top: 1px solid #B0BEC5; margin: 1.5rem 0; }}
        .custom-info {{ background: #EBF5FF; border-left: 4px solid #42A5F5; padding: 0.8rem 1rem; border-radius: 12px; margin-top: 0.75rem; }}
        .custom-info b {{ color: #1565C0; }}
        .custom-info li {{ color: #546E7A; }}
        pre {{ background: #EBF5FF; padding: 0.8rem; border-radius: 8px; border: 1px solid #B0BEC5; color: #1A237E; }}
    </style>
    </head>
    <body>
        <h1>{project_name}</h1>
        <p>Data Quality &amp; EDA Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

        <h2>Dataset Overview</h2>
        <div class="metrics">
            <div class="metric-box"><div class="value">{df_before.shape[0]:,}</div><div class="label">Rows (original)</div></div>
            <div class="metric-box"><div class="value">{df_after.shape[0]:,}</div><div class="label">Rows (cleaned)</div></div>
            <div class="metric-box"><div class="value">{df_after.shape[1]:,}</div><div class="label">Columns</div></div>
        </div>

        <h2>Data Quality Score</h2>
        <div class="metrics">
            <div class="metric-box"><div class="value">{quality_before['overall_score']}%</div><div class="label">Before cleaning</div></div>
            <div class="metric-box"><div class="value">{quality_after['overall_score']}%</div><div class="label">After cleaning</div></div>
            <div class="metric-box"><div class="value">{quality_after['completeness_pct']}%</div><div class="label">Completeness (after)</div></div>
            <div class="metric-box"><div class="value">{quality_after['uniqueness_pct']}%</div><div class="label">Uniqueness (after)</div></div>
        </div>

        <h2>Detected Column Roles</h2>
        <table><tr><th>Role</th><th>Columns</th></tr>{roles_html}</table>

        <h2>Cleaning Actions Log</h2>
        <ul>{log_items}</ul>

        <h2>Exploratory Data Analysis</h2>
        {charts_html if charts_html else '<p>No numeric or categorical columns available for charting.</p>'}

        <h2>Performance Evaluation (Full Evaluation — Synthetic)</h2>
        <div class="custom-info" style="background:#f8fafc;border-left:4px solid #0f4c81;padding:0.8rem 1rem;border-radius:12px; margin-top:0.75rem;">
            <b>How to interpret synthetic evaluation metrics:</b>
            <ul>
                <li><b>RMSE (continuous):</b> average error magnitude in the target's units. Example: RMSE=9 means predictions are ~9 units away on average.</li>
                <li><b>RMSE needs context:</b> without the target range, RMSE alone can't tell if the error is small or large.</li>
                <li><b>Percent error heuristic:</b> Percent error approx = RMSE / (max−min) for a rough scale check.</li>
                <li><b>Percentage error bands (rule of thumb):</b>
                    <ul>
                        <li><10%: Excellent</li>
                        <li>10–20%: Good</li>
                        <li>21–49%: Weak</li>
                        <li>>50%: Poor</li>
                    </ul>
                </li>
                <li><b>Accuracy (categorical):</b> always compare to a baseline (random or majority-class). High accuracy can still mean the model isn't learning.</li>
            </ul>
        </div>

        {
            "" if not evaluation_results else (

                (
                    "<h3>Objective 2 — Machine learning-based imputation accuracy</h3>"
                    "<div class='metrics'>"
                    + (
                        "<div class='metric-box'><div class='value'>"
                        + str((evaluation_results.get('imputation', {}).get('continuous_overall_mae', '—')))
                        + "</div><div class='label'>Continuous MAE (synthetic)</div></div>"
                        + "<div class='metric-box'><div class='value'>"
                        + str((evaluation_results.get('imputation', {}).get('continuous_overall_rmse', '—')))
                        + "</div><div class='label'>Continuous RMSE (synthetic)</div></div>"
                        + "<div class='metric-box'><div class='value'>"
                        + str((evaluation_results.get('imputation', {}).get('categorical_overall_accuracy', '—')))
                        + "</div><div class='label'>Categorical accuracy (synthetic)</div></div>"
                    )
                    + "</div>"
                    + "<div style='margin-top:0.6rem;'>"
                    + str(evaluation_results.get('imputation', {}).get('html_block', ''))
                    + "</div>"
                )
                + "<hr/>"
                + (
                    "<h3>Objective 4 — Outlier detection accuracy + robustness</h3>"
                    + "<div class='metrics'>"
                    + (
                        "<div class='metric-box'><div class='value'>"
                        + str(evaluation_results.get('outlier_detection', {}).get('tp', '—'))
                        + "</div><div class='label'>TP injected (rows)</div></div>"
                        + "<div class='metric-box'><div class='value'>"
                        + str(evaluation_results.get('outlier_detection', {}).get('fp', '—'))
                        + "</div><div class='label'>FP (rows)</div></div>"
                        + "<div class='metric-box'><div class='value'>"
                        + str(evaluation_results.get('outlier_detection', {}).get('precision', '—'))
                        + "</div><div class='label'>Precision</div></div>"
                        + "<div class='metric-box'><div class='value'>"
                        + str(evaluation_results.get('outlier_detection', {}).get('recall', '—'))
                        + "</div><div class='label'>Recall</div></div>"
                        + "<div class='metric-box'><div class='value'>"
                        + str(evaluation_results.get('outlier_detection', {}).get('f1', '—'))
                        + "</div><div class='label'>F1-score</div></div>"
                    )
                    + "</div>"
                    + "<div style='margin-top:0.6rem;'>"
                        + str(evaluation_results.get('outlier_detection', {}).get('html_block', ''))
                    + "</div>"
                )
            )
        }

        {analysis_html}

        <footer>Generated by Automated Analyser — Group 13, BDS III, EASTC</footer>

    </body>
    </html>
    """
    return html


"""
ai_interpreter.py

Secure AI-powered interpretation of analysis outputs using Google Gemini API.
PRIVACY-FIRST: Only analysis METRICS and SUMMARIES are sent to Gemini.
NO raw data, NO individual records, NO original dataset values are ever transmitted.
"""

from __future__ import annotations

import os
import re
from typing import Any

# ---------------------------------------------------------------------------
# Gemini client (lazy import)
# ---------------------------------------------------------------------------
GEMINI_API_KEY = "AIzaSyCkt3FB4QGKe8c1oKRhc9IMHrrLO3rzVOY"

_GEMINI_AVAILABLE = False
_GEMINI_MODEL = None


def _ensure_gemini():
    """Lazy-initialize the Gemini model (only when first interpretation is requested)."""
    global _GEMINI_AVAILABLE, _GEMINI_MODEL
    if _GEMINI_AVAILABLE:
        return True
    try:
        import google.generativeai as genai

        genai.configure(api_key=GEMINI_API_KEY)
        _GEMINI_MODEL = genai.GenerativeModel("gemini-2.0-flash-lite")
        _GEMINI_AVAILABLE = True
        return True
    except Exception:
        _GEMINI_AVAILABLE = False
        return False


# ---------------------------------------------------------------------------
# Privacy-safe prompt builder
# ---------------------------------------------------------------------------
def _build_privacy_prompt(analysis_type: str, summary: str, details: dict, html_block: str | None = None) -> str:
    """Build a prompt containing ONLY analysis metadata — NO raw data, NO record-level values."""

    # Extract key metrics in a structured format
    metric_lines = []
    if details:
        for key, value in details.items():
            # Skip large nested structures, lists, and complex objects
            if isinstance(value, (int, float, str, bool)):
                metric_lines.append(f"  - {key.replace('_', ' ').title()}: {value}")
            elif isinstance(value, dict):
                # Only include small dicts (feature importance, coefficients)
                if len(value) <= 20:
                    items = ", ".join(f"{k}={v}" for k, v in list(value.items())[:10])
                    metric_lines.append(f"  - {key.replace('_', ' ').title()}: {{{items}}}")
            elif isinstance(value, list) and len(value) <= 10:
                metric_lines.append(f"  - {key.replace('_', ' ').title()}: {value}")

    summary_text = summary or "No summary available."
    if len(summary_text) > 1000:
        summary_text = summary_text[:1000] + "..."

    html_snippet = ""
    if html_block:
        # Strip HTML tags for plain text
        html_snippet = re.sub(r"<[^>]+>", " ", html_block)
        if len(html_snippet) > 500:
            html_snippet = html_snippet[:500] + "..."

    prompt = f"""You are a professional data science consultant. Interpret the following analysis results for a business user who is NOT a statistician.

## Analysis Type
{analysis_type}

## Summary
{summary_text}

## Key Metrics
{chr(10).join(metric_lines) if metric_lines else "No numeric metrics available."}

## Additional Details (if any)
{html_snippet if html_snippet else "None"}

## Instructions
- Provide a clear, concise interpretation in 2-4 paragraphs.
- Explain what the metrics MEAN in plain language.
- Tell the user if the results are good, bad, or need caution.
- Use analogies or comparisons where helpful.
- NEVER mention that you are an AI or that you didn't have access to raw data.
- Focus ONLY on interpreting these numbers and what they imply.
- If the analysis failed or had errors, suggest possible reasons and next steps.

## Format
Return your response as plain text paragraphs. Do not use markdown formatting."""
    return prompt


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def interpret_analysis_result(result: dict, analysis_type: str | None = None) -> str:
    """Send ONLY analysis metadata to Gemini for interpretation.

    Args:
        result: The analysis result dict (from analysis.run_analysis)
        analysis_type: Optional override for the analysis type name

    Returns:
        Plain-text interpretation string, or an error/fallback message.
    """
    if not _ensure_gemini():
        return "AI interpretation is not available. Please check your internet connection and Gemini API key."

    try:
        an_type = analysis_type or result.get("type", "Unknown Analysis")
        error = result.get("error")

        if error:
            prompt = f"""The following analysis could not be completed:

## Analysis Type
{an_type}

## Error Message
{error}

## Instructions
Explain to a business user why this analysis failed in plain language.
Suggest 2-3 possible reasons and what they can do to fix it (e.g., check column types, add more data, select different columns).
Keep it concise and helpful. Do not mention AI."""
        else:
            summary = result.get("summary", "")
            details = result.get("details", {})
            html_block = result.get("html_block")
            prompt = _build_privacy_prompt(an_type, summary, details, html_block)

        response = _GEMINI_MODEL.generate_content(
            prompt,
            generation_config={
                "temperature": 0.4,
                "max_output_tokens": 600,
                "top_p": 0.9,
            },
        )

        if response and response.text:
            return response.text.strip()
        return "No interpretation could be generated."

    except Exception as e:
        return f"AI interpretation encountered an issue: {str(e)}"


def interpret_evaluation_metrics(evaluation_type: str, metrics: dict) -> str:
    """Interpret evaluation metrics (e.g., imputation accuracy, outlier detection)."""
    if not _ensure_gemini():
        return "AI interpretation is not available."

    try:
        metric_lines = []
        for key, value in metrics.items():
            if key == "html_block" or key.startswith("_"):
                continue
            if isinstance(value, (int, float, str)):
                metric_lines.append(f"  - {key.replace('_', ' ').title()}: {value}")
            elif isinstance(value, list) and len(value) <= 10:
                metric_lines.append(f"  - {key.replace('_', ' ').title()}: {value}")

        prompt = f"""You are a data quality consultant. Interpret these {evaluation_type} evaluation metrics for a business user.

## Evaluation Type
{evaluation_type}

## Metrics
{chr(10).join(metric_lines) if metric_lines else "No metrics available."}

## Instructions
- Explain what these metrics mean in plain English.
- Tell the user if the performance is good or needs improvement.
- For imputation: explain MAE, RMSE, and accuracy in context.
- For outlier detection: explain precision, recall, F1-score.
- Use simple language. Do not use markdown. Do not mention AI."""

        response = _GEMINI_MODEL.generate_content(
            prompt,
            generation_config={
                "temperature": 0.3,
                "max_output_tokens": 500,
                "top_p": 0.9,
            },
        )

        if response and response.text:
            return response.text.strip()
        return "No interpretation could be generated."

    except Exception as e:
        return f"AI interpretation encountered an issue: {str(e)}"


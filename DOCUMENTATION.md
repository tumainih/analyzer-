# Automated Analyser — Full Documentation

## Overview

Automated Analyser is an automated, ML-powered data cleaning, analysis, and dashboard web application built with Streamlit. It provides a complete 7-step guided pipeline for cleaning structured datasets, detecting quality issues, imputing missing values, detecting outliers, performing 18 advanced statistical analyses, and exporting clean data with a comprehensive HTML report.

**Author:** Group 13, BDS III, EASTC

---

## Table of Contents

1. [Architecture](#1-architecture)
2. [Files Structure](#2-files-structure)
3. [Installation & Setup](#3-installation--setup)
4. [Running with Docker](#4-running-with-docker)
5. [The 7-Step Pipeline](#5-the-7-step-pipeline)
6. [AI-Powered Interpretation (Gemini API)](#6-ai-powered-interpretation-gemini-api)
7. [Evaluation Metrics](#7-evaluation-metrics)
8. [Supported File Formats](#8-supported-file-formats)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Architecture

```
┌─────────────────────────────────────────────────────────┐
│              Streamlit Dashboard UI (app.py)              │
│  7-Step Guided Pipeline                                   │
├─────────────────────────────────────────────────────────┤
│               Core Engine (pipeline.py)                    │
│  - Column profiling   - Duplicate detection               │
│  - Missing values     - Standardization                   │
│  - ML Imputation      - Outlier detection                 │
│  - Quality scoring    - Synthetic evaluation              │
├─────────────────────────────────────────────────────────┤
│              Analysis Engine (analysis.py)                 │
│  18 statistical/ML analysis types                         │
├─────────────────────────────────────────────────────────┤
│             AI Interpreter (ai_interpreter.py)             │
│  Google Gemini API integration (privacy-safe)             │
├─────────────────────────────────────────────────────────┤
│             Report Generator (report.py)                   │
│  CSV/Excel export + self-contained HTML report            │
├─────────────────────────────────────────────────────────┤
│           Evaluation Metrics (evaluation_metrics.py)       │
│  Standalone evaluation for 4 system objectives            │
└─────────────────────────────────────────────────────────┘
```

---

## 2. Files Structure

| File | Purpose |
|------|---------|
| `app.py` | Main Streamlit application — 7-step dashboard UI pipeline |
| `pipeline.py` | Core data cleaning engine: profiling, deduplication, standardization, ML imputation, outlier detection, quality scoring, synthetic evaluation |
| `analysis.py` | 18 advanced statistical and machine learning analyses |
| `ai_interpreter.py` | Google Gemini API integration for privacy-safe AI interpretation |
| `report.py` | CSV/Excel export and self-contained HTML report builder |
| `evaluation_metrics.py` | Standalone evaluation helpers for the 4 system objectives |
| `requirements.txt` | Python package dependencies |
| `TODO.md` | Bug fixes and enhancement tracking |
| `CHAPTER_FIVE_EVALUATION.md` | Chapter 5 evaluation documentation |
| `TODO_PLAN_EVAL.md` | Evaluation plan tracking |
| `Dockerfile` | Docker container configuration |
| `DOCUMENTATION.md` | This documentation file |
| `README.md` | Project overview and quick-start guide |

---

## 3. Installation & Setup

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

### Step 1: Clone the repository

```bash
git clone <repository-url>
cd smart_data_cleaner16july
```

### Step 2: Create a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`.

### Gemini API Key (Optional)

The app comes with a pre-configured Gemini API key in `ai_interpreter.py`. To use your own:

1. Open `ai_interpreter.py`
2. Replace the value of `GEMINI_API_KEY` with your own key
3. Get a free API key at: https://aistudio.google.com/apikey

---

## 4. Running with Docker

### Build the Docker image

```bash
docker build -t automated-analyser .
```

### Run the container

```bash
docker run -p 8501:8501 automated-analyser
```

### Access the app

Open your browser and navigate to: `http://localhost:8501`

### Docker Compose (optional)

Create a `docker-compose.yml` file:

```yaml
version: '3.8'
services:
  automated-analyser:
    build: .
    ports:
      - "8501:8501"
    volumes:
      - ./data:/app/data
```

Then run:

```bash
docker-compose up
```

---

## 5. The 7-Step Pipeline

### Step 1: Upload & Profile

- Upload your dataset (CSV, Excel, SPSS, Stata, RData)
- View dataset overview (rows, columns, missing values, duplicates)
- Run automatic column profiling: columns classified as Identity, Date, Continuous, or Categorical
- Manually override column roles if needed

### Step 2: Missing Values & Duplicates

- View missing value report per column
- View rows grouped by missing-value count
- Detect and remove full-row duplicates
- Optionally resolve identity-column duplicates (keeps most complete row)

### Step 3: Standardize & Impute

- Configure negative value handling per continuous column
- Set max categories for categorical columns
- Configure minimum training-data ratio for ML imputation
- Choose missing date-fill strategy (unknown/ffill/bfill/mode)
- Run full pipeline: standardization → identity imputation → date imputation → Random Forest continuous imputation → Random Forest categorical imputation
- View before/after comparison and quality scores

### Step 4: Outlier Detection

- Configure expected outlier proportion (contamination parameter)
- Run Isolation Forest outlier detection
- View flagged records and decide whether to remove them
- Optionally skip this step

### Step 5: EDA & Insights

- Numeric distribution histograms with summary statistics
- Categorical frequency bar charts
- Correlation matrix for numeric columns

### Step 6: Advanced Analysis

- 18 analysis types organised in 7 categories:
  - **Regression:** Linear Regression, Multiple Linear Regression, Logistic Regression, GLMs
  - **Group Comparison:** ANOVA, MANOVA
  - **Dimensionality Reduction:** PCA, Factor Analysis (EFA)
  - **Clustering & Classification:** K-Means, Discriminant Analysis
  - **Machine Learning:** Decision Trees, Random Forest, SVM, Neural Networks (MLP)
  - **Time Series:** Time Series Analysis, ARIMA/SARIMA
  - **Specialized:** Mixed Effects Models, Survival Analysis
- Configure analysis parameters with intuitive UI widgets
- View results, charts, and AI-powered interpretation
- "Run All Analyses" batch mode with auto-detected parameters

### Step 7: Export

- Download cleaned dataset as CSV or Excel
- Generate and download self-contained HTML data quality report
- Report includes: dataset overview, quality scores, column roles, cleaning logs, EDA charts, evaluation metrics, and all analysis results

---

## 6. AI-Powered Interpretation (Gemini API)

### Privacy-First Design

The AI interpreter in `ai_interpreter.py` is designed with privacy as the top priority:

- **NO raw data is ever sent** to the Gemini API
- **NO individual records** or original values are transmitted
- Only **analysis metadata** is sent: metrics, summaries, and error messages
- **Sensitive columns** (Identity) are excluded from prompts

### How It Works

1. After running any analysis in Step 6, click "Generate Interpretation" under the AI Interpretation section
2. The app sends only the analysis metrics to Google Gemini
3. Gemini returns a plain-language interpretation written for non-technical business users
4. The interpretation is displayed in a styled card within the app

### Features

- `interpret_analysis_result()` — Interprets any analysis result (regression, classification, clustering, etc.)
- `interpret_evaluation_metrics()` — Interprets imputation/outlier evaluation metrics
- Error handling with graceful fallback messages
- Configurable generation parameters (temperature, token limit)

---

## 7. Evaluation Metrics

The `evaluation_metrics.py` module provides comprehensive evaluation for 4 system objectives:

### Objective 1: Data Quality Issue Detection
- Missingness report (before/after)
- Duplicate detection summary
- Outlier summary
- Data quality score (completeness + uniqueness)

### Objective 2: ML-Based Imputation Accuracy
- Continuous: MAE (Mean Absolute Error), RMSE (Root Mean Square Error)
- Categorical: Accuracy score
- Synthetic evaluation via random masking of known values

### Objective 3: EDA Module
- Number of candidate continuous/categorical columns
- Availability of chart inputs

### Objective 4: Outlier Detection & Efficiency
- Precision, Recall, F1-score
- Synthetic outlier injection evaluation
- Optional timing metrics

---

## 8. Supported File Formats

| Format | Extension | Library Used |
|--------|-----------|-------------|
| CSV | `.csv` | pandas |
| Excel | `.xlsx`, `.xls` | pandas + openpyxl |
| SPSS | `.sav` | pyreadstat |
| Stata | `.dta` | pandas |
| RData | `.rdata`, `.rda` | pyreadr |

---

## 9. Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'google.generativeai'` | Run `pip install google-generativeai` |
| App doesn't start | Ensure all dependencies are installed: `pip install -r requirements.txt` |
| File upload fails | Check file format (supported: CSV, Excel, SPSS, Stata, RData) |
| AI interpretation unavailable | Check internet connection and Gemini API key in `ai_interpreter.py` |
| Memory errors with large files | Reduce file size before uploading (recommended < 50MB) |

### Getting Help

- Check the `CHAPTER_FIVE_EVALUATION.md` for evaluation documentation
- Review `TODO.md` for known issues and planned enhancements
- Open an issue on the project repository

---

*Generated by Automated Analyser — Group 13, BDS III, EASTC*



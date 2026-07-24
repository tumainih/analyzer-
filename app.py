import numpy as np
import pandas as pd
import streamlit as st
from io import BytesIO

import pipeline as pl
import report as rp
import analysis as anl
import ai_interpreter as ai

st.set_page_config(
    page_title="Automated Analyser | Dashboard",
    page_icon="📊",
    layout="wide",
)

# -----------------------------------------------------------------
# Styling
# -----------------------------------------------------------------
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@600;700;800&family=Inter:wght@400;500;600&display=swap');

:root{

--primary:#1565C0;
--secondary:#1976D2;
--accent:#42A5F5;

--background:#F5F9FF;
--surface:#EBF5FF;
--surface-hover:#E3F2FD;

--text:#1A237E;
--muted:#546E7A;

--border:#B0BEC5;

}

/* ===========================
BACKGROUND
=========================== */

body{

background:linear-gradient(180deg,#F5F9FF,#E3F2FD);

font-family:'Inter',sans-serif;

color:var(--text);

}

.stApp{

background:transparent;

}

/* ===========================
MAIN CONTAINER
=========================== */

.block-container{

background:rgba(255,255,255,.82);

backdrop-filter:blur(16px);

border-radius:28px;

padding-top:2rem;

padding-bottom:2rem;

border:1px solid #B0BEC5;

box-shadow:0 18px 45px rgba(21,101,192,.06);

}

/* ===========================
TYPOGRAPHY
=========================== */

h1,h2,h3,h4,h5,h6{

font-family:'Poppins',sans-serif;

color:var(--text)!important;

font-weight:700;

}

p,label,span{

font-family:'Inter',sans-serif;

color:var(--muted)!important;

}

/* ===========================
HERO
=========================== */

.hero{

background:linear-gradient(
135deg,
#1565C0 0%,
#1976D2 45%,
#42A5F5 100%
);

padding:2.8rem;

border-radius:26px;

color:white;

box-shadow:0 20px 45px rgba(21,101,192,.20);

margin-bottom:2rem;

}

.hero h1{

color:white!important;

font-size:3rem;

margin-bottom:.4rem;

}

.hero p{

color:#F5F9FF!important;

font-size:1.1rem;

}

/* ===========================
CARDS
=========================== */

.stMarkdown,
.stExpander,
.stDataFrame,
.stFileUploader,
.stSelectbox,
.stCheckbox,
.stRadio,
.stSlider,
.stTextInput,
.stNumberInput,
.stTextArea{

background:var(--surface)!important;

border:1px solid var(--border)!important;

border-radius:18px!important;

padding:1rem!important;

box-shadow:0 8px 20px rgba(21,101,192,.04)!important;

transition:.25s;

}

.stMarkdown:hover,
.stExpander:hover{

background:var(--surface-hover)!important;

}

/* ===========================
BUTTONS
=========================== */

.stButton>button,
.stDownloadButton>button{

background:linear-gradient(
135deg,
#1565C0,
#1976D2
)!important;

color:white!important;

border:none!important;

border-radius:14px!important;

padding:.8rem 1.5rem!important;

font-weight:600;

box-shadow:0 10px 25px rgba(21,101,192,.18);

transition:.25s;

}

.stButton>button:hover,
.stDownloadButton>button:hover{

transform:translateY(-2px);

box-shadow:0 15px 35px rgba(21,101,192,.30);

}

.stButton>button[kind="secondary"],
.stDownloadButton>button[kind="secondary"]{

background:linear-gradient(
135deg,
#64B5F6,
#42A5F5
)!important;

box-shadow:0 10px 25px rgba(66,165,245,.18);

}

/* ===========================
INPUTS
=========================== */

input,
textarea{

background:white!important;

border:1px solid var(--border)!important;

border-radius:12px!important;

color:var(--text)!important;

}

/* ===========================
EXPANDERS
=========================== */

.streamlit-expanderHeader{

font-weight:600;

color:var(--text)!important;

}

/* ===========================
STAGE PILLS
=========================== */

.stage-pill{

display:inline-block;

background:#E3F2FD;

color:#1565C0;

padding:.55rem 1rem;

border-radius:999px;

font-weight:600;

margin-right:.5rem;

}

.stage-pill.active{

background:#1565C0;

color:white;

}

.stage-pill.completed{

background:#0D47A1;

color:white;

}

/* ===========================
INFO BOX
=========================== */

.custom-info{

background:#EBF5FF;

border-left:5px solid #42A5F5;

padding:1rem;

border-radius:14px;

color:#546E7A;

}

/* ===========================
TABLES
=========================== */

thead tr th{

background:#E3F2FD!important;

color:#1565C0!important;

}

tbody tr:hover{

background:#F5F9FF!important;

}

/* ===========================
SIDEBAR
=========================== */

section[data-testid="stSidebar"]{

background:#EBF5FF;

border-right:1px solid #B0BEC5;

}

/* ===========================
SCROLLBAR
=========================== */

::-webkit-scrollbar{

width:10px;

}

::-webkit-scrollbar-thumb{

background:#B0BEC5;

border-radius:20px;

}

::-webkit-scrollbar-thumb:hover{

background:#1976D2;

}

/* ===========================
SUCCESS / ERROR / WARNING
=========================== */

.stAlert{

border-radius:14px!important;

}

.stSuccess{

background:#EBF5FF!important;

border-left:5px solid #42A5F5!important;

color:#546E7A!important;

}

/* ===========================
STATUS COLOR
=========================== */

.st-ae{

color:#1565C0!important;

}

.st-b9{

color:#1976D2!important;

}

/* ===========================
METRIC TILES
=========================== */

[data-testid="stMetric"]{

background:#EBF5FF!important;

border:1px solid #B0BEC5!important;

border-radius:16px!important;

padding:1rem!important;

box-shadow:0 4px 12px rgba(21,101,192,.06)!important;

}

[data-testid="stMetricLabel"]{

color:#546E7A!important;

font-weight:600!important;

}

[data-testid="stMetricValue"]{

color:#1565C0!important;

font-weight:700!important;

font-size:1.8rem!important;

}

</style>
""", unsafe_allow_html=True)
st.markdown(
    f"""
    <div class='hero'>
        <h1 style='margin-bottom:0.2rem;'>Automated Analyser — Dashboard</h1>
        <h2 style='margin-top:0.2rem; opacity:0.95;'>
        📊 ML-powered data cleaning · imputation · analysis · insights for structured datasets
        </h2>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class='hero' style='margin-top:0rem;'>
        <h3 style='margin-top:0.2rem; opacity:0.95;'>Upload your dataset and get a complete analytical overview — from cleaning to export</h3>
        <h4 style='margin-top:0.2rem; opacity:0.85;'>Common questions this dashboard answers:</h4>
        <ul style='margin-top:0.5rem; opacity:0.85;'>
            <li>What's actually hiding inside my spreadsheet?</li>
            <li>Which columns are dates, identifiers, numbers, or categories?</li>
            <li>How many duplicates and missing values exist — and can they be fixed automatically?</li>
            <li>Can incomplete data be filled intelligently using patterns in the dataset itself?</li>
            <li>Which rows don't belong — and would I even notice if I looked myself?</li>
            <li>What statistical and ML insights can I extract without writing code?</li>
            <li>Can I get a professional-quality report to share with my team?</li>
            </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------
# Session state initialisation
# -----------------------------------------------------------------
defaults = {
    "raw_df": None,
    "profile": None,
    "clean_df": None,
    "action_log": [],
    "duplicates_report": None,
    "outlier_report": None,
    "stage_reached": 0,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_pipeline():
    for key, value in defaults.items():
        st.session_state[key] = value


@st.cache_data(show_spinner=False)
def load_dataset(file_bytes, file_name):
    if file_bytes is None:
        return None

    name = file_name.lower()

    try:
        if name.endswith(".csv"):
            return pd.read_csv(BytesIO(file_bytes))

        if name.endswith((".xlsx", ".xls")):
            return pd.read_excel(BytesIO(file_bytes))

        if name.endswith(".sav"):
            import pyreadstat

            df, _meta = pyreadstat.read_sav(BytesIO(file_bytes))
            return df

        if name.endswith(".dta"):
            # pandas uses a reasonable default for Stata files
            import pandas as _pd

            return _pd.read_stata(BytesIO(file_bytes))

        if name.endswith((".rdata", ".rda")):
            # RData can contain multiple objects. Extract the first DataFrame-like object.
            import pyreadr

            result = pyreadr.read_r(BytesIO(file_bytes))
            # result is a dict-like: {object_name: object}
            for _obj_name, obj in result.items():
                # pyreadr usually returns a DataFrame or something convertible
                if hasattr(obj, "to_pandas"):
                    return obj.to_pandas()
                if isinstance(obj, pd.DataFrame):
                    return obj
                try:
                    return pd.DataFrame(obj)
                except Exception:
                    continue

            st.error("Could not find a data frame inside the provided .RData file.")
            return None

        st.error(
            "Unsupported file type. Please upload one of: CSV (.csv), Excel (.xlsx/.xls), SPSS (.sav), Stata (.dta), or RData (.RData)."
        )
        return None

    except Exception as e:
        st.error(f"Failed to load the dataset: {e}")
        return None


def get_export_df(df: pd.DataFrame) -> pd.DataFrame:
    columns = st.session_state.get("original_columns")
    if columns:
        return df.reindex(columns=columns)
    return df.copy()


# -----------------------------------------------------------------
# Main controls
# -----------------------------------------------------------------
if "current_stage" not in st.session_state:
    st.session_state.current_stage = 0

uploaded_file = st.file_uploader(
    "Upload data file (CSV, Excel, SPSS .sav, Stata .dta, or RData .RData)",
    type=["csv", "xlsx", "xls", "sav", "dta", "RData"],
    label_visibility="visible",
    accept_multiple_files=False,
)

if uploaded_file is not None and (
    st.session_state.raw_df is None or uploaded_file.name != st.session_state.get("_last_file")
):
    df_loaded = load_dataset(uploaded_file.getvalue(), uploaded_file.name)
    if df_loaded is not None:
        reset_pipeline()
        st.session_state.raw_df = df_loaded
        st.session_state.original_columns = df_loaded.columns.tolist()
        st.session_state["_last_file"] = uploaded_file.name
        # Use uploaded dataset name for filenames/reports
        base_name = uploaded_file.name.rsplit(".", 1)[0]
        st.session_state.project_name = base_name
        st.session_state.current_stage = 0

# If no dataset is loaded, stop early BEFORE using raw_df.
# This prevents import/runtime crashes when Streamlit tries to render the script.

if st.session_state.raw_df is None:
    st.info("📂 Upload a CSV or Excel dataset above to start the automated analysis pipeline.")
    st.stop()

steps = [

    "Upload & Profile",
    "Missing Values & Duplicates",
    "Standardize & Impute",
    "Outlier Detection",
    "EDA & Insights",
    "Advanced Analysis",
    "Export",
]
stage_idx = st.session_state.current_stage


stage_html = "<div class='stage-row'>"
for idx, label in enumerate(steps):
    css_class = "stage-pill"
    if idx == stage_idx:
        css_class += " active"
    elif idx < st.session_state.stage_reached:
        css_class += " completed"
    stage_html += f"<div class='{css_class}'>Step {idx + 1}: {label}</div>"
stage_html += "</div>"
st.markdown(stage_html, unsafe_allow_html=True)



if st.button("🔄 Restart pipeline", width="content"):
    reset_pipeline()
    st.session_state.current_stage = 0
    st.rerun()

st.markdown("---")

if st.session_state.raw_df is None:
    st.info("📂 Upload a CSV or Excel dataset above to start the automated analysis pipeline.")
    st.stop()





raw_df = st.session_state.raw_df

# ===================================================================
# STEP 1 — Upload & Profile
# ===================================================================
if stage_idx == 0:
    st.subheader("Step 1 · Dataset Overview & Column Profiling")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{raw_df.shape[0]:,}")
    c2.metric("Columns", f"{raw_df.shape[1]:,}")
    c3.metric("Missing values", f"{raw_df.isna().sum().sum():,}")
    c4.metric("Duplicate rows", f"{int(raw_df.duplicated().sum()):,}")

    st.markdown("#### Preview")
    st.dataframe(raw_df.head(100), width="stretch")

    st.markdown("#### Automatic column type detection")
    st.caption(
        "Columns are classified as Identity, Date, Continuous, or Categorical using pattern "
        "and statistical heuristics — this drives every downstream cleaning step."
    )

    if st.button("🔍 Run column profiling", type="primary"):
        with st.spinner("Profiling dataset..."):
            profile = pl.profile_dataset(raw_df)
        st.session_state.profile = profile
        st.session_state.stage_reached = max(st.session_state.stage_reached, 1)
        st.success("Profiling complete.")

    if st.session_state.profile:
        profile = st.session_state.profile
        colA, colB, colC, colD = st.columns(4)
        colA.markdown(f"**🪪 Identity ({len(profile['Identity'])})**\n\n" + "\n".join(f"- {c}" for c in profile["Identity"]) or "—")
        colB.markdown(f"**📅 Date ({len(profile['Date'])})**\n\n" + "\n".join(f"- {c}" for c in profile["Date"]) or "—")
        colC.markdown(f"**🔢 Continuous ({len(profile['Continuous'])})**\n\n" + "\n".join(f"- {c}" for c in profile["Continuous"]) or "—")
        colD.markdown(f"**🏷️ Categorical ({len(profile['Categorical'])})**\n\n" + "\n".join(f"- {c}" for c in profile["Categorical"]) or "—")

        st.markdown("Adjust detected roles if needed:")
        all_cols = list(raw_df.columns)
        with st.expander("✏️ Manually override column roles"):
            new_identity = st.multiselect("Identity columns", all_cols, default=profile["Identity"])
            new_date = st.multiselect("Date columns", all_cols, default=profile["Date"])
            new_continuous = st.multiselect("Continuous columns", all_cols, default=profile["Continuous"])
            new_categorical = st.multiselect("Categorical columns", all_cols, default=profile["Categorical"])
            if st.button("Apply overrides"):
                profile["Identity"] = new_identity
                profile["Date"] = new_date
                profile["Continuous"] = new_continuous
                profile["Categorical"] = new_categorical
                st.session_state.profile = profile
                st.success("Column roles updated.")

    if st.session_state.stage_reached >= 1:
        nav1, nav2 = st.columns([1, 1])
        if nav2.button("Continue to Step 2 →", key="next_stage_1"):
            st.session_state.current_stage = 1
            st.rerun()
    else:
        st.info("Complete profiling to unlock the next stage.")

# ===================================================================
# STEP 2 — Missing values & duplicates
# ===================================================================
elif stage_idx == 1:
    st.subheader("Step 2 · Missing Value Summary & Duplicate Review")

    if not st.session_state.profile:
        st.warning("Please complete Step 1 (column profiling) first.")
        st.stop()

    profile = st.session_state.profile
    working_df = profile["Data"]

    column_report, row_summary = pl.missing_value_report(working_df)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("#### Missing values per column")
        st.dataframe(column_report, width="stretch", height=280)
    with col2:
        st.markdown("#### Rows by missing-value count")
        st.dataframe(row_summary, width="stretch", height=280)

    st.markdown("#### Duplicate detection")
    resolve_ids = st.checkbox(
        "Also resolve identity-column duplicates (keep the most complete row)", value=False
    )

    if st.button("🧹 Detect & remove duplicates", type="primary"):
        with st.spinner("Reviewing duplicates..."):
            deduped_df, dup_report = pl.review_duplicates(
                working_df, profile["Identity"], resolve_identity_duplicates=resolve_ids
            )
        st.session_state.clean_df = deduped_df
        st.session_state.duplicates_report = dup_report
        st.session_state.stage_reached = max(st.session_state.stage_reached, 2)
        st.success(f"Removed {dup_report['full_row_duplicates_removed']} full-row duplicates.")

    if st.session_state.duplicates_report:
        rep = st.session_state.duplicates_report
        st.markdown(f"- **Full-row duplicates removed:** {rep['full_row_duplicates_removed']}")
        if rep["identity_duplicates_found"]:
            st.markdown("- **Identity duplicates found:**")
            for col, vals in rep["identity_duplicates_found"].items():
                st.write(f"  · `{col}`: {vals[:10]}{' ...' if len(vals) > 10 else ''}")
        if rep["identity_duplicates_resolved"]:
            for col, removed in rep["identity_duplicates_resolved"].items():
                st.write(f"  · Resolved `{col}`: removed {removed} duplicate identity rows")

    if st.session_state.stage_reached >= 2:
        nav1, nav2 = st.columns([1, 1])
        if nav1.button("← Back to Step 1", key="back_stage_2"):
            st.session_state.current_stage = 0
            st.rerun()
        if nav2.button("Continue to Step 3 →", key="next_stage_2"):
            st.session_state.current_stage = 2
            st.rerun()
    else:
        st.info("Run duplicate detection to unlock the next stage.")

# ===================================================================
# STEP 3 — Standardization & ML imputation
# ===================================================================
elif stage_idx == 2:
    st.subheader("Step 3 · Data Standardization & ML-Based Imputation")

    if st.session_state.clean_df is None:
        st.warning("Please complete Step 2 (duplicate review) first.")
        st.stop()

    profile = st.session_state.profile
    df = st.session_state.clean_df

    st.markdown("#### Standardization options")
    c1, c2 = st.columns(2)

    with c1:
        st.caption("Negative values in each Continuous column")
        clip_negative_by_column = {}
        for col in profile["Continuous"]:
            # checkbox meaning: allow negative values (so unchecked => negatives clipped to NaN)
            allow_neg = st.checkbox(
                f"Allow negatives in {col}",
                value=True,
                key=f"allow_neg_{col}",
            )
            clip_negative_by_column[col] = allow_neg

    with c2:
        max_categories = st.slider("Max categories kept per categorical column", 5, 50, 20)

    st.markdown("#### Imputation options")
    c3, c4 = st.columns(2)
    with c3:
        min_training_ratio = st.slider(
            "Minimum training-data ratio required for ML imputation", 0.0, 0.95, 0.5, 0.05,
            help="Columns with less known data than this ratio fall back to median/mode imputation."
        )
    with c4:
        date_strategy = st.selectbox(
            "Missing date-fill strategy", ["unknown", "ffill", "bfill", "mode"], index=0
        )

    run_btn_disabled = st.session_state.get("_is_running_step3", False)

    if run_btn_disabled:
        st.markdown(
            """
            <style>
            div[data-baseweb='button'] button {
                background: #e53935 !important;
                color: white !important;
                border: none !important;
                filter: saturate(1.1);
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

    run_btn_label = "⚙️ Running..." if run_btn_disabled else "⚙️ Run standardization + ML imputation pipeline"
    if st.button(
        run_btn_label,
        type="primary",
        disabled=run_btn_disabled,
        use_container_width=True,
    ):
        # Prevent re-clicking while running
        st.session_state["_is_running_step3"] = True
        log = []
        with st.spinner("Standardizing data..."):
            df_std, std_log = pl.standardize_dataset(
                df, profile["Identity"], profile["Date"], profile["Continuous"], profile["Categorical"],
                clip_negative_continuous=False,
                clip_negative_by_column=clip_negative_by_column,
                max_categories=max_categories,
            )
        log += std_log

        with st.spinner("Imputing missing identity values..."):
            df_std, id_log = pl.fill_missing_identity(df_std, profile["Identity"])
        log += id_log

        with st.spinner("Imputing missing dates..."):
            df_std, date_log = pl.fill_missing_dates(df_std, profile["Date"], strategy=date_strategy)
        log += date_log

        with st.spinner("Running Random Forest imputation for continuous columns..."):
            df_std, cont_log = pl.fill_continuous_missing_rf(
                df_std, profile["Continuous"], profile["Identity"], profile["Date"], min_training_ratio
            )
        log += cont_log

        with st.spinner("Running Random Forest imputation for categorical columns..."):
            df_std, cat_log = pl.fill_categorical_missing_rf(
                df_std, profile["Categorical"], profile["Identity"], profile["Date"], min_training_ratio
            )
        log += cat_log

        st.session_state.clean_df = df_std
        st.session_state.action_log = log

        # Synthetic evaluation for imputation accuracy (full-evaluation requirement)
        try:
            evaluation_results = st.session_state.get("evaluation_results") or {}
            imputation_eval = pl.evaluate_imputation_synthetic(
                df,
                df_std,
                profile["Identity"],
                profile["Date"],
                profile["Continuous"],
                profile["Categorical"],
                mask_fraction=0.10,
                seed=42,
                min_samples=10,
            )
            evaluation_results["imputation"] = imputation_eval
            evaluation_results["html_block_imputation"] = imputation_eval.get("html_block")
            st.session_state["evaluation_results"] = evaluation_results
        except Exception as e:
            evaluation_results = st.session_state.get("evaluation_results") or {}
            evaluation_results["imputation_error"] = str(e)
            st.session_state["evaluation_results"] = evaluation_results

        st.session_state.stage_reached = max(st.session_state.stage_reached, 3)
        st.success("Standardization and imputation complete.")
        st.session_state["_is_running_step3"] = False


    if st.session_state.action_log:
        with st.expander("📋 View cleaning action log", expanded=True):
            for entry in st.session_state.action_log:
                st.write(f"- {entry}")

        st.markdown("#### Before vs. after")
        before_missing = int(raw_df.isna().sum().sum())
        after_missing = int(st.session_state.clean_df.isna().sum().sum())
        q_before = pl.data_quality_score(raw_df)
        q_after = pl.data_quality_score(st.session_state.clean_df)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Missing values before", f"{before_missing:,}")
        c2.metric("Missing values after", f"{after_missing:,}")
        c3.metric("Quality score before", f"{q_before['overall_score']}%")
        c4.metric("Quality score after", f"{q_after['overall_score']}%")

        st.dataframe(st.session_state.clean_df.head(100), width="stretch")

    if st.session_state.stage_reached >= 3:
        nav1, nav2 = st.columns([1, 1])
        if nav1.button("← Back to Step 2", key="back_stage_3"):
            st.session_state.current_stage = 1
            st.rerun()
        if nav2.button("Continue to Step 4 →", key="next_stage_3"):
            st.session_state.current_stage = 3
            st.rerun()
    else:
        st.info("Run standardization and imputation to unlock the next stage.")

# ===================================================================
# STEP 4 — Outlier detection
# ===================================================================
elif stage_idx == 3:
    st.subheader("Step 4 · Isolation Forest Outlier Detection")

    if st.session_state.stage_reached < 3:
        st.warning("Please complete Step 3 (standardization & imputation) first.")
        st.stop()

    profile = st.session_state.profile
    df = st.session_state.clean_df

    # contamination is the expected outlier fraction (e.g., 0.02 = 2%).
    contamination = st.slider(
        "Expected outlier proportion (contamination)",
        0.01, 0.02, 0.01, 0.005,
        help="0.01 = 1%, 0.02 = 2% (Isolation Forest contamination parameter)."
    )

    if st.button("🚨 Run outlier detection", type="primary"):
        with st.spinner("Scoring anomalies with Isolation Forest..."):
            flagged_df, outlier_results = pl.detect_outliers_isolation_forest(
                df, profile["Continuous"], profile["Categorical"], contamination=contamination
            )
        st.session_state.clean_df = flagged_df
        st.session_state.outlier_report = outlier_results

        # Synthetic evaluation for outlier detection (full-evaluation requirement)
        try:
            evaluation_results = st.session_state.get("evaluation_results") or {}
            outlier_eval = pl.evaluate_outlier_detection_synthetic(
                flagged_df,
                profile["Identity"],
                profile["Date"],
                profile["Continuous"],
                profile["Categorical"],
                contamination=contamination,
                outlier_fraction=0.05,
                seed=42,
                min_injected=5,
            )
            evaluation_results["outlier_detection"] = outlier_eval
            evaluation_results["html_block_outlier"] = outlier_eval.get("html_block")
            st.session_state["evaluation_results"] = evaluation_results
        except Exception as e:
            evaluation_results = st.session_state.get("evaluation_results") or {}
            evaluation_results["outlier_error"] = str(e)
            st.session_state["evaluation_results"] = evaluation_results

        st.session_state.stage_reached = max(st.session_state.stage_reached, 4)
        st.success("Outlier detection complete.")


    if st.session_state.outlier_report:
        rep = st.session_state.outlier_report
        c1, c2, c3 = st.columns(3)
        c1.metric("Continuous outliers", rep.get("continuous", 0))
        c2.metric("Categorical outliers", rep.get("categorical", 0))
        c3.metric("Overall flagged rows", rep.get("overall", 0))

        if "overall_outlier" in st.session_state.clean_df.columns:
            st.markdown("#### Flagged records")
            flagged = st.session_state.clean_df[st.session_state.clean_df["overall_outlier"]]
            st.dataframe(flagged.head(200), width="stretch")

            drop_outliers = st.checkbox("Remove flagged outlier rows from the cleaned dataset")
            if drop_outliers and st.button("Apply outlier removal"):
                st.session_state.clean_df = st.session_state.clean_df[
                    ~st.session_state.clean_df["overall_outlier"]
                ].reset_index(drop=True)
                st.success("Outlier rows removed.")

    if st.session_state.stage_reached >= 4:
        nav1, nav2 = st.columns([1, 1])
        if nav1.button("← Back to Step 3", key="back_stage_4"):
            st.session_state.current_stage = 2
            st.rerun()
        if nav2.button("Continue to Step 5 →", key="next_stage_4"):
            st.session_state.current_stage = 4
            st.rerun()
    else:
        if st.button("Skip outlier detection and continue", key="skip_outlier_stage"):
            st.session_state.current_stage = 4
            st.session_state.stage_reached = max(st.session_state.stage_reached, 4)
            st.rerun()
        st.info("Run outlier detection or skip it to continue to EDA.")

# ===================================================================
# STEP 5 — EDA
# ===================================================================
elif stage_idx == 4:
    st.subheader("Step 5 · Exploratory Data Analysis")

    if st.session_state.stage_reached < 3:
        st.warning("Please complete Step 3 (standardization & imputation) first.")
        st.stop()

    profile = st.session_state.profile
    df = st.session_state.clean_df

    st.markdown("#### Dataset summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

    numeric_cols = profile["Continuous"]
    categorical_cols = profile["Categorical"]

    tab1, tab2, tab3 = st.tabs(["Numeric distributions", "Categorical frequencies", "Correlation"])

    with tab1:
        if numeric_cols:
            selected_num = st.selectbox("Choose a numeric column", numeric_cols)
            colh, colb = st.columns(2)
            with colh:
                st.markdown("**Histogram**")
                hist_data = df[selected_num].dropna().value_counts(bins=20).sort_index()
                hist_data.index = hist_data.index.astype(str)
                st.bar_chart(hist_data)
            with colb:
                st.markdown("**Summary statistics**")
                st.dataframe(df[numeric_cols].describe().T, width="stretch")
        else:
            st.write("No continuous columns detected.")

    with tab2:
        if categorical_cols:
            selected_cat = st.selectbox("Choose a categorical column", categorical_cols)
            counts = df[selected_cat].value_counts().head(15)
            st.bar_chart(counts)
        else:
            st.write("No categorical columns detected.")

    with tab3:
        if len(numeric_cols) > 1:
            corr = df[numeric_cols].corr(numeric_only=True)
            st.dataframe(corr.style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1), width="stretch")
        else:
            st.write("Not enough numeric columns for a correlation matrix.")

    st.session_state.stage_reached = max(st.session_state.stage_reached, 5)
    nav1, nav2 = st.columns([1, 1])
    if nav1.button("← Back to Step 4", key="back_stage_5"):
        st.session_state.current_stage = 3
        st.rerun()
    if nav2.button("Continue to Step 6 →", key="next_stage_5"):
        st.session_state.current_stage = 5
        st.rerun()

# ===================================================================
# STEP 6 — Advanced Analysis
# ===================================================================
elif stage_idx == 5:
    st.subheader("Step 6 · Advanced Statistical & ML Analysis")

    if st.session_state.stage_reached < 3:
        st.warning("Please complete Step 3 (standardization & imputation) first.")
        st.stop()

    profile = st.session_state.profile
    df = st.session_state.clean_df

    # Group analysis types by category
    analysis_categories = {
        "Regression": [
            "Linear Regression",
            "Multiple Linear Regression",
            "Logistic Regression",
            "Generalized Linear Models (GLMs)",
        ],
        "Group Comparison": [
            "ANOVA (Analysis of Variance)",
            "MANOVA (Multivariate ANOVA)",
        ],
        "Dimensionality Reduction": [
            "Principal Component Analysis (PCA)",
            "Factor Analysis (EFA)",
        ],
        "Clustering & Classification": [
            "Cluster Analysis (K-Means)",
            "Discriminant Analysis",
        ],
        "Machine Learning": [
            "Decision Trees",
            "Random Forest",
            "Support Vector Machine (SVM)",
            "Neural Networks / MLP",
        ],
        "Time Series": [
            "Time Series Analysis",
            "ARIMA / SARIMA",
        ],
        "Specialized": [
            "Mixed Effects Models",
            "Survival Analysis",
        ],
    }

    # Flatten for selection
    analysis_options = []
    for cat, methods in analysis_categories.items():
        for m in methods:
            analysis_options.append(m)

    col1, col2 = st.columns([1, 2])
    with col1:
        selected_analysis = st.selectbox(
            "Choose analysis type",
            analysis_options,
            help="Select a statistical or machine learning analysis to run on your cleaned dataset.",
        )

        # Get analysis info
        info = anl.get_analysis_info(selected_analysis)
        if info:
            st.caption(info.get("description", ""))

    with col2:
        st.markdown("#### Analysis description")
        if selected_analysis == "Linear Regression":
            st.markdown(
                "Predict a continuous target variable using **one** predictor variable. "
                "Fits a straight-line relationship: y = mx + c."
            )
        elif selected_analysis == "Multiple Linear Regression":
            st.markdown(
                "Predict a continuous target using **multiple** predictor variables. "
                "Extends simple linear regression to handle several features simultaneously."
            )
        elif selected_analysis == "Logistic Regression":
            st.markdown(
                "Predict a **binary categorical** outcome using one or more predictors. "
                "Outputs class probabilities via the sigmoid function."
            )
        elif selected_analysis == "ANOVA (Analysis of Variance)":
            st.markdown(
                "Compare means across **three or more groups**. Tests if at least one "
                "group mean significantly differs from the others."
            )
        elif selected_analysis == "MANOVA (Multivariate ANOVA)":
            st.markdown(
                "Compare groups using **multiple continuous dependent variables** simultaneously. "
                "Accounts for correlations between outcomes."
            )
        elif selected_analysis == "Time Series Analysis":
            st.markdown(
                "Analyze data collected over time. Includes stationarity testing "
                "(ADF test), trend/seasonal decomposition, and basic forecasting readiness."
            )
        elif selected_analysis == "Generalized Linear Models (GLMs)":
            st.markdown(
                "Extend linear regression to non-normal outcomes. Supports Gaussian, "
                "Binomial (logistic), and Poisson families."
            )
        elif selected_analysis == "Mixed Effects Models":
            st.markdown(
                "Analyze hierarchical or repeated-measures data with both fixed and "
                "random effects. Requires a grouping column."
            )
        elif selected_analysis == "Survival Analysis":
            st.markdown(
                "Analyze time-to-event data. Includes Kaplan-Meier survival curves "
                "and Cox proportional hazards regression."
            )
        elif selected_analysis == "Cluster Analysis (K-Means)":
            st.markdown(
                "Group similar observations into clusters using K-Means. "
                "Minimizes within-cluster variance."
            )
        elif selected_analysis == "Principal Component Analysis (PCA)":
            st.markdown(
                "Reduce dimensionality by projecting data onto orthogonal components "
                "that capture maximum variance."
            )
        elif selected_analysis == "Factor Analysis (EFA)":
            st.markdown(
                "Identify latent (unobserved) factors that explain patterns in observed "
                "variables. Useful for scale development and construct validation."
            )
        elif selected_analysis == "Discriminant Analysis":
            st.markdown(
                "Classify observations into known groups based on continuous predictors. "
                "Finds linear boundaries that best separate classes."
            )
        elif selected_analysis == "Decision Trees":
            st.markdown(
                "Non-parametric supervised learning using tree-based decisions. "
                "Works for both classification and regression."
            )
        elif selected_analysis == "Random Forest":
            st.markdown(
                "Ensemble of decision trees that reduces overfitting. "
                "Provides feature importance rankings."
            )
        elif selected_analysis == "Support Vector Machine (SVM)":
            st.markdown(
                "Powerful classification or regression using kernel trick. "
                "Finds the optimal hyperplane that maximizes class separation."
            )
        elif selected_analysis == "Neural Networks / MLP":
            st.markdown(
                "Multi-layer perceptron for complex pattern recognition. "
                "Uses ReLU activation and Adam optimization."
            )
        elif selected_analysis == "ARIMA / SARIMA":
            st.markdown(
                "Time-series forecasting model (AutoRegressive Integrated Moving Average). "
                "Captures autocorrelation patterns in sequential data."
            )

    # ===================================================================
    # Auto-configure parameters for batch analysis
    # ===================================================================
    def _auto_configure_params(an_type: str, df_local, profile_local, numeric_cols_local, cat_cols_local, date_cols_local, identity_cols_local, all_cols_local):
        """Automatically configure parameters for batch-running all analyses."""
        if an_type == "Linear Regression":
            if len(numeric_cols_local) >= 2:
                tgt = numeric_cols_local[0]
                pred = numeric_cols_local[1]
                return {"target": tgt, "predictor": pred}
        elif an_type == "Multiple Linear Regression":
            if len(numeric_cols_local) >= 3:
                tgt = numeric_cols_local[0]
                preds = numeric_cols_local[1:4]
                return {"target": tgt, "predictors": preds}
        elif an_type == "Logistic Regression":
            binary_cats = [c for c in cat_cols_local if df_local[c].dropna().nunique() == 2]
            if binary_cats and len(numeric_cols_local) >= 1:
                return {"target": binary_cats[0], "predictors": numeric_cols_local[:3]}
        elif an_type == "ANOVA (Analysis of Variance)":
            if len(numeric_cols_local) >= 1 and len(cat_cols_local) >= 1:
                return {"target": numeric_cols_local[0], "group_col": cat_cols_local[0]}
        elif an_type == "MANOVA (Multivariate ANOVA)":
            if len(numeric_cols_local) >= 2 and len(cat_cols_local) >= 1:
                return {"dep_vars": numeric_cols_local[:3], "group_col": cat_cols_local[0]}
        elif an_type == "Time Series Analysis":
            if len(numeric_cols_local) >= 1 and len(date_cols_local) >= 1:
                return {"target": numeric_cols_local[0], "date_col": date_cols_local[0]}
        elif an_type == "ARIMA / SARIMA":
            if len(numeric_cols_local) >= 1 and len(date_cols_local) >= 1:
                return {"target": numeric_cols_local[0], "date_col": date_cols_local[0], "order": (1, 1, 1)}
        elif an_type == "Generalized Linear Models (GLMs)":
            if len(numeric_cols_local) >= 2:
                return {"target": numeric_cols_local[0], "predictors": numeric_cols_local[1:4], "family": "gaussian"}
        elif an_type == "Mixed Effects Models":
            if len(numeric_cols_local) >= 1 and len(cat_cols_local) >= 1:
                return {"target": numeric_cols_local[0], "predictors": numeric_cols_local[1:4], "group_col": cat_cols_local[0]}
        elif an_type == "Survival Analysis":
            if len(numeric_cols_local) >= 2:
                return {"duration_col": numeric_cols_local[0], "event_col": numeric_cols_local[1], "predictors": None}
        elif an_type == "Cluster Analysis (K-Means)":
            if len(numeric_cols_local) >= 2:
                return {"predictors": numeric_cols_local[:4], "n_clusters": 3}
        elif an_type == "Principal Component Analysis (PCA)":
            if len(numeric_cols_local) >= 3:
                return {"predictors": numeric_cols_local[:5], "n_components": min(3, len(numeric_cols_local))}
        elif an_type == "Factor Analysis (EFA)":
            if len(numeric_cols_local) >= 3:
                return {"predictors": numeric_cols_local[:5], "n_factors": min(2, len(numeric_cols_local))}
        elif an_type == "Discriminant Analysis":
            if len(cat_cols_local) >= 1 and len(numeric_cols_local) >= 2:
                return {"target": cat_cols_local[0], "predictors": numeric_cols_local[:4]}
        elif an_type in ["Decision Trees", "Random Forest", "Support Vector Machine (SVM)", "Neural Networks / MLP"]:
            if len(numeric_cols_local) >= 2:
                return {"target": numeric_cols_local[0], "predictors": numeric_cols_local[1:5]}
        return None

    st.markdown("---")

    # ===================================================================
    # Configure analysis parameters
    # ===================================================================
    st.markdown("### Configure Parameters")

    all_cols = list(df.columns)
    numeric_cols = [c for c in profile.get("Continuous", []) if c in df.columns]
    cat_cols = [c for c in profile.get("Categorical", []) if c in df.columns]
    date_cols = [c for c in profile.get("Date", []) if c in df.columns]
    identity_cols = [c for c in profile.get("Identity", []) if c in df.columns]

    params = {}

    if selected_analysis in ["Linear Regression"]:
        col_a, col_b = st.columns(2)
        with col_a:
            target = st.selectbox("Target (dependent) variable", numeric_cols, key="lr_target")
        with col_b:
            predictor = st.selectbox("Predictor (independent) variable", [c for c in all_cols if c != target], key="lr_pred")
        params["target"] = target
        params["predictor"] = predictor

    elif selected_analysis in ["Multiple Linear Regression", "Decision Trees", "Random Forest", "SVM", "Neural Networks"]:
        col_a, col_b = st.columns(2)
        with col_a:
            # Allow both numeric and categorical as target
            all_targetable = numeric_cols + cat_cols
            target = st.selectbox("Target (dependent) variable", all_targetable, key="ml_target")
        with col_b:
            predictors = st.multiselect(
                "Predictor variables", [c for c in all_cols if c != target and c not in identity_cols],
                default=[c for c in numeric_cols if c != target][:3],
                key="ml_predictors"
            )
        params["target"] = target
        params["predictors"] = predictors

    elif selected_analysis == "Logistic Regression":
        col_a, col_b = st.columns(2)
        with col_a:
            binary_cats = [c for c in cat_cols if df[c].dropna().nunique() == 2]
            if not binary_cats:
                # Try to use any categorical that's actually in data
                binary_cats = [c for c in cat_cols if df[c].dropna().nunique() > 0]
            target = st.selectbox("Target (binary categorical)", binary_cats if binary_cats else cat_cols, key="logit_target")
        with col_b:
            predictors = st.multiselect(
                "Predictor variables", [c for c in all_cols if c != target and c not in identity_cols],
                default=[c for c in numeric_cols[:3] if c != target],
                key="logit_predictors"
            )
        params["target"] = target
        params["predictors"] = predictors

    elif selected_analysis == "ANOVA (Analysis of Variance)":
        col_a, col_b = st.columns(2)
        with col_a:
            target = st.selectbox("Target (continuous outcome)", numeric_cols, key="anova_target")
        with col_b:
            group_col = st.selectbox("Group column (categorical)", cat_cols, key="anova_group")
        params["target"] = target
        params["group_col"] = group_col

    elif selected_analysis == "MANOVA (Multivariate ANOVA)":
        col_a, col_b = st.columns(2)
        with col_a:
            dep_vars = st.multiselect("Dependent variables (continuous, 2+)", numeric_cols, default=numeric_cols[:2], key="manova_dv")
        with col_b:
            group_col = st.selectbox("Group column (categorical)", cat_cols, key="manova_group")
        params["dep_vars"] = dep_vars
        params["group_col"] = group_col

    elif selected_analysis in ["Time Series Analysis", "ARIMA / SARIMA"]:
        col_a, col_b = st.columns(2)
        with col_a:
            target = st.selectbox("Target (numeric time series)", numeric_cols, key="ts_target")
        with col_b:
            date_col = st.selectbox("Date/time column", date_cols if date_cols else all_cols, key="ts_date")
            if not date_cols:
                st.warning("No date columns detected. Selected column will be parsed as dates.")
        params["target"] = target
        params["date_col"] = date_col
        if selected_analysis == "ARIMA / SARIMA":
            col_c, col_d, col_e = st.columns(3)
            with col_c:
                p = st.number_input("AR order (p)", min_value=0, max_value=5, value=1, key="arima_p")
            with col_d:
                d = st.number_input("Differencing (d)", min_value=0, max_value=2, value=1, key="arima_d")
            with col_e:
                q = st.number_input("MA order (q)", min_value=0, max_value=5, value=1, key="arima_q")
            params["order"] = (int(p), int(d), int(q))

    elif selected_analysis == "Generalized Linear Models (GLMs)":
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            target = st.selectbox("Target variable", all_cols, key="glm_target")
        with col_b:
            family = st.selectbox("Distribution family", ["gaussian", "binomial", "poisson"], key="glm_family")
        with col_c:
            predictors = st.multiselect(
                "Predictor variables", [c for c in all_cols if c != target and c not in identity_cols],
                default=[c for c in numeric_cols[:3] if c != target],
                key="glm_predictors"
            )
        params["target"] = target
        params["predictors"] = predictors
        params["family"] = family

    elif selected_analysis == "Mixed Effects Models":
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            target = st.selectbox("Target (continuous)", numeric_cols, key="mixed_target")
        with col_b:
            group_col = st.selectbox("Group/random-effects column", cat_cols, key="mixed_group")
        with col_c:
            predictors = st.multiselect(
                "Fixed-effect predictors", [c for c in all_cols if c != target and c != group_col and c not in identity_cols],
                default=[c for c in numeric_cols[:3] if c != target and c != group_col],
                key="mixed_predictors"
            )
        params["target"] = target
        params["predictors"] = predictors
        params["group_col"] = group_col

    elif selected_analysis == "Survival Analysis":
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            duration_col = st.selectbox("Duration/time column", numeric_cols, key="surv_duration")
        with col_b:
            event_col = st.selectbox("Event column (0/1 or binary)", [c for c in all_cols if c != duration_col], key="surv_event")
        with col_c:
            surv_predictors = st.multiselect(
                "Additional predictors (optional)", [c for c in all_cols if c not in [duration_col, event_col] and c not in identity_cols],
                key="surv_predictors"
            )
        params["duration_col"] = duration_col
        params["event_col"] = event_col
        params["predictors"] = surv_predictors if surv_predictors else None

    elif selected_analysis == "Cluster Analysis (K-Means)":
        col_a, col_b = st.columns(2)
        with col_a:
            n_clusters = st.slider("Number of clusters (K)", 2, 10, 3, key="kmeans_k")
        with col_b:
            clust_predictors = st.multiselect(
                "Features to cluster on", numeric_cols,
                default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols,
                key="kmeans_features"
            )
        params["predictors"] = clust_predictors
        params["n_clusters"] = n_clusters

    elif selected_analysis in ["Principal Component Analysis (PCA)", "Factor Analysis (EFA)"]:
        col_a, col_b = st.columns(2)
        with col_a:
            n_comp = st.slider("Number of components/factors", 2, min(10, len(numeric_cols)), min(3, len(numeric_cols)), key="pca_n")
        with col_b:
            pca_predictors = st.multiselect(
                "Variables to reduce", numeric_cols,
                default=numeric_cols[:min(5, len(numeric_cols))],
                key="pca_features"
            )
        params["predictors"] = pca_predictors
        if selected_analysis == "Principal Component Analysis (PCA)":
            params["n_components"] = n_comp
        else:
            params["n_factors"] = n_comp

    elif selected_analysis == "Discriminant Analysis":
        col_a, col_b = st.columns(2)
        with col_a:
            target = st.selectbox("Target (categorical groups)", cat_cols, key="lda_target")
        with col_b:
            lda_predictors = st.multiselect(
                "Predictor variables (continuous)", numeric_cols,
                default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols,
                key="lda_predictors"
            )
        params["target"] = target
        params["predictors"] = lda_predictors

    # ===================================================================
    # Helper to render chart_data visualizations
    # ===================================================================
    def _render_chart_data(result: dict, analysis_type: str):
        """Render visualizations based on chart_data from analysis results."""
        chart_data = result.get("chart_data")
        if not chart_data:
            return

        chart_type = chart_data.get("chart_type")

        if chart_type == "scatter" and analysis_type == "Linear Regression":
            # Render scatter plot from actual df columns
            pred = params.get("predictor")
            tgt = params.get("target")
            if pred and tgt and pred in df.columns and tgt in df.columns:
                scatter_df = df[[pred, tgt]].dropna()
                if len(scatter_df) > 10:
                    st.markdown("#### 📈 Regression Scatter Plot")
                    scatter_df = scatter_df.rename(columns={pred: "x", tgt: "y"})
                    st.scatter_chart(scatter_df, x="x", y="y")

        elif chart_type == "scree":
            # PCA scree plot
            ev = chart_data.get("explained_variance", [])
            if ev:
                st.markdown("#### 📊 Scree Plot (Explained Variance)")
                scree_df = pd.DataFrame({
                    "Component": [f"PC{i+1}" for i in range(len(ev))],
                    "Variance Ratio": ev,
                }).set_index("Component")
                st.bar_chart(scree_df)

        elif chart_type == "cluster":
            # K-Means cluster visualization (first 2 PCs of feature space)
            preds = params.get("predictors", [])
            labels = chart_data.get("labels", [])
            if preds and labels and len(preds) >= 2:
                from sklearn.decomposition import PCA as _PCA
                st.markdown("#### 🎯 Cluster Visualization (PCA-reduced)")
                X_raw = df[preds].dropna()
                if len(X_raw) >= 10:
                    from sklearn.preprocessing import StandardScaler
                    X_scaled = StandardScaler().fit_transform(X_raw.select_dtypes(include=np.number).fillna(0))
                    X_2d = _PCA(n_components=2).fit_transform(X_scaled)
                    clust_df = pd.DataFrame({
                        "PC1": X_2d[:, 0],
                        "PC2": X_2d[:, 1],
                        "Cluster": [str(i) for i in chart_data.get("labels", [])[:len(X_2d)]],
                    })
                    st.scatter_chart(clust_df, x="PC1", y="PC2", color="Cluster")

        elif chart_type == "line":
            # Time series line chart
            tgt = params.get("target")
            date_c = params.get("date_col")
            if tgt and date_c and tgt in df.columns and date_c in df.columns:
                ts_df = df[[date_c, tgt]].dropna().copy()
                try:
                    ts_df[date_c] = pd.to_datetime(ts_df[date_c], errors="coerce")
                    ts_df = ts_df.dropna().set_index(date_c).sort_index()
                    if len(ts_df) > 5:
                        st.markdown("#### 📈 Time Series Plot")
                        st.line_chart(ts_df)
                except Exception:
                    pass

    # ===================================================================
    # Run analysis button + results
    # ===================================================================
    st.markdown("---")

    col_run, col_batch = st.columns([2, 1])
    with col_run:
        if st.button(f"▶ Run {selected_analysis}", type="primary", use_container_width=True):
            with st.spinner(f"Running {selected_analysis}..."):
                result = anl.run_analysis(selected_analysis, df, **params)

            st.session_state["_last_analysis_result"] = result

            # Store analysis history
            if "analysis_history" not in st.session_state:
                st.session_state["analysis_history"] = []
            st.session_state["analysis_history"].append({
                "type": selected_analysis,
                "params": params,
                "result": result,
            })

    # Batch-run all analyses that can be auto-configured
    with col_batch:
        if st.button("🚀 Run All Analyses", type="secondary", use_container_width=True,
                     help="Run all applicable analyses with auto-detected parameters. Unsupported analyses will be skipped."):
            all_analyses = []
            for cat_label, methods in analysis_categories.items():
                for m in methods:
                    all_analyses.append(m)

            if "analysis_history" not in st.session_state:
                st.session_state["analysis_history"] = []

            progress_bar = st.progress(0, text="Running all analyses...")
            status_text = st.empty()

            # Auto-configure and run each analysis
            batch_results = []
            for i, an_type in enumerate(all_analyses):
                status_text.info(f"🔄 Running {an_type}...")
                auto_params = _auto_configure_params(an_type, df, profile, numeric_cols, cat_cols, date_cols, identity_cols, all_cols)
                if auto_params is None:
                    batch_results.append({"type": an_type, "result": {"error": "Skipped: insufficient columns/data"}})
                else:
                    try:
                        res = anl.run_analysis(an_type, df, **auto_params)
                        batch_results.append({"type": an_type, "params": auto_params, "result": res})
                        st.session_state["analysis_history"].append({
                            "type": an_type,
                            "params": auto_params,
                            "result": res,
                        })
                    except Exception as e:
                        batch_results.append({"type": an_type, "result": {"error": str(e)}})

                progress_bar.progress((i + 1) / len(all_analyses),
                                      text=f"Running {an_type}... ({i+1}/{len(all_analyses)})")

            progress_bar.empty()
            status_text.empty()

            # Show batch summary
            succeeded = sum(1 for br in batch_results if not br["result"].get("error"))
            failed = sum(1 for br in batch_results if br["result"].get("error"))
            st.success(f"✅ Batch complete: {succeeded} succeeded, {failed} failed/skipped")

            # Store last result as the final one
            if batch_results:
                st.session_state["_last_analysis_result"] = batch_results[-1]["result"]

    # Display last result
    if st.session_state.get("_last_analysis_result"):
        result = st.session_state["_last_analysis_result"]

        if result.get("error"):
            st.error(f"❌ {result['error']}")
        else:
            st.success("✅ Analysis completed successfully!")

            # Get the analysis type from history for context
            last_type = ""
            if st.session_state.get("analysis_history"):
                last_type = st.session_state["analysis_history"][-1]["type"]

            c1, c2 = st.columns([3, 2])

            with c1:
                st.markdown("#### 📊 Results Summary")
                if result.get("summary"):
                    st.text(result["summary"])
                if result.get("html_block"):
                    st.markdown(result["html_block"], unsafe_allow_html=True)

                # Render chart_data visualizations
                _render_chart_data(result, last_type)

            with c2:
                st.markdown("#### 📋 Details")
                details = result.get("details", {})
                if details:
                    for key, value in details.items():
                        if isinstance(value, dict):
                            with st.expander(f"{key}"):
                                st.json(value)
                        elif isinstance(value, list):
                            with st.expander(f"{key} ({len(value)} items)"):
                                st.write(value[:50])  # limit to 50 items
                        else:
                            try:
                                st.metric(key.replace("_", " ").title(), value)
                            except Exception:
                                st.caption(f"{key}: {value}")

            # ===================================================================
            # AI-Powered Interpretation (Gemini — privacy-safe, no raw data sent)
            # ===================================================================
            with st.expander("🤖 AI Interpretation (powered by Gemini)", expanded=False):
                interpret_btn = st.button(
                    "🔮 Generate Interpretation",
                    key="interpret_analysis_btn",
                    type="secondary",
                    use_container_width=True,
                )
                if interpret_btn:
                    with st.spinner("🤖 Gemini is interpreting the analysis..."):
                        try:
                            interpretation = ai.interpret_analysis_result(result, last_type)
                            st.markdown(
                                f"""
                                <div style='
                                    background:#EBF5FF;
                                    border:1px solid #B0BEC5;
                                    border-radius:14px;
                                    padding:1.2rem;
                                    margin-top:0.5rem;
                                    color:#1A237E;
                                    font-size:0.95rem;
                                    line-height:1.6;
                                '>
                                    {interpretation}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                        except Exception as e:
                            st.warning(f"AI interpretation unavailable: {str(e)}")

    # Display analysis history
    if st.session_state.get("analysis_history"):
        with st.expander("📚 Analysis History", expanded=False):
            for i, entry in enumerate(st.session_state["analysis_history"]):
                res = entry["result"]
                icon = "✅" if not res.get("error") else "❌"
                st.markdown(f"**{i+1}. {icon} {entry['type']}**")
                if res.get("summary"):
                    st.caption(res["summary"][:300])
                st.markdown("---")

    st.session_state.stage_reached = max(st.session_state.stage_reached, 6)
    nav1, nav2 = st.columns([1, 1])
    if nav1.button("← Back to Step 5", key="back_stage_6"):
        st.session_state.current_stage = 4
        st.rerun()
    if nav2.button("Continue to Step 7 →", key="next_stage_6"):
        st.session_state.current_stage = 6
        st.rerun()


elif stage_idx == 6:
    st.subheader("Step 7 · Export Cleaned Data & Report")

    if st.session_state.stage_reached < 3:
        st.warning("Please complete Step 3 (standardization & imputation) first.")
        st.stop()

    profile = st.session_state.profile
    df = st.session_state.clean_df

    q_before = pl.data_quality_score(raw_df)
    q_after = pl.data_quality_score(df)

    c1, c2 = st.columns(2)
    c1.metric("Quality score before", f"{q_before['overall_score']}%")
    c2.metric("Quality score after", f"{q_after['overall_score']}%")

    st.markdown("#### Export cleaned dataset")
    export_cols = st.columns(2)
    export_df = get_export_df(df)
    with export_cols[0]:
        st.download_button(
            "⬇️ Download as CSV",
            data=rp.export_dataframe(export_df, "csv"),
            file_name=f"{st.session_state.project_name.replace(' ', '_')}_cleaned.csv",
            mime="text/csv",
            width="stretch",
        )
    with export_cols[1]:
        st.download_button(
            "⬇️ Download as Excel",
            data=rp.export_dataframe(export_df, "excel"),
            file_name=f"{st.session_state.project_name.replace(' ', '_')}_cleaned.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )

    st.markdown("#### Export data quality & EDA report")
    if st.button("📄 Generate HTML report", type="primary"):
        with st.spinner("Building report..."):
            html_report = rp.build_html_report(
                st.session_state.project_name, raw_df, df, profile, q_before, q_after, st.session_state.action_log,
                evaluation_results=st.session_state.get("evaluation_results"),
                analysis_history=st.session_state.get("analysis_history"),
            )

        st.session_state["_html_report"] = html_report
        st.success("Report generated.")

    if st.button("← Back to Step 6", key="back_stage_7"):
        st.session_state.current_stage = 5
        st.rerun()

    if st.session_state.get("_html_report"):
        st.download_button(
            "⬇️ Download report (HTML)",
            data=st.session_state["_html_report"],
            file_name=f"{st.session_state.project_name.replace(' ', '_')}_report.html",
            mime="text/html",
            width="stretch",
        )

    st.balloons()

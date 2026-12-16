from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Sales & Demand Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
VIS_DIR = BASE_DIR / "outputs" / "visualizations"
MODEL_PATH = BASE_DIR / "sales_forecasting_model.pkl"
SUBMISSION_PATH = BASE_DIR / "sales_forecast_submission.csv"


def load_csv_safe(path: Path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as exc:
            st.warning(f"Could not read `{path.name}`: {exc}")
    return None


def find_report_file(prefix: str):
    if not REPORTS_DIR.exists():
        return None
    matches = sorted(REPORTS_DIR.glob(f"{prefix}*"))
    return matches[0] if matches else None


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            return None
    return None


st.title("📈 Sales & Demand Forecasting Dashboard")
st.caption("Task 1 • Interactive forecast explorer, reports viewer, and saved visualizations")

model = load_model()

# Sidebar status
st.sidebar.header("Project Assets Status")
st.sidebar.write("Model (`sales_forecasting_model.pkl`):", "✅ Loaded" if model is not None else "ℹ️ Not loaded / custom format")
st.sidebar.write("Submission CSV:", "✅ Available" if SUBMISSION_PATH.exists() else "❌ Missing")
st.sidebar.write("Reports Folder:", "✅ Found" if REPORTS_DIR.exists() else "❌ Missing")
st.sidebar.write("Visualizations Folder:", "✅ Found" if VIS_DIR.exists() else "❌ Missing")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Interactive Forecast",
    "📊 Forecast Reports",
    "🖼️ Visual Charts",
    "📥 Submission & Data",
])

# Tab 1: Interactive Forecast / Filter
with tab1:
    st.subheader("Interactive Forecast Explorer")

    daily_df = load_csv_safe(REPORTS_DIR / "daily_forecast_report.csv")
    item_df = load_csv_safe(REPORTS_DIR / "item_forecast_report.csv")
    store_df = load_csv_safe(REPORTS_DIR / "store_forecast_report.csv")
    monthly_df = load_csv_safe(find_report_file("monthly_forecast_report"))

    available_views = {}
    if daily_df is not None:
        available_views["Daily Forecast"] = daily_df
    if monthly_df is not None:
        available_views["Monthly Forecast"] = monthly_df
    if store_df is not None:
        available_views["Store Forecast"] = store_df
    if item_df is not None:
        available_views["Item Forecast"] = item_df

    if available_views:
        selected_view = st.selectbox("Select Forecast Report", list(available_views.keys()))
        df_view = available_views[selected_view].copy()

        # Optional filters for common column names
        filter_cols = st.columns(3)
        col_idx = 0
        for candidate in ["store", "Store", "store_nbr", "item", "Item", "item_nbr", "family"]:
            if candidate in df_view.columns and col_idx < 3:
                options = ["All"] + sorted(df_view[candidate].dropna().astype(str).unique().tolist())
                choice = filter_cols[col_idx].selectbox(f"Filter by {candidate}", options)
                if choice != "All":
                    df_view = df_view[df_view[candidate].astype(str) == choice]
                col_idx += 1

        st.dataframe(df_view.head(200), use_container_width=True)

        # Plot first numeric column if available
        numeric_cols = df_view.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            target_col = st.selectbox("Select Numeric Column to Plot", numeric_cols)
            st.line_chart(df_view[target_col].head(200))

        csv_bytes = df_view.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Download Filtered {selected_view} CSV",
            data=csv_bytes,
            file_name=f"filtered_{selected_view.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )
    else:
        st.info("Forecast CSV files were not found in `outputs/reports/`.")

    if model is not None:
        with st.expander("Model Inference Tester (Optional)"):
            st.write("Loaded model type:", type(model).__name__)
            st.caption("If your saved model expects specific engineered feature columns, run predictions inside `Sales_Forecasting.ipynb` or pass a matching feature row.")
            sample_input = st.text_input(
                "Enter comma-separated numeric feature values (if applicable)",
                placeholder="e.g., 1, 2, 2025, 6",
            )
            if st.button("Test Model Predict") and sample_input.strip():
                try:
                    vals = [float(x.strip()) for x in sample_input.split(",")]
                    pred = model.predict([vals])
                    st.success(f"Prediction Output: {pred[0]}")
                except Exception as exc:
                    st.error(f"Could not run direct prediction on raw input: {exc}")

# Tab 2: Reports & Model Performance
with tab2:
    st.subheader("Model Performance & Evaluation Reports")

    perf_file = find_report_file("final_model_performance")
    actual_pred_file = find_report_file("actual_vs_predicted_report")
    monthly_err_file = find_report_file("monthly_forecast_error_re")
    rec_err_file = find_report_file("recursive_forecast_error_r")

    report_map = {}
    for label, path in [
        ("Final Model Performance", perf_file),
        ("Actual vs Predicted Report", actual_pred_file),
        ("Monthly Forecast Error Report", monthly_err_file),
        ("Recursive Forecast Error Report", rec_err_file),
    ]:
        if path is not None:
            report_map[label] = path

    if report_map:
        chosen_report = st.selectbox("Choose Evaluation / Error Report", list(report_map.keys()))
        rep_df = load_csv_safe(report_map[chosen_report])
        if rep_df is not None:
            st.dataframe(rep_df, use_container_width=True)
    else:
        st.info("No evaluation reports found in `outputs/reports/`.")

# Tab 3: Saved Visualizations
with tab3:
    st.subheader("Forecast Visualizations")

    chart_files = [
        ("Daily Forecast", VIS_DIR / "daily_forecast.png"),
        ("Monthly Forecast", VIS_DIR / "monthly_forecast.png"),
        ("Store Forecast", VIS_DIR / "store_forecast.png"),
        ("Item Forecast", VIS_DIR / "item_forecast.png"),
    ]

    cols = st.columns(2)
    shown_any = False
    for idx, (title, img_path) in enumerate(chart_files):
        if img_path.exists():
            shown_any = True
            with cols[idx % 2]:
                st.markdown(f"**{title}**")
                st.image(str(img_path), use_container_width=True)

    if not shown_any:
        st.info("No PNG charts found in `outputs/visualizations/`.")

# Tab 4: Submission & Raw Data Preview
with tab4:
    st.subheader("Submission & Dataset Preview")

    dataset_options = {}
    if SUBMISSION_PATH.exists():
        dataset_options["sales_forecast_submission.csv"] = SUBMISSION_PATH
    for name in ["train.csv", "test.csv", "sample_submission.csv"]:
        p = DATA_DIR / name
        if p.exists():
            dataset_options[f"data/{name}"] = p

    if dataset_options:
        picked = st.selectbox("Select File to Preview", list(dataset_options.keys()))
        preview_df = load_csv_safe(dataset_options[picked])
        if preview_df is not None:
            st.write(f"Rows: `{len(preview_df):,}` | Columns: `{len(preview_df.columns)}`")
            st.dataframe(preview_df.head(100), use_container_width=True)
            if picked == "sales_forecast_submission.csv":
                st.download_button(
                    label="Download sales_forecast_submission.csv",
                    data=preview_df.to_csv(index=False).encode("utf-8"),
                    file_name="sales_forecast_submission.csv",
                    mime="text/csv",
                )
    else:
        st.info("No dataset or submission CSV found.")
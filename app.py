"""
Enterprise Business Analytics Studio
------------------------------------
A senior-analyst-grade, user-friendly, executive-ready Streamlit application
for interactive dataset upload, automated processing, numerical analysis,
visual storytelling, time-series forecasting, segmentation, anomaly detection,
and boardroom reporting.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import (
    aggregate_time_series,
    descriptive_statistics,
    detect_anomalies,
    detect_primary_dimension,
    detect_primary_metric,
    forecast_time_series,
    format_number,
    generate_executive_insights,
    pareto_analysis,
    run_group_hypothesis_test,
    run_kmeans_segmentation,
    top_correlations,
)
from src.charts import (
    CORPORATE_PALETTE,
    PALETTE_OPTIONS,
    apply_executive_layout,
    plot_anomaly_scatter,
    plot_bar_chart,
    plot_box_or_violin,
    plot_correlation_heatmap,
    plot_forecast_chart,
    plot_hierarchy_chart,
    plot_histogram,
    plot_line_or_area,
    plot_missing_values_bar,
    plot_pareto_chart,
    plot_pie_or_donut,
    plot_scatter_with_ols,
)
from src.data_loader import (
    SUPPORTED_EXTENSIONS,
    generate_sample_mnc_dataset,
    get_excel_sheet_names,
    load_uploaded_file,
)
from src.processor import (
    apply_cleaning_pipeline,
    auto_standardize_types,
    build_column_profile,
    compute_quality_score,
    infer_schema,
)
from src.ui_components import (
    export_excel_workbook,
    generate_html_report,
    generate_markdown_report,
    inject_custom_css,
    render_banner,
    render_insight_card,
    render_kpi_card,
    render_section_heading,
)


st.set_page_config(
    page_title="Enterprise Business Analytics Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def _init_state() -> None:
    if "raw_df" not in st.session_state:
        sample = generate_sample_mnc_dataset(1200, seed=42)
        std_sample, actions = auto_standardize_types(sample)
        st.session_state.raw_df = sample
        st.session_state.df = std_sample
        st.session_state.dataset_name = "Enterprise Sample Sales (2024–2025)"
        st.session_state.source_hash = "sample_default"
        st.session_state.audit_actions = actions or ["Loaded built-in enterprise sample dataset."]
        st.session_state.last_cleaning_report = None
        st.session_state.is_sample = True


_init_state()


def _deduplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure uploaded DataFrames never fail due to duplicate header names."""
    cols = []
    seen: Dict[str, int] = {}
    for c in df.columns:
        name = str(c).strip() or "Column"
        if name in seen:
            seen[name] += 1
            cols.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            cols.append(name)
    out = df.copy()
    out.columns = cols
    return out


# ---------------------------------------------------------------------------
# Sidebar: Quick Upload, Dataset Status, Navigation
# ---------------------------------------------------------------------------
NAV_PAGES = [
    "🏠 Executive Overview",
    "📤 Data Upload & Processing",
    "🔢 Numerical & Statistical Analysis",
    "📈 Charts & Visual Studio",
    "🔮 Trends & Forecasting",
    "🎯 Segmentation & Anomalies",
    "📑 Executive Report & Export",
]

with st.sidebar:
    st.markdown(
        """
        <div style="padding:0.4rem 0 0.7rem 0; border-bottom:1px solid #E3E8EE; margin-bottom:0.8rem;">
            <div style="font-size:1.18rem; font-weight:800; color:#1B4F72;">📊 BizPulse Analytics</div>
            <div style="font-size:0.78rem; color:#5D6D7E;">Enterprise Business Analytics Studio</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio("Navigation", NAV_PAGES, index=0)

    st.divider()
    st.markdown("**Quick Dataset Upload**")
    uploaded_file = st.file_uploader(
        "Upload CSV, Excel, TSV, or JSON",
        type=SUPPORTED_EXTENSIONS,
        key="sidebar_uploader",
        help="Upload your business dataset from any page. It will be profiled and processed automatically.",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        sheet_choice: Optional[str] = None
        if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
            try:
                sheets = get_excel_sheet_names(file_bytes)
                if len(sheets) > 1:
                    sheet_choice = st.selectbox("Select Excel Sheet", sheets, key="sidebar_sheet")
                else:
                    sheet_choice = sheets[0]
            except Exception as exc:
                st.error(f"Could not read Excel sheets: {exc}")

        file_hash = hashlib.md5(file_bytes + (sheet_choice or "").encode()).hexdigest()
        if st.session_state.source_hash != file_hash:
            try:
                loaded_df, info_msg = load_uploaded_file(file_bytes, uploaded_file.name, sheet_choice)
                loaded_df = _deduplicate_columns(loaded_df)
                std_df, actions = auto_standardize_types(loaded_df)
                st.session_state.raw_df = loaded_df
                st.session_state.df = std_df
                st.session_state.dataset_name = uploaded_file.name if not sheet_choice else f"{uploaded_file.name} [{sheet_choice}]"
                st.session_state.source_hash = file_hash
                st.session_state.audit_actions = [info_msg] + actions
                st.session_state.last_cleaning_report = None
                st.session_state.is_sample = False
                st.success("Dataset loaded & auto-profiled!")
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        if st.button("Sample Data", width="stretch", help="Load built-in MNC enterprise sales dataset"):
            sample = generate_sample_mnc_dataset(1200, seed=42)
            std_sample, actions = auto_standardize_types(sample)
            st.session_state.raw_df = sample
            st.session_state.df = std_sample
            st.session_state.dataset_name = "Enterprise Sample Sales (2024–2025)"
            st.session_state.source_hash = "sample_default"
            st.session_state.audit_actions = actions or ["Loaded built-in sample dataset."]
            st.session_state.last_cleaning_report = None
            st.session_state.is_sample = True
            st.rerun()
    with col_sb2:
        if st.button("Reset Raw", width="stretch", help="Undo cleaning steps and restore original uploaded data"):
            std_df, actions = auto_standardize_types(st.session_state.raw_df)
            st.session_state.df = std_df
            st.session_state.audit_actions = ["Reset active dataset to standardized raw upload."] + actions
            st.session_state.last_cleaning_report = None
            st.rerun()

    # Active dataset status card
    active_raw_quality = compute_quality_score(st.session_state.df)
    st.markdown(
        f"""
        <div style="background:#F4F6F9; border-radius:10px; padding:0.7rem 0.85rem; margin-top:0.6rem; font-size:0.8rem;">
            <div style="font-weight:700; color:#1B4F72; margin-bottom:0.2rem;">Active Dataset</div>
            <div style="color:#1C2833; word-break:break-word;">{st.session_state.dataset_name}</div>
            <div style="color:#5D6D7E; margin-top:0.25rem;">
                Rows: <b>{len(st.session_state.df):,}</b> &nbsp;|&nbsp; Cols: <b>{len(st.session_state.df.columns)}</b><br>
                Quality: <b>{active_raw_quality['overall']}/100</b> ({active_raw_quality['grade']})
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Global Interactive Filter Bar (applies cleanly across all analysis pages)
# ---------------------------------------------------------------------------
def apply_global_filters(df: pd.DataFrame) -> pd.DataFrame:
    schema = infer_schema(df)
    filterable_cats = [c for c in schema.categorical_cols if 2 <= df[c].nunique(dropna=True) <= 40]
    has_filters = bool(schema.datetime_cols or filterable_cats)
    if not has_filters:
        return df

    filtered = df.copy()
    active_count = 0

    with st.expander("🔎 Global Filters — slice the active dataset across all charts & KPIs", expanded=False):
        fc1, fc2 = st.columns([1, 2])
        with fc1:
            if schema.datetime_cols:
                dt_col = st.selectbox("Date Filter Column", ["None"] + schema.datetime_cols, index=1, key="gf_dt_col")
                if dt_col != "None":
                    valid_dates = pd.to_datetime(filtered[dt_col], errors="coerce").dropna()
                    if not valid_dates.empty:
                        min_d, max_d = valid_dates.min().date(), valid_dates.max().date()
                        date_range = st.date_input(
                            "Date Range",
                            value=(min_d, max_d),
                            min_value=min_d,
                            max_value=max_d,
                            key=f"gf_range_{dt_col}_{min_d}_{max_d}",
                        )
                        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                            start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
                            s_dt = pd.to_datetime(filtered[dt_col], errors="coerce")
                            filtered = filtered[(s_dt >= start_d) & (s_dt <= end_d)]
                            if date_range[0] != min_d or date_range[1] != max_d:
                                active_count += 1
        with fc2:
            if filterable_cats:
                selected_filter_cols = st.multiselect(
                    "Filter by Categorical Column(s)",
                    filterable_cats,
                    default=[],
                    max_selections=4,
                    key="gf_cat_cols",
                )
                if selected_filter_cols:
                    cat_cols_ui = st.columns(min(len(selected_filter_cols), 2))
                    for idx, c in enumerate(selected_filter_cols):
                        opts = sorted(df[c].dropna().astype(str).unique().tolist())
                        with cat_cols_ui[idx % 2]:
                            chosen = st.multiselect(f"{c}", opts, default=opts, key=f"gf_val_{c}_{len(opts)}")
                            if chosen and len(chosen) < len(opts):
                                filtered = filtered[filtered[c].astype(str).isin(chosen)]
                                active_count += 1

        if active_count > 0:
            st.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** rows ({len(filtered)/max(len(df),1)*100:.1f}%) with {active_count} active filter(s).")
        else:
            st.caption(f"Showing all **{len(filtered):,}** records (no filters applied).")

    return filtered


base_df: pd.DataFrame = st.session_state.df
df: pd.DataFrame = apply_global_filters(base_df) if page != "📤 Data Upload & Processing" else base_df
schema = infer_schema(df)
quality = compute_quality_score(df)

if st.session_state.is_sample and page == "🏠 Executive Overview":
    st.info(
        "Currently exploring the **built-in MNC Enterprise Sample Dataset** (1,208 records, with slight real-world missing values, duplicates, and outliers). "
        "Upload your own CSV/Excel/TSV/JSON anytime from the sidebar or **Data Upload & Processing** page."
    )

if df.empty:
    st.warning("No records match the current filters. Adjust or clear your Global Filters above to view analytics.")
    st.stop()


# ===========================================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ===========================================================================
if page == "🏠 Executive Overview":
    render_banner(
        "Executive Overview",
        f"Instant KPIs, plain-English insights, and visual summary for: {st.session_state.dataset_name}",
    )

    primary_metric = detect_primary_metric(schema.numeric_cols)
    primary_dim = detect_primary_dimension(df, schema.categorical_cols)

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Records", f"{len(df):,}", f"{len(df.columns)} active columns", accent="navy")
    with k2:
        accent_q = "teal" if quality["overall"] >= 90 else ("amber" if quality["overall"] >= 70 else "crimson")
        render_kpi_card("Data Quality Score", f"{quality['overall']}/100", f"{quality['grade']} • {quality['missing_pct']}% missing", accent=accent_q)
    with k3:
        if primary_metric:
            total_val = float(df[primary_metric].sum())
            render_kpi_card(f"Total {primary_metric}", format_number(total_val), f"Avg: {format_number(df[primary_metric].mean())}", accent="teal")
        else:
            render_kpi_card("Categorical Fields", f"{len(schema.categorical_cols)}", f"{len(schema.datetime_cols)} date/time column(s)", accent="teal")
    with k4:
        if primary_metric:
            med_val = float(df[primary_metric].median())
            render_kpi_card(f"Median {primary_metric}", format_number(med_val), f"Max: {format_number(df[primary_metric].max())}", accent="amber")
        else:
            render_kpi_card("Duplicate Rows", f"{quality['duplicate_rows']:,}", f"{quality['duplicate_pct']}% of dataset", accent="amber")

    # Optional secondary metric selector strip
    if len(schema.numeric_cols) >= 2:
        extra_metrics = [c for c in schema.numeric_cols if c != primary_metric][:4]
        st.markdown("")
        m_cols = st.columns(len(extra_metrics))
        for col_ui, m_name in zip(m_cols, extra_metrics):
            s = df[m_name].dropna()
            with col_ui:
                render_kpi_card(
                    m_name,
                    format_number(float(s.sum())) if len(s) else "—",
                    f"Mean: {format_number(float(s.mean()))} | Med: {format_number(float(s.median()))}" if len(s) else "No data",
                    accent="navy",
                )

    st.markdown("")
    left_col, right_col = st.columns([1.05, 1.35])

    with left_col:
        render_section_heading("Automated Executive Insights")
        insights = generate_executive_insights(df)
        for ins in insights:
            render_insight_card(ins["title"], ins["body"], ins["severity"])

        render_section_heading("Dataset Structure")
        st.markdown(
            f'<span class="badge-pill">Numeric: {len(schema.numeric_cols)}</span>'
            f'<span class="badge-pill">Categorical: {len(schema.categorical_cols)}</span>'
            f'<span class="badge-pill">Date/Time: {len(schema.datetime_cols)}</span>'
            f'<span class="badge-pill">Boolean: {len(schema.boolean_cols)}</span>'
            f'<span class="badge-pill">ID/Text: {len(schema.id_like_cols)}</span>',
            unsafe_allow_html=True,
        )

    with right_col:
        render_section_heading("Executive Visual Summary")
        if schema.datetime_cols and primary_metric:
            dt_col = schema.datetime_cols[0]
            ts = aggregate_time_series(df, dt_col, primary_metric, freq="ME", agg="sum")
            if len(ts) >= 2:
                fig_ts = plot_line_or_area(ts, "Period", "Value", area=True, title=f"Monthly {primary_metric} Trend")
                st.plotly_chart(fig_ts, width="stretch")
        elif primary_metric:
            fig_hist = plot_histogram(df, primary_metric, title=f"Distribution of {primary_metric}")
            st.plotly_chart(fig_hist, width="stretch")

        if primary_dim and primary_metric:
            cat_agg = (
                df.groupby(primary_dim, dropna=False)[primary_metric]
                .sum()
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )
            cat_agg[primary_dim] = cat_agg[primary_dim].fillna("Unknown").astype(str)
            fig_cat = plot_bar_chart(
                cat_agg.iloc[::-1],
                x_col=primary_dim,
                y_col=primary_metric,
                orientation="h",
                title=f"Top {primary_dim} by {primary_metric}",
                show_values=True,
            )
            st.plotly_chart(fig_cat, width="stretch")

    render_section_heading("Quick Data Preview (Top 15 Rows)")
    st.dataframe(df.head(15), width="stretch", height=320)


# ===========================================================================
# PAGE 2: DATA UPLOAD & PROCESSING
# ===========================================================================
elif page == "📤 Data Upload & Processing":
    render_banner(
        "Data Upload & Processing",
        "Ingest any business dataset, audit its health, apply automated cleaning, and inspect before/after quality.",
    )

    tab_upload, tab_clean, tab_profile = st.tabs(["📥 Upload & Preview", "🧹 Automated Cleaning Studio", "📋 Schema & Quality Audit"])

    with tab_upload:
        st.markdown("Upload a file here (or via the sidebar from any page). Supported formats: **CSV, Excel (.xlsx/.xls), TSV, TXT, JSON** (up to 200 MB).")
        main_up = st.file_uploader("Drop your dataset here", type=SUPPORTED_EXTENSIONS, key="main_uploader")
        if main_up is not None:
            fb = main_up.getvalue()
            sheet_sel: Optional[str] = None
            if main_up.name.lower().endswith((".xlsx", ".xls")):
                sheets = get_excel_sheet_names(fb)
                if len(sheets) > 1:
                    sheet_sel = st.selectbox("Select worksheet", sheets, key="main_sheet_sel")
                else:
                    sheet_sel = sheets[0]
            fhash = hashlib.md5(fb + (sheet_sel or "").encode()).hexdigest()
            if st.session_state.source_hash != fhash:
                try:
                    loaded, msg = load_uploaded_file(fb, main_up.name, sheet_sel)
                    loaded = _deduplicate_columns(loaded)
                    std_df, actions = auto_standardize_types(loaded)
                    st.session_state.raw_df = loaded
                    st.session_state.df = std_df
                    st.session_state.dataset_name = main_up.name if not sheet_sel else f"{main_up.name} [{sheet_sel}]"
                    st.session_state.source_hash = fhash
                    st.session_state.audit_actions = [msg] + actions
                    st.session_state.last_cleaning_report = None
                    st.session_state.is_sample = False
                    st.success(msg)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load file: {exc}")

        cur_df = st.session_state.df
        cur_q = compute_quality_score(cur_df)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Rows", f"{len(cur_df):,}", "Total observations")
        with c2:
            render_kpi_card("Columns", f"{len(cur_df.columns)}", f"{len(infer_schema(cur_df).numeric_cols)} numeric", accent="teal")
        with c3:
            render_kpi_card("Missing Cells", f"{cur_q['missing_cells']:,}", f"{cur_q['missing_pct']}% of all cells", accent="amber" if cur_q["missing_cells"] else "teal")
        with c4:
            render_kpi_card("Duplicate Rows", f"{cur_q['duplicate_rows']:,}", f"{cur_q['duplicate_pct']}% duplicate", accent="crimson" if cur_q["duplicate_rows"] else "teal")

        render_section_heading("Active Dataset Preview")
        n_preview = st.slider("Number of rows to preview", 10, min(500, max(10, len(cur_df))), min(50, len(cur_df)))
        st.dataframe(cur_df.head(n_preview), width="stretch", height=380)

    with tab_clean:
        st.markdown("Configure your automated cleaning pipeline below or click **Apply Cleaning Pipeline** with senior-analyst defaults.")
        with st.form("cleaning_form"):
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                opt_std = st.checkbox("Auto-infer dates & currency/percent numbers", value=True)
                opt_trim = st.checkbox("Trim extra whitespace in text", value=True)
                opt_dup = st.checkbox("Remove exact duplicate rows", value=True)
            with cc2:
                opt_num_imp = st.selectbox("Missing numeric values", ["median", "mean", "zero", "none"], index=0)
                opt_cat_imp = st.selectbox("Missing categorical values", ["mode", "unknown", "none"], index=0)
                opt_drop_rows = st.checkbox("Drop rows with any missing value instead", value=False)
            with cc3:
                opt_drop_high = st.slider("Drop columns with ≥ X% missing (100 = disable)", 50, 100, 70, step=5)
                opt_const = st.checkbox("Drop constant (single-value) columns", value=False)
                opt_cap = st.checkbox("Cap extreme numeric outliers (IQR)", value=False)

            submitted = st.form_submit_button("✨ Apply Cleaning Pipeline", type="primary", width="stretch")

        if submitted:
            cleaned_df, report = apply_cleaning_pipeline(
                st.session_state.raw_df,
                standardize_types=opt_std,
                remove_duplicates=opt_dup,
                trim_text=opt_trim,
                drop_high_missing_pct=float(opt_drop_high),
                drop_constant_cols=opt_const,
                numeric_impute=opt_num_imp,
                categorical_impute=opt_cat_imp,
                cap_outliers=opt_cap,
                drop_missing_rows=opt_drop_rows,
            )
            st.session_state.df = cleaned_df
            st.session_state.last_cleaning_report = report
            st.session_state.audit_actions = report.actions
            st.success("Cleaning pipeline executed successfully! All charts, KPIs, and exports now use the cleaned data.")

        rep = st.session_state.last_cleaning_report
        if rep is not None:
            render_section_heading("Before vs. After Cleaning Impact")
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Rows", f"{rep.after_rows:,}", f"{rep.after_rows - rep.before_rows:+,}")
            b2.metric("Columns", f"{rep.after_cols}", f"{rep.after_cols - rep.before_cols:+}")
            b3.metric("Missing Cells", f"{rep.after_missing:,}", f"{rep.after_missing - rep.before_missing:+,}", delta_color="inverse")
            b4.metric("Duplicate Rows", f"{rep.after_duplicates:,}", f"{rep.after_duplicates - rep.before_duplicates:+,}", delta_color="inverse")

        render_section_heading("Processing Audit Log")
        for act in st.session_state.audit_actions:
            st.markdown(f"- {act}")

        st.download_button(
            "⬇️ Download Cleaned Dataset (CSV)",
            data=st.session_state.df.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            width="stretch",
        )

    with tab_profile:
        cur_df = st.session_state.df
        cur_q = compute_quality_score(cur_df)
        q1, q2, q3 = st.columns(3)
        with q1:
            render_kpi_card("Completeness", f"{cur_q['completeness']}%", f"{cur_q['missing_cells']:,} missing cells", accent="teal")
        with q2:
            render_kpi_card("Uniqueness", f"{cur_q['uniqueness']}%", f"{cur_q['duplicate_rows']:,} duplicates", accent="navy")
        with q3:
            render_kpi_card("Consistency", f"{cur_q['consistency']}%", f"{cur_q['outlier_pct']}% outlier cells", accent="amber")

        render_section_heading("Missing Values Overview")
        st.plotly_chart(plot_missing_values_bar(cur_df), width="stretch")

        render_section_heading("Column-by-Column Schema Audit")
        profile_df = build_column_profile(cur_df)
        st.dataframe(profile_df, width="stretch", height=400)


# ===========================================================================
# PAGE 3: NUMERICAL & STATISTICAL ANALYSIS
# ===========================================================================
elif page == "🔢 Numerical & Statistical Analysis":
    render_banner(
        "Numerical & Statistical Analysis",
        "Complete quantitative representation, summary statistics, pivot tables, correlations, and hypothesis testing.",
    )

    tab_desc, tab_pivot, tab_corr, tab_cat, tab_test = st.tabs(
        ["📊 Descriptive Stats", "🧮 Pivot & Group-By", "🔗 Correlation Matrix", "🏷️ Category Frequency", "🧪 Hypothesis Testing"]
    )

    with tab_desc:
        if not schema.numeric_cols:
            st.info("No numeric columns detected in this dataset.")
        else:
            stats_df = descriptive_statistics(df, schema.numeric_cols)
            st.dataframe(stats_df, width="stretch", height=min(520, len(stats_df) * 38 + 60))

            sel_metric = st.selectbox("Inspect Numeric Representation & Distribution", schema.numeric_cols)
            s = df[sel_metric].dropna()
            if len(s) > 0:
                mc1, mc2, mc3, mc4, mc5 = st.columns(5)
                mc1.metric("Sum", format_number(float(s.sum())))
                mc2.metric("Mean", format_number(float(s.mean())))
                mc3.metric("Median", format_number(float(s.median())))
                mc4.metric("Std Dev", format_number(float(s.std())))
                mc5.metric("IQR (Q3−Q1)", format_number(float(s.quantile(0.75) - s.quantile(0.25))))

                st.plotly_chart(plot_histogram(df, sel_metric, title=f"Distribution & Box Summary: {sel_metric}"), width="stretch")

                st.caption(
                    f"Percentiles for `{sel_metric}` — P5: **{format_number(float(s.quantile(0.05)))}** | "
                    f"P25: **{format_number(float(s.quantile(0.25)))}** | P50: **{format_number(float(s.quantile(0.50)))}** | "
                    f"P75: **{format_number(float(s.quantile(0.75)))}** | P95: **{format_number(float(s.quantile(0.95)))}** | "
                    f"P99: **{format_number(float(s.quantile(0.99)))}**"
                )

    with tab_pivot:
        if not schema.categorical_cols or not schema.numeric_cols:
            st.info("Need at least one categorical and one numeric column to build pivot tables.")
        else:
            pc1, pc2, pc3, pc4 = st.columns(4)
            with pc1:
                row_dim = st.selectbox("Row Dimension", schema.categorical_cols, index=0)
            with pc2:
                col_opts = ["None"] + [c for c in schema.categorical_cols if c != row_dim]
                col_dim = st.selectbox("Column Dimension (optional)", col_opts, index=0)
            with pc3:
                val_col = st.selectbox("Numeric Metric", schema.numeric_cols, index=schema.numeric_cols.index(detect_primary_metric(schema.numeric_cols)))
            with pc4:
                agg_fn = st.selectbox("Aggregation", ["sum", "mean", "median", "count", "min", "max", "std"], index=0)

            if col_dim == "None":
                pivot = (
                    df.groupby(row_dim, dropna=False)[val_col]
                    .agg(agg_fn)
                    .reset_index()
                    .rename(columns={val_col: f"{agg_fn.title()}({val_col})"})
                    .sort_values(by=f"{agg_fn.title()}({val_col})", ascending=False)
                )
                total_v = pivot[f"{agg_fn.title()}({val_col})"].sum()
                if agg_fn == "sum" and total_v != 0:
                    pivot["% of Total"] = (pivot[f"{agg_fn.title()}({val_col})"] / total_v * 100.0).round(2)
                st.dataframe(pivot, width="stretch", height=420)
                st.plotly_chart(
                    plot_bar_chart(pivot.head(15), row_dim, f"{agg_fn.title()}({val_col})", title=f"{agg_fn.title()} of {val_col} by {row_dim}", show_values=True),
                    width="stretch",
                )
            else:
                pivot = pd.pivot_table(
                    df,
                    index=row_dim,
                    columns=col_dim,
                    values=val_col,
                    aggfunc=agg_fn,
                    fill_value=0,
                    margins=True,
                    margins_name="Grand Total",
                ).round(2)
                st.dataframe(pivot, width="stretch", height=420)

                heatmap_data = pivot.drop(index="Grand Total", errors="ignore").drop(columns="Grand Total", errors="ignore")
                if not heatmap_data.empty and heatmap_data.shape[0] <= 30 and heatmap_data.shape[1] <= 20:
                    fig_hm = px.imshow(heatmap_data, text_auto=".2s", color_continuous_scale="Blues", aspect="auto")
                    st.plotly_chart(apply_executive_layout(fig_hm, title=f"Pivot Heatmap: {agg_fn.title()}({val_col})"), width="stretch")

    with tab_corr:
        if len(schema.numeric_cols) < 2:
            st.info("Need at least 2 numeric columns to compute correlations.")
        else:
            corr_method = st.radio("Correlation Method", ["pearson", "spearman", "kendall"], horizontal=True)
            corr_mat, pairs_df = top_correlations(df, schema.numeric_cols, method=corr_method, top_n=15)
            cl, cr = st.columns([1.3, 1.0])
            with cl:
                st.plotly_chart(plot_correlation_heatmap(corr_mat, title=f"{corr_method.title()} Correlation Matrix"), width="stretch")
            with cr:
                render_section_heading("Top Ranked Driver Pairs")
                st.dataframe(pairs_df, width="stretch", height=420)

    with tab_cat:
        if not schema.categorical_cols:
            st.info("No categorical columns found.")
        else:
            cat_col = st.selectbox("Select Categorical Column", schema.categorical_cols)
            vc = df[cat_col].fillna("Missing / Unknown").astype(str).value_counts().reset_index()
            vc.columns = [cat_col, "Count"]
            vc["Share (%)"] = (vc["Count"] / max(len(df), 1) * 100.0).round(2)
            vc["Cumulative (%)"] = vc["Share (%)"].cumsum().clip(upper=100.0).round(2)
            cl, cr = st.columns([1, 1.2])
            with cl:
                st.dataframe(vc, width="stretch", height=400)
            with cr:
                st.plotly_chart(plot_bar_chart(vc.head(15), cat_col, "Count", title=f"Frequency of {cat_col}", show_values=True), width="stretch")

    with tab_test:
        if not schema.categorical_cols or not schema.numeric_cols:
            st.info("Need at least one categorical group column and one numeric metric.")
        else:
            test_cats = [c for c in schema.categorical_cols if 2 <= df[c].nunique(dropna=True) <= 20]
            if not test_cats:
                st.info("No categorical column with 2–20 groups available for hypothesis testing.")
            else:
                tc1, tc2 = st.columns(2)
                with tc1:
                    g_col = st.selectbox("Group Column", test_cats)
                with tc2:
                    m_col = st.selectbox("Numeric Metric to Compare", schema.numeric_cols, key="ht_metric")
                res = run_group_hypothesis_test(df, g_col, m_col)
                if "error" in res:
                    st.warning(res["error"])
                else:
                    render_insight_card(
                        f"{res['test_name']} — {'Significant' if res['significant'] else 'Not Significant'}",
                        res["interpretation"],
                        severity="positive" if res["significant"] else "info",
                    )
                    r1, r2 = st.columns(2)
                    r1.metric("Test Statistic", f"{res['statistic']:.4f}")
                    r2.metric("p-value", f"{res['p_value']:.4g}")
                    st.dataframe(res["summary"], width="stretch")
                    st.plotly_chart(plot_box_or_violin(df, g_col, m_col, kind="box", title=f"{m_col} Spread across {g_col}"), width="stretch")


# ===========================================================================
# PAGE 4: CHARTS & VISUAL STUDIO
# ===========================================================================
elif page == "📈 Charts & Visual Studio":
    render_banner(
        "Charts & Visual Studio",
        "Interactive executive chart builder — bar, line, area, donut, scatter with OLS trend, histogram, box, violin, treemap, and sunburst.",
    )

    chart_types = [
        "Bar Chart",
        "Horizontal Bar Chart",
        "Line Chart",
        "Area Chart",
        "Donut / Pie Chart",
        "Scatter Plot (with Trendline)",
        "Histogram (Distribution)",
        "Box Plot",
        "Violin Plot",
        "Treemap Hierarchy",
        "Sunburst Hierarchy",
    ]

    ctrl_col, vis_col = st.columns([0.95, 2.35])

    all_cols = list(df.columns)
    num_cols = schema.numeric_cols
    cat_cols = schema.categorical_cols
    non_num_cols = [c for c in all_cols if c not in schema.id_like_cols]

    with ctrl_col:
        st.markdown("**Chart Controls**")
        chart_type = st.selectbox("Chart Type", chart_types, index=0)
        palette_name = st.selectbox("Color Palette", list(PALETTE_OPTIONS.keys()), index=0)
        palette = PALETTE_OPTIONS[palette_name]
        custom_title = st.text_input("Custom Chart Title (optional)", value="")

        x_col: Optional[str] = None
        y_col: Optional[str] = None
        color_col: str = "None"
        size_col: str = "None"
        agg_choice: str = "sum"
        top_n: int = 15
        show_vals = False
        barmode = "group"
        add_ols = True
        nbins = 30
        hierarchy_path: List[str] = []

        if chart_type in {"Bar Chart", "Horizontal Bar Chart"}:
            x_col = st.selectbox("Category (Axis)", cat_cols or non_num_cols)
            y_col = st.selectbox("Metric (Value)", num_cols) if num_cols else None
            color_col = st.selectbox("Color / Group By", ["None"] + cat_cols)
            agg_choice = st.selectbox("Aggregation", ["sum", "mean", "median", "count"])
            top_n = st.slider("Top N Categories", 3, 40, 12)
            barmode = st.radio("Bar Layout", ["group", "stack"], horizontal=True)
            show_vals = st.checkbox("Show Value Labels", value=True)
        elif chart_type in {"Line Chart", "Area Chart"}:
            x_col = st.selectbox("X-Axis (Date / Category)", schema.datetime_cols + cat_cols + num_cols)
            y_col = st.selectbox("Y-Axis (Metric)", num_cols) if num_cols else None
            color_col = st.selectbox("Split Series By", ["None"] + cat_cols)
            agg_choice = st.selectbox("Aggregation", ["sum", "mean", "median", "count"])
        elif chart_type == "Donut / Pie Chart":
            x_col = st.selectbox("Slice Category", cat_cols or non_num_cols)
            y_col = st.selectbox("Value Metric", num_cols) if num_cols else None
            agg_choice = st.selectbox("Aggregation", ["sum", "mean", "count"])
            top_n = st.slider("Top N Slices (rest grouped as Other)", 3, 15, 7)
            show_vals = st.checkbox("Donut Hole Style", value=True)
        elif chart_type == "Scatter Plot (with Trendline)":
            if len(num_cols) >= 1:
                x_col = st.selectbox("X-Axis (Numeric)", num_cols, index=0)
                y_col = st.selectbox("Y-Axis (Numeric)", num_cols, index=min(1, len(num_cols) - 1))
            color_col = st.selectbox("Color By", ["None"] + cat_cols)
            size_col = st.selectbox("Bubble Size", ["None"] + num_cols)
            add_ols = st.checkbox("Show OLS Linear Trendline", value=True)
        elif chart_type == "Histogram (Distribution)":
            x_col = st.selectbox("Numeric Column", num_cols) if num_cols else None
            color_col = st.selectbox("Color By", ["None"] + cat_cols)
            nbins = st.slider("Number of Bins", 10, 80, 30)
        elif chart_type in {"Box Plot", "Violin Plot"}:
            x_col = st.selectbox("Group By (optional)", ["None"] + cat_cols)
            y_col = st.selectbox("Numeric Metric", num_cols) if num_cols else None
            color_col = st.selectbox("Color By", ["None"] + cat_cols)
        elif chart_type in {"Treemap Hierarchy", "Sunburst Hierarchy"}:
            hierarchy_path = st.multiselect("Hierarchy Levels (order matters)", cat_cols, default=cat_cols[:2])
            y_col = st.selectbox("Size Metric", num_cols) if num_cols else None

    with vis_col:
        chart_data_export: Optional[pd.DataFrame] = None
        fig = None

        try:
            if chart_type in {"Bar Chart", "Horizontal Bar Chart"} and x_col and y_col:
                group_cols = [x_col] + ([color_col] if color_col != "None" and color_col != x_col else [])
                plot_df = df.groupby(group_cols, dropna=False)[y_col].agg(agg_choice).reset_index()
                plot_df[x_col] = plot_df[x_col].fillna("Unknown").astype(str)
                top_cats = plot_df.groupby(x_col)[y_col].sum().sort_values(ascending=False).head(top_n).index
                plot_df = plot_df[plot_df[x_col].isin(top_cats)]
                order_cats = plot_df.groupby(x_col)[y_col].sum().sort_values(ascending=(chart_type == "Horizontal Bar Chart")).index
                plot_df[x_col] = pd.Categorical(plot_df[x_col], categories=list(order_cats), ordered=True)
                plot_df = plot_df.sort_values(x_col)
                title = custom_title or f"{agg_choice.title()} of {y_col} by {x_col}"
                fig = plot_bar_chart(
                    plot_df,
                    x_col=x_col,
                    y_col=y_col,
                    color_col=color_col if color_col != x_col else "None",
                    orientation="h" if chart_type == "Horizontal Bar Chart" else "v",
                    title=title,
                    palette=palette,
                    show_values=show_vals and (color_col == "None"),
                    barmode=barmode,
                )
                chart_data_export = plot_df

            elif chart_type in {"Line Chart", "Area Chart"} and x_col and y_col:
                work = df.copy()
                if pd.api.types.is_datetime64_any_dtype(work[x_col]):
                    work["_period"] = work[x_col].dt.to_period("M").dt.to_timestamp()
                    gx = "_period"
                else:
                    gx = x_col
                gcols = [gx] + ([color_col] if color_col != "None" and color_col != x_col else [])
                plot_df = work.groupby(gcols, dropna=False)[y_col].agg(agg_choice).reset_index().sort_values(gx)
                title = custom_title or f"{agg_choice.title()} of {y_col} over {x_col}"
                fig = plot_line_or_area(
                    plot_df,
                    x_col=gx,
                    y_col=y_col,
                    color_col=color_col if color_col != x_col else "None",
                    area=(chart_type == "Area Chart"),
                    title=title,
                    palette=palette,
                )
                chart_data_export = plot_df

            elif chart_type == "Donut / Pie Chart" and x_col and y_col:
                plot_df = df.groupby(x_col, dropna=False)[y_col].agg(agg_choice).reset_index()
                plot_df[x_col] = plot_df[x_col].fillna("Unknown").astype(str)
                plot_df = plot_df[plot_df[y_col] > 0].sort_values(y_col, ascending=False)
                if len(plot_df) > top_n:
                    head = plot_df.head(top_n)
                    other_val = plot_df.iloc[top_n:][y_col].sum()
                    plot_df = pd.concat([head, pd.DataFrame({x_col: ["Other"], y_col: [other_val]})], ignore_index=True)
                title = custom_title or f"{y_col} Share by {x_col}"
                fig = plot_pie_or_donut(plot_df, x_col, y_col, donut=show_vals, title=title, palette=palette)
                chart_data_export = plot_df

            elif chart_type == "Scatter Plot (with Trendline)" and x_col and y_col:
                plot_df = df.head(4000) if len(df) > 4000 else df
                title = custom_title or f"{y_col} vs. {x_col}"
                fig = plot_scatter_with_ols(plot_df, x_col, y_col, color_col=color_col, size_col=size_col, add_trendline=add_ols, title=title, palette=palette)
                chart_data_export = plot_df[[c for c in [x_col, y_col, color_col, size_col] if c and c != "None"]]

            elif chart_type == "Histogram (Distribution)" and x_col:
                title = custom_title or f"Distribution of {x_col}"
                fig = plot_histogram(df, x_col, color_col=color_col, nbins=nbins, title=title, palette=palette)
                chart_data_export = df[[x_col]]

            elif chart_type in {"Box Plot", "Violin Plot"} and y_col:
                title = custom_title or f"{chart_type} of {y_col}" + (f" by {x_col}" if x_col and x_col != "None" else "")
                fig = plot_box_or_violin(df, x_col, y_col, color_col=color_col, kind="violin" if "Violin" in chart_type else "box", title=title, palette=palette)

            elif chart_type in {"Treemap Hierarchy", "Sunburst Hierarchy"} and hierarchy_path and y_col:
                title = custom_title or f"{y_col} Breakdown ({' → '.join(hierarchy_path)})"
                fig = plot_hierarchy_chart(df, hierarchy_path, y_col, kind="sunburst" if "Sunburst" in chart_type else "treemap", title=title, palette=palette)

            if fig is not None:
                st.plotly_chart(fig, width="stretch")
                if chart_data_export is not None and not chart_data_export.empty:
                    st.download_button(
                        "⬇️ Download Chart Underlying Data (CSV)",
                        data=chart_data_export.to_csv(index=False).encode("utf-8"),
                        file_name="chart_data.csv",
                        mime="text/csv",
                    )
            else:
                st.info("Select valid numeric/categorical columns in the control panel on the left to render this chart.")
        except Exception as exc:
            st.error(f"Could not render chart with selected options: {exc}")


# ===========================================================================
# PAGE 5: TRENDS & FORECASTING
# ===========================================================================
elif page == "🔮 Trends & Forecasting":
    render_banner(
        "Trends & Forecasting",
        "Time-series aggregation, growth tracking, seasonality breakdown, and predictive forecasting with 95% confidence bands.",
    )

    if not schema.datetime_cols or not schema.numeric_cols:
        st.warning("This page requires at least **one date/time column** and **one numeric metric** in your dataset.")
        st.info("If your date column was loaded as text, visit **Data Upload & Processing → Automated Cleaning Studio** and enable date auto-inference.")
    else:
        fc1, fc2, fc3, fc4, fc5 = st.columns(5)
        with fc1:
            dt_col = st.selectbox("Date Column", schema.datetime_cols)
        with fc2:
            m_col = st.selectbox("Metric", schema.numeric_cols, index=schema.numeric_cols.index(detect_primary_metric(schema.numeric_cols)))
        with fc3:
            freq_label = st.selectbox("Granularity", ["Monthly", "Quarterly", "Weekly", "Daily", "Yearly"], index=0)
            freq_code = {"Daily": "D", "Weekly": "W", "Monthly": "ME", "Quarterly": "QE", "Yearly": "YE"}[freq_label]
        with fc4:
            agg_fn = st.selectbox("Aggregation", ["sum", "mean", "median", "count"], index=0, key="ts_agg")
        with fc5:
            horizon = st.slider("Forecast Horizon", 2, 18, 6)

        model_method = st.radio("Forecasting Model", ["Damped Linear + Trend", "Holt Exponential Smoothing"], horizontal=True)

        ts_df = aggregate_time_series(df, dt_col, m_col, freq=freq_code, agg=agg_fn)
        if len(ts_df) < 4:
            st.warning(f"Only {len(ts_df)} time period(s) found at `{freq_label}` granularity. Choose a finer granularity (e.g. Weekly or Daily).")
        else:
            fc_df, fc_metrics = forecast_time_series(ts_df, horizon=horizon, freq=freq_code, method=model_method)

            latest_val = float(ts_df["Value"].iloc[-1])
            latest_growth = ts_df["Period_Growth_%"].iloc[-1]
            fc_end = float(fc_df["Forecast"].iloc[-1]) if not fc_df.empty else np.nan
            total_fc = float(fc_df["Forecast"].sum()) if not fc_df.empty else np.nan

            tk1, tk2, tk3, tk4 = st.columns(4)
            with tk1:
                render_kpi_card(f"Latest {freq_label} Value", format_number(latest_val), f"MoM/PoP: {latest_growth:+.1f}%" if pd.notna(latest_growth) else "—", accent="navy")
            with tk2:
                render_kpi_card(f"Projected {horizon}-Period Sum", format_number(total_fc), f"End period: {format_number(fc_end)}", accent="teal")
            with tk3:
                render_kpi_card("Model Fit (R²)", f"{fc_metrics['r2']:.3f}", f"Slope: {fc_metrics['slope']:+,.2f} / period", accent="amber")
            with tk4:
                render_kpi_card("In-Sample MAPE", f"{fc_metrics['mape']:.1f}%", f"RMSE: {format_number(fc_metrics['rmse'])}", accent="crimson" if fc_metrics["mape"] > 25 else "teal")

            st.plotly_chart(
                plot_forecast_chart(ts_df, fc_df, m_col, title=f"{freq_label} {m_col} Actuals & {horizon}-Period Forecast ({model_method})"),
                width="stretch",
            )

            col_s1, col_s2 = st.columns(2)
            with col_s1:
                render_section_heading("Forecast Projection Table")
                st.dataframe(fc_df, width="stretch", height=280)
            with col_s2:
                render_section_heading("Historical Trend & Growth Table")
                st.dataframe(ts_df.sort_values("Period", ascending=False), width="stretch", height=280)

            # Seasonality charts
            render_section_heading("Seasonality Profile")
            s_work = df[[dt_col, m_col]].dropna().copy()
            s_work[dt_col] = pd.to_datetime(s_work[dt_col], errors="coerce")
            s_work = s_work.dropna(subset=[dt_col])
            s_work["Month"] = s_work[dt_col].dt.month_name().str[:3]
            month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            m_agg = s_work.groupby("Month")[m_col].agg(agg_fn).reindex([m for m in month_order if m in s_work["Month"].values]).reset_index()

            s_work["Day"] = s_work[dt_col].dt.day_name().str[:3]
            day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            d_agg = s_work.groupby("Day")[m_col].agg(agg_fn).reindex([d for d in day_order if d in s_work["Day"].values]).reset_index()

            sc1, sc2 = st.columns(2)
            with sc1:
                st.plotly_chart(plot_bar_chart(m_agg, "Month", m_col, title=f"Seasonality by Month ({agg_fn.title()})", show_values=True), width="stretch")
            with sc2:
                st.plotly_chart(plot_bar_chart(d_agg, "Day", m_col, title=f"Seasonality by Day of Week ({agg_fn.title()})", show_values=True), width="stretch")


# ===========================================================================
# PAGE 6: SEGMENTATION & ANOMALIES
# ===========================================================================
elif page == "🎯 Segmentation & Anomalies":
    render_banner(
        "Segmentation & Anomalies",
        "80/20 Pareto concentration analysis, K-Means clustering, and statistical outlier/anomaly detection.",
    )

    tab_pareto, tab_cluster, tab_anom = st.tabs(["🏆 Pareto (80/20 ABC)", "🧩 K-Means Clustering", "🚨 Anomaly Detector"])

    with tab_pareto:
        if not schema.categorical_cols or not schema.numeric_cols:
            st.info("Need at least one categorical and one numeric column for Pareto analysis.")
        else:
            pc1, pc2 = st.columns(2)
            with pc1:
                p_cat = st.selectbox("Category Dimension", schema.categorical_cols, index=schema.categorical_cols.index(detect_primary_dimension(df, schema.categorical_cols)) if detect_primary_dimension(df, schema.categorical_cols) in schema.categorical_cols else 0)
            with pc2:
                p_num = st.selectbox("Value Metric", schema.numeric_cols, index=schema.numeric_cols.index(detect_primary_metric(schema.numeric_cols)))
            p_df = pareto_analysis(df, p_cat, p_num)
            a_count = int((p_df["ABC Class"] == "A (Top 80%)").sum())
            st.caption(f"**{a_count}** of **{len(p_df)}** `{p_cat}` item(s) drive up to ~80% of total `{p_num}`.")
            st.plotly_chart(plot_pareto_chart(p_df, p_cat, title=f"Pareto (80/20) Analysis: {p_num} by {p_cat}"), width="stretch")
            st.dataframe(p_df, width="stretch", height=340)

    with tab_cluster:
        if len(schema.numeric_cols) < 2:
            st.info("Need at least 2 numeric columns for K-Means clustering.")
        else:
            kc1, kc2 = st.columns([2, 1])
            with kc1:
                default_feats = schema.numeric_cols[: min(4, len(schema.numeric_cols))]
                feat_cols = st.multiselect("Features for Clustering", schema.numeric_cols, default=default_feats)
            with kc2:
                n_clusters = st.slider("Number of Segments (K)", 2, 8, 4)

            if len(feat_cols) < 2:
                st.warning("Select at least 2 numeric features.")
            else:
                try:
                    clustered_df, profile_df, sil = run_kmeans_segmentation(df, feat_cols, n_clusters=n_clusters)
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        render_kpi_card("Records Clustered", f"{len(clustered_df):,}", "Complete rows used", accent="navy")
                    with c2:
                        render_kpi_card("Segments Created", f"{n_clusters}", f"Features: {len(feat_cols)}", accent="teal")
                    with c3:
                        sil_note = "Strong separation" if sil >= 0.5 else ("Moderate separation" if sil >= 0.25 else "Overlapping clusters")
                        render_kpi_card("Silhouette Score", f"{sil:.3f}", sil_note, accent="amber")

                    fig_cl = px.scatter(
                        clustered_df,
                        x="PC1",
                        y="PC2",
                        color="Cluster",
                        hover_data=feat_cols[:4],
                        color_discrete_sequence=CORPORATE_PALETTE,
                        opacity=0.82,
                    )
                    st.plotly_chart(apply_executive_layout(fig_cl, title=f"K-Means Segments (2D PCA Projection, K={n_clusters})", height=450), width="stretch")

                    render_section_heading("Cluster Profile Summary (Mean Values)")
                    st.dataframe(profile_df, width="stretch")
                except Exception as exc:
                    st.error(f"Clustering could not run: {exc}")

    with tab_anom:
        if not schema.numeric_cols:
            st.info("No numeric columns available for anomaly detection.")
        else:
            ac1, ac2, ac3 = st.columns(3)
            with ac1:
                a_metric = st.selectbox("Target Metric", schema.numeric_cols, index=schema.numeric_cols.index(detect_primary_metric(schema.numeric_cols)), key="anom_metric")
            with ac2:
                a_method = st.radio("Detection Method", ["IQR", "Z-Score"], horizontal=True)
            with ac3:
                default_thr = 1.5 if a_method == "IQR" else 3.0
                a_thr = st.slider("Sensitivity Threshold", 1.0, 4.0, default_thr, step=0.1)

            flagged, summary = detect_anomalies(df, a_metric, method=a_method, threshold=a_thr)

            ak1, ak2, ak3, ak4 = st.columns(4)
            with ak1:
                render_kpi_card("Flagged Anomalies", f"{summary['count']:,}", f"{summary['pct']}% of observations", accent="crimson" if summary["count"] else "teal")
            with ak2:
                render_kpi_card("High Spikes", f"{summary.get('high_count', 0):,}", f"> {format_number(summary['upper'])}", accent="amber")
            with ak3:
                render_kpi_card("Low Dips", f"{summary.get('low_count', 0):,}", f"< {format_number(summary['lower'])}", accent="navy")
            with ak4:
                render_kpi_card("Normal Range", f"{format_number(summary['lower'])} – {format_number(summary['upper'])}", f"Method: {a_method}", accent="teal")

            st.plotly_chart(plot_anomaly_scatter(df, a_metric, summary["lower"], summary["upper"], title=f"Anomaly Scan: {a_metric} ({a_method})"), width="stretch")

            if not flagged.empty:
                render_section_heading(f"Flagged Records ({len(flagged):,})")
                st.dataframe(flagged.head(200), width="stretch", height=320)
                st.download_button(
                    "⬇️ Download Flagged Anomalies (CSV)",
                    data=flagged.to_csv(index=False).encode("utf-8"),
                    file_name=f"anomalies_{a_metric}.csv",
                    mime="text/csv",
                )
            else:
                st.success("No statistical anomalies detected at the current sensitivity threshold.")


# ===========================================================================
# PAGE 7: EXECUTIVE REPORT & EXPORT
# ===========================================================================
elif page == "📑 Executive Report & Export":
    render_banner(
        "Executive Report & Export",
        "Download boardroom-ready deliverables — cleaned CSV, multi-sheet Excel workbook, printable HTML report, and Markdown brief.",
    )

    e1, e2, e3, e4 = st.columns(4)
    safe_base = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in st.session_state.dataset_name)[:40] or "dataset"

    with e1:
        render_kpi_card("Cleaned CSV", f"{len(df):,} rows", "Universal spreadsheet format", accent="navy")
        st.download_button(
            "⬇️ Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"{safe_base}_processed.csv",
            mime="text/csv",
            width="stretch",
        )

    with e2:
        render_kpi_card("Excel Workbook", "4 Sheets", "Summary, Stats, Audit, Data", accent="teal")
        xlsx_bytes = export_excel_workbook(df, st.session_state.dataset_name)
        st.download_button(
            "⬇️ Download Excel (.xlsx)",
            data=xlsx_bytes,
            file_name=f"{safe_base}_executive_pack.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )

    with e3:
        render_kpi_card("Executive HTML", "Print → PDF", "Self-contained styled report", accent="amber")
        html_report = generate_html_report(df, st.session_state.dataset_name, st.session_state.audit_actions)
        st.download_button(
            "⬇️ Download HTML Report",
            data=html_report.encode("utf-8"),
            file_name=f"{safe_base}_executive_report.html",
            mime="text/html",
            width="stretch",
        )

    with e4:
        render_kpi_card("Markdown Brief", "Ready to Share", "Slack / Teams / Docs summary", accent="navy")
        md_report = generate_markdown_report(df, st.session_state.dataset_name)
        st.download_button(
            "⬇️ Download Markdown (.md)",
            data=md_report.encode("utf-8"),
            file_name=f"{safe_base}_summary.md",
            mime="text/markdown",
            width="stretch",
        )

    render_section_heading("Live Executive Brief Preview")
    st.markdown(md_report)

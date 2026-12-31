"""Reusable corporate UI styling, KPI cards, insight panels, and report/Excel exporters."""

from __future__ import annotations

import html
import io
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

from src.analytics import descriptive_statistics, generate_executive_insights, format_number
from src.processor import build_column_profile, compute_quality_score, infer_schema


def inject_custom_css() -> None:
    """Apply clean MNC executive visual styling across the Streamlit app."""
    st.markdown(
        """
        <style>
        /* Main container spacing */
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }
        /* Brand banner */
        .exec-banner {
            background: linear-gradient(120deg, #1B4F72 0%, #2471A3 62%, #00A896 100%);
            padding: 1.25rem 1.6rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.15rem;
            box-shadow: 0 4px 16px rgba(27, 79, 114, 0.16);
        }
        .exec-banner h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: #FFFFFF;
        }
        .exec-banner p {
            margin: 0.3rem 0 0 0;
            font-size: 0.94rem;
            color: rgba(255, 255, 255, 0.90);
        }
        /* KPI cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E3E8EE;
            border-top: 4px solid #1B4F72;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 2px 8px rgba(28, 40, 51, 0.04);
            height: 100%;
        }
        .kpi-card.teal { border-top-color: #00A896; }
        .kpi-card.amber { border-top-color: #F39C12; }
        .kpi-card.crimson { border-top-color: #C0392B; }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #5D6D7E;
            margin-bottom: 0.28rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #1C2833;
            line-height: 1.18;
        }
        .kpi-sub {
            font-size: 0.80rem;
            color: #7F8C8D;
            margin-top: 0.22rem;
        }
        /* Insight callouts */
        .insight-box {
            background: #FFFFFF;
            border-left: 4px solid #2E86AB;
            border-radius: 8px;
            padding: 0.78rem 1rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04);
        }
        .insight-box.positive { border-left-color: #00A896; background: #F4FBF9; }
        .insight-box.warning { border-left-color: #F39C12; background: #FEF9E7; }
        .insight-title {
            font-weight: 700;
            font-size: 0.93rem;
            color: #1C2833;
            margin-bottom: 0.18rem;
        }
        .insight-body {
            font-size: 0.87rem;
            color: #34495E;
            line-height: 1.45;
        }
        /* Sidebar polish */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E3E8EE;
        }
        div[data-testid="stRadio"] > label {
            font-weight: 600;
            color: #1B4F72;
        }
        .section-heading {
            font-size: 1.12rem;
            font-weight: 700;
            color: #1B4F72;
            margin: 0.65rem 0 0.45rem 0;
            padding-bottom: 0.28rem;
            border-bottom: 2px solid #E3E8EE;
        }
        .badge-pill {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: #EBF5FB;
            color: #1B4F72;
            margin-right: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="exec-banner">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent: str = "navy") -> None:
    cls = f"kpi-card {accent}" if accent in {"teal", "amber", "crimson"} else "kpi-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(str(value))}</div>
            <div class="kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_card(title: str, body: str, severity: str = "info") -> None:
    cls = f"insight-box {severity}" if severity in {"positive", "warning"} else "insight-box"
    # Lightweight markdown bold/code conversion for HTML box
    safe_body = html.escape(body)
    import re
    safe_body = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", safe_body)
    safe_body = re.sub(r"`(.*?)`", r"<code>\1</code>", safe_body)
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="insight-title">{html.escape(title)}</div>
            <div class="insight-body">{safe_body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(text: str) -> None:
    st.markdown(f'<div class="section-heading">{html.escape(text)}</div>', unsafe_allow_html=True)


def export_excel_workbook(df: pd.DataFrame, dataset_name: str = "Dataset") -> bytes:
    """Create a multi-sheet executive Excel workbook with Processed Data, Stats, and Quality Audit."""
    buffer = io.BytesIO()
    schema = infer_schema(df)
    quality = compute_quality_score(df)
    profile_df = build_column_profile(df)
    stats_df = descriptive_statistics(df, schema.numeric_cols)

    summary_rows = [
        {"Metric": "Dataset Name", "Value": dataset_name},
        {"Metric": "Generated On", "Value": datetime.now().strftime("%Y-%m-%d %H:%M")},
        {"Metric": "Total Rows", "Value": len(df)},
        {"Metric": "Total Columns", "Value": len(df.columns)},
        {"Metric": "Numeric Columns", "Value": len(schema.numeric_cols)},
        {"Metric": "Categorical Columns", "Value": len(schema.categorical_cols)},
        {"Metric": "Date/Time Columns", "Value": len(schema.datetime_cols)},
        {"Metric": "Quality Score (0-100)", "Value": f"{quality['overall']} ({quality['grade']})"},
        {"Metric": "Completeness (%)", "Value": quality["completeness"]},
        {"Metric": "Uniqueness (%)", "Value": quality["uniqueness"]},
        {"Metric": "Missing Cells", "Value": quality["missing_cells"]},
        {"Metric": "Duplicate Rows", "Value": quality["duplicate_rows"]},
    ]
    summary_df = pd.DataFrame(summary_rows)

    # Strip timezones so openpyxl writes Excel datetimes cleanly
    export_df = df.copy()
    for col in export_df.columns:
        if isinstance(export_df[col].dtype, pd.DatetimeTZDtype):
            export_df[col] = export_df[col].dt.tz_localize(None)

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Executive Summary", index=False)
        if not stats_df.empty:
            stats_df.to_excel(writer, sheet_name="Numeric Statistics", index=False)
        profile_df.to_excel(writer, sheet_name="Column Audit", index=False)
        export_df.to_excel(writer, sheet_name="Processed Data", index=False)

    return buffer.getvalue()


def generate_html_report(df: pd.DataFrame, dataset_name: str = "Dataset", audit_actions: Optional[List[str]] = None) -> str:
    """Generate a self-contained boardroom HTML report (printable directly to PDF)."""
    schema = infer_schema(df)
    quality = compute_quality_score(df)
    insights = generate_executive_insights(df)
    stats_df = descriptive_statistics(df, schema.numeric_cols)
    profile_df = build_column_profile(df)
    timestamp = datetime.now().strftime("%B %d, %Y at %H:%M")

    insight_html = "".join(
        f'<div class="insight {i["severity"]}"><strong>{html.escape(i["title"])}</strong><br>{html.escape(i["body"])}</div>'
        for i in insights
    )
    audit_html = ""
    if audit_actions:
        items = "".join(f"<li>{html.escape(a)}</li>" for a in audit_actions)
        audit_html = f"<h2>Data Processing Log</h2><ul>{items}</ul>"

    stats_table = stats_df.to_html(index=False, classes="data-table") if not stats_df.empty else "<p>No numeric columns detected.</p>"
    profile_table = profile_df.to_html(index=False, classes="data-table")

    kpi_cards = f"""
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Total Records</div><div class="val">{len(df):,}</div></div>
      <div class="kpi"><div class="label">Columns</div><div class="val">{len(df.columns)}</div></div>
      <div class="kpi"><div class="label">Data Quality Score</div><div class="val">{quality['overall']}/100</div><div class="sub">{quality['grade']}</div></div>
      <div class="kpi"><div class="label">Missing Rate</div><div class="val">{quality['missing_pct']}%</div><div class="sub">{quality['missing_cells']:,} cells</div></div>
    </div>
    """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Executive Analytics Report — {html.escape(dataset_name)}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1C2833; margin: 28px auto; max-width: 1080px; padding: 0 20px; background: #F8FAFC; }}
  .header {{ background: linear-gradient(120deg, #1B4F72, #00A896); color: #fff; padding: 26px 30px; border-radius: 12px; }}
  .header h1 {{ margin: 0; font-size: 24px; }}
  .header p {{ margin: 6px 0 0; opacity: 0.9; font-size: 13px; }}
  h2 {{ color: #1B4F72; border-bottom: 2px solid #D5DBDB; padding-bottom: 6px; margin-top: 28px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 20px 0; }}
  .kpi {{ background: #fff; border: 1px solid #E3E8EE; border-top: 4px solid #1B4F72; border-radius: 10px; padding: 14px 16px; }}
  .kpi .label {{ font-size: 11px; text-transform: uppercase; color: #5D6D7E; font-weight: 700; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  .kpi .sub {{ font-size: 12px; color: #7F8C8D; }}
  .insight {{ background: #fff; border-left: 4px solid #2E86AB; padding: 12px 15px; border-radius: 6px; margin-bottom: 10px; font-size: 13px; }}
  .insight.positive {{ border-left-color: #00A896; background: #F4FBF9; }}
  .insight.warning {{ border-left-color: #F39C12; background: #FEF9E7; }}
  table.data-table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 12px; margin-top: 10px; }}
  table.data-table th {{ background: #1B4F72; color: #fff; text-align: left; padding: 8px; }}
  table.data-table td {{ border-bottom: 1px solid #EAEDED; padding: 7px 8px; }}
  table.data-table tr:nth-child(even) td {{ background: #F9FBFD; }}
  .footer {{ margin-top: 32px; font-size: 11px; color: #7F8C8D; text-align: center; }}
  @media print {{ body {{ background: #fff; }} }}
</style>
</head>
<body>
  <div class="header">
    <h1>Executive Business Analytics Report</h1>
    <p>Dataset: <strong>{html.escape(dataset_name)}</strong> &nbsp;|&nbsp; Generated: {html.escape(timestamp)}</p>
  </div>
  {kpi_cards}
  <h2>Automated Executive Insights</h2>
  {insight_html}
  {audit_html}
  <h2>Descriptive Statistics (Numeric Columns)</h2>
  {stats_table}
  <h2>Column Schema &amp; Quality Audit</h2>
  {profile_table}
  <div class="footer">Generated by Enterprise Business Analytics Studio (Streamlit)</div>
</body>
</html>"""


def generate_markdown_report(df: pd.DataFrame, dataset_name: str = "Dataset") -> str:
    """Generate a concise Markdown summary suitable for Slack, Teams, or GitHub docs."""
    schema = infer_schema(df)
    quality = compute_quality_score(df)
    insights = generate_executive_insights(df)

    lines = [
        f"# Executive Summary — {dataset_name}",
        f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
        "",
        "## Dataset Snapshot",
        f"- **Rows:** {len(df):,}",
        f"- **Columns:** {len(df.columns)} ({len(schema.numeric_cols)} numeric, {len(schema.categorical_cols)} categorical, {len(schema.datetime_cols)} date/time)",
        f"- **Data Quality Score:** {quality['overall']}/100 ({quality['grade']})",
        f"- **Missing Cells:** {quality['missing_cells']:,} ({quality['missing_pct']}%)",
        f"- **Duplicate Rows:** {quality['duplicate_rows']:,}",
        "",
        "## Key Executive Insights",
    ]
    for ins in insights:
        lines.append(f"- **{ins['title']}:** {ins['body']}")

    if schema.numeric_cols:
        lines.extend(["", "## Top Numeric Totals"])
        for col in schema.numeric_cols[:6]:
            s = df[col].dropna()
            if len(s) > 0:
                lines.append(f"- **{col}:** Total `{format_number(s.sum())}` | Mean `{format_number(s.mean())}` | Median `{format_number(s.median())}`")
    return "\n".join(lines)

"""Automated data profiling, type inference, cleaning, and global filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd


@dataclass
class SchemaInfo:
    numeric_cols: List[str] = field(default_factory=list)
    categorical_cols: List[str] = field(default_factory=list)
    datetime_cols: List[str] = field(default_factory=list)
    boolean_cols: List[str] = field(default_factory=list)
    id_like_cols: List[str] = field(default_factory=list)


@dataclass
class CleaningReport:
    before_rows: int
    after_rows: int
    before_cols: int
    after_cols: int
    before_missing: int
    after_missing: int
    before_duplicates: int
    after_duplicates: int
    actions: List[str] = field(default_factory=list)


_CURRENCY_PERCENT_RE = re.compile(r"^[\s\(\-\+\$€£¥₹]*\d[\d,]*(\.\d+)?[\s%\)a-zA-Z]*$")
_DATE_HINT_RE = re.compile(r"(date|time|timestamp|month|year|created|updated|order_dt|shipped)", re.IGNORECASE)
_ID_HINT_RE = re.compile(r"(^id$|_id$|^code$|_code$|^uuid$|^guid$|serial|order_no|invoice_no)", re.IGNORECASE)


def _try_parse_numeric_strings(series: pd.Series) -> Optional[pd.Series]:
    """Convert object columns holding currency/percentage/comma numbers into floats."""
    non_null = series.dropna().astype(str).str.strip()
    if len(non_null) == 0:
        return None
    sample = non_null.head(200)
    matches = sample.apply(lambda v: bool(_CURRENCY_PERCENT_RE.match(v))).mean()
    if matches < 0.85:
        return None

    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
        .str.replace(r"[\$€£¥₹,\s%]", "", regex=True)
    )
    cleaned = cleaned.replace({"nan": np.nan, "None": np.nan, "": np.nan, "NaT": np.nan})
    converted = pd.to_numeric(cleaned, errors="coerce")
    if converted.notna().mean() >= max(0.75, series.notna().mean() * 0.85):
        return converted
    return None


def _try_parse_datetime_strings(series: pd.Series, col_name: str) -> Optional[pd.Series]:
    """Parse date-like string columns into pandas datetime without corrupting plain numbers."""
    non_null = series.dropna().astype(str).str.strip()
    if len(non_null) == 0:
        return None
    sample = non_null.head(150)

    # Avoid converting pure 4-digit integers/numbers unless column name clearly says date/year
    if sample.str.fullmatch(r"\d+(\.\d+)?").mean() > 0.85:
        return None

    hint = bool(_DATE_HINT_RE.search(col_name))
    has_date_sep = sample.str.contains(r"[-/]|\d{4}", regex=True).mean() > 0.70
    if not (hint or has_date_sep):
        return None

    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(series, errors="coerce")

    valid_ratio = parsed.notna().sum() / max(len(non_null), 1)
    if valid_ratio >= 0.80:
        return parsed
    return None


def infer_schema(df: pd.DataFrame) -> SchemaInfo:
    """Classify DataFrame columns into numeric, categorical, datetime, boolean, and ID-like."""
    schema = SchemaInfo()
    n_rows = max(len(df), 1)

    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            schema.boolean_cols.append(col)
        elif pd.api.types.is_datetime64_any_dtype(s):
            schema.datetime_cols.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            unique_ratio = s.nunique(dropna=True) / n_rows
            if _ID_HINT_RE.search(col) and unique_ratio > 0.85 and n_rows > 20:
                schema.id_like_cols.append(col)
            else:
                schema.numeric_cols.append(col)
        else:
            unique_count = s.nunique(dropna=True)
            unique_ratio = unique_count / n_rows
            if (_ID_HINT_RE.search(col) and unique_ratio > 0.85 and n_rows > 20) or (
                unique_count > 100 and unique_ratio > 0.92 and n_rows > 100
            ):
                schema.id_like_cols.append(col)
            else:
                schema.categorical_cols.append(col)
    return schema


def auto_standardize_types(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Safely trim strings and infer datetime/numeric columns on upload."""
    out = df.copy()
    actions: List[str] = []

    # Clean column names lightly (strip whitespace)
    new_cols = [str(c).strip() for c in out.columns]
    if new_cols != list(out.columns):
        out.columns = new_cols
        actions.append("Trimmed leading/trailing whitespace from column headers.")

    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            # Strip whitespace while preserving NaNs
            mask = out[col].notna()
            if mask.any():
                out.loc[mask, col] = out.loc[mask, col].astype(str).str.strip()
                out.loc[out[col].isin(["", "NA", "N/A", "null", "NULL", "None", "nan", "-"]), col] = np.nan

            # Try datetime first for date-looking strings
            parsed_dt = _try_parse_datetime_strings(out[col], col)
            if parsed_dt is not None:
                out[col] = parsed_dt
                actions.append(f"Converted column `{col}` to datetime.")
                continue

            # Try currency/percentage/numeric strings
            parsed_num = _try_parse_numeric_strings(out[col])
            if parsed_num is not None:
                out[col] = parsed_num
                actions.append(f"Converted column `{col}` from formatted text to numeric.")

    return out, actions


def compute_quality_score(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute an overall 0-100 Data Quality Score across completeness, uniqueness, and validity."""
    n_rows, n_cols = df.shape
    total_cells = max(n_rows * n_cols, 1)
    missing_cells = int(df.isna().sum().sum())
    missing_pct = (missing_cells / total_cells) * 100.0
    completeness = max(0.0, 100.0 - missing_pct)

    dup_rows = int(df.duplicated().sum())
    dup_pct = (dup_rows / max(n_rows, 1)) * 100.0
    uniqueness = max(0.0, 100.0 - dup_pct)

    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    schema = infer_schema(df)
    outlier_cells = 0
    numeric_cells = 0
    for c in schema.numeric_cols:
        s = df[c].dropna()
        if len(s) >= 8:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                outlier_cells += int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            numeric_cells += len(s)
    outlier_pct = (outlier_cells / max(numeric_cells, 1)) * 100.0
    consistency = max(0.0, 100.0 - min(outlier_pct * 2.0, 30.0) - len(constant_cols) * 3.0)

    overall = round(0.45 * completeness + 0.30 * uniqueness + 0.25 * consistency, 1)
    if overall >= 90:
        grade = "Excellent"
    elif overall >= 78:
        grade = "Good"
    elif overall >= 60:
        grade = "Fair"
    else:
        grade = "Needs Cleaning"

    return {
        "overall": overall,
        "grade": grade,
        "completeness": round(completeness, 1),
        "uniqueness": round(uniqueness, 1),
        "consistency": round(consistency, 1),
        "missing_cells": missing_cells,
        "missing_pct": round(missing_pct, 2),
        "duplicate_rows": dup_rows,
        "duplicate_pct": round(dup_pct, 2),
        "constant_cols": constant_cols,
        "outlier_cells": outlier_cells,
        "outlier_pct": round(outlier_pct, 2),
    }


def build_column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean column-level audit table suitable for display and export."""
    schema = infer_schema(df)
    type_lookup: Dict[str, str] = {}
    for c in schema.numeric_cols:
        type_lookup[c] = "Numeric"
    for c in schema.categorical_cols:
        type_lookup[c] = "Categorical"
    for c in schema.datetime_cols:
        type_lookup[c] = "Date/Time"
    for c in schema.boolean_cols:
        type_lookup[c] = "Boolean"
    for c in schema.id_like_cols:
        type_lookup[c] = "ID / High-Cardinality"

    rows = []
    n = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        miss = int(s.isna().sum())
        uniq = int(s.nunique(dropna=True))
        sample_vals = s.dropna().head(3).astype(str).tolist()
        sample_preview = ", ".join(v[:28] for v in sample_vals) if sample_vals else "—"
        rows.append(
            {
                "Column": col,
                "Role": type_lookup.get(col, "Other"),
                "Data Type": str(s.dtype),
                "Non-Null": int(s.notna().sum()),
                "Missing": miss,
                "Missing %": round(miss / n * 100, 2),
                "Unique Values": uniq,
                "Sample Values": sample_preview,
            }
        )
    return pd.DataFrame(rows)


def apply_cleaning_pipeline(
    df: pd.DataFrame,
    standardize_types: bool = True,
    remove_duplicates: bool = True,
    trim_text: bool = True,
    drop_high_missing_pct: Optional[float] = 70.0,
    drop_constant_cols: bool = False,
    numeric_impute: str = "median",
    categorical_impute: str = "mode",
    cap_outliers: bool = False,
    drop_missing_rows: bool = False,
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Execute a configurable, auditable cleaning pipeline on a DataFrame."""
    before_rows, before_cols = df.shape
    before_missing = int(df.isna().sum().sum())
    before_duplicates = int(df.duplicated().sum())

    cleaned = df.copy()
    actions: List[str] = []

    if trim_text:
        trimmed_cols = 0
        for col in cleaned.columns:
            if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col]):
                mask = cleaned[col].notna()
                if mask.any():
                    cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()
                    trimmed_cols += 1
        if trimmed_cols:
            actions.append(f"Trimmed whitespace across {trimmed_cols} text column(s).")

    if standardize_types:
        cleaned, std_actions = auto_standardize_types(cleaned)
        actions.extend(std_actions)

    if drop_high_missing_pct is not None and drop_high_missing_pct < 100:
        miss_pct = cleaned.isna().mean() * 100.0
        to_drop = miss_pct[miss_pct >= drop_high_missing_pct].index.tolist()
        if to_drop:
            cleaned = cleaned.drop(columns=to_drop)
            actions.append(
                f"Dropped {len(to_drop)} column(s) with ≥{drop_high_missing_pct:.0f}% missing values: {', '.join(to_drop)}."
            )

    if drop_constant_cols:
        const_cols = [c for c in cleaned.columns if cleaned[c].nunique(dropna=True) <= 1]
        if const_cols:
            cleaned = cleaned.drop(columns=const_cols)
            actions.append(f"Dropped {len(const_cols)} constant column(s): {', '.join(const_cols)}.")

    if remove_duplicates:
        dup_count = int(cleaned.duplicated().sum())
        if dup_count > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            actions.append(f"Removed {dup_count:,} duplicate row(s).")

    if drop_missing_rows:
        before = len(cleaned)
        cleaned = cleaned.dropna().reset_index(drop=True)
        removed = before - len(cleaned)
        if removed:
            actions.append(f"Dropped {removed:,} row(s) containing missing values.")
    else:
        schema = infer_schema(cleaned)
        if numeric_impute != "none":
            filled_num = 0
            for col in schema.numeric_cols:
                miss = int(cleaned[col].isna().sum())
                if miss == 0:
                    continue
                if numeric_impute == "median":
                    val = cleaned[col].median()
                elif numeric_impute == "mean":
                    val = cleaned[col].mean()
                elif numeric_impute == "zero":
                    val = 0.0
                else:
                    val = None
                if val is not None and pd.notna(val):
                    cleaned[col] = cleaned[col].fillna(val)
                    filled_num += miss
            if filled_num:
                actions.append(f"Imputed {filled_num:,} missing numeric cell(s) using `{numeric_impute}`.")

        if categorical_impute != "none":
            filled_cat = 0
            for col in schema.categorical_cols:
                miss = int(cleaned[col].isna().sum())
                if miss == 0:
                    continue
                if categorical_impute == "mode":
                    modes = cleaned[col].mode(dropna=True)
                    val = modes.iloc[0] if len(modes) > 0 else "Unknown"
                elif categorical_impute == "unknown":
                    val = "Unknown"
                else:
                    val = None
                if val is not None:
                    cleaned[col] = cleaned[col].fillna(val)
                    filled_cat += miss
            if filled_cat:
                actions.append(f"Imputed {filled_cat:,} missing categorical cell(s) using `{categorical_impute}`.")

    if cap_outliers:
        schema = infer_schema(cleaned)
        total_capped = 0
        for col in schema.numeric_cols:
            s = cleaned[col]
            if s.notna().sum() < 8:
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            if iqr <= 0:
                continue
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((s < lo) | (s > hi)).sum())
            if count > 0:
                cleaned[col] = s.clip(lower=lo, upper=hi)
                total_capped += count
        if total_capped:
            actions.append(f"Capped {total_capped:,} numeric outlier value(s) via IQR winsorization.")

    if not actions:
        actions.append("No structural modifications were needed — dataset is already clean.")

    report = CleaningReport(
        before_rows=before_rows,
        after_rows=len(cleaned),
        before_cols=before_cols,
        after_cols=len(cleaned.columns),
        before_missing=before_missing,
        after_missing=int(cleaned.isna().sum().sum()),
        before_duplicates=before_duplicates,
        after_duplicates=int(cleaned.duplicated().sum()),
        actions=actions,
    )
    return cleaned, report

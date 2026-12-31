"""Statistical analysis, KPI engine, forecasting, clustering, anomaly detection, and insight generation."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.processor import infer_schema, compute_quality_score


def format_number(val: float, decimals: int = 2) -> str:
    """Human-readable executive number formatting (K, M, B)."""
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return "—"
    abs_val = abs(val)
    if abs_val >= 1_000_000_000:
        return f"{val / 1_000_000_000:,.{decimals}f}B"
    if abs_val >= 1_000_000:
        return f"{val / 1_000_000:,.{decimals}f}M"
    if abs_val >= 10_000:
        return f"{val / 1_000:,.1f}K"
    if abs_val == int(abs_val) and abs_val < 10_000:
        return f"{int(val):,}"
    return f"{val:,.{decimals}f}"


def detect_primary_metric(numeric_cols: List[str]) -> Optional[str]:
    """Pick the most business-meaningful primary numeric KPI column automatically."""
    if not numeric_cols:
        return None
    priority = [
        "revenue", "sales", "amount", "income", "turnover",
        "profit", "margin", "value", "total", "price", "cost", "score",
    ]
    for kw in priority:
        for col in numeric_cols:
            if kw in col.lower():
                return col
    return numeric_cols[0]


def detect_primary_dimension(df: pd.DataFrame, categorical_cols: List[str]) -> Optional[str]:
    """Pick an informative categorical dimension with manageable cardinality (2–25 unique values)."""
    good = [c for c in categorical_cols if 2 <= df[c].nunique(dropna=True) <= 25]
    if not good:
        return categorical_cols[0] if categorical_cols else None
    priority = ["region", "department", "business_unit", "category", "segment", "product", "country", "channel"]
    for kw in priority:
        for col in good:
            if kw in col.lower():
                return col
    return good[0]


def descriptive_statistics(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    """Comprehensive descriptive statistics table for all numeric columns."""
    rows = []
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        mean_v = float(s.mean())
        std_v = float(s.std()) if len(s) > 1 else 0.0
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        mode_s = s.mode()
        mode_v = float(mode_s.iloc[0]) if len(mode_s) > 0 else np.nan
        cv = (std_v / abs(mean_v) * 100.0) if abs(mean_v) > 1e-12 else np.nan

        rows.append(
            {
                "Metric": col,
                "Count": int(len(s)),
                "Missing": int(df[col].isna().sum()),
                "Sum": round(float(s.sum()), 2),
                "Mean": round(mean_v, 2),
                "Median": round(float(s.median()), 2),
                "Mode": round(mode_v, 2) if pd.notna(mode_v) else np.nan,
                "Std Dev": round(std_v, 2),
                "CV (%)": round(cv, 1) if pd.notna(cv) else np.nan,
                "Min": round(float(s.min()), 2),
                "Q1 (25%)": round(q1, 2),
                "Q3 (75%)": round(q3, 2),
                "IQR": round(iqr, 2),
                "Max": round(float(s.max()), 2),
                "Skewness": round(float(s.skew()), 3) if len(s) > 2 else np.nan,
                "Kurtosis": round(float(s.kurt()), 3) if len(s) > 3 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def top_correlations(df: pd.DataFrame, numeric_cols: List[str], method: str = "pearson", top_n: int = 12) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return correlation matrix and ranked table of strongest pairwise relationships."""
    if len(numeric_cols) < 2:
        return pd.DataFrame(), pd.DataFrame()

    corr_matrix = df[numeric_cols].corr(method=method)
    pairs = []
    cols = list(corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr_matrix.iloc[i, j]
            if pd.isna(r):
                continue
            abs_r = abs(r)
            if abs_r >= 0.7:
                strength = "Strong"
            elif abs_r >= 0.4:
                strength = "Moderate"
            elif abs_r >= 0.2:
                strength = "Weak"
            else:
                strength = "Negligible"
            direction = "Positive" if r >= 0 else "Negative"
            pairs.append(
                {
                    "Feature A": cols[i],
                    "Feature B": cols[j],
                    "Correlation (r)": round(float(r), 3),
                    "Abs |r|": round(float(abs_r), 3),
                    "Direction": direction,
                    "Strength": strength,
                }
            )
    pairs_df = pd.DataFrame(pairs)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values("Abs |r|", ascending=False).head(top_n).reset_index(drop=True)
    return corr_matrix, pairs_df


def pareto_analysis(df: pd.DataFrame, category_col: str, metric_col: str) -> pd.DataFrame:
    """Compute Pareto / 80-20 ABC classification for a category and numeric metric."""
    grouped = (
        df.groupby(category_col, dropna=False)[metric_col]
        .sum()
        .reset_index()
        .rename(columns={metric_col: "Total"})
        .sort_values("Total", ascending=False)
        .reset_index(drop=True)
    )
    grouped[category_col] = grouped[category_col].fillna("Missing / Unknown").astype(str)
    total_sum = grouped["Total"].sum()
    if total_sum == 0:
        grouped["Share %"] = 0.0
        grouped["Cumulative %"] = 0.0
        grouped["ABC Class"] = "C"
        return grouped

    grouped["Share %"] = (grouped["Total"] / total_sum * 100.0).round(2)
    grouped["Cumulative %"] = grouped["Share %"].cumsum().clip(upper=100.0).round(2)
    grouped["ABC Class"] = np.where(
        grouped["Cumulative %"] <= 80.0,
        "A (Top 80%)",
        np.where(grouped["Cumulative %"] <= 95.0, "B (Next 15%)", "C (Tail 5%)"),
    )
    return grouped


def run_group_hypothesis_test(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
) -> Dict[str, Any]:
    """Run Welch's t-test (2 groups) or one-way ANOVA (3+ groups) across categories."""
    clean = df[[group_col, metric_col]].dropna()
    groups = [g[metric_col].values for _, g in clean.groupby(group_col) if len(g) >= 2]
    labels = [str(k) for k, g in clean.groupby(group_col) if len(g) >= 2]

    if len(groups) < 2:
        return {"error": "Need at least 2 groups with ≥ 2 observations each."}

    if len(groups) == 2:
        stat, p_val = stats.ttest_ind(groups[0], groups[1], equal_var=False)
        test_name = "Welch's Two-Sample t-test"
    else:
        stat, p_val = stats.f_oneway(*groups)
        test_name = f"One-Way ANOVA ({len(groups)} groups)"

    significant = bool(p_val < 0.05)
    interpretation = (
        f"Statistically significant difference detected in `{metric_col}` across `{group_col}` "
        f"(p = {p_val:.4g} < 0.05)."
        if significant
        else f"No statistically significant difference detected in `{metric_col}` across `{group_col}` "
        f"(p = {p_val:.4g} ≥ 0.05)."
    )

    group_summary = (
        clean.groupby(group_col)[metric_col]
        .agg(Count="count", Mean="mean", Median="median", Std="std")
        .round(2)
        .reset_index()
        .sort_values("Mean", ascending=False)
    )
    return {
        "test_name": test_name,
        "statistic": round(float(stat), 4),
        "p_value": float(p_val),
        "significant": significant,
        "interpretation": interpretation,
        "groups": labels,
        "summary": group_summary,
    }


def aggregate_time_series(
    df: pd.DataFrame,
    date_col: str,
    metric_col: str,
    freq: str = "ME",
    agg: str = "sum",
) -> pd.DataFrame:
    """Aggregate a metric over a time column with growth rate and moving average."""
    ts = df[[date_col, metric_col]].dropna().copy()
    ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
    ts = ts.dropna(subset=[date_col]).sort_values(date_col)
    if ts.empty:
        return pd.DataFrame()

    freq_map = {"D": "D", "W": "W", "M": "ME", "ME": "ME", "Q": "QE", "QE": "QE", "Y": "YE", "YE": "YE"}
    pd_freq = freq_map.get(freq, "ME")

    resampled = ts.set_index(date_col)[metric_col].resample(pd_freq).agg(agg).reset_index()
    resampled.columns = ["Period", "Value"]
    resampled["Period_Growth_%"] = (resampled["Value"].pct_change() * 100.0).replace([np.inf, -np.inf], np.nan).round(2)
    win = 3 if len(resampled) >= 3 else 1
    resampled["Moving_Avg"] = resampled["Value"].rolling(window=win, min_periods=1).mean().round(2)
    resampled["Cumulative"] = resampled["Value"].cumsum().round(2)
    return resampled


def forecast_time_series(
    ts_df: pd.DataFrame,
    horizon: int = 6,
    freq: str = "ME",
    method: str = "Damped Linear + Trend",
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Lightweight, deployment-safe time-series forecasting with 95% prediction interval.
    Supports Linear Trend Regression and Holt-style Double Exponential Smoothing.
    """
    if ts_df.empty or len(ts_df) < 4:
        return pd.DataFrame(), {"r2": 0.0, "mape": 0.0, "slope": 0.0}

    y = ts_df["Value"].to_numpy(dtype=float)
    n = len(y)
    x = np.arange(n, dtype=float)

    last_date = pd.to_datetime(ts_df["Period"].iloc[-1])
    freq_map = {"D": "D", "W": "W", "M": "ME", "ME": "ME", "Q": "QE", "QE": "QE", "Y": "YE", "YE": "YE"}
    pd_freq = freq_map.get(freq, "ME")
    future_dates = pd.date_range(start=last_date, periods=horizon + 1, freq=pd_freq)[1:]

    if method == "Holt Exponential Smoothing":
        alpha, beta = 0.45, 0.25
        level = y[0]
        trend = (y[min(2, n - 1)] - y[0]) / max(min(2, n - 1), 1)
        fitted = np.zeros(n)
        fitted[0] = y[0]
        for t in range(1, n):
            prev_level = level
            level = alpha * y[t] + (1 - alpha) * (level + trend)
            trend = beta * (level - prev_level) + (1 - beta) * trend
            fitted[t] = prev_level + trend
        steps = np.arange(1, horizon + 1, dtype=float)
        preds = level + trend * steps
        slope_val = float(trend)
    else:
        slope, intercept, r_val, _, _ = stats.linregress(x, y)
        fitted = intercept + slope * x
        future_x = np.arange(n, n + horizon, dtype=float)
        preds = intercept + slope * future_x
        slope_val = float(slope)

    residuals = y - fitted
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residuals ** 2)) / ss_tot if ss_tot > 0 else 0.0
    non_zero = np.abs(y) > 1e-9
    mape = float(np.mean(np.abs(residuals[non_zero] / y[non_zero])) * 100.0) if non_zero.any() else 0.0

    # Expanding uncertainty band with forecast horizon
    band = 1.96 * rmse * np.sqrt(1.0 + np.arange(1, horizon + 1) * 0.12)
    fc_df = pd.DataFrame(
        {
            "Period": future_dates,
            "Forecast": np.round(preds, 2),
            "Lower_95": np.round(preds - band, 2),
            "Upper_95": np.round(preds + band, 2),
        }
    )
    metrics = {"r2": round(r2, 3), "mape": round(mape, 1), "rmse": round(rmse, 2), "slope": round(slope_val, 2)}
    return fc_df, metrics


def detect_anomalies(
    df: pd.DataFrame,
    metric_col: str,
    method: str = "IQR",
    threshold: float = 1.5,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Flag statistical outliers in a numeric column using IQR or Z-Score."""
    s = df[metric_col]
    valid = s.dropna()
    if len(valid) < 5:
        return pd.DataFrame(), {"count": 0, "pct": 0.0, "lower": np.nan, "upper": np.nan}

    if method == "Z-Score":
        mean_v, std_v = valid.mean(), valid.std()
        if std_v == 0:
            lower, upper = mean_v, mean_v
            mask = pd.Series(False, index=df.index)
        else:
            lower = mean_v - threshold * std_v
            upper = mean_v + threshold * std_v
            z = (s - mean_v).abs() / std_v
            mask = z > threshold
    else:
        q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        mask = (s < lower) | (s > upper)

    flagged = df.loc[mask.fillna(False)].copy()
    flagged["Anomaly_Type"] = np.where(flagged[metric_col] > upper, "High Spike", "Low Dip")
    flagged = flagged.sort_values(metric_col, ascending=False)

    summary = {
        "count": int(len(flagged)),
        "pct": round(len(flagged) / max(len(valid), 1) * 100.0, 2),
        "lower": round(float(lower), 2),
        "upper": round(float(upper), 2),
        "high_count": int((flagged["Anomaly_Type"] == "High Spike").sum()),
        "low_count": int((flagged["Anomaly_Type"] == "Low Dip").sum()),
    }
    return flagged, summary


def run_kmeans_segmentation(
    df: pd.DataFrame,
    feature_cols: List[str],
    n_clusters: int = 4,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Perform standardized K-Means clustering + 2D PCA projection for visualization."""
    work = df[feature_cols].dropna().copy()
    if len(work) < max(n_clusters + 2, 10):
        raise ValueError("Not enough complete rows for clustering. Try cleaning missing values or fewer clusters.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(work)

    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = model.fit_predict(X_scaled)

    sil = float(silhouette_score(X_scaled, labels)) if len(set(labels)) > 1 and len(work) > n_clusters else 0.0

    # 2D projection via PCA for intuitive scatter view
    if len(feature_cols) >= 2:
        pca = PCA(n_components=2, random_state=random_state)
        coords = pca.fit_transform(X_scaled)
        work["PC1"] = coords[:, 0]
        work["PC2"] = coords[:, 1]
    else:
        work["PC1"] = X_scaled[:, 0]
        work["PC2"] = 0.0

    work["Cluster"] = [f"Segment {l + 1}" for l in labels]

    # Profile summary table
    profile = work.groupby("Cluster")[feature_cols].mean().round(2)
    profile["Records"] = work.groupby("Cluster").size()
    profile["Share (%)"] = (profile["Records"] / len(work) * 100.0).round(1)
    profile = profile.reset_index()

    return work, profile, round(sil, 3)


def generate_executive_insights(df: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Generate plain-English executive insights automatically from any uploaded dataset.
    Each insight has {'title': ..., 'body': ..., 'severity': 'info'|'positive'|'warning'}.
    """
    insights: List[Dict[str, str]] = []
    if df.empty:
        return [{"title": "Empty Dataset", "body": "Upload a dataset with at least one row to generate insights.", "severity": "warning"}]

    schema = infer_schema(df)
    quality = compute_quality_score(df)

    # 1. Data quality overview
    if quality["overall"] >= 90:
        insights.append(
            {
                "title": f"Data Readiness: {quality['overall']}/100 ({quality['grade']})",
                "body": f"Your dataset contains {len(df):,} rows and {len(df.columns)} columns with only {quality['missing_pct']}% missing values and {quality['duplicate_rows']:,} duplicate rows.",
                "severity": "positive",
            }
        )
    else:
        insights.append(
            {
                "title": f"Data Quality Attention: {quality['overall']}/100 ({quality['grade']})",
                "body": f"Detected {quality['missing_cells']:,} missing cells ({quality['missing_pct']}%) and {quality['duplicate_rows']:,} duplicate rows. Visit Data Upload & Processing to run one-click cleaning.",
                "severity": "warning",
            }
        )

    primary_num = detect_primary_metric(schema.numeric_cols)
    primary_dim = detect_primary_dimension(df, schema.categorical_cols)

    # 2. Primary metric concentration & top driver
    if primary_num and primary_dim:
        p = pareto_analysis(df, primary_dim, primary_num)
        if not p.empty:
            top_row = p.iloc[0]
            top_3_share = p.head(3)["Share %"].sum()
            insights.append(
                {
                    "title": f"Top {primary_dim}: {top_row[primary_dim]}",
                    "body": f"`{top_row[primary_dim]}` leads `{primary_num}` with **{format_number(top_row['Total'])}** ({top_row['Share %']:.1f}% of total). Top 3 categories account for **{top_3_share:.1f}%** of total `{primary_num}`.",
                    "severity": "info",
                }
            )

    # 3. Time trend insight
    if schema.datetime_cols and primary_num:
        dt_col = schema.datetime_cols[0]
        ts = aggregate_time_series(df, dt_col, primary_num, freq="ME", agg="sum")
        if len(ts) >= 2:
            last_v = ts["Value"].iloc[-1]
            prev_v = ts["Value"].iloc[-2]
            if prev_v != 0:
                chg = (last_v - prev_v) / abs(prev_v) * 100.0
                direction = "increased" if chg >= 0 else "decreased"
                sev = "positive" if chg >= 0 else "warning"
                last_lbl = pd.to_datetime(ts["Period"].iloc[-1]).strftime("%b %Y")
                prev_lbl = pd.to_datetime(ts["Period"].iloc[-2]).strftime("%b %Y")
                insights.append(
                    {
                        "title": f"Latest Monthly Trend: {chg:+.1f}%",
                        "body": f"Total `{primary_num}` {direction} from **{format_number(prev_v)}** ({prev_lbl}) to **{format_number(last_v)}** ({last_lbl}).",
                        "severity": sev,
                    }
                )

    # 4. Strongest numeric driver correlation
    if len(schema.numeric_cols) >= 2:
        _, pairs = top_correlations(df, schema.numeric_cols, method="pearson", top_n=1)
        if not pairs.empty:
            r_row = pairs.iloc[0]
            insights.append(
                {
                    "title": f"Strongest Statistical Driver (r = {r_row['Correlation (r)']:+.2f})",
                    "body": f"`{r_row['Feature A']}` and `{r_row['Feature B']}` show a **{r_row['Strength'].lower()} {r_row['Direction'].lower()}** linear relationship across records.",
                    "severity": "info",
                }
            )

    # 5. Outlier alert on primary KPI
    if primary_num:
        _, anom = detect_anomalies(df, primary_num, method="IQR", threshold=1.5)
        if anom["count"] > 0:
            insights.append(
                {
                    "title": f"Anomaly Scan: {anom['count']:,} Outliers Flagged",
                    "body": f"In `{primary_num}`, {anom['pct']}% of observations fall outside the normal IQR band ({format_number(anom['lower'])} to {format_number(anom['upper'])}). Review them in Segmentation & Anomalies.",
                    "severity": "warning" if anom["pct"] > 5 else "info",
                }
            )

    return insights

"""Dataset loading, multi-format parsing, and realistic MNC sample data generation."""

from __future__ import annotations

import io
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd


SUPPORTED_EXTENSIONS = ["csv", "xlsx", "xls", "tsv", "txt", "json"]


def get_excel_sheet_names(file_bytes: bytes) -> List[str]:
    """Return sheet names from an uploaded Excel workbook."""
    excel = pd.ExcelFile(io.BytesIO(file_bytes))
    return list(excel.sheet_names)


def load_uploaded_file(
    file_bytes: bytes,
    filename: str,
    sheet_name: Optional[str] = None,
) -> Tuple[pd.DataFrame, str]:
    """
    Load an uploaded CSV, TSV, TXT, Excel, or JSON dataset with robust encoding fallbacks.

    Returns
    -------
    (DataFrame, info_message)
    """
    lower = filename.lower()

    if lower.endswith((".xlsx", ".xls")):
        sheet = sheet_name if sheet_name else 0
        df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet)
        label = sheet_name if sheet_name else "Sheet 1"
        return df, f"Loaded Excel file `{filename}` ({label}) with {len(df):,} rows and {len(df.columns)} columns."

    if lower.endswith(".json"):
        buffer = io.BytesIO(file_bytes)
        try:
            df = pd.read_json(buffer)
        except ValueError:
            buffer.seek(0)
            df = pd.read_json(buffer, lines=True)
        return df, f"Loaded JSON file `{filename}` with {len(df):,} rows and {len(df.columns)} columns."

    # Delimited text formats (CSV / TSV / TXT)
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]
    sep = "\t" if lower.endswith(".tsv") else None
    last_error: Optional[Exception] = None

    for enc in encodings:
        try:
            text_stream = io.BytesIO(file_bytes)
            if sep is not None:
                df = pd.read_csv(text_stream, encoding=enc, sep=sep)
            else:
                df = pd.read_csv(text_stream, encoding=enc, sep=None, engine="python")
            return df, f"Loaded `{filename}` (encoding: `{enc}`) with {len(df):,} rows and {len(df.columns)} columns."
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except Exception as exc:
            # Fallback to standard comma delimiter if python sniffer struggles
            last_error = exc
            try:
                text_stream = io.BytesIO(file_bytes)
                df = pd.read_csv(text_stream, encoding=enc)
                return df, f"Loaded `{filename}` (encoding: `{enc}`) with {len(df):,} rows and {len(df.columns)} columns."
            except Exception as inner_exc:
                last_error = inner_exc
                continue

    raise ValueError(f"Unable to parse `{filename}`. Last error: {last_error}")


def generate_sample_mnc_dataset(n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic multinational enterprise sales & operations dataset.
    Includes intentional slight imperfections (a few missing values, duplicates, and outliers)
    so users can immediately test both executive insights and automated data cleaning.
    """
    rng = np.random.default_rng(seed)

    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    chosen_dates = rng.choice(dates, size=n_rows, replace=True)
    order_dates = pd.to_datetime(chosen_dates).sort_values()

    regions = ["North America", "EMEA", "APAC", "LATAM"]
    region_weights = [0.36, 0.30, 0.23, 0.11]
    countries_by_region = {
        "North America": ["United States", "Canada", "Mexico"],
        "EMEA": ["United Kingdom", "Germany", "France", "Netherlands", "UAE"],
        "APAC": ["India", "Singapore", "Japan", "Australia"],
        "LATAM": ["Brazil", "Argentina", "Chile", "Colombia"],
    }

    departments = ["Cloud Software", "Enterprise Hardware", "Managed Services", "Cybersecurity", "Data & AI"]
    dept_weights = [0.32, 0.22, 0.20, 0.14, 0.12]
    dept_price_map = {
        "Cloud Software": (1200, 420),
        "Enterprise Hardware": (2600, 900),
        "Managed Services": (1800, 600),
        "Cybersecurity": (2200, 750),
        "Data & AI": (3100, 950),
    }
    dept_margin_map = {
        "Cloud Software": 0.44,
        "Enterprise Hardware": 0.24,
        "Managed Services": 0.31,
        "Cybersecurity": 0.39,
        "Data & AI": 0.46,
    }

    segments = ["Enterprise", "Mid-Market", "SMB", "Government"]
    segment_weights = [0.38, 0.32, 0.20, 0.10]
    channels = ["Direct Sales", "Partner Channel", "Online Portal", "Inside Sales"]
    channel_weights = [0.40, 0.26, 0.20, 0.14]
    payment_modes = ["Wire Transfer", "Credit Card", "Invoice Net-30", "Invoice Net-60"]

    chosen_regions = rng.choice(regions, size=n_rows, p=region_weights)
    chosen_countries = [rng.choice(countries_by_region[r]) for r in chosen_regions]
    chosen_depts = rng.choice(departments, size=n_rows, p=dept_weights)
    chosen_segments = rng.choice(segments, size=n_rows, p=segment_weights)
    chosen_channels = rng.choice(channels, size=n_rows, p=channel_weights)
    chosen_payments = rng.choice(payment_modes, size=n_rows, p=[0.35, 0.22, 0.28, 0.15])

    # Seasonality + upward growth trend across 2024–2025
    months = order_dates.month.to_numpy()
    years = order_dates.year.to_numpy()
    seasonal_factor = 1.0 + 0.18 * np.sin((months - 3) * np.pi / 6) + np.where(months == 12, 0.16, 0.0)
    growth_factor = np.where(years == 2025, 1.14, 1.0)

    unit_prices = np.array([
        max(180, rng.normal(dept_price_map[d][0], dept_price_map[d][1]))
        for d in chosen_depts
    ])
    quantities = np.clip(
        rng.poisson(lam=np.where(np.array(chosen_segments) == "Enterprise", 10, 5), size=n_rows),
        1,
        35,
    )
    discounts = np.round(np.clip(rng.beta(1.5, 9.0, size=n_rows) * 0.45, 0.0, 0.35), 3)

    gross_revenue = unit_prices * quantities * seasonal_factor * growth_factor
    revenue = np.round(gross_revenue * (1.0 - discounts), 2)

    base_margins = np.array([dept_margin_map[d] for d in chosen_depts])
    actual_margin = np.clip(base_margins - discounts * 0.55 + rng.normal(0, 0.045, size=n_rows), 0.05, 0.72)
    profit = np.round(revenue * actual_margin, 2)
    cost = np.round(revenue - profit, 2)

    marketing_spend = np.round(revenue * rng.uniform(0.05, 0.16, size=n_rows), 2)
    csat = np.round(np.clip(rng.normal(4.25, 0.52, size=n_rows) - discounts * 0.6, 1.5, 5.0), 1)
    delivery_days = np.clip(rng.normal(7.5, 3.2, size=n_rows).round().astype(int), 1, 28)

    # Inject a few realistic enterprise bulk anomalies
    anomaly_idx = rng.choice(n_rows, size=10, replace=False)
    revenue[anomaly_idx] = np.round(revenue[anomaly_idx] * rng.uniform(2.6, 4.0, size=10), 2)
    profit[anomaly_idx] = np.round(revenue[anomaly_idx] * rng.uniform(0.28, 0.52, size=10), 2)
    cost[anomaly_idx] = np.round(revenue[anomaly_idx] - profit[anomaly_idx], 2)

    statuses = np.where(csat < 2.6, "At Risk", np.where(delivery_days > 14, "Delayed", "Completed"))

    df = pd.DataFrame(
        {
            "Order_ID": [f"ORD-{240000 + i}" for i in range(n_rows)],
            "Order_Date": order_dates,
            "Region": chosen_regions,
            "Country": chosen_countries,
            "Business_Unit": chosen_depts,
            "Customer_Segment": chosen_segments,
            "Sales_Channel": chosen_channels,
            "Payment_Mode": chosen_payments,
            "Order_Status": statuses,
            "Units_Sold": quantities,
            "Unit_Price": np.round(unit_prices, 2),
            "Discount_Pct": np.round(discounts * 100, 1),
            "Revenue": revenue,
            "Operating_Cost": cost,
            "Profit": profit,
            "Profit_Margin_Pct": np.round((profit / np.maximum(revenue, 1)) * 100, 2),
            "Marketing_Spend": marketing_spend,
            "Customer_Satisfaction": csat,
            "Delivery_Days": delivery_days,
        }
    )

    # Inject modest real-world imperfections (~2% missing values & 8 duplicate rows)
    for col, count in [("Customer_Satisfaction", 18), ("Marketing_Spend", 14), ("Country", 8), ("Discount_Pct", 10)]:
        miss_idx = rng.choice(n_rows, size=count, replace=False)
        df.loc[miss_idx, col] = np.nan

    dup_rows = df.sample(n=8, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    return df

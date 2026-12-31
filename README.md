# 📊 Enterprise Business Analytics Studio (`BizPulse Analytics`)

A user-friendly, executive-ready **Streamlit** application built for fast, clear, end-to-end business analytics. Upload any CSV, Excel, TSV, or JSON dataset and instantly receive automated data quality profiling, cleaning, KPI cards, plain-English insights, interactive Plotly charts, statistical analysis, time-series forecasting, customer/record segmentation, anomaly detection, and boardroom-ready exports.

---

## ✨ Key Features

- **Executive Overview**: Instant KPI scorecards, automated plain-English business insights, data readiness score (0–100), and auto-generated trend & top-category visuals.
- **Data Upload & Processing**:
  - Upload from **any page** via the sidebar (CSV, `.xlsx`/`.xls` with multi-sheet selector, TSV, TXT, JSON).
  - Automatic type inference for dates, currencies (`$1,200.50`), and percentages (`15.5%`).
  - One-click **Automated Cleaning Pipeline** (duplicate removal, whitespace trimming, missing-value imputation, high-missing/constant column removal, IQR outlier capping) with Before/After impact metrics and audit log.
  - Global Filter Bar that slices the dataset across **every** page simultaneously.
- **Numerical & Statistical Analysis**:
  - Full descriptive statistics (Count, Missing, Sum, Mean, Median, Mode, Std Dev, CV%, Min, Q1, Q3, IQR, Max, Skewness, Kurtosis).
  - Interactive **Pivot & Group-By Builder** with Grand Totals and heatmaps.
  - **Correlation Matrix** (Pearson / Spearman / Kendall) with ranked strongest driver pairs.
  - **Categorical Frequency** tables & **Hypothesis Testing** (Welch's t-test / One-Way ANOVA).
- **Charts & Visual Studio**: Bar, Horizontal Bar, Stacked/Grouped Bar, Line, Area, Donut/Pie, Scatter (with OLS Trendline), Histogram, Box Plot, Violin Plot, Treemap, and Sunburst — with custom color palettes and underlying data download.
- **Trends & Forecasting**: Multi-granularity time-series aggregation (Daily/Weekly/Monthly/Quarterly/Yearly), moving averages, period growth %, seasonality breakdown, and forecasting with 95% confidence bands (Linear Trend & Holt Exponential Smoothing).
- **Segmentation & Anomalies**: 80/20 **Pareto / ABC** analysis, **K-Means Clustering** with 2D PCA view & silhouette score, and **IQR / Z-Score Anomaly Detection**.
- **Executive Report & Export**: Download Cleaned CSV, 4-sheet **Excel Workbook (`.xlsx`)**, self-contained **HTML Executive Report** (open & Print → PDF), and **Markdown Summary Brief**.

---

## 🚀 Quick Start (Local)

### Option 1 — One-Click (Windows)
Double-click `run_app.bat`. It checks dependencies, installs anything missing, and launches the dashboard in your browser.

### Option 2 — Terminal / PowerShell
```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## ☁️ Easy Deployment

### Deploy to Streamlit Community Cloud (Free & Fastest)
1. Push this folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in.
3. Click **New app**, select your repository, branch, and set **Main file path** to `app.py`.
4. Click **Deploy** — Streamlit installs `requirements.txt` and publishes your live URL automatically.

### Deploy with Docker
```bash
docker build -t bizpulse-analytics .
docker run -p 8501:8501 bizpulse-analytics
```

---

## 📁 Project Structure

```text
Business Analytics Project/
├── app.py                          # Main Streamlit app & 7-page executive navigation
├── requirements.txt                # Deployment dependencies
├── run_app.bat                     # One-click Windows launcher
├── Dockerfile                      # Production container config
├── .streamlit/config.toml          # Corporate navy/teal light theme
├── data/
│   └── sample_enterprise_sales.csv # Built-in MNC sample dataset (1,208 records)
└── src/
    ├── data_loader.py              # Multi-format loader & sample generator
    ├── processor.py                # Profiling, schema inference & cleaning pipeline
    ├── analytics.py                # Stats, Pareto, forecasting, clustering, insights
    ├── charts.py                   # Interactive Plotly executive chart builders
    └── ui_components.py            # Corporate CSS, KPI cards & Excel/HTML/MD exporters
```

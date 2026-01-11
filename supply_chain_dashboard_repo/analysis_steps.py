
"""
analysis_steps.py
BI workflow script sesuai rubrik:
1) ETL
2) Data Cleaning
3) EDA
4) Linear Regression
5) Cluster Analysis
6) Time Series (ARIMA)
7) Visualization export (optional)
8) Dashboard dijalankan via app.py

Run:
    python analysis_steps.py
Outputs:
    reports/clean_data.parquet
    reports/supplier_scorecard.csv
    reports/regression_top_drivers.csv
    reports/arima_forecast.csv
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, mean_absolute_error

from statsmodels.tsa.arima.model import ARIMA


ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "supply_chain_data.csv"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)


def to_snake(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


# ----------------------------
# 1) ETL
# ----------------------------
def extract() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def transform(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [to_snake(c) for c in df.columns]

    # standardize string categories
    cat_cols = [
        "product_type", "customer_demographics", "shipping_carriers",
        "supplier_name", "location", "inspection_results",
        "transportation_modes", "routes"
    ]
    for c in cat_cols:
        df[c] = df[c].astype(str).str.strip()

    # numeric coercion
    num_cols = [
        "price", "availability", "number_of_products_sold", "revenue_generated",
        "stock_levels", "lead_times", "order_quantities", "shipping_times",
        "shipping_costs", "lead_time", "production_volumes", "manufacturing_lead_time",
        "manufacturing_costs", "defect_rates", "costs"
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = np.nan

    # basic missing handling
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())

    # feature engineering (ops & finance)
    df["logistics_cost"] = df["shipping_costs"] + df["costs"]
    df["total_manufacturing_cost"] = df["manufacturing_costs"]  # treat as total per record for sanity
    df["total_cost"] = df["logistics_cost"] + df["total_manufacturing_cost"]
    df["profit"] = df["revenue_generated"] - df["total_cost"]
    df["profit_margin"] = np.where(df["revenue_generated"] > 0, df["profit"] / df["revenue_generated"], np.nan)

    df["stockout_flag"] = (df["stock_levels"] < df["order_quantities"]).astype(int)
    df["fill_rate"] = np.where(
        df["order_quantities"] > 0,
        np.minimum(df["stock_levels"], df["order_quantities"]) / df["order_quantities"],
        np.nan
    )

    df["on_time_flag"] = (df["shipping_times"] <= df["lead_times"]).astype(int)
    df["delay_days"] = df["shipping_times"] - df["lead_times"]

    # synthetic timeline for ARIMA
    df = df.sort_values(["sku"]).reset_index(drop=True)
    end = pd.Timestamp.today().normalize()
    df["date"] = pd.date_range(end=end, periods=len(df), freq="D")

    return df


def load(df: pd.DataFrame):
    # For BI pipelines: load to parquet (fast, typed). Could also load to SQLite/warehouse.
    df.to_parquet(OUT / "clean_data.parquet", index=False)


# ----------------------------
# 2) Data Cleaning report
# ----------------------------
def cleaning_report(df: pd.DataFrame):
    report = {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    pd.Series(report).to_csv(OUT / "cleaning_report.csv", header=False)


# ----------------------------
# 3) EDA
# ----------------------------
def eda_report(df: pd.DataFrame):
    # Univariate: summary stats
    df.describe(include="all").to_csv(OUT / "eda_describe.csv")

    # Bivariate: correlation (numeric only)
    num = df.select_dtypes(include="number")
    corr = num.corr(numeric_only=True)
    corr.to_csv(OUT / "eda_corr.csv")


# ----------------------------
# 4) Linear Regression (business: driver of logistics cost)
# ----------------------------
def regression_driver(df: pd.DataFrame):
    y = df["logistics_cost"]
    X = df[
        [
            "product_type", "shipping_carriers", "supplier_name", "location",
            "transportation_modes", "routes",
            "shipping_times", "lead_times", "order_quantities", "stock_levels",
            "defect_rates", "manufacturing_lead_time"
        ]
    ]

    cat_cols = ["product_type", "shipping_carriers", "supplier_name", "location", "transportation_modes", "routes"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", Pipeline([("scaler", StandardScaler())]), num_cols),
        ]
    )
    model = Pipeline([("prep", pre), ("lr", LinearRegression())])

    idx = np.arange(len(df))
    test_mask = (idx % 5 == 0)
    X_train, X_test = X.loc[~test_mask], X.loc[test_mask]
    y_train, y_test = y.loc[~test_mask], y.loc[test_mask]

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = pd.Series({
        "r2": r2_score(y_test, pred),
        "mae": mean_absolute_error(y_test, pred),
    })
    metrics.to_csv(OUT / "regression_metrics.csv", header=False)

    ohe = model.named_steps["prep"].named_transformers_["cat"]
    feature_names = np.concatenate([ohe.get_feature_names_out(cat_cols), np.array(num_cols)])
    coef_df = pd.DataFrame({"feature": feature_names, "coef": model.named_steps["lr"].coef_})
    coef_df["abs_coef"] = coef_df["coef"].abs()
    coef_df.sort_values("abs_coef", ascending=False).head(25).to_csv(OUT / "regression_top_drivers.csv", index=False)


# ----------------------------
# 5) Cluster Analysis (supplier segmentation)
# ----------------------------
def supplier_scorecard(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("supplier_name", as_index=False).agg(
        shipments=("sku", "count"),
        on_time_rate=("on_time_flag", "mean"),
        avg_defect=("defect_rates", "mean"),
        avg_logistics_cost=("logistics_cost", "mean"),
        avg_lead_time=("lead_time", "mean"),
        stockout_rate=("stockout_flag", "mean"),
    )
    g.to_csv(OUT / "supplier_scorecard.csv", index=False)
    return g


def clustering(score_df: pd.DataFrame, k=4):
    feat = ["on_time_rate", "avg_defect", "avg_logistics_cost", "avg_lead_time", "stockout_rate"]
    X = score_df[feat]
    Xs = (X - X.mean()) / (X.std() + 1e-9)

    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    score_df = score_df.copy()
    score_df["cluster"] = km.fit_predict(Xs)
    score_df.to_csv(OUT / "supplier_clusters.csv", index=False)


# ----------------------------
# 6) Time Series (ARIMA baseline)
# ----------------------------
def time_series_arima(df: pd.DataFrame, horizon=14):
    daily = df.groupby("date", as_index=False)["logistics_cost"].sum().sort_values("date")
    ts = daily.set_index("date")["logistics_cost"]

    model = ARIMA(ts, order=(1, 1, 1)).fit()
    fc = model.get_forecast(steps=horizon).summary_frame()

    future = pd.DataFrame({"date": pd.date_range(daily["date"].max() + pd.Timedelta(days=1), periods=horizon, freq="D")})
    future["forecast"] = fc["mean"].values
    future["lower"] = fc["mean_ci_lower"].values
    future["upper"] = fc["mean_ci_upper"].values

    out = future.copy()
    out.to_csv(OUT / "arima_forecast.csv", index=False)


def main():
    raw = extract()
    df = transform(raw)
    load(df)

    cleaning_report(df)
    eda_report(df)
    regression_driver(df)

    sc = supplier_scorecard(df)
    clustering(sc, k=4)

    time_series_arima(df, horizon=14)

    print("Done. Outputs saved to ./reports/")


if __name__ == "__main__":
    main()

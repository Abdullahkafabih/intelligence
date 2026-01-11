
import pathlib
import re
from functools import lru_cache

import numpy as np
import pandas as pd

import dash
from dash import Dash, dcc, html, dash_table, Input, Output
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.cluster import KMeans

from statsmodels.tsa.arima.model import ARIMA


# ----------------------------
# 1) ETL helpers
# ----------------------------
REPO_ROOT = pathlib.Path(__file__).parent
DATA_PATH = REPO_ROOT / "data" / "supply_chain_data.csv"


def to_snake(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


@lru_cache(maxsize=1)
def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df


def clean_and_feature_engineer(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()

    # Standardize column names
    df.columns = [to_snake(c) for c in df.columns]

    # Basic string standardization
    for c in ["product_type", "customer_demographics", "shipping_carriers",
              "supplier_name", "location", "inspection_results",
              "transportation_modes", "routes"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()

    # Numeric coercion (safe)
    numeric_cols = [
        "price", "availability", "number_of_products_sold", "revenue_generated",
        "stock_levels", "lead_times", "order_quantities", "shipping_times",
        "shipping_costs", "lead_time", "production_volumes",
        "manufacturing_lead_time", "manufacturing_costs",
        "defect_rates", "costs"
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Remove negative values if any (data quality)
    for c in numeric_cols:
        if c in df.columns:
            df.loc[df[c] < 0, c] = np.nan

    # Fill missing numeric values with median (small dataset baseline)
    for c in numeric_cols:
        if c in df.columns and df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    # Derived business metrics
    df["logistics_cost"] = df["shipping_costs"] + df["costs"]

    # Dataset ini tidak menjelaskan apakah manufacturing_costs adalah "per unit" atau "total per record".
    # Agar metrik finansial tidak bias ekstrem, kita treat manufacturing_costs sebagai total cost per record.
    # Di perusahaan: ganti dengan struktur biaya yang benar (cost/unit * qty).
    df["total_manufacturing_cost"] = df["manufacturing_costs"]
    df["total_cost"] = df["logistics_cost"] + df["total_manufacturing_cost"]
    df["profit"] = df["revenue_generated"] - df["total_cost"]
    df["profit_margin"] = np.where(df["revenue_generated"] > 0,
                                   df["profit"] / df["revenue_generated"],
                                   np.nan)

    # Service level / inventory risk
    df["stockout_flag"] = (df["stock_levels"] < df["order_quantities"]).astype(int)
    df["fill_rate"] = np.where(df["order_quantities"] > 0,
                               np.minimum(df["stock_levels"], df["order_quantities"]) / df["order_quantities"],
                               np.nan)

    # Delivery performance: on-time vs promised (use lead_times as customer promised lead time)
    df["on_time_flag"] = (df["shipping_times"] <= df["lead_times"]).astype(int)
    df["delay_days"] = df["shipping_times"] - df["lead_times"]

    # Synthetic date index (because dataset has no timestamps).
    # In real deployment: use order_date / ship_date from ERP/WMS/TMS.
    end = pd.Timestamp.today().normalize()
    df = df.sort_values(["sku"]).reset_index(drop=True)
    df["date"] = pd.date_range(end=end, periods=len(df), freq="D")

    return df


@lru_cache(maxsize=1)
def get_data() -> pd.DataFrame:
    return clean_and_feature_engineer(load_raw())


# ----------------------------
# 2) Analytics helpers
# ----------------------------
def kpi_pack(d: pd.DataFrame) -> dict:
    return {
        "total_revenue": float(d["revenue_generated"].sum()),
        "total_logistics_cost": float(d["logistics_cost"].sum()),
        "total_manufacturing_cost": float(d["total_manufacturing_cost"].sum()),
        "total_profit": float(d["profit"].sum()),
        "on_time_rate": float(d["on_time_flag"].mean()),
        "stockout_rate": float(d["stockout_flag"].mean()),
        "avg_shipping_time": float(d["shipping_times"].mean()),
        "avg_defect_rate": float(d["defect_rates"].mean()),
    }


def supplier_scorecard(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("supplier_name", as_index=False).agg(
        shipments=("sku", "count"),
        on_time_rate=("on_time_flag", "mean"),
        avg_defect=("defect_rates", "mean"),
        avg_logistics_cost=("logistics_cost", "mean"),
        avg_lead_time=("lead_time", "mean"),
        stockout_rate=("stockout_flag", "mean"),
        avg_profit_margin=("profit_margin", "mean"),
    )
    # Simple weighted score (tunable)
    g["score"] = (
        (g["on_time_rate"] * 0.45)
        + ((1 - (g["avg_defect"] / (g["avg_defect"].max() + 1e-9))) * 0.25)
        + ((1 - (g["avg_logistics_cost"] / (g["avg_logistics_cost"].max() + 1e-9))) * 0.20)
        + ((1 - (g["stockout_rate"])) * 0.10)
    )
    return g.sort_values("score", ascending=False)


def build_regression(d: pd.DataFrame):
    # Predict logistics_cost to find drivers of transportation+shipping spend
    y = d["logistics_cost"]

    X = d[
        [
            "product_type",
            "shipping_carriers",
            "supplier_name",
            "location",
            "transportation_modes",
            "routes",
            "shipping_times",
            "lead_times",
            "order_quantities",
            "stock_levels",
            "defect_rates",
            "manufacturing_lead_time",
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

    # Train/test split (simple, deterministic)
    idx = np.arange(len(d))
    test_mask = (idx % 5 == 0)  # 20% test
    X_train, X_test = X.loc[~test_mask], X.loc[test_mask]
    y_train, y_test = y.loc[~test_mask], y.loc[test_mask]

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "r2": float(r2_score(y_test, pred)),
        "mae": float(mean_absolute_error(y_test, pred)),
    }

    # Get top coefficients (global, post one-hot)
    ohe = model.named_steps["prep"].named_transformers_["cat"]
    cat_names = ohe.get_feature_names_out(cat_cols)
    num_names = np.array(num_cols)
    feature_names = np.concatenate([cat_names, num_names])

    coefs = model.named_steps["lr"].coef_
    coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
    coef_df["abs_coef"] = coef_df["coef"].abs()
    coef_df = coef_df.sort_values("abs_coef", ascending=False).head(15)

    residuals = y_test - pred
    resid_df = pd.DataFrame({"y_true": y_test.values, "y_pred": pred, "residual": residuals.values})

    return model, metrics, coef_df, resid_df


def supplier_clustering(score_df: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    feat_cols = ["on_time_rate", "avg_defect", "avg_logistics_cost", "avg_lead_time", "stockout_rate"]
    X = score_df[feat_cols].copy()

    # Scale
    Xs = (X - X.mean()) / (X.std() + 1e-9)

    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    score_df = score_df.copy()
    score_df["cluster"] = km.fit_predict(Xs)

    return score_df


def best_arima_order(ts: pd.Series, p_max=3, d_max=1, q_max=3):
    best = None
    for p in range(p_max + 1):
        for d in range(d_max + 1):
            for q in range(q_max + 1):
                if p == d == q == 0:
                    continue
                try:
                    m = ARIMA(ts, order=(p, d, q), trend="t").fit()
                    aic = m.aic
                    if best is None or aic < best["aic"]:
                        best = {"order": (p, d, q), "aic": aic}
                except Exception:
                    pass
    return best["order"] if best else (1, 1, 1)



def arima_forecast(d: pd.DataFrame, horizon: int = 8):
    # 1) daily series
    daily = d.groupby("date", as_index=False)["logistics_cost"].sum().sort_values("date")
    ts = daily.set_index("date")["logistics_cost"]

    # 2) RESAMPLE weekly biar pola lebih kebaca
    ts_w = ts.resample("W").sum()

    # 3) Batasi differencing biar gak kebablasan datar
    order = best_arima_order(ts_w, p_max=3, d_max=1, q_max=3)

    # 4) Tambahkan trend supaya prediksi tidak “mean-reverting” doang
    model = ARIMA(ts_w, order=order, trend="t").fit()

    fc = model.get_forecast(steps=horizon)
    fc_df = fc.summary_frame().rename(columns={"mean": "forecast"})

    out = ts_w.reset_index().rename(columns={"logistics_cost": "logistics_cost"})
    out["forecast"] = np.nan
    out["lower"] = np.nan
    out["upper"] = np.nan

    future_idx = pd.date_range(out["date"].max() + pd.Timedelta(days=7), periods=horizon, freq="W")
    future = pd.DataFrame({"date": future_idx})
    future["logistics_cost"] = np.nan
    future["forecast"] = fc_df["forecast"].values
    future["lower"] = fc_df["mean_ci_lower"].values
    future["upper"] = fc_df["mean_ci_upper"].values

    combo = pd.concat([out, future], ignore_index=True)
    return combo, order


# ----------------------------
# 3) Dash App (BI Dashboard)
# ----------------------------
df = get_data()

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="Supply Chain & Logistics Dashboard",
)
server = app.server


def money(x: float) -> str:
    return f"${x:,.0f}"


def pct(x: float) -> str:
    return f"{x*100:,.1f}%"


def kpi_card(title, value, subtitle=None, color="primary"):
    return dbc.Card(
        dbc.CardBody(
            [
                html.Div(title, className="kpi-title"),
                html.Div(value, className=f"kpi-value text-{color}"),
                html.Div(subtitle or "", className="kpi-subtitle"),
            ]
        ),
        className="kpi-card",
    )


filters = dbc.Card(
    dbc.CardBody(
        [
            html.Div("Filters", className="section-title"),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label("Product type"),
                            dcc.Dropdown(
                                options=[{"label": x, "value": x} for x in sorted(df["product_type"].unique())],
                                value=sorted(df["product_type"].unique()),
                                multi=True,
                                id="f_product",
                            ),
                        ],
                        md=4,
                    ),
                    dbc.Col(
                        [
                            html.Label("Supplier"),
                            dcc.Dropdown(
                                options=[{"label": x, "value": x} for x in sorted(df["supplier_name"].unique())],
                                value=sorted(df["supplier_name"].unique()),
                                multi=True,
                                id="f_supplier",
                            ),
                        ],
                        md=4,
                    ),
                    dbc.Col(
                        [
                            html.Label("Transportation mode"),
                            dcc.Dropdown(
                                options=[{"label": x, "value": x} for x in sorted(df["transportation_modes"].unique())],
                                value=sorted(df["transportation_modes"].unique()),
                                multi=True,
                                id="f_mode",
                            ),
                        ],
                        md=4,
                    ),
                ],
                className="g-3",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label("Route"),
                            dcc.Dropdown(
                                options=[{"label": x, "value": x} for x in sorted(df["routes"].unique())],
                                value=sorted(df["routes"].unique()),
                                multi=True,
                                id="f_route",
                            ),
                        ],
                        md=4,
                    ),
                    dbc.Col(
                        [
                            html.Label("Location"),
                            dcc.Dropdown(
                                options=[{"label": x, "value": x} for x in sorted(df["location"].unique())],
                                value=sorted(df["location"].unique()),
                                multi=True,
                                id="f_loc",
                            ),
                        ],
                        md=4,
                    ),
                    dbc.Col(
                        [
                            html.Label("Focus KPI"),
                            dcc.Dropdown(
                                options=[
                                    {"label": "Logistics cost", "value": "logistics_cost"},
                                    {"label": "Shipping time", "value": "shipping_times"},
                                    {"label": "Defect rate", "value": "defect_rates"},
                                    {"label": "Profit margin", "value": "profit_margin"},
                                    {"label": "Stockout risk", "value": "stockout_flag"},
                                ],
                                value="logistics_cost",
                                id="f_focus",
                            ),
                        ],
                        md=4,
                    ),
                ],
                className="g-3 mt-1",
            ),
        ]
    ),
    className="mb-3",
)


tabs = dcc.Tabs(
    id="tabs",
    value="tab_ops",
    children=[
        dcc.Tab(label="Operations (Core)", value="tab_ops"),
        dcc.Tab(label="Supplier Performance", value="tab_supplier"),
        dcc.Tab(label="Cost & Bottlenecks", value="tab_cost"),
        dcc.Tab(label="Advanced Analytics (Reg/Cluster/ARIMA)", value="tab_analytics"),
    ],
)


app.layout = dbc.Container(
    [
        html.Div(
            [
                html.Div("Supply Chain & Logistics Dashboard", className="app-title"),
                html.Div("Inventory • Shipping • Supplier • Transportation Cost", className="app-subtitle"),
            ],
            className="app-header",
        ),
        filters,
        tabs,
        html.Div(id="tab_content"),
        html.Div(
            "Note: dataset tidak punya kolom tanggal. Untuk demo analisis time series, aplikasi membuat timeline sintetis dari urutan SKU. "
            "Di perusahaan, gantikan dengan order_date / ship_date dari ERP/WMS/TMS.",
            className="footnote",
        ),
    ],
    fluid=True,
)


def apply_filters(d: pd.DataFrame, product, supplier, mode, route, loc) -> pd.DataFrame:
    out = d.copy()
    out = out[out["product_type"].isin(product)]
    out = out[out["supplier_name"].isin(supplier)]
    out = out[out["transportation_modes"].isin(mode)]
    out = out[out["routes"].isin(route)]
    out = out[out["location"].isin(loc)]
    return out


@app.callback(
    Output("tab_content", "children"),
    Input("tabs", "value"),
    Input("f_product", "value"),
    Input("f_supplier", "value"),
    Input("f_mode", "value"),
    Input("f_route", "value"),
    Input("f_loc", "value"),
    Input("f_focus", "value"),
)
def render_tab(tab, f_product, f_supplier, f_mode, f_route, f_loc, focus):
    d = apply_filters(df, f_product, f_supplier, f_mode, f_route, f_loc)

    kpis = kpi_pack(d)

    kpi_row = dbc.Row(
        [
            dbc.Col(kpi_card("Total revenue", money(kpis["total_revenue"]), "Penjualan total (dataset)"), md=3),
            dbc.Col(kpi_card("Logistics cost", money(kpis["total_logistics_cost"]), "Shipping + transport"), md=3),
            dbc.Col(kpi_card("On-time rate", pct(kpis["on_time_rate"]), "Shipping time ≤ promised lead time"), md=3),
            dbc.Col(kpi_card("Stockout rate", pct(kpis["stockout_rate"]), "Stock levels < order qty"), md=3),
        ],
        className="g-3 mb-3",
    )

    if tab == "tab_ops":
        # Inventory risk by SKU
        inv = d.copy()
        inv["gap"] = inv["stock_levels"] - inv["order_quantities"]
        inv = inv.sort_values("gap").head(20)

        fig_inv = px.bar(
            inv,
            x="sku",
            y=["stock_levels", "order_quantities"],
            barmode="group",
            title="Top 20 SKU: Stock vs Order Quantity (indikasi stockout)",
        )

        # On-time scatter
        fig_ot = px.scatter(
            d,
            x="lead_times",
            y="shipping_times",
            color="on_time_flag",
            hover_data=["sku", "supplier_name", "shipping_carriers", "routes"],
            title="On-time performance: Shipping time vs Promised Lead Time",
            labels={"lead_times": "Promised lead time", "shipping_times": "Actual shipping time", "on_time_flag": "On-time"},
        )
        fig_ot.add_shape(
            type="line",
            x0=d["lead_times"].min(),
            y0=d["lead_times"].min(),
            x1=d["lead_times"].max(),
            y1=d["lead_times"].max(),
        )

        # Inventory service level by product type
        serv = d.groupby("product_type", as_index=False).agg(
            fill_rate=("fill_rate", "mean"),
            stockout_rate=("stockout_flag", "mean"),
        )
        fig_serv = px.bar(serv, x="product_type", y="fill_rate", title="Average Fill Rate by Product Type")

        return html.Div(
            [
                kpi_row,
                dbc.Row(
                    [
                        dbc.Col(dcc.Graph(figure=fig_inv), md=6),
                        dbc.Col(dcc.Graph(figure=fig_ot), md=6),
                    ],
                    className="g-3",
                ),
                dbc.Row([dbc.Col(dcc.Graph(figure=fig_serv), md=12)], className="g-3 mt-1"),
            ]
        )

    if tab == "tab_supplier":
        sc = supplier_scorecard(d)
        sc_bad = sc.sort_values("score").head(5)[["supplier_name", "on_time_rate", "avg_defect", "avg_logistics_cost", "stockout_rate", "score"]]

        fig_score = px.bar(
            sc.sort_values("score", ascending=False).head(10),
            x="supplier_name",
            y="score",
            title="Top 10 Supplier Overall Score (weighted)",
        )

        fig_ot = px.bar(
            sc.sort_values("on_time_rate").head(10),
            x="supplier_name",
            y="on_time_rate",
            title="Bottom 10 Supplier On-time Rate (prioritas improvement)",
        )

        cols = [{"name": c.replace("_", " ").title(), "id": c} for c in sc_bad.columns]
        table = dash_table.DataTable(
            data=sc_bad.round(3).to_dict("records"),
            columns=cols,
            page_size=5,
            style_table={"overflowX": "auto"},
            style_cell={"padding": "8px", "fontFamily": "system-ui"},
            style_header={"fontWeight": "600"},
        )

        insights = build_recommendations(d)

        return html.Div(
            [
                kpi_row,
                dbc.Row(
                    [
                        dbc.Col(dcc.Graph(figure=fig_score), md=6),
                        dbc.Col(dcc.Graph(figure=fig_ot), md=6),
                    ],
                    className="g-3",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dbc.Card(
                                dbc.CardBody(
                                    [
                                        html.Div("Supplier yang perlu ditangani dulu", className="section-title"),
                                        html.Div("Berdasarkan skor gabungan (on-time, defect, cost, stockout)."),
                                        html.Br(),
                                        table,
                                    ]
                                )
                            ),
                            md=7,
                        ),
                        dbc.Col(
                            dbc.Card(
                                dbc.CardBody(
                                    [
                                        html.Div("Actionable Recommendations", className="section-title"),
                                        html.Ul([html.Li(x) for x in insights]),
                                    ]
                                )
                            ),
                            md=5,
                        ),
                    ],
                    className="g-3 mt-1",
                ),
            ]
        )

    if tab == "tab_cost":
        # Cost by mode
        mode = d.groupby("transportation_modes", as_index=False).agg(
            total_cost=("logistics_cost", "sum"),
            avg_cost=("logistics_cost", "mean"),
            shipments=("sku", "count"),
        ).sort_values("total_cost", ascending=False)

        fig_mode = px.bar(mode, x="transportation_modes", y="total_cost", title="Total Logistics Cost by Transportation Mode")

        # Cost by route
        route = d.groupby("routes", as_index=False).agg(
            total_cost=("logistics_cost", "sum"),
            avg_cost=("logistics_cost", "mean"),
            shipments=("sku", "count"),
        ).sort_values("total_cost", ascending=False)

        fig_route = px.bar(route, x="routes", y="total_cost", title="Total Logistics Cost by Route")

        # Bottleneck list: high cost + late + stockout
        b = d.copy()
        b["bottleneck_score"] = (
            (b["logistics_cost"] / (b["logistics_cost"].max() + 1e-9)) * 0.45
            + (np.maximum(b["delay_days"], 0) / (np.maximum(b["delay_days"], 0).max() + 1e-9)) * 0.35
            + b["stockout_flag"] * 0.20
        )
        b = b.sort_values("bottleneck_score", ascending=False).head(15)[
            ["sku", "supplier_name", "transportation_modes", "routes", "location",
             "logistics_cost", "lead_times", "shipping_times", "delay_days", "stock_levels", "order_quantities", "bottleneck_score"]
        ]

        cols = [{"name": c.replace("_", " ").title(), "id": c} for c in b.columns]
        table = dash_table.DataTable(
            data=b.round(3).to_dict("records"),
            columns=cols,
            page_size=8,
            style_table={"overflowX": "auto"},
            style_cell={"padding": "8px", "fontFamily": "system-ui", "fontSize": "13px"},
            style_header={"fontWeight": "600"},
        )

        return html.Div(
            [
                kpi_row,
                dbc.Row(
                    [
                        dbc.Col(dcc.Graph(figure=fig_mode), md=6),
                        dbc.Col(dcc.Graph(figure=fig_route), md=6),
                    ],
                    className="g-3",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dbc.Card(
                                dbc.CardBody(
                                    [
                                        html.Div("Top Bottlenecks (prioritas investigasi)", className="section-title"),
                                        html.Div("Skor menggabungkan biaya tinggi, keterlambatan, dan risiko stockout."),
                                        html.Br(),
                                        table,
                                    ]
                                )
                            ),
                            md=12,
                        ),
                    ],
                    className="g-3 mt-1",
                ),
            ]
        )

    # tab_analytics
    model, metrics, coef_df, resid_df = build_regression(d)

    fig_coef = px.bar(coef_df.sort_values("abs_coef"), x="coef", y="feature", orientation="h",
                      title=f"Top Drivers of Logistics Cost (Linear Regression) | R²={metrics['r2']:.2f}, MAE={metrics['mae']:.1f}")

    fig_resid = px.scatter(resid_df, x="y_pred", y="residual", title="Residual Plot (check homoscedasticity)")
    fig_hist = px.histogram(resid_df, x="residual", title="Residual Distribution (check normal-ish shape)")

    # Clustering suppliers
    sc = supplier_scorecard(d)
    sc_k = supplier_clustering(sc, k=4)

    fig_cluster = px.scatter(
        sc_k,
        x="avg_logistics_cost",
        y="on_time_rate",
        color="cluster",
        size="shipments",
        hover_data=["supplier_name", "avg_defect", "stockout_rate", "score"],
        title="Supplier Segmentation (KMeans) — cost vs on-time",
    )

    # ARIMA forecast
    fc_df, order = arima_forecast(d, horizon=14)
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["logistics_cost"], mode="lines", name="Actual"))
    fig_fc.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["forecast"], mode="lines", name="Forecast"))
    fig_fc.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["upper"], mode="lines", name="Upper", line=dict(width=0)))
    fig_fc.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["lower"], mode="lines", name="Lower", fill="tonexty", line=dict(width=0)))
    fig_fc.update_layout(title=f"ARIMA Forecast of Daily Logistics Cost (synthetic timeline) | order={order}")

    return html.Div(
        [
            kpi_row,
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(figure=fig_coef), md=6),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(
                                [
                                    html.Div("Cara baca hasil regresi", className="section-title"),
                                    html.Ul(
                                        [
                                            html.Li("Koefisien (+) artinya menaikkan cost; (−) artinya menurunkan cost."),
                                            html.Li("Fitur kategori (mode/route/carrier/supplier) muncul sebagai one-hot."),
                                            html.Li("Jika MAE besar: butuh fitur yang lebih kaya (jarak, berat, volume, SLA)."),
                                        ]
                                    ),
                                ]
                            )
                        ),
                        md=6,
                    ),
                ],
                className="g-3",
            ),
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(figure=fig_resid), md=6),
                    dbc.Col(dcc.Graph(figure=fig_hist), md=6),
                ],
                className="g-3 mt-1",
            ),
            dbc.Row([dbc.Col(dcc.Graph(figure=fig_cluster), md=12)], className="g-3 mt-1"),
            dbc.Row([dbc.Col(dcc.Graph(figure=fig_fc), md=12)], className="g-3 mt-1"),
        ]
    )


def build_recommendations(d: pd.DataFrame):
    recs = []

    # Supplier issues
    sc = supplier_scorecard(d)
    worst_ot = sc.sort_values("on_time_rate").head(1).iloc[0]
    worst_def = sc.sort_values("avg_defect", ascending=False).head(1).iloc[0]

    if worst_ot["on_time_rate"] < 0.8:
        recs.append(
            f"Prioritas: improve ketepatan waktu supplier '{worst_ot['supplier_name']}' "
            f"(on-time {worst_ot['on_time_rate']:.0%}). Review SLA, buffer stock, dan jadwal pickup."
        )

    if worst_def["avg_defect"] > d["defect_rates"].median() * 1.5:
        recs.append(
            f"Kontrol kualitas: supplier '{worst_def['supplier_name']}' punya defect rate relatif tinggi "
            f"({worst_def['avg_defect']:.2f}). Perketat inspeksi inbound + root-cause (5-Why, fishbone)."
        )

    # Route / mode costs
    route = d.groupby("routes", as_index=False)["logistics_cost"].mean().sort_values("logistics_cost", ascending=False)
    if len(route) > 0:
        top_route = route.iloc[0]
        recs.append(
            f"Biaya rata-rata tertinggi ada di {top_route['routes']} (avg {top_route['logistics_cost']:.0f}). "
            "Audit: apakah rute ini terlalu sering pakai ekspedisi premium / volume kecil?"
        )

    mode = d.groupby("transportation_modes", as_index=False)["logistics_cost"].mean().sort_values("logistics_cost", ascending=False)
    if len(mode) > 0:
        top_mode = mode.iloc[0]
        recs.append(
            f"Mode paling mahal (rata-rata) adalah {top_mode['transportation_modes']} (avg {top_mode['logistics_cost']:.0f}). "
            "Untuk shipment yang tidak urgent, pertimbangkan switching mode ke opsi lebih murah."
        )

    # Inventory
    stockout_rate = d["stockout_flag"].mean()
    if stockout_rate > 0.15:
        recs.append(
            f"Stockout rate {stockout_rate:.0%} cukup tinggi. Naikkan safety stock untuk SKU high-volume, "
            "atau lakukan reorder point berdasarkan lead time + demand."
        )
    else:
        recs.append(
            "Stockout relatif rendah. Fokus berikutnya: kurangi biaya per shipment lewat konsolidasi order dan negosiasi carrier."
        )

    # Profit
    low_margin = d.sort_values("profit_margin").head(1).iloc[0]
    recs.append(
        f"SKU '{low_margin['sku']}' punya margin terendah (≈{low_margin['profit_margin']:.0%}). "
        "Cek: harga jual, biaya produksi, dan rute/mode yang dipakai untuk SKU ini."
    )

    return recs[:6]


if __name__ == "__main__":
    app.run_server(debug=True)

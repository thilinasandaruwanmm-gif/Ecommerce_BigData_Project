from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Retail Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# 2. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

SUMMARY_FILE = DATA_DIR / "sales_summary.csv"
TOP_PRODUCTS_FILE = DATA_DIR / "top_products.csv"
TOP_REVENUE_FILE = DATA_DIR / "top_revenue.csv"
MONTHLY_FILE = DATA_DIR / "monthly_sales.csv"
CUSTOMER_HISTORY_FILE = DATA_DIR / "customer_history.csv"
CUSTOMER_RECOMMENDATIONS_FILE = DATA_DIR / "customer_recommendations.csv"
FREQUENTLY_BOUGHT_FILE = DATA_DIR / "frequently_bought_together.csv"
RAW_RETAIL_FILE = PROJECT_DIR / "data" / "Online Retail.xlsx"


# --------------------------------------------------
# 3. DASHBOARD STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    /* Main application background */
    .stApp {
        background-color: #0b1120;
        color: #f8fafc;
    }

    /* Main content spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    /* Main headings */
    h1, h2, h3, h4 {
        color: #f8fafc !important;
    }

    /* Paragraphs and general text */
    p, label, .stMarkdown {
        color: #e2e8f0;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: #172033 !important;
        padding: 22px 20px !important;
        border-radius: 14px !important;
        border: 1px solid #293750 !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.15);
        min-height: 125px;
    }

    /* Metric labels */
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p {
        color: #cbd5e1 !important;
        font-size: 15px !important;
        font-weight: 500 !important;
    }

    /* Metric values */
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] div,
    div[data-testid="stMetricValue"] span {
        color: #38bdf8 !important;
        font-size: 30px !important;
        font-weight: 700 !important;
    }

    /* Metric delta */
    div[data-testid="stMetricDelta"] {
        color: #94a3b8 !important;
    }

    /* Dividers */
    hr {
        border-color: #293750 !important;
    }

    /* Expander */
    div[data-testid="stExpander"] {
        background-color: #111a2b;
        border: 1px solid #293750;
        border-radius: 12px;
    }

    /* Dataframes */
    div[data-testid="stDataFrame"] {
        border: 1px solid #293750;
        border-radius: 10px;
        overflow: hidden;
    }

    /* Select box text */
    div[data-testid="stSelectbox"] {
        color: #f8fafc;
    }

    /* Captions */
    .stCaption {
        color: #94a3b8 !important;
    }

    /* Information messages */
    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* Footer */
    .dashboard-footer {
        text-align: center;
        color: #94a3b8;
        padding: 12px;
        font-size: 13px;
    }

    /* Premium dashboard polish */
    .stApp { background: radial-gradient(circle at 12% 0%, #172554 0, #0b1120 36%, #080d18 100%); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #151d2f 0%, #0c1322 100%); border-right: 1px solid #26344d; }
    [data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
    .hero-card { padding: 1.6rem 1.8rem; border-radius: 22px; background: linear-gradient(120deg, rgba(37,99,235,.23), rgba(14,165,233,.08) 55%, rgba(30,41,59,.72)); border: 1px solid rgba(96,165,250,.3); margin-bottom: 1.2rem; }
    .hero-eyebrow { text-transform: uppercase; letter-spacing: .16em; font-size: .76rem; font-weight: 700; color: #93c5fd; margin-bottom: .5rem; }
    .hero-title { font-size: clamp(1.8rem, 3vw, 2.7rem); line-height: 1.15; font-weight: 800; color: #f8fafc; margin: 0; }
    .hero-copy { color: #cbd5e1; margin-top: .75rem; font-size: 1rem; }
    .nav-label { color: #94a3b8; text-transform: uppercase; letter-spacing: .12em; font-size: .72rem; font-weight: 800; margin: 1.2rem 0 .55rem; }
    a.side-nav { display: block; padding: .65rem .75rem; margin: .2rem 0; border: 1px solid transparent; border-radius: 10px; color: #dbeafe !important; text-decoration: none !important; font-size: .92rem; transition: all .15s ease; }
    a.side-nav:hover { background: rgba(59,130,246,.16); border-color: rgba(96,165,250,.28); color: white !important; }
    .section-kicker { color: #60a5fa; font-size: .75rem; text-transform: uppercase; letter-spacing: .14em; font-weight: 800; margin-bottom: .2rem; }
    div[data-testid="stMetric"] { background: linear-gradient(145deg, #18243a, #111a2b) !important; border: 1px solid #30415f !important; border-radius: 17px !important; box-shadow: 0 8px 24px rgba(0,0,0,.14); transition: transform .15s ease, border-color .15s ease; }
    div[data-testid="stMetric"]:hover { transform: translateY(-2px); border-color: #60a5fa !important; }
    div[data-testid="stMetricValue"] { color: #f8fafc !important; font-weight: 800; }
    div[data-testid="stDataFrame"] { border: 1px solid #293750; border-radius: 12px; overflow: hidden; }
    .stButton button, .stDownloadButton button { border-radius: 10px; }
    hr { border-color: #293750 !important; }
    @media (max-width: 768px) { .hero-card { padding: 1.2rem; } }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# 4. LOAD PROCESSED DATA
# --------------------------------------------------

required_files = [
    SUMMARY_FILE,
    TOP_PRODUCTS_FILE,
    TOP_REVENUE_FILE,
    MONTHLY_FILE,
]

missing_files = [
    path.name for path in required_files if not path.exists()
]

if missing_files:
    st.error(
        "Processed data files are missing: "
        + ", ".join(missing_files)
    )
    st.info(
        "Please run `python src/analysis.py` in your project terminal "
        "and then refresh this dashboard."
    )
    st.stop()


@st.cache_data
def load_data():
    summary = pd.read_csv(SUMMARY_FILE)
    top_products = pd.read_csv(TOP_PRODUCTS_FILE)
    top_revenue = pd.read_csv(TOP_REVENUE_FILE)
    monthly_sales = pd.read_csv(MONTHLY_FILE)
    customer_history = pd.read_csv(CUSTOMER_HISTORY_FILE) if CUSTOMER_HISTORY_FILE.exists() else pd.DataFrame()
    customer_recommendations = pd.read_csv(CUSTOMER_RECOMMENDATIONS_FILE) if CUSTOMER_RECOMMENDATIONS_FILE.exists() else pd.DataFrame()
    frequently_bought = pd.read_csv(FREQUENTLY_BOUGHT_FILE) if FREQUENTLY_BOUGHT_FILE.exists() else pd.DataFrame()

    return (summary, top_products, top_revenue, monthly_sales, customer_history, customer_recommendations, frequently_bought)


try:
    (summary, top_products, top_revenue, monthly_sales, customer_history, customer_recommendations, frequently_bought) = load_data()

except Exception as error:
    st.error(f"Unable to load the processed data: {error}")
    st.stop()


# --------------------------------------------------
# 5. PREPARE DATA
# --------------------------------------------------

required_summary_columns = [
    "TotalRevenue",
    "TotalItemsSold",
    "TotalTransactions",
]

if summary.empty or not all(
    column in summary.columns
    for column in required_summary_columns
):
    st.error(
        "The sales summary file does not contain the expected columns. "
        "Please rerun src/analysis.py."
    )
    st.stop()


required_product_columns = ["Description", "UnitsSold", "Revenue"]
required_revenue_columns = ["Description", "TotalRevenue"]
required_month_columns = ["Month", "TotalRevenue"]

if not all(
    column in top_products.columns
    for column in required_product_columns
):
    st.error("The top_products.csv file has an unexpected format.")
    st.stop()

if not all(
    column in top_revenue.columns
    for column in required_revenue_columns
):
    st.error("The top_revenue.csv file has an unexpected format.")
    st.stop()

if not all(
    column in monthly_sales.columns
    for column in required_month_columns
):
    st.error("The monthly_sales.csv file has an unexpected format.")
    st.stop()


total_revenue = float(summary["TotalRevenue"].iloc[0])
total_items = int(summary["TotalItemsSold"].iloc[0])

# This value represents processed rows, not unique invoices.
total_records = int(summary["TotalTransactions"].iloc[0])

monthly_sales["Month"] = monthly_sales["Month"].astype(str)
monthly_sales["TotalRevenue"] = pd.to_numeric(
    monthly_sales["TotalRevenue"],
    errors="coerce",
)

monthly_sales = monthly_sales.dropna(
    subset=["Month", "TotalRevenue"]
)

top_products["UnitsSold"] = pd.to_numeric(
    top_products["UnitsSold"],
    errors="coerce",
).fillna(0)

top_products["Revenue"] = pd.to_numeric(
    top_products["Revenue"],
    errors="coerce",
).fillna(0)

top_revenue["TotalRevenue"] = pd.to_numeric(
    top_revenue["TotalRevenue"],
    errors="coerce",
).fillna(0)



# --------------------------------------------------
# 6. SIDEBAR PROJECT OVERVIEW
# --------------------------------------------------

with st.sidebar:
    st.markdown("<div style='font-size:2rem'>🛍️</div><div style='font-size:1.35rem;font-weight:800;color:#f8fafc'>Smart Retail</div><div style='color:#94a3b8;font-size:.85rem'>Analytics workspace</div>", unsafe_allow_html=True)
    st.markdown("<div class='nav-label'>Dashboard navigation</div>", unsafe_allow_html=True)
    nav_items = [
        ("#sales-kpis", "📊", "Sales KPIs"),
        ("#monthly-revenue", "📈", "Monthly Revenue"),
        ("#product-performance", "🏆", "Product Performance"),
        ("#sales-forecast", "🔮", "Sales Forecast"),
        ("#business-insights", "💡", "Business Insights"),
        ("#customer-recommendations", "🤖", "Customer Recommendations"),
        ("#social-recommendations", "🔗", "Social Link Recommendations"),
        ("#frequently-bought", "🛒", "Frequently Bought Together"),
        ("#detailed-records", "🗂️", "Detailed Records"),
    ]
    for href, icon, label in nav_items:
        st.markdown(f"<a class='side-nav' href='{href}'>{icon}&nbsp;&nbsp; {label} <span style='float:right;color:#64748b'>↗</span></a>", unsafe_allow_html=True)
    st.markdown("<div style='height:1px;background:#293750;margin:1.2rem 0'></div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#94a3b8;font-size:.78rem;line-height:1.8'>📦 <b>Dataset</b><br>UCI Online Retail<br><br>⚙️ <b>Technology</b><br>Python · Apache Spark · Pandas · Plotly · Streamlit</div>", unsafe_allow_html=True)


# --------------------------------------------------
# 6. DASHBOARD HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="hero-card" id="top">
      <div class="hero-eyebrow">Retail intelligence · Big Data Analytics</div>
      <h1 class="hero-title">Smart E-Commerce<br>Sales Analytics</h1>
      <div class="hero-copy">Turn transaction data into clear business decisions. Explore revenue trends, product performance, customer behaviour and a simple sales forecast.</div>
    </div>
    """, unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# 7. KEY PERFORMANCE INDICATORS
# --------------------------------------------------

st.markdown("<div id='sales-kpis'></div><div class='section-kicker'>Analytics section</div>", unsafe_allow_html=True)
st.subheader("📊 Key Performance Indicators")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="💰 Total Revenue",
        value=f"{total_revenue:,.2f}",
        help="Total revenue calculated from the processed sales records.",
    )

with col2:
    st.metric(
        label="📦 Total Items Sold",
        value=f"{total_items:,}",
        help="Total quantity of items sold after data cleaning.",
    )

with col3:
    st.metric(
        label="🧾 Processed Records",
        value=f"{total_records:,}",
        help="Number of cleaned sales records, not unique invoices.",
    )

st.divider()


# --------------------------------------------------
# 8. MONTHLY SALES ANALYSIS
# --------------------------------------------------

st.markdown("<div id='monthly-revenue'></div><div class='section-kicker'>Analytics section</div>", unsafe_allow_html=True)
st.subheader("📈 Monthly Sales Analysis")

if not monthly_sales.empty:

    monthly_sales = monthly_sales.sort_values("Month")

    fig_monthly = px.line(
        monthly_sales,
        x="Month",
        y="TotalRevenue",
        markers=True,
        title="Monthly Revenue Trend",
        labels={
            "Month": "Month",
            "TotalRevenue": "Revenue",
        },
        template="plotly_dark",
    )

    fig_monthly.update_traces(
        line=dict(width=3),
        marker=dict(size=8),
        hovertemplate=(
            "Month: %{x}<br>"
            "Revenue: %{y:,.2f}"
            "<extra></extra>"
        ),
    )

    fig_monthly.update_layout(
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111a2b",
        font=dict(
            color="#e2e8f0",
            size=12,
        ),
        title_font=dict(
            size=20,
            color="#f8fafc",
        ),
        xaxis_title="Month",
        yaxis_title="Revenue",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=65, b=20),
    )

    fig_monthly.update_xaxes(
        showgrid=False,
        tickangle=-45,
    )

    fig_monthly.update_yaxes(
        gridcolor="#293750",
        zerolinecolor="#293750",
        tickformat=",.2s",
    )

    st.plotly_chart(
        fig_monthly,
        use_container_width=True,
    )

else:
    st.warning("No monthly sales data is available.")


st.divider()


# --------------------------------------------------
# 9. PRODUCT PERFORMANCE
# --------------------------------------------------

st.markdown("<div id='product-performance'></div><div class='section-kicker'>Analytics section</div>", unsafe_allow_html=True)
st.subheader("🏆 Product Performance")

left, right = st.columns(2)

with left:

    st.markdown("#### Best-Selling Products")

    if not top_products.empty:

        quantity_data = top_products.sort_values(
            "UnitsSold",
            ascending=True,
        )

        fig_quantity = px.bar(
            quantity_data,
            x="UnitsSold",
            y="Description",
            orientation="h",
            title="Top Products by Quantity Sold",
            labels={
                "UnitsSold": "Units Sold",
                "Description": "Product",
            },
            template="plotly_dark",
            text="UnitsSold",
        )

        fig_quantity.update_traces(
            texttemplate="%{text:,.0f}",
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "Product: %{y}<br>"
                "Units Sold: %{x:,.0f}"
                "<extra></extra>"
            ),
        )

        fig_quantity.update_layout(
            paper_bgcolor="#0b1120",
            plot_bgcolor="#111a2b",
            font=dict(color="#e2e8f0"),
            margin=dict(l=10, r=35, t=65, b=20),
            yaxis_title="",
            xaxis_title="Units Sold",
        )

        fig_quantity.update_xaxes(
            gridcolor="#293750",
            zerolinecolor="#293750",
        )

        fig_quantity.update_yaxes(
            automargin=True,
            showgrid=False,
        )

        st.plotly_chart(
            fig_quantity,
            use_container_width=True,
        )

    else:
        st.warning("No product quantity data is available.")


with right:

    st.markdown("#### Highest-Revenue Products")

    if not top_revenue.empty:

        revenue_data = top_revenue.sort_values(
            "TotalRevenue",
            ascending=True,
        )

        fig_revenue = px.bar(
            revenue_data,
            x="TotalRevenue",
            y="Description",
            orientation="h",
            title="Top Products by Revenue",
            labels={
                "TotalRevenue": "Revenue",
                "Description": "Product",
            },
            template="plotly_dark",
            text="TotalRevenue",
        )

        fig_revenue.update_traces(
            texttemplate="%{text:,.0f}",
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "Product: %{y}<br>"
                "Revenue: %{x:,.2f}"
                "<extra></extra>"
            ),
        )

        fig_revenue.update_layout(
            paper_bgcolor="#0b1120",
            plot_bgcolor="#111a2b",
            font=dict(color="#e2e8f0"),
            margin=dict(l=10, r=35, t=65, b=20),
            yaxis_title="",
            xaxis_title="Revenue",
        )

        fig_revenue.update_xaxes(
            gridcolor="#293750",
            zerolinecolor="#293750",
            tickformat=",.2s",
        )

        fig_revenue.update_yaxes(
            automargin=True,
            showgrid=False,
        )

        st.plotly_chart(
            fig_revenue,
            use_container_width=True,
        )

    else:
        st.warning("No product revenue data is available.")


st.divider()


# --------------------------------------------------
# 10. POPULAR PRODUCT RECOMMENDATIONS
# --------------------------------------------------

st.subheader("⭐ Popular Product Recommendations")

st.write(
    "Choose a product to explore other popular products "
    "in the retail dataset."
)

product_names = (
    top_products["Description"]
    .dropna()
    .astype(str)
    .tolist()
)

if product_names:

    selected_product = st.selectbox(
        "Select a product",
        product_names,
    )

    recommendations = (
        top_products[
            top_products["Description"].astype(str) != selected_product
        ]
        .sort_values("UnitsSold", ascending=False)
        .head(5)
    )

    st.markdown("#### Recommended popular products")

    if not recommendations.empty:

        recommendation_table = recommendations[
            ["Description", "UnitsSold", "Revenue"]
        ].rename(
            columns={
                "Description": "Product",
                "UnitsSold": "Units Sold",
                "Revenue": "Revenue",
            }
        )

        st.dataframe(
            recommendation_table,
            use_container_width=True,
            hide_index=True,
        )

    st.info(
        "These suggestions are based on overall product popularity. "
        "They are not personalized recommendations based on individual "
        "customer behaviour or purchase similarity."
    )

else:
    st.warning("No products are available for recommendations.")


st.divider()




st.divider()



# --------------------------------------------------
# 11. SALES FORECAST (LINEAR REGRESSION)
# --------------------------------------------------

st.markdown("<div id='sales-forecast'></div><div class='section-kicker'>Analytics section</div>", unsafe_allow_html=True)
st.subheader("🔮 Sales Forecast")
st.write(
    "A simple linear-regression baseline estimates the next three months "
    "from the historical monthly revenue trend."
)

forecast_data = monthly_sales[["Month", "TotalRevenue"]].copy()
forecast_data["MonthDate"] = pd.to_datetime(
    forecast_data["Month"], format="%Y-%m", errors="coerce"
)
forecast_data["TotalRevenue"] = pd.to_numeric(
    forecast_data["TotalRevenue"], errors="coerce"
)
forecast_data = (
    forecast_data.dropna(subset=["MonthDate", "TotalRevenue"])
    .sort_values("MonthDate")
    .reset_index(drop=True)
)

if len(forecast_data) < 3:
    st.info("At least three months of valid sales data are needed for a forecast.")
else:
    # Fit a straight-line trend against sequential month numbers.
    x_values = np.arange(len(forecast_data), dtype=float)
    y_values = forecast_data["TotalRevenue"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x_values, y_values, 1)

    future_x = np.arange(len(forecast_data), len(forecast_data) + 3, dtype=float)
    future_revenue = slope * future_x + intercept
    # Revenue cannot be negative in this display.
    future_revenue = np.maximum(future_revenue, 0)

    last_month = forecast_data["MonthDate"].max()
    future_dates = pd.date_range(
        last_month + pd.offsets.MonthBegin(1), periods=3, freq="MS"
    )

    historical_plot = forecast_data[["MonthDate", "TotalRevenue"]].copy()
    historical_plot["Series"] = "Historical revenue"

    forecast_plot = pd.DataFrame({
        "MonthDate": future_dates,
        "TotalRevenue": future_revenue,
        "Series": "Estimated revenue",
    })

    combined_plot = pd.concat([historical_plot, forecast_plot], ignore_index=True)

    fig_forecast = go.Figure()
    fig_forecast.add_trace(go.Scatter(
        x=historical_plot["MonthDate"],
        y=historical_plot["TotalRevenue"],
        mode="lines+markers",
        name="Historical revenue",
        line=dict(width=3),
        hovertemplate="Month: %{x|%Y-%m}<br>Revenue: %{y:,.2f}<extra></extra>",
    ))
    fig_forecast.add_trace(go.Scatter(
        x=forecast_plot["MonthDate"],
        y=forecast_plot["TotalRevenue"],
        mode="lines+markers",
        name="Estimated revenue",
        line=dict(width=3, dash="dash"),
        hovertemplate="Month: %{x|%Y-%m}<br>Estimated revenue: %{y:,.2f}<extra></extra>",
    ))
    fig_forecast.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111a2b",
        font=dict(color="#e2e8f0"),
        xaxis_title="Month",
        yaxis_title="Revenue",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig_forecast.update_xaxes(showgrid=False)
    fig_forecast.update_yaxes(gridcolor="#293750", tickformat=",.2s")
    st.plotly_chart(fig_forecast, use_container_width=True)

    forecast_cols = st.columns(3)
    for idx, (_, row) in enumerate(forecast_plot.iterrows()):
        with forecast_cols[idx]:
            st.metric(
                label=f"Estimated revenue — {row['MonthDate']:%Y-%m}",
                value=f"{row['TotalRevenue']:,.2f}",
            )

    st.warning(
        "This is an educational baseline, not a reliable business forecast. "
        "It uses only a straight-line trend from the available monthly data and "
        "does not model seasonality, holidays, promotions, or other business factors."
    )

st.divider()


# --------------------------------------------------
# 11. AUTOMATED BUSINESS INSIGHTS
# --------------------------------------------------

st.markdown("<div id='business-insights'></div><div class='section-kicker'>Analytics section</div>", unsafe_allow_html=True)
st.subheader("💡 Business Insights")
st.write(
    "Quick observations generated from the processed sales data to help "
    "understand sales performance."
)

insight_cols = st.columns(3)

with insight_cols[0]:
    if not monthly_sales.empty:
        best_month_row = monthly_sales.loc[monthly_sales["TotalRevenue"].idxmax()]
        st.metric(
            "📅 Highest-Revenue Month",
            str(best_month_row["Month"]),
            help="Month with the highest recorded revenue.",
        )
        st.caption(f"Revenue: {float(best_month_row['TotalRevenue']):,.2f}")
    else:
        st.metric("📅 Highest-Revenue Month", "N/A")

with insight_cols[1]:
    if not top_products.empty:
        best_quantity_row = top_products.loc[top_products["UnitsSold"].idxmax()]
        st.metric(
            "📦 Most-Sold Product",
            str(best_quantity_row["Description"])[:28],
            help="Product with the highest total quantity sold.",
        )
        st.caption(f"Units sold: {float(best_quantity_row['UnitsSold']):,.0f}")
    else:
        st.metric("📦 Most-Sold Product", "N/A")

with insight_cols[2]:
    if not top_revenue.empty:
        best_revenue_row = top_revenue.loc[top_revenue["TotalRevenue"].idxmax()]
        st.metric(
            "💰 Highest-Revenue Product",
            str(best_revenue_row["Description"])[:28],
            help="Product contributing the highest total revenue.",
        )
        st.caption(f"Revenue: {float(best_revenue_row['TotalRevenue']):,.2f}")
    else:
        st.metric("💰 Highest-Revenue Product", "N/A")

if not monthly_sales.empty:
    best_month_row = monthly_sales.loc[monthly_sales["TotalRevenue"].idxmax()]
    lowest_month_row = monthly_sales.loc[monthly_sales["TotalRevenue"].idxmin()]
    average_monthly_revenue = monthly_sales["TotalRevenue"].mean()

    st.markdown("#### 📌 Key Findings")
    st.markdown(
        f"""
        - **Strongest sales month:** {best_month_row['Month']} with revenue of
          **{float(best_month_row['TotalRevenue']):,.2f}**.
        - **Lowest sales month:** {lowest_month_row['Month']} with revenue of
          **{float(lowest_month_row['TotalRevenue']):,.2f}**.
        - **Average monthly revenue:** **{average_monthly_revenue:,.2f}** across
          the months available in the processed dataset.
        """
    )

st.caption(
    "These insights describe the available historical dataset; they do not "
    "predict future sales."
)

st.divider()


# --------------------------------------------------
# 11. CUSTOMER-BASED RECOMMENDATIONS
# --------------------------------------------------

st.markdown("<div id='customer-recommendations'></div><div class='section-kicker'>Analytics section</div>", unsafe_allow_html=True)
st.subheader("🤖 Personalized Customer Recommendations")
st.write("Choose a customer to view their purchase history and product suggestions.")

if customer_history.empty:
    st.warning("Customer history is unavailable. Check data/processed/customer_history.csv.")
else:
    history_customer_col = next(
        (c for c in customer_history.columns if c.lower().replace("_", "") == "customerid"),
        None,
    )
    if history_customer_col is None:
        st.warning(f"CustomerID column not found in customer_history.csv. Columns: {', '.join(customer_history.columns)}")
    else:
        customer_ids = sorted(customer_history[history_customer_col].dropna().astype(str).unique().tolist())
        if not customer_ids:
            st.info("No customers were found.")
        else:
            selected_customer = st.selectbox("Select Customer ID", customer_ids)
            history_rows = customer_history[
                customer_history[history_customer_col].astype(str) == selected_customer
            ].copy()

            left, right = st.columns(2)
            with left:
                st.markdown("#### 🧾 Customer Purchase History")
                st.dataframe(history_rows, use_container_width=True, hide_index=True)

            with right:
                st.markdown("#### ⭐ Top 5 Personalized Recommendations")
                if customer_recommendations.empty:
                    st.info("Customer recommendations CSV is not available.")
                else:
                    rec_customer_col = next(
                        (c for c in customer_recommendations.columns if c.lower().replace("_", "") == "customerid"),
                        None,
                    )
                    if rec_customer_col is None:
                        st.warning("CustomerID column not found in customer_recommendations.csv.")
                    else:
                        rec_rows = customer_recommendations[
                            customer_recommendations[rec_customer_col].astype(str) == selected_customer
                        ].copy()
                        score_col = next(
                            (c for c in ["RecommendationScore", "CombinedAssociationScore", "AssociationScore", "InvoicesTogether"]
                             if c in rec_rows.columns),
                            None,
                        )
                        if score_col:
                            rec_rows[score_col] = pd.to_numeric(rec_rows[score_col], errors="coerce")
                            rec_rows = rec_rows.sort_values(score_col, ascending=False, na_position="last")
                        if rec_rows.empty:
                            st.info("No recommendations found for this customer.")
                        else:
                            st.dataframe(rec_rows.head(5), use_container_width=True, hide_index=True)

            st.caption("Recommendations are based on historical purchase associations and are suggestions only.")

st.divider()


# --------------------------------------------------
# 12. SOCIAL NETWORK LINK-ANALYSIS RECOMMENDATIONS
# --------------------------------------------------
st.markdown("<div id='social-recommendations'></div><div class='section-kicker'>Social Network Analysis · Link prediction</div>", unsafe_allow_html=True)
st.subheader("🔗 Social Link-Based Product Recommendations")
st.write(
    "This section adapts the link-prediction methods from the Social Network Link Analysis notebook "
    "to products. Products bought in the same invoice are treated as connected nodes. For a selected "
    "customer, the system recommends products linked to items they already purchased. No network graph is displayed."
)
st.caption("Methods: Adamic–Adar, Jaccard coefficient, and Preferential Attachment. These score candidate product links; they do not prove that a customer will buy an item.")

@st.cache_data(show_spinner=False)
def build_product_link_data(raw_path: str, history_path: str):
    """Return invoice-level purchase data, with a processed-history fallback."""
    data = pd.DataFrame()
    source_note = ""
    raw = Path(raw_path)
    hist = Path(history_path)
    if raw.exists():
        try:
            data = pd.read_excel(raw, usecols=lambda c: str(c).strip() in {"InvoiceNo", "StockCode", "Description", "Quantity", "CustomerID", "UnitPrice", "Country"})
            source_note = "Source: data/Online Retail.xlsx"
        except Exception:
            data = pd.DataFrame()
    if data.empty and hist.exists():
        try:
            candidate = pd.read_csv(hist)
            normalized = {str(c).strip().lower().replace("_", "").replace(" ", ""): c for c in candidate.columns}
            if all(k in normalized for k in ("customerid", "description")):
                data = candidate.rename(columns={normalized["customerid"]: "CustomerID", normalized["description"]: "Description"})
                if "InvoiceNo" not in data.columns:
                    inv_col = next((c for c in data.columns if str(c).strip().lower().replace("_", "") in ("invoiceno", "invoice")), None)
                    if inv_col:
                        data = data.rename(columns={inv_col: "InvoiceNo"})
                source_note = "Source: processed customer history (fallback)"
        except Exception:
            data = pd.DataFrame()
    needed = {"CustomerID", "Description"}
    if not data.empty and needed.issubset(data.columns):
        data = data.dropna(subset=["CustomerID", "Description"]).copy()
        data["CustomerID"] = data["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True)
        data["Description"] = data["Description"].astype(str).str.strip()
        data = data[(data["Description"] != "") & (data["Description"].str.lower() != "nan")]
        if "Quantity" in data.columns:
            data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce").fillna(0)
            data = data[data["Quantity"] > 0]
        if "InvoiceNo" in data.columns:
            data = data.dropna(subset=["InvoiceNo"])
            data["InvoiceNo"] = data["InvoiceNo"].astype(str)
    return data, source_note

link_data, link_source_note = build_product_link_data(str(RAW_RETAIL_FILE), str(CUSTOMER_HISTORY_FILE))
if link_data.empty:
    st.warning("Could not build product links. Keep data/Online Retail.xlsx in the project data folder, or ensure customer_history.csv contains CustomerID and Description (and preferably InvoiceNo).")
elif "InvoiceNo" not in link_data.columns:
    st.warning("Product link prediction needs invoice-level purchase data. The available customer history does not include InvoiceNo, so this section cannot calculate co-purchase links reliably.")
else:
    st.caption(link_source_note)
    # Build an undirected product graph from items that occur in the same invoice.
    # Neighbor sets are sufficient for the notebook's Adamic-Adar, Jaccard and PA scores.
    invoice_products = link_data.groupby("InvoiceNo")["Description"].apply(lambda x: sorted(set(x.astype(str))))
    neighbors = {}
    product_degree = {}
    pair_invoice_count = {}
    for products_in_invoice in invoice_products:
        for product in products_in_invoice:
            neighbors.setdefault(product, set())
            product_degree[product] = product_degree.get(product, 0) + 1
        for i in range(len(products_in_invoice)):
            for j in range(i + 1, len(products_in_invoice)):
                a, b = products_in_invoice[i], products_in_invoice[j]
                neighbors[a].add(b)
                neighbors[b].add(a)
                pair_invoice_count[(a, b)] = pair_invoice_count.get((a, b), 0) + 1
    customers_for_links = sorted(link_data["CustomerID"].dropna().astype(str).unique().tolist())
    if not customers_for_links:
        st.info("No customer IDs are available for recommendations.")
    else:
        pick_col, n_col = st.columns([3, 1])
        with pick_col:
            link_customer = st.selectbox("Choose a customer for link-based suggestions", customers_for_links, key="social_link_customer")
        with n_col:
            recommendation_count = st.selectbox("Number of suggestions", [5, 10, 15, 20], index=0, key="social_link_count")
        customer_rows = link_data[link_data["CustomerID"].astype(str) == str(link_customer)]
        customer_products = set(customer_rows["Description"].astype(str))
        st.metric("Products already purchased", f"{len(customer_products):,}")
        st.write("**Customer's purchased products**")
        st.dataframe(pd.DataFrame({"Purchased product": sorted(customer_products)}), use_container_width=True, hide_index=True, height=180)

        # Score products connected to the customer's known products.
        # Adamic-Adar = sum(1/log(degree(common neighbour))); Jaccard = intersection/union;
        # Preferential Attachment = degree(candidate) * degree(purchased product).
        candidates = set()
        for product in customer_products:
            candidates.update(neighbors.get(product, set()))
        candidates -= customer_products
        scored = []
        for candidate in candidates:
            aa_total, jc_total, pa_total = 0.0, 0.0, 0.0
            contributing_products = 0
            candidate_neighbors = neighbors.get(candidate, set())
            for purchased in customer_products:
                purchased_neighbors = neighbors.get(purchased, set())
                common = candidate_neighbors & purchased_neighbors
                union = candidate_neighbors | purchased_neighbors
                aa = sum(1.0 / np.log(len(neighbors.get(common_product, set()))) for common_product in common if len(neighbors.get(common_product, set())) > 1)
                jc = len(common) / len(union) if union else 0.0
                pa = len(candidate_neighbors) * len(purchased_neighbors)
                aa_total += aa
                jc_total += jc
                pa_total += pa
                if common:
                    contributing_products += 1
            if customer_products:
                aa_total /= len(customer_products)
                jc_total /= len(customer_products)
                pa_total /= len(customer_products)
            scored.append({
                "Recommended product": candidate,
                "Adamic–Adar": aa_total,
                "Jaccard": jc_total,
                "Preferential Attachment": pa_total,
                "Linked purchased items": contributing_products,
                "Co-purchase invoices": sum(pair_invoice_count.get(tuple(sorted((candidate, purchased))), 0) for purchased in customer_products),
                "Product popularity": product_degree.get(candidate, 0),
            })
        scores_df = pd.DataFrame(scored)
        if scores_df.empty:
            st.info("There are no linked, unpurchased products for this customer in the available invoice data.")
        else:
            # Normalize the three notebook link-prediction scores before combining them.
            score_columns = ["Adamic–Adar", "Jaccard", "Preferential Attachment"]
            for col in score_columns:
                maximum = scores_df[col].max()
                scores_df[col + " (normalized)"] = scores_df[col] / maximum if maximum and np.isfinite(maximum) else 0.0
            scores_df["Combined Link Score"] = (
                0.50 * scores_df["Adamic–Adar (normalized)"]
                + 0.35 * scores_df["Jaccard (normalized)"]
                + 0.15 * scores_df["Preferential Attachment (normalized)"]
            )
            scores_df = scores_df.sort_values(["Combined Link Score", "Co-purchase invoices", "Product popularity"], ascending=False)
            display_columns = ["Recommended product", "Combined Link Score", "Adamic–Adar", "Jaccard", "Preferential Attachment", "Linked purchased items", "Co-purchase invoices"]
            st.markdown("#### 🎯 Recommended products")
            st.dataframe(scores_df[display_columns].head(recommendation_count).round(4), use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download recommendations as CSV",
                data=scores_df[display_columns].head(recommendation_count).to_csv(index=False).encode("utf-8-sig"),
                file_name=f"social_link_recommendations_customer_{link_customer}.csv",
                mime="text/csv",
            )
            with st.expander("How are these suggestions calculated?"):
                st.markdown("""
                - **Adamic–Adar:** gives more weight to shared product neighbours that are less common.
                - **Jaccard coefficient:** compares the overlap between product-neighbour sets.
                - **Preferential Attachment:** scores pairs using the product degrees (how often each product is linked to others).
                - **Combined Link Score:** normalized Adamic–Adar (50%), Jaccard (35%), and Preferential Attachment (15%). The weights are a project design choice, not values specified by the notebook.

                The product graph is derived from products appearing together in an invoice. Products already purchased by the selected customer are excluded from the suggestions.
                """)

st.divider()

# --------------------------------------------------
# 12. FREQUENTLY BOUGHT TOGETHER
# --------------------------------------------------

st.markdown("<div id='frequently-bought'></div><div class='section-kicker'>Analytics section</div>", unsafe_allow_html=True)
st.subheader("🛒 Frequently Bought Together")
if frequently_bought.empty:
    st.info("Frequently bought together data is unavailable.")
else:
    if "AssociationScore" in frequently_bought.columns:
        frequently_bought["AssociationScore"] = pd.to_numeric(frequently_bought["AssociationScore"], errors="coerce")
        frequently_bought = frequently_bought.sort_values("AssociationScore", ascending=False, na_position="last")
    st.dataframe(frequently_bought.head(20), use_container_width=True, hide_index=True)

st.divider()

# --------------------------------------------------
# 13. DETAILED DATA TABLES
# --------------------------------------------------
st.markdown("<div id='detailed-records'></div><div class='section-kicker'>Explore the underlying data</div>", unsafe_allow_html=True)

with st.expander("📋 View Detailed Sales Data"):

    st.markdown("#### Best-Selling Products")

    st.dataframe(
        top_products,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Highest-Revenue Products")

    st.dataframe(
        top_revenue,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Monthly Sales Records")

    st.dataframe(
        monthly_sales,
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------------------------
# 14. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div class="dashboard-footer">
        <strong>Smart E-Commerce Sales Analytics</strong><br>
        Big Data Analytics Academic Project<br>
        Data source: UCI Online Retail Dataset<br>
        Revenue figures are calculated from processed sales records.
    </div>
    """,
    unsafe_allow_html=True,
)

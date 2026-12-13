
import os
from pathlib import Path

import requests
import pandas as pd
import streamlit as st
import plotly.express as px

from dotenv import load_dotenv


# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv()

API_URL = os.getenv("API_URL", "https://customer-segmetation-ux1b.vercel.app").rstrip("/")

BASE_DIR = Path(__file__).resolve().parent
EDA_DIR = (
    BASE_DIR.parent
    / "backend"
    / "data"
    / "processed"
    / "eda"
)

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)


# ==================================================
# 2. CUSTOM STYLING
# ==================================================


st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #1e293b;
    color: #ffffff;
}

/* Content spacing */
.block-container {
    padding-top: 1.5rem;
}

/* KPI cards */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1e3a8a, #2563eb);
    padding: 20px;
    border-radius: 12px;
    border: none;
    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.12);
}

/* KPI labels */
[data-testid="stMetricLabel"] p {
    color: #ffffff !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* KPI values */
[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 27px !important;
    font-weight: 700 !important;
}

/* KPI delta text */
[data-testid="stMetricDelta"] {
    color: #ffffff !important;
}

/* Headings */
h1, h2, h3 {
    color: #0f172a;
}

/* General text */
.stMarkdown, .stCaption {
    color: #334155;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. DATA LOADING
# ==================================================

EDA_FILES = {
    "monthly": "monthly_sales.csv",
    "yearly": "yearly_sales.csv",
    "customers": "customer_analysis.csv",
    "products": "product_analysis.csv",
    "countries": "country_analysis.csv"
}


@st.cache_data
def load_eda_data():

    datasets = {}

    for key, filename in EDA_FILES.items():

        file_path = EDA_DIR / filename

        if file_path.exists():
            datasets[key] = pd.read_csv(file_path)
        else:
            datasets[key] = pd.DataFrame()

    return datasets



@st.cache_data
def load_customer_country():

    data_path = (
        BASE_DIR.parent
        / "backend"
        / "data"
        / "processed"
        / "customer_transactions_cleaned.csv"
    )

    if not data_path.exists():
        return pd.DataFrame()

    transactions = pd.read_csv(
        data_path,
        usecols=["CustomerID", "Country"]
    )

    transactions = transactions.dropna(
        subset=["CustomerID", "Country"]
    )

    transactions["CustomerID"] = pd.to_numeric(
        transactions["CustomerID"],
        errors="coerce"
    ).astype("Int64")

    transactions = transactions.dropna(
        subset=["CustomerID"]
    )

    # Count transactions by customer and country
    country_counts = (
        transactions.groupby(["CustomerID", "Country"])
        .size()
        .reset_index(name="Transaction_Count")
    )

    # Assign each customer their most frequent country
    country_counts = country_counts.sort_values(
        ["CustomerID", "Transaction_Count", "Country"],
        ascending=[True, False, True]
    )

    customer_country = country_counts.drop_duplicates(
        subset=["CustomerID"]
    )

    return customer_country[["CustomerID", "Country"]]



# ==================================================
# 4. HELPER FUNCTIONS
# ==================================================

def find_column(df, possible_names):

    if df.empty:
        return None

    normalized = {
        str(col).strip().lower().replace(" ", "_"): col
        for col in df.columns
    }

    for name in possible_names:

        key = name.lower().replace(" ", "_")

        if key in normalized:
            return normalized[key]

    return None


def find_numeric_columns(df):

    if df.empty:
        return []

    return df.select_dtypes(include="number").columns.tolist()


def display_missing_files(eda_data):

    missing = [
        EDA_FILES[key]
        for key, value in eda_data.items()
        if value.empty
    ]

    if missing:
        st.warning(
            "Some EDA files could not be loaded: "
            + ", ".join(missing)
        )


# ==================================================
# 5. API CONNECTION
# ==================================================

@st.cache_data(ttl=60)
def get_segmentation(dataset, k):

    response = requests.get(
        f"{API_URL}/segment",
        params={
            "dataset": dataset,
            "k": k
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()


# ==================================================
# 6. LOAD EDA DATA
# ==================================================

eda_data = load_eda_data()

monthly_df = eda_data["monthly"]
yearly_df = eda_data["yearly"]
customer_df = eda_data["customers"]
product_df = eda_data["products"]
country_df = eda_data["countries"]


# ==================================================
# 7. PAGE HEADER
# ==================================================

st.title("📊 Customer Segmentation Dashboard")

st.markdown(
    """
    An interactive customer analytics application for
    understanding purchasing behaviour, exploring business
    performance and identifying meaningful customer segments.
    """
)

st.markdown("---")


# ==================================================
# 8. NAVIGATION TABS
# ==================================================

overview_tab, eda_tab, segmentation_tab = st.tabs([
    "🏠 Overview",
    "📈 Exploratory Data Analysis",
    "🎯 Customer Segmentation"
])


# ==================================================
# TAB 1: OVERVIEW
# ==================================================

with overview_tab:

    st.header("Business Overview")

    st.write(
        "A summary of the retail dataset and its customer "
        "purchasing activities."
    )

    total_customers = (
        customer_df["CustomerID"].nunique()
        if "CustomerID" in customer_df.columns
        else len(customer_df)
    )

    revenue_col = find_column(
        monthly_df,
        ["Revenue", "Total_Revenue", "Sales", "Total_Sales"]
    )

    total_revenue = (
        monthly_df[revenue_col].sum()
        if revenue_col
        else None
    )

    invoice_col = find_column(
        customer_df,
        ["Frequency", "Total_Invoices", "Invoice_Count"]
    )

    total_invoices = (
        customer_df[invoice_col].sum()
        if invoice_col
        else None
    )

    product_col = find_column(
        product_df,
        ["StockCode", "Product", "Description"]
    )

    total_products = (
        product_df[product_col].nunique()
        if product_col
        else len(product_df)
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    c2.metric(
        "Total Revenue",
        f"£{total_revenue:,.2f}" if total_revenue is not None else "N/A"
    )

    c3.metric(
        "Total Invoices",
        f"{total_invoices:,.0f}" if total_invoices is not None else "N/A"
    )

    c4.metric(
        "Unique Products",
        f"{total_products:,}"
    )

    st.markdown("---")

    st.subheader("Sales Performance")

    if not monthly_df.empty:

        month_col = find_column(
            monthly_df,
            ["InvoiceMonth", "Month", "YearMonth", "Date"]
        )

        if month_col is None:
            month_col = monthly_df.columns[0]

        if revenue_col:

            fig = px.line(
                monthly_df,
                x=month_col,
                y=revenue_col,
                markers=True,
                title="Monthly Revenue Trend"
            )

            fig.update_layout(
                template="plotly_white",
                height=400,
                xaxis_title="Month",
                yaxis_title="Revenue (£)"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("Revenue column was not identified in monthly sales data.")

    else:
        st.warning("Monthly sales data is unavailable.")

    if not yearly_df.empty:

        year_col = find_column(
            yearly_df,
            ["Year"]
        )

        year_revenue = find_column(
            yearly_df,
            ["Revenue", "Total_Revenue", "Sales", "Total_Sales"]
        )

        if year_col and year_revenue:

            fig = px.bar(
                yearly_df,
                x=year_col,
                y=year_revenue,
                text_auto=".2s",
                title="Yearly Revenue Comparison"
            )

            fig.update_layout(
                template="plotly_white",
                height=400,
                xaxis_title="Year",
                yaxis_title="Revenue (£)"
            )

            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Dataset Information")

    info_col1, info_col2 = st.columns(2)

    with info_col1:
        st.write("**Customer Analysis**")
        st.dataframe(
            customer_df.head(10),
            use_container_width=True,
            hide_index=True
        )

    with info_col2:
        st.write("**Product Analysis**")
        st.dataframe(
            product_df.head(10),
            use_container_width=True,
            hide_index=True
        )


# ==================================================
# TAB 2: EXPLORATORY DATA ANALYSIS
# ==================================================

with eda_tab:

    st.header("Exploratory Data Analysis")

    st.write(
        "Explore sales trends, customer behaviour, "
        "product performance and geographical distribution."
    )

    display_missing_files(eda_data)

    # ----------------------------------------------
    # 2.1 MONTHLY SALES
    # ----------------------------------------------

    st.subheader("1. Monthly Sales Analysis")

    if not monthly_df.empty:

        month_col = find_column(
            monthly_df,
            ["InvoiceMonth", "Month", "YearMonth", "Date"]
        )

        revenue_col = find_column(
            monthly_df,
            ["Revenue", "Total_Revenue", "Sales", "Total_Sales"]
        )

        quantity_col = find_column(
            monthly_df,
            ["Quantity", "Total_Quantity"]
        )

        if month_col and revenue_col:

            fig = px.line(
                monthly_df,
                x=month_col,
                y=revenue_col,
                markers=True,
                title="Monthly Revenue Trend"
            )

            fig.update_layout(
                template="plotly_white",
                height=450,
                xaxis_title="Month",
                yaxis_title="Revenue (£)"
            )

            st.plotly_chart(fig, use_container_width=True)

        if month_col and quantity_col:

            fig = px.bar(
                monthly_df,
                x=month_col,
                y=quantity_col,
                title="Monthly Quantity Sold"
            )

            fig.update_layout(
                template="plotly_white",
                height=400
            )

            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View Monthly Sales Data"):
            st.dataframe(
                monthly_df,
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info("Monthly sales data is unavailable.")

    st.markdown("---")

    # ----------------------------------------------
    # 2.2 YEARLY SALES
    # ----------------------------------------------

    st.subheader("2. Yearly Sales Analysis")

    if not yearly_df.empty:

        year_col = find_column(yearly_df, ["Year"])

        year_revenue = find_column(
            yearly_df,
            ["Revenue", "Total_Revenue", "Sales", "Total_Sales"]
        )

        year_quantity = find_column(
            yearly_df,
            ["Quantity", "Total_Quantity"]
        )

        if year_col and year_revenue:
            yearly_plot = yearly_df.copy()
            yearly_plot["Year_Label"] = yearly_plot[year_col].astype(str)

            fig = px.bar(
                yearly_plot,
                x="Year_Label",
                y=year_revenue,
                color="Year_Label",
                text_auto=".2s",
                title="Revenue by Year"
            )

            fig.update_layout(
                template="plotly_white",
                height=400,
                showlegend=False,
                yaxis_title="Revenue (£)"
            )

            st.plotly_chart(fig, use_container_width=True)

        if year_col and year_quantity:

            fig = px.bar(
                yearly_df,
                x=year_col,
                y=year_quantity,
                text_auto=".2s",
                title="Quantity Sold by Year"
            )

            fig.update_layout(
                template="plotly_white",
                height=400
            )

            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View Yearly Sales Data"):
            st.dataframe(
                yearly_df,
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info("Yearly sales data is unavailable.")

    st.markdown("---")

    # ----------------------------------------------
    # 2.3 CUSTOMER ANALYSIS
    # ----------------------------------------------

    st.subheader("3. Customer Purchasing Behaviour")

    if not customer_df.empty:

        frequency_col = find_column(
            customer_df,
            ["Frequency", "Total_Invoices", "Invoice_Count"]
        )

        monetary_col = find_column(
            customer_df,
            ["Monetary", "Total_Spent", "Revenue", "Total_Revenue"]
        )

        recency_col = find_column(
            customer_df,
            ["Recency"]
        )

        col1, col2 = st.columns(2)

        with col1:

            if frequency_col:

                fig = px.histogram(
                    customer_df,
                    x=frequency_col,
                    nbins=40,
                    title="Customer Purchase Frequency"
                )

                fig.update_layout(
                    template="plotly_white",
                    height=400
                )

                st.plotly_chart(fig, use_container_width=True)

        with col2:

            if monetary_col:

                fig = px.histogram(
                    customer_df,
                    x=monetary_col,
                    nbins=40,
                    title="Customer Spending Distribution"
                )

                fig.update_layout(
                    template="plotly_white",
                    height=400
                )

                st.plotly_chart(fig, use_container_width=True)

        if recency_col and monetary_col:

            fig = px.scatter(
                customer_df,
                x=recency_col,
                y=monetary_col,
                hover_data=["CustomerID"] if "CustomerID" in customer_df.columns else None,
                title="Customer Recency vs Monetary Value",
                opacity=0.6
            )

            fig.update_layout(
                template="plotly_white",
                height=450
            )

            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View Customer Analysis Data"):
            st.dataframe(
                customer_df,
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info("Customer analysis data is unavailable.")

    st.markdown("---")

    # ----------------------------------------------
    # 2.4 PRODUCT ANALYSIS
    # ----------------------------------------------

    st.subheader("4. Product Performance")

    if not product_df.empty:

        product_name = find_column(
            product_df,
            ["Description", "Product", "StockCode"]
        )

        product_revenue = find_column(
            product_df,
            ["Revenue", "Total_Revenue", "Sales"]
        )

        product_quantity = find_column(
            product_df,
            ["Quantity", "Total_Quantity"]
        )

        col1, col2 = st.columns(2)

        with col1:

            if product_name and product_revenue:

                top_products = product_df.nlargest(
                    10,
                    product_revenue
                )

                fig = px.bar(
                    top_products.sort_values(product_revenue),
                    x=product_revenue,
                    y=product_name,
                    orientation="h",
                    title="Top 10 Products by Revenue"
                )

                fig.update_layout(
                    template="plotly_white",
                    height=500,
                    xaxis_title="Revenue (£)",
                    yaxis_title="Product"
                )

                st.plotly_chart(fig, use_container_width=True)

        with col2:

            if product_name and product_quantity:

                top_products = product_df.nlargest(
                    10,
                    product_quantity
                )

                fig = px.bar(
                    top_products.sort_values(product_quantity),
                    x=product_quantity,
                    y=product_name,
                    orientation="h",
                    title="Top 10 Products by Quantity Sold"
                )

                fig.update_layout(
                    template="plotly_white",
                    height=500
                )

                st.plotly_chart(fig, use_container_width=True)

        with st.expander("View Product Analysis Data"):
            st.dataframe(
                product_df,
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info("Product analysis data is unavailable.")

    st.markdown("---")

    # ----------------------------------------------
    # 2.5 COUNTRY ANALYSIS
    # ----------------------------------------------

    st.subheader("5. Geographical Sales Analysis")

    if not country_df.empty:

        country_col = find_column(
            country_df,
            ["Country"]
        )

        country_revenue = find_column(
            country_df,
            ["Revenue", "Total_Revenue", "Sales"]
        )

        country_customers = find_column(
            country_df,
            ["Customers", "Customer_Count", "Unique_Customers"]
        )

        col1, col2 = st.columns(2)

        with col1:

            if country_col and country_revenue:

                top_countries = country_df.nlargest(
                    10,
                    country_revenue
                )

                fig = px.bar(
                    top_countries.sort_values(country_revenue),
                    x=country_revenue,
                    y=country_col,
                    orientation="h",
                    title="Top 10 Countries by Revenue"
                )

                fig.update_layout(
                    template="plotly_white",
                    height=500,
                    xaxis_title="Revenue (£)"
                )

                st.plotly_chart(fig, use_container_width=True)

        with col2:

            if country_col and country_customers:

                top_countries = country_df.nlargest(
                    10,
                    country_customers
                )

                fig = px.bar(
                    top_countries.sort_values(country_customers),
                    x=country_customers,
                    y=country_col,
                    orientation="h",
                    title="Top 10 Countries by Customer Count"
                )

                fig.update_layout(
                    template="plotly_white",
                    height=500
                )

                st.plotly_chart(fig, use_container_width=True)

        with st.expander("View Country Analysis Data"):
            st.dataframe(
                country_df,
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info("Country analysis data is unavailable.")


# ==================================================
# TAB 3: CUSTOMER SEGMENTATION
# ==================================================

with segmentation_tab:

    st.header("Interactive Customer Segmentation")

    st.write(
        "Experiment with different feature datasets and "
        "numbers of clusters using K-Means."
    )

    # ----------------------------------------------
    # SEGMENTATION CONTROLS
    # ----------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        dataset = st.selectbox(
            "Select Feature Dataset",
            ["RFM", "Reduced"],
            key="dataset_selection"
        )

    with col2:

        k = st.slider(
            "Number of Clusters (K)",
            min_value=2,
            max_value=10,
            value=4,
            step=1
        )

    if dataset == "RFM":

        st.caption(
            "RFM: Recency, Frequency and Monetary Value."
        )

    else:

        st.caption(
            "Reduced: Seven selected customer behaviour features."
        )

    st.markdown("---")

    # ----------------------------------------------
    # FETCH API DATA
    # ----------------------------------------------

    try:

        with st.spinner("Generating customer segments..."):

            data = get_segmentation(dataset, k)

        customers = pd.DataFrame(data["customers"])

        #Attach  geographical information to each customer
        customer_country = load_customer_country()

        if not customer_country.empty:
            customers["CustomerID"] = pd.to_numeric(
                customers["CustomerID"],
                errors =  "coerce"
            ).astype("Int64")

            customers = customers.merge(
                customer_country,
                on="CustomerID",
                how="left"
            )
        else:
            customers["Country"]=None
        

        distribution = pd.DataFrame(
            data["cluster_distribution"]
        )

        profiles = data["cluster_profile"]

        metrics = data["metrics"]

    except requests.exceptions.ConnectionError:

        st.error(
            "Unable to connect to the backend. "
            "Make sure your FastAPI server is running."
        )

        st.stop()

    except requests.exceptions.RequestException as error:

        st.error(f"API request failed: {error}")
        st.stop()

    except Exception as error:

        st.error(f"An unexpected error occurred: {error}")
        st.stop()

    # ----------------------------------------------
    # SEGMENTATION METRICS
    # ----------------------------------------------

    st.subheader("Segmentation Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        f"{len(customers):,}"
    )

    c2.metric(
        "Number of Clusters",
        k
    )

    c3.metric(
        "Silhouette Score",
        f"{metrics['silhouette_score']:.4f}"
    )

    c4.metric(
        "Davies-Bouldin Index",
        f"{metrics['davies_bouldin_score']:.4f}"
    )

    st.metric(
        "Calinski-Harabasz Index",
        f"{metrics['calinski_harabasz_score']:,.2f}"
    )

    st.markdown("---")

    # ----------------------------------------------
    # PCA VISUALISATION
    # ----------------------------------------------

    st.subheader("Customer Segments: 2D Visualisation")

    fig = px.scatter(
        customers,
        x="PC1",
        y="PC2",
        color=customers["Cluster"].astype(str),
        hover_data=["CustomerID", "Cluster"],
        title=f"{dataset} Customer Segments (K={k})",
        labels={
            "PC1": "Principal Component 1",
            "PC2": "Principal Component 2",
            "color": "Customer Cluster"
        },
        opacity=0.7
    )

    fig.update_traces(
        marker=dict(size=7)
    )

    fig.update_layout(
        height=600,
        template="plotly_white",
        legend_title="Customer Clusters"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "PCA is used only to display customer clusters in "
        "two dimensions. Clustering itself uses the original "
        "scaled features."
    )

    st.markdown("---")

    # ----------------------------------------------
    # CLUSTER DISTRIBUTION
    # ----------------------------------------------

    st.subheader("Customer Distribution Across Clusters")

    col1, col2 = st.columns(2)

    with col1:

        fig_distribution = px.bar(
            distribution,
            x="cluster",
            y="customers",
            color="cluster",
            text="customers",
            title="Number of Customers per Cluster"
        )

        fig_distribution.update_layout(
            template="plotly_white",
            showlegend=False
        )

        st.plotly_chart(
            fig_distribution,
            use_container_width=True
        )

    with col2:

        fig_pie = px.pie(
            distribution,
            names="cluster",
            values="customers",
            hole=0.45,
            title="Customer Segment Proportions"
        )

        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )

    st.markdown("---")


    # ----------------------------------------------
    # GEOGRAPHICAL DISTRIBUTION OF CUSTOMER CLUSTERS
    # ----------------------------------------------

    st.markdown("---")

    st.subheader("Geographical Distribution of Customer Segments")

    if "Country" in customers.columns and customers["Country"].notna().any():

        geo_col1, geo_col2 = st.columns([1, 3])

        with geo_col1:

            selected_geo_cluster = st.selectbox(
                "Select Customer Cluster",
                sorted(customers["Cluster"].unique()),
                key="geo_cluster"
            )

            st.caption(
                "The map shows the geographical distribution "
                "of customers belonging to the selected cluster."
            )

        # Filter customers by selected cluster
        selected_customers = customers[
            (customers["Cluster"] == selected_geo_cluster)
            & (customers["Country"].notna())
        ]

        # Count unique customers per country
        country_summary = (
            selected_customers.groupby("Country")
            .agg(
                Customer_Count=("CustomerID", "nunique")
            )
            .reset_index()
        )

        # Standardise some country names for Plotly maps
        country_summary["Map_Country"] = country_summary["Country"].replace({
            "EIRE": "Ireland",
            "USA": "United States",
            "RSA": "South Africa"
        })

        with geo_col2:

            if not country_summary.empty:

                fig_map = px.choropleth(
                    country_summary,
                    locations="Map_Country",
                    locationmode="country names",
                    color="Customer_Count",
                    hover_name="Country",
                    hover_data={
                        "Customer_Count": True,
                        "Map_Country": False
                    },
                    color_continuous_scale="Blues",
                    title=f"Geographical Distribution - Cluster {selected_geo_cluster}"
                )

                fig_map.update_geos(
                    projection_type="natural earth",
                    showcoastlines=True,
                    showcountries=True,
                    showland=True
                )

                fig_map.update_layout(
                    template="plotly_white",
                    height=550,
                    margin=dict(l=0, r=0, t=50, b=0)
                )

                st.plotly_chart(
                    fig_map,
                    use_container_width=True
                )

        # ------------------------------------------
        # COUNTRY VS CLUSTER COMPARISON
        # ------------------------------------------

        st.markdown("---")

        st.subheader("Customer Distribution by Country and Cluster")

        country_cluster = (
            customers.dropna(subset=["Country"])
            .groupby(["Country", "Cluster"])
            .agg(
                Customers=("CustomerID", "nunique")
            )
            .reset_index()
        )

        top_countries = (
            country_cluster.groupby("Country")["Customers"]
            .sum()
            .nlargest(12)
            .index
        )

        comparison_data = country_cluster[
            country_cluster["Country"].isin(top_countries)
        ]

        fig_country_cluster = px.bar(
            comparison_data,
            x="Country",
            y="Customers",
            color="Cluster",
            barmode="stack",
            title="Customer Segments Across Top 12 Countries"
        )

        fig_country_cluster.update_layout(
            template="plotly_white",
            height=500,
            xaxis_title="Country",
            yaxis_title="Number of Customers"
        )

        st.plotly_chart(
            fig_country_cluster,
            use_container_width=True
        )

        # ------------------------------------------
        # COUNTRY-CLUSTER SUMMARY TABLE
        # ------------------------------------------

        st.subheader("Geographical Cluster Summary")

        country_pivot = country_cluster.pivot(
            index="Country",
            columns="Cluster",
            values="Customers"
        ).fillna(0)

        st.dataframe(
            country_pivot.style.format("{:,.0f}"),
            use_container_width=True
        )

    else:

        st.warning(
            "Customer geographical information is unavailable. "
            "Check that customer_transactions_cleaned.csv exists."
        )




    # ----------------------------------------------
    # CLUSTER PROFILES
    # ----------------------------------------------

    st.subheader("Customer Segment Profiles")

    profile_rows = []

    for cluster, features in profiles.items():

        for feature, statistics in features.items():

            profile_rows.append({
                "Cluster": int(cluster),
                "Feature": feature,
                "Mean": statistics["mean"],
                "Median": statistics["median"],
                "Count": statistics["count"]
            })

    profile_df = pd.DataFrame(profile_rows)

    if not profile_df.empty:

        profile_pivot = profile_df.pivot(
            index="Feature",
            columns="Cluster",
            values="Mean"
        )

        st.write("Mean feature values by cluster")

        st.dataframe(
            profile_pivot.style.format("{:,.2f}"),
            use_container_width=True
        )

        selected_feature = st.selectbox(
            "Select feature to compare across clusters",
            profile_df["Feature"].unique()
        )

        selected_profile = profile_df[
            profile_df["Feature"] == selected_feature
        ]

        fig_profile = px.bar(
            selected_profile,
            x="Cluster",
            y="Mean",
            color="Cluster",
            title=f"{selected_feature}: Mean Value Across Clusters"
        )

        fig_profile.update_layout(
            template="plotly_white",
            showlegend=False
        )

        st.plotly_chart(
            fig_profile,
            use_container_width=True
        )

    st.markdown("---")

    # ----------------------------------------------
    # CLUSTER SUMMARY
    # ----------------------------------------------

    st.subheader("Cluster Summary")

    st.dataframe(
        distribution.rename(columns={
            "cluster": "Cluster",
            "customers": "Customers",
            "percentage": "Percentage (%)"
        }).style.format({
            "Percentage (%)": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # ----------------------------------------------
    # CUSTOMER EXPLORER
    # ----------------------------------------------

    st.subheader("Explore Individual Customers")

    search_id = st.text_input(
        "Enter Customer ID",
        placeholder="Enter a CustomerID"
    )

    if search_id:

        customer_match = customers[
            customers["CustomerID"].astype(str) == search_id.strip()
        ]

        if not customer_match.empty:

            st.success("Customer found.")

            st.dataframe(
                customer_match,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning("No matching customer was found.")

    st.markdown("---")

    # ----------------------------------------------
    # DOWNLOAD RESULTS
    # ----------------------------------------------

    st.subheader("Download Segmentation Results")

    csv_data = customers.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Customer Segments (CSV)",
        data=csv_data,
        file_name=f"{dataset.lower()}_customer_segments_k{k}.csv",
        mime="text/csv"
    )

    st.success(
        f"Successfully generated {k} customer segments "
        f"using the {dataset} dataset."
    )


    # ==================================================
    # FOOTER
    # ==================================================

    st.markdown("---")

    st.caption(
        "Customer Segmentation Project | Online Retail II Dataset | "
        "K-Means Clustering"
    )

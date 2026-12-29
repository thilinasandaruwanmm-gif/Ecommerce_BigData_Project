from pathlib import Path

import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    sum as spark_sum,
    count,
    countDistinct,
    first,
    round as spark_round,
    date_format,
    to_timestamp,
    row_number,
    desc,
    concat_ws,
    collect_set,
)

from pyspark.sql.window import Window


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "Online Retail.xlsx"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"


spark = (
    SparkSession.builder
    .appName("SmartEcommerceAnalytics")

    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.executor.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.default.parallelism", "2")
    .getOrCreate()
)


spark.sparkContext.setLogLevel("ERROR")


# --------------------------------------------------
# 3. MAIN ANALYSIS
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("SMART E-COMMERCE SALES ANALYTICS")
    print("WITH PRODUCT RECOMMENDATION ENGINE")
    print("=" * 60)

    # --------------------------------------------------
    # CHECK DATASET
    # --------------------------------------------------

    if not DATA_FILE.exists():
        print(f"\nDataset not found: {DATA_FILE}")
        print("Please check the Excel file inside the data folder.")
        return

    print("\nLoading Online Retail dataset...")

    pandas_df = pd.read_excel(
        DATA_FILE,
        engine="openpyxl",
    )

    df = spark.createDataFrame(pandas_df)

    print(f"Original records: {df.count():,}")
    print(f"Original columns: {len(df.columns)}")

    # --------------------------------------------------
    # 4. CLEAN DATA
    # --------------------------------------------------

    print("\nCleaning dataset...")

    df = df.dropna(
        subset=[
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "UnitPrice",
        ]
    )

    # Remove cancelled invoices and invalid sales.
    df = df.filter(
        (col("Quantity") > 0)
        & (col("UnitPrice") > 0)
        & (~col("InvoiceNo").cast("string").startswith("C"))
    )

    df = df.dropDuplicates()

    # Calculate revenue for each sales record.
    df = df.withColumn(
        "Revenue",
        col("Quantity") * col("UnitPrice"),
    )

    print(f"Clean records: {df.count():,}")

    # Create a string version of the product code.
    df = df.withColumn(
        "StockCode",
        col("StockCode").cast("string"),
    )

    # --------------------------------------------------
    # 5. OVERALL SALES SUMMARY
    # --------------------------------------------------

    print("\n--- SALES SUMMARY ---")

    summary = df.agg(
        spark_round(
            spark_sum("Revenue"), 2
        ).alias("TotalRevenue"),

        spark_sum(
            "Quantity"
        ).alias("TotalItemsSold"),

        count(
            "*"
        ).alias("TotalTransactions"),
    )

    summary.show(truncate=False)

    # --------------------------------------------------
    # 6. TOP 10 PRODUCTS BY QUANTITY
    # --------------------------------------------------

    print("\n--- TOP 10 BEST-SELLING PRODUCTS ---")

    top_products = (
        df.groupBy("StockCode", "Description")
        .agg(
            spark_sum("Quantity").alias("UnitsSold"),

            spark_round(
                spark_sum("Revenue"), 2
            ).alias("Revenue"),
        )
        .orderBy(col("UnitsSold").desc())
        .limit(10)
    )

    top_products.show(truncate=False)

    # --------------------------------------------------
    # 7. TOP 10 PRODUCTS BY REVENUE
    # --------------------------------------------------

    print("\n--- TOP 10 PRODUCTS BY REVENUE ---")

    top_revenue = (
        df.groupBy("StockCode", "Description")
        .agg(
            spark_round(
                spark_sum("Revenue"), 2
            ).alias("TotalRevenue")
        )
        .orderBy(col("TotalRevenue").desc())
        .limit(10)
    )

    top_revenue.show(truncate=False)

    # --------------------------------------------------
    # 8. MONTHLY SALES ANALYSIS
    # --------------------------------------------------

    print("\n--- MONTHLY SALES ANALYSIS ---")

    df = df.withColumn(
        "InvoiceTimestamp",
        to_timestamp(col("InvoiceDate")),
    )

    monthly_sales = (
        df.withColumn(
            "Month",
            date_format(
                col("InvoiceTimestamp"),
                "yyyy-MM",
            ),
        )
        .groupBy("Month")
        .agg(
            spark_round(
                spark_sum("Revenue"), 2
            ).alias("TotalRevenue"),

            spark_sum(
                "Quantity"
            ).alias("ItemsSold"),
        )
        .orderBy("Month")
    )

    monthly_sales.show(100, truncate=False)

    # --------------------------------------------------
    # 9. CUSTOMER PURCHASE HISTORY
    # --------------------------------------------------

    print("\n--- CUSTOMER PURCHASE ANALYSIS ---")

    # CustomerID is needed for customer-based recommendations.
    # Records without a CustomerID are still included in
    # the overall sales analysis above.

    customer_df = df.filter(
        col("CustomerID").isNotNull()
    )

    customer_df = customer_df.withColumn(
        "CustomerID",
        col("CustomerID").cast("long"),
    )

    # One row per customer and product.
    customer_history = (
        customer_df
        .groupBy(
            "CustomerID",
            "StockCode",
            "Description",
        )
        .agg(
            spark_sum(
                "Quantity"
            ).alias("UnitsPurchased"),

            spark_round(
                spark_sum("Revenue"), 2
            ).alias("TotalSpent"),

            countDistinct(
                "InvoiceNo"
            ).alias("PurchaseCount"),
        )
    )

    # Customer-level summary.
    customer_summary = (
        customer_df
        .groupBy("CustomerID")
        .agg(
            countDistinct(
                "InvoiceNo"
            ).alias("TotalOrders"),

            spark_sum(
                "Quantity"
            ).alias("TotalItemsPurchased"),

            spark_round(
                spark_sum("Revenue"), 2
            ).alias("TotalCustomerSpend"),
        )
        .orderBy("CustomerID")
    )

    print(f"Customers found: {customer_summary.count():,}")

    # --------------------------------------------------
    # 10. PREPARE PRODUCT INFORMATION
    # --------------------------------------------------

    products = (
        df.groupBy("StockCode")
        .agg(
            first(
                "Description",
                ignorenulls=True,
            ).alias("Description")
        )
    )

    # --------------------------------------------------
    # 11. FREQUENTLY BOUGHT TOGETHER
    # --------------------------------------------------

    print("\n--- FREQUENTLY BOUGHT TOGETHER ---")

    # Get unique products purchased in each invoice.
    # Multiple lines for the same product are treated as
    # one product occurrence within that invoice.

    invoice_products = (
        df.select(
            col("InvoiceNo").cast("string").alias("InvoiceNo"),
            col("StockCode"),
        )
        .dropDuplicates(
            ["InvoiceNo", "StockCode"]
        )
    )

    # Match products from the same invoice.
    # StockCode < RecommendedStockCode prevents duplicate
    # pairs and pairing a product with itself.

    a = invoice_products.alias("a")
    b = invoice_products.alias("b")

    product_pairs = (
        a.join(
            b,
            (
                (col("a.InvoiceNo") == col("b.InvoiceNo"))
                & (
                    col("a.StockCode")
                    < col("b.StockCode")
                )
            ),
            "inner",
        )
        .select(
            col("a.StockCode").alias("StockCode"),
            col("b.StockCode").alias(
                "RecommendedStockCode"
            ),
            col("a.InvoiceNo").alias("InvoiceNo"),
        )
    )

    # Count the number of distinct invoices containing each pair.
    pair_counts = (
        product_pairs
        .groupBy(
            "StockCode",
            "RecommendedStockCode",
        )
        .agg(
            countDistinct(
                "InvoiceNo"
            ).alias("InvoicesTogether")
        )
    )

    # Count invoices containing each individual product.
    product_invoice_counts = (
        invoice_products
        .groupBy("StockCode")
        .agg(
            countDistinct(
                "InvoiceNo"
            ).alias("ProductInvoiceCount")
        )
    )

    # Add a simple association score:
    # P(B | A) = invoices containing both A and B
    #            / invoices containing A
    #
    # This is a basic association measure, not a causal claim.

    pair_counts = (
        pair_counts
        .join(
            product_invoice_counts,
            on="StockCode",
            how="inner",
        )
        .withColumn(
            "AssociationScore",
            spark_round(
                col("InvoicesTogether")
                / col("ProductInvoiceCount"),
                4,
            ),
        )
    )

    source_products = products.select(
        col("StockCode"),
        col("Description").alias("Product"),
    )

    recommended_products = products.select(
        col("StockCode").alias("RecommendedStockCode"),
        col("Description").alias("RecommendedProduct"),
    )

    frequently_bought_together = (
        pair_counts
        .join(
            source_products,
            on="StockCode",
            how="left",
        )
        .join(
            recommended_products,
            on="RecommendedStockCode",
            how="left",
        )
        .select(
            "StockCode",
            "Product",
            "RecommendedStockCode",
            "RecommendedProduct",
            "InvoicesTogether",
            "ProductInvoiceCount",
            "AssociationScore",
        )
        .filter(
            col("InvoicesTogether") >= 2
        )
        .orderBy(
            desc("InvoicesTogether"),
            desc("AssociationScore"),
        )
    )

    print("Top product combinations:")

    frequently_bought_together.show(
        20,
        truncate=False,
    )


    # --------------------------------------------------
    # 12. CUSTOMER-BASED RECOMMENDATIONS
    # --------------------------------------------------

    print("\n--- CUSTOMER PRODUCT RECOMMENDATIONS ---")

    # Find unique products purchased by each customer.
    customer_products = (
        customer_df
        .select("CustomerID", "StockCode")
        .dropDuplicates(["CustomerID", "StockCode"])
    )

    # Find products associated with products each customer bought.
    customer_candidate_pairs = (
        customer_products.alias("customer")
        .join(
            pair_counts.alias("pairs"),
            col("customer.StockCode") == col("pairs.StockCode"),
            "inner",
        )
        .select(
            col("customer.CustomerID").alias("CustomerID"),
            col("customer.StockCode").alias("BasedOnStockCode"),
            col("pairs.RecommendedStockCode").alias(
                "RecommendedStockCode"
            ),
            col("pairs.InvoicesTogether").alias(
                "InvoicesTogether"
            ),
            col("pairs.AssociationScore").alias(
                "AssociationScore"
            ),
        )
    )

    # Remove products that the customer has already purchased.
    already_purchased = customer_products.select(
        col("CustomerID").alias("ExistingCustomerID"),
        col("StockCode").alias("AlreadyPurchasedCode"),
    )

    customer_candidate_pairs = (
        customer_candidate_pairs.alias("candidates")
        .join(
            already_purchased.alias("existing"),
            (
                col("candidates.CustomerID")
                == col("existing.ExistingCustomerID")
            )
            & (
                col("candidates.RecommendedStockCode")
                == col("existing.AlreadyPurchasedCode")
            ),
            "left_anti",
        )
        .select(
            col("candidates.CustomerID").alias("CustomerID"),
            col("candidates.BasedOnStockCode").alias(
                "BasedOnStockCode"
            ),
            col("candidates.RecommendedStockCode").alias(
                "RecommendedStockCode"
            ),
            col("candidates.InvoicesTogether").alias(
                "InvoicesTogether"
            ),
            col("candidates.AssociationScore").alias(
                "AssociationScore"
            ),
        )
    )

    # Aggregate recommendations supported by multiple products
    # in the customer's purchase history.
    customer_recommendations = (
        customer_candidate_pairs
        .groupBy("CustomerID", "RecommendedStockCode")
        .agg(
            spark_sum("InvoicesTogether").alias(
                "RecommendationScore"
            ),
            spark_round(
                spark_sum("AssociationScore"), 4
            ).alias("CombinedAssociationScore"),
            collect_set("BasedOnStockCode").alias(
                "BasedOnStockCodes"
            ),
        )
    )

    # Attach product descriptions.

    # Attach human-readable product descriptions.
    customer_recommendations = (
        customer_recommendations
        .join(
            recommended_products,
            on="RecommendedStockCode",
            how="left",
        )
        .withColumn(
            "BasedOnProducts",
            concat_ws(
                ", ",
                col("BasedOnStockCodes"),
            ),
        )
        .select(
            "CustomerID",
            "RecommendedStockCode",
            "RecommendedProduct",
            "RecommendationScore",
            "CombinedAssociationScore",
            "BasedOnProducts",
        )
    )

    # Keep the top five recommendations per customer.
    recommendation_window = (
        Window
        .partitionBy("CustomerID")
        .orderBy(
            desc("RecommendationScore"),
            desc("CombinedAssociationScore"),
        )
    )

    customer_recommendations = (
        customer_recommendations
        .withColumn(
            "RecommendationRank",
            row_number().over(recommendation_window),
        )
        .filter(
            col("RecommendationRank") <= 5
        )
        .orderBy(
            "CustomerID",
            "RecommendationRank",
        )
    )

    print("Sample customer recommendations:")

    customer_recommendations.show(
        20,
        truncate=False,
    )

    # --------------------------------------------------
    # 13. SAVE OUTPUT FILES
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nSaving processed data...")

    summary.toPandas().to_csv(
        OUTPUT_DIR / "sales_summary.csv",
        index=False,
    )

    top_products.toPandas().to_csv(
        OUTPUT_DIR / "top_products.csv",
        index=False,
    )

    top_revenue.toPandas().to_csv(
        OUTPUT_DIR / "top_revenue.csv",
        index=False,
    )

    monthly_sales.toPandas().to_csv(
        OUTPUT_DIR / "monthly_sales.csv",
        index=False,
    )

    customer_summary.toPandas().to_csv(
        OUTPUT_DIR / "customer_summary.csv",
        index=False,
    )

    customer_history.toPandas().to_csv(
        OUTPUT_DIR / "customer_history.csv",
        index=False,
    )

    frequently_bought_together.toPandas().to_csv(
        OUTPUT_DIR / "frequently_bought_together.csv",
        index=False,
    )

    customer_recommendations.toPandas().to_csv(
        OUTPUT_DIR / "customer_recommendations.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nGenerated files:")
    print("1. sales_summary.csv")
    print("2. top_products.csv")
    print("3. top_revenue.csv")
    print("4. monthly_sales.csv")
    print("5. customer_summary.csv")
    print("6. customer_history.csv")
    print("7. frequently_bought_together.csv")
    print("8. customer_recommendations.csv")


# --------------------------------------------------
# 14. RUN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    try:
        main()
    finally:
        spark.stop()

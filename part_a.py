
import pandas as pd

# Load the original project datasets
subscriber_data = pd.read_csv("data/raw/subscribers.csv")
recharge_data = pd.read_csv("data/raw/recharges.csv")
plan_data = pd.read_csv("data/raw/plans.csv")

# Examine each dataset before cleaning
for dataset_name, dataset in [
    ("Subscribers", subscriber_data),
    ("Recharges", recharge_data),
    ("Plans", plan_data)
]:
    print(f"\n--- {dataset_name} Dataset ---")

    print(f"Number of rows and columns: {dataset.shape}")

    print("\nAvailable columns:")
    print(list(dataset.columns))

    print("\nColumn data types:")
    print(dataset.dtypes)

    print("\nMissing values in each column:")
    print(dataset.isna().sum())

    print("\nSample records:")
    print(dataset.head())

# Check duplicate subscriber records
print("\nDuplicate subscriber records:",
      subscriber_data.duplicated().sum())

# Check different city spellings
print("\nCity values:")
print(sorted(subscriber_data["city"].dropna().unique()))

# Check auto-renew values
print("\nAuto-renew values:")
print(subscriber_data["auto_renew"].value_counts(dropna=False))

# Check payment modes
print("\nPayment mode values:")
print(subscriber_data["payment_mode"].value_counts(dropna=False))

# Check age range to identify invalid ages
print("\nAge range:")
print(subscriber_data["age"].describe())

# Check churn distribution
print("\nChurn distribution:")
print(subscriber_data["churned"].value_counts())

# Create a separate copy for cleaning
clean_subscribers = subscriber_data.copy()

# Remove duplicate rows
clean_subscribers = clean_subscribers.drop_duplicates()

# Standardize city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "madras": "Chennai",
    "chennai": "Chennai",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune"
}

clean_subscribers["city"] = (
    clean_subscribers["city"]
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

# Standardize auto-renew values
renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

clean_subscribers["auto_renew"] = (
    clean_subscribers["auto_renew"]
    .str.strip()
    .str.lower()
    .map(renew_mapping)
)

# Mark invalid ages as missing
clean_subscribers.loc[
    ~clean_subscribers["age"].between(10, 100),
    "age"
] = pd.NA

# Save the cleaned subscriber dataset
clean_subscribers.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

# Display cleaning results
print("\n--- Cleaned Subscribers ---")
print("Final shape:", clean_subscribers.shape)
print("Missing ages:", clean_subscribers["age"].isna().sum())
print("Missing payment modes:",
      clean_subscribers["payment_mode"].isna().sum())
print("\nCity counts:")
print(clean_subscribers["city"].value_counts())
print("\nAuto-renew counts:")
print(clean_subscribers["auto_renew"].value_counts())

# Inspect recharge data quality

print("\n--- Recharge Data Audit ---")

print("Duplicate recharge rows:",
      recharge_data.duplicated().sum())

print("\nRecharge status values:")
print(recharge_data["status"].value_counts(dropna=False))

print("\nRecharge amount values:")
print(recharge_data["amount_inr"].value_counts().head(20))

print("\nRecharge channels:")
print(recharge_data["channel"].value_counts())

print("\nUnique recharge subscribers:",
      recharge_data["subscriber_id"].nunique())

print("\nSubscribers not found in subscriber dataset:",
      (~recharge_data["subscriber_id"].isin(
          subscriber_data["subscriber_id"]
      )).sum())

# Clean recharge data
clean_recharges = recharge_data.drop_duplicates().copy()

clean_recharges = clean_recharges[
    clean_recharges["subscriber_id"].isin(
        clean_subscribers["subscriber_id"]
    )
].copy()

clean_recharges["status"] = (
    clean_recharges["status"].str.strip().str.lower()
)

clean_recharges["amount_inr"] = pd.to_numeric(
    clean_recharges["amount_inr"], errors="coerce"
)

clean_recharges.to_csv(
    "data/clean/recharges.csv", index=False
)

print("\nCleaned recharge rows:", len(clean_recharges))
print(clean_recharges["status"].value_counts())

# Rebuild invalid recharge amounts
invalid_amounts = clean_recharges["amount_inr"].isna()

monthly_amounts = clean_subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

clean_recharges.loc[invalid_amounts, "amount_inr"] = (
    clean_recharges.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_amounts)
)

# Convert recharge dates into date format
clean_recharges["recharge_date"] = pd.to_datetime(
    clean_recharges["recharge_date"],
    errors="coerce"
)

# Save the final cleaned datasets
clean_subscribers.to_csv(
    "data/clean/subscribers.csv", index=False
)

clean_recharges.to_csv(
    "data/clean/recharges.csv", index=False
)

plan_data.to_csv(
    "data/clean/plans.csv", index=False
)

# Verify final results
print("\n--- Final Part A Results ---")
print("Invalid amounts rebuilt:", invalid_amounts.sum())
print("Recharge rows:", len(clean_recharges))
print("Subscriber rows:", len(clean_subscribers))

print("\nRecharge status:")
print(clean_recharges["status"].value_counts())

print("\nTotal successful recharge amount:")
print(
    clean_recharges.loc[
        clean_recharges["status"] == "success",
        "amount_inr"
    ].sum()
)

import sqlite3

database_path = "data/tataplay.db"

with sqlite3.connect(database_path) as connection:
    clean_subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
    clean_recharges.to_sql("recharges", connection, if_exists="replace", index=False)
    plan_data.to_sql("plans", connection, if_exists="replace", index=False)

    q1 = """
    SELECT p.plan_name,
           SUM(r.amount_inr) AS total_revenue,
           ROUND(AVG(r.amount_inr), 2) AS average_recharge,
           COUNT(DISTINCT r.subscriber_id) AS subscriber_count
    FROM recharges r
    INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
    INNER JOIN plans p ON s.plan_id = p.plan_id
    WHERE r.status = 'success'
    GROUP BY p.plan_name
    ORDER BY total_revenue DESC;
    """

    q2 = """
    SELECT s.subscriber_id, s.tenure_months
    FROM subscribers s
    LEFT JOIN recharges r
      ON s.subscriber_id = r.subscriber_id
      AND r.status = 'success'
    WHERE r.recharge_id IS NULL;
    """

    q3 = """
    WITH totals AS (
        SELECT subscriber_id, SUM(amount_inr) AS total
        FROM recharges
        WHERE status = 'success'
        GROUP BY subscriber_id
    )
    SELECT s.city, t.subscriber_id, t.total,
           RANK() OVER (
               PARTITION BY s.city ORDER BY t.total DESC
           ) AS rank_position,
           DENSE_RANK() OVER (
               PARTITION BY s.city ORDER BY t.total DESC
           ) AS dense_rank_position,
           ROW_NUMBER() OVER (
               PARTITION BY s.city
               ORDER BY t.total DESC, t.subscriber_id
           ) AS row_position
    FROM totals t
    INNER JOIN subscribers s
      ON t.subscriber_id = s.subscriber_id
    ORDER BY s.city, rank_position, t.subscriber_id;
    """

    q4 = """
    SELECT recharge_id, recharge_date, amount_inr,
           SUM(amount_inr) OVER (
               ORDER BY recharge_date, recharge_id
           ) AS running_total
    FROM recharges
    WHERE subscriber_id = 'TP00010'
      AND status = 'success'
    ORDER BY recharge_date, recharge_id;
    """

    with open("sql/queries.sql", "w", encoding="utf-8") as f:
        f.write("-- Q1: Revenue by plan\n" + q1 + "\n")
        f.write("-- Q2: Never successfully recharged\n" + q2 + "\n")
        f.write("-- Q3: Ranking within each city\n" + q3 + "\n")
        f.write("-- Q4: Running total\n" + q4 + "\n")

    result_q1 = pd.read_sql_query(q1, connection)
    result_q2 = pd.read_sql_query(q2, connection)
    result_q3 = pd.read_sql_query(q3, connection)
    result_q4 = pd.read_sql_query(q4, connection)

print("\n--- Q1: Revenue by Plan ---")
print(result_q1.to_string(index=False))

print("\n--- Q2: Never Successfully Recharged ---")
print("Total:", len(result_q2))
print("Zero tenure:", (result_q2["tenure_months"] == 0).sum())

print("\n--- Q3: Rank 1 Count by City ---")
print(
    result_q3[result_q3["rank_position"] == 1]
    .groupby("city")["subscriber_id"].count()
)

print("\nKolkata first four rows:")
print(
    result_q3[result_q3["city"] == "Kolkata"]
    .head(4).to_string(index=False)
)

print("\n--- Q4: Running Total ---")
print(result_q4.to_string(index=False))

print("\nDatabase and SQL queries created successfully.")


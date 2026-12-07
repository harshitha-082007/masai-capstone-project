
import pandas as pd

CUTOFF = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(
    subscribers_path="data/clean/subscribers.csv",
    recharges_path="data/clean/recharges.csv"
):
    """Build subscriber features using recharge history up to the cutoff date."""

    df = pd.read_csv(subscribers_path)
    recharges = pd.read_csv(recharges_path)

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

    recharges["status"] = (
        recharges["status"].astype(str).str.strip().str.lower()
    )

    past = recharges[recharges["recharge_date"] <= CUTOFF].copy()

    start_date = (
        CUTOFF - pd.DateOffset(months=6) + pd.Timedelta(days=1)
    )

    recent = past[past["recharge_date"] >= start_date]

    counts = (
        recent[recent["status"].isin(["success", "failed"])]
        .groupby(["subscriber_id", "status"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["success", "failed"], fill_value=0)
        .rename(columns={
            "success": "n_success_6m",
            "failed": "n_failed_6m"
        })
    )

    last_success = (
        past[past["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    df = df.set_index("subscriber_id")
    df = df.join(counts, how="left")

    df[["n_success_6m", "n_failed_6m"]] = (
        df[["n_success_6m", "n_failed_6m"]].fillna(0)
    )

    df["recency_days"] = (
        CUTOFF - df.index.to_series().map(last_success)
    ).dt.days

    return df

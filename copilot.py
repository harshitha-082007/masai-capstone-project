
import os
import json
import sqlite3
import pandas as pd
import numpy as np
import joblib

from features import build_features, FEATURE_COLUMNS
from llm_client import call_llm
import mock_llm


def build_brief(subscriber_id):
    """Build a retention brief for one subscriber."""

    conn = sqlite3.connect("data/tataplay.db")

    subscriber = pd.read_sql_query(
        "SELECT * FROM subscribers WHERE subscriber_id = ?",
        conn, params=(subscriber_id,)
    )

    failed = pd.read_sql_query(
        """
        SELECT COUNT(*) AS failed_count
        FROM recharges
        WHERE subscriber_id = ?
        AND LOWER(TRIM(status)) = 'failed'
        AND recharge_date BETWEEN '2025-10-01' AND '2026-03-31'
        """,
        conn, params=(subscriber_id,)
    )

    conn.close()

    if subscriber.empty:
        raise ValueError("Subscriber not found")

    tenure = int(subscriber.iloc[0]["tenure_months"])
    failed_count = int(failed.iloc[0]["failed_count"])

    features = build_features()
    row = features.loc[[subscriber_id], FEATURE_COLUMNS].copy()
    row = row.replace({None: np.nan})

    model = joblib.load("outputs/churn_model.joblib")
    probability = float(model.predict_proba(row)[0][1])

    priority = pd.read_csv("outputs/retention_priority.csv")
    priority_row = priority[
        priority["subscriber_id"].astype(str) == str(subscriber_id)
    ]

    if not priority_row.empty:
        prob_column = next(
            c for c in priority.columns if "prob" in c.lower()
        )
        expected = float(priority_row.iloc[0][prob_column])
        assert round(probability, 4) == round(expected, 4)

    risk = (
        "High" if probability >= 0.40
        else "Medium" if probability >= 0.20
        else "Low"
    )

    segments = pd.read_csv("outputs/segments.csv")
    segment_row = segments[
        segments["subscriber_id"].astype(str) == str(subscriber_id)
    ]

    segment = (
        str(segment_row.iloc[0]["segment_name"])
        if not segment_row.empty else "Unknown"
    )

    if risk == "High" and failed_count >= 3:
        action = "Auto-renew setup call plus grace extension"
    elif risk == "High" and tenure >= 12:
        action = "Loyalty discount of 15%"
    elif risk == "High":
        action = "Free add-on pack for 2 months"
    else:
        action = "No offer"

    policy_source = "retention_offers_policy.txt"

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF. Return one JSON object only. "
                "Use these exact facts and action. Do not change them. "
                "Include subscriber_id, risk_band, recommended_action, "
                "and policy_source."
            )
        },
        {
            "role": "user",
            "content": f"""FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk}
tenure_months: {tenure}
failed_recharges_6m: {failed_count}
segment: {segment}

REQUIRED ACTION: {action}
POLICY SOURCE: {policy_source}"""
        }
    ]

    reply = call_llm(messages)

    for attempt in range(3):
        try:
            start = reply.find("{")
            end = reply.rfind("}") + 1
            brief = json.loads(reply[start:end])

            assert str(brief["subscriber_id"]) == str(subscriber_id)
            assert brief["risk_band"] == risk
            assert brief["recommended_action"] == action
            assert brief["policy_source"] == policy_source

            return {
                "subscriber_id": str(subscriber_id),
                "risk_band": risk,
                "probability": probability,
                "tenure_months": tenure,
                "failed_recharges_6m": failed_count,
                "segment": segment,
                "brief": brief,
                "status": "valid"
            }

        except Exception as error:
            if attempt == 2:
                return {
                    "subscriber_id": str(subscriber_id),
                    "status": "manual_review",
                    "error": str(error)
                }

            messages.extend([
                {"role": "assistant", "content": reply},
                {
                    "role": "user",
                    "content": "VALIDATION ERROR: " + str(error)
                }
            ])
            reply = call_llm(messages)


def main():
    """Generate briefs for the 15 priority subscribers."""

    priority = pd.read_csv("outputs/retention_priority.csv")
    mock_llm.reset()

    results = []

    for subscriber_id in priority["subscriber_id"].head(15):
        print("Processing:", subscriber_id)
        try:
            results.append(build_brief(subscriber_id))
        except Exception as error:
            print("Error:", error)

    os.makedirs("outputs", exist_ok=True)

    with open(
        "outputs/retention_briefs.jsonl", "w", encoding="utf-8"
    ) as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    valid = [r for r in results if r.get("status") == "valid"]

    print("\nRETENTION COPILOT SUMMARY")
    print("Processed:", len(results))
    print("Valid:", len(valid))
    print("Manual review:", len(results) - len(valid))
    print("Risk bands:", pd.Series(
        [r["risk_band"] for r in valid]
    ).value_counts().to_dict())
    print("Saved: outputs/retention_briefs.jsonl")


if __name__ == "__main__":
    main()

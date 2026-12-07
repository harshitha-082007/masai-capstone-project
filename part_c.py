
import os
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# --------------------------------------------------
# SETUP
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

subscribers = pd.read_csv("data/clean/subscribers.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")

print("=" * 60)
print("PART C - SEGMENTS, SPEND MODEL AND REVENUE AT RISK")
print("=" * 60)


# --------------------------------------------------
# TASK 1: K-MEANS CLUSTERING
# --------------------------------------------------

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_cluster = subscribers[cluster_features].copy()

cluster_scaler = StandardScaler()
X_scaled = cluster_scaler.fit_transform(X_cluster)

cluster_results = []

for k in range(2, 9):
    km = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )
    labels = km.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)

    cluster_results.append({
        "K": k,
        "Inertia": km.inertia_,
        "Silhouette": score
    })

cluster_table = pd.DataFrame(cluster_results)

print("\nK-MEANS RESULTS")
print(cluster_table.round(3).to_string(index=False))

cluster_table.to_csv(
    "outputs/kmeans_results.csv",
    index=False
)

# Choose K=4 using elbow, silhouette and business interpretability.
FINAL_K = 4

kmeans = KMeans(
    n_clusters=FINAL_K,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = kmeans.fit_predict(X_scaled)


# --------------------------------------------------
# TASK 2: PROFILE AND NAME SEGMENTS
# --------------------------------------------------

profile = subscribers.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profile["churn_rate"] = profile["churn_rate"] * 100

premium_id = profile.loc[
    profile["mean_monthly_recharge"].idxmax(),
    "segment_id"
]

risk_id = profile.loc[
    profile["churn_rate"].idxmax(),
    "segment_id"
]

segment_names = {}

for _, row in profile.iterrows():
    sid = int(row["segment_id"])

    if sid == premium_id and sid == risk_id:
        name = "Premium At-Risk"
    elif sid == premium_id:
        name = "Premium Viewers"
    elif sid == risk_id:
        name = "At-Risk Viewers"
    elif row["mean_tenure"] < profile["mean_tenure"].median():
        name = "New & Growing"
    else:
        name = "Steady Viewers"

    segment_names[sid] = name

subscribers["segment_name"] = (
    subscribers["segment_id"].map(segment_names)
)

profile["segment_name"] = profile["segment_id"].map(segment_names)

actions = {
    "Premium Viewers": "Offer loyalty benefits and premium packages.",
    "At-Risk Viewers": "Provide retention offers and proactive support.",
    "Premium At-Risk": "Provide personal retention offers and premium support.",
    "New & Growing": "Encourage engagement with suitable plans and add-ons.",
    "Steady Viewers": "Maintain satisfaction with regular engagement offers."
}

profile["recommended_action"] = profile["segment_name"].map(actions)

print("\nSEGMENT PROFILES")
print(profile.round(2).to_string(index=False))

profile.to_csv(
    "outputs/segment_profile.csv",
    index=False
)

segments_output = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments_output.to_csv(
    "outputs/segments.csv",
    index=False
)

# New subscriber assignment by hand
new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = cluster_scaler.transform(new_subscriber)

distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

nearest_cluster = int(np.argmin(distances))
predicted_cluster = int(kmeans.predict(new_scaled)[0])

print("\nNEW SUBSCRIBER ASSIGNMENT")
for i, distance in enumerate(distances):
    print(
        f"Segment {i} ({segment_names[i]}): "
        f"distance = {distance:.4f}"
    )

print("Nearest segment:", nearest_cluster)
print("Segment name:", segment_names[nearest_cluster])
print("kmeans.predict result:", predicted_cluster)
print("Manual and predict agree:", nearest_cluster == predicted_cluster)


# --------------------------------------------------
# TASK 3A: CORRELATION AND COLLINEARITY
# --------------------------------------------------

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[
    correlation_features
].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

correlation_matrix.to_csv(
    "outputs/correlation_matrix.csv"
)

print("\nPAIRS WITH ABSOLUTE CORRELATION ABOVE 0.9")

high_pairs = []

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        value = correlation_matrix.iloc[i, j]

        if abs(value) > 0.9:
            pair = (
                correlation_features[i],
                correlation_features[j],
                value
            )
            high_pairs.append(pair)
            print(f"{pair[0]} - {pair[1]}: {value:.3f}")


# --------------------------------------------------
# TASK 3B: LINEAR REGRESSION, RIDGE AND LASSO
# --------------------------------------------------

regression_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

active_subscribers = subscribers[
    subscribers["churned"] == 0
].copy()

X = active_subscribers[regression_features]
y = active_subscribers["next_cycle_recharge_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nREGRESSION DATA SPLIT")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Linear Regression
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

# Ridge Grid Search
alpha_values = [
    0.001, 0.01, 0.1, 0.5, 1,
    2, 3, 10, 30, 100
]

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_search = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_search.fit(X_train, y_train)
best_ridge = ridge_search.best_estimator_

# Lasso Grid Search
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_search = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_search.fit(X_train, y_train)
best_lasso = lasso_search.best_estimator_


# Evaluate all three models
models = {
    "Linear Regression": linear_pipeline,
    "Ridge": best_ridge,
    "Lasso": best_lasso
}

regression_results = []

for name, model in models.items():
    predictions = model.predict(X_test)

    result = {
        "Model": name,
        "Best Alpha": (
            ridge_search.best_params_["model__alpha"]
            if name == "Ridge"
            else (
                lasso_search.best_params_["model__alpha"]
                if name == "Lasso"
                else "Not applicable"
            )
        ),
        "CV R2": (
            ridge_search.best_score_
            if name == "Ridge"
            else (
                lasso_search.best_score_
                if name == "Lasso"
                else np.nan
            )
        ),
        "Test R2": r2_score(y_test, predictions),
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions))
    }

    regression_results.append(result)

regression_table = pd.DataFrame(regression_results)

print("\nREGRESSION MODEL RESULTS")
print(regression_table.round(4).to_string(index=False))

regression_table.to_csv(
    "outputs/regression_results.csv",
    index=False
)

print("\nBEST RIDGE ALPHA:", ridge_search.best_params_)
print("BEST RIDGE CV R2:", ridge_search.best_score_)

print("\nBEST LASSO ALPHA:", lasso_search.best_params_)
print("BEST LASSO CV R2:", lasso_search.best_score_)


# --------------------------------------------------
# TASK 3C: LASSO ZERO COEFFICIENTS
# --------------------------------------------------

lasso_coefficients = pd.Series(
    best_lasso.named_steps["model"].coef_,
    index=regression_features
)

print("\nLASSO COEFFICIENTS")
print(lasso_coefficients.round(6))

zero_features = lasso_coefficients[
    lasso_coefficients == 0
].index.tolist()

print("Features with exactly zero coefficients:", zero_features)

lasso_coefficients.to_csv(
    "outputs/lasso_coefficients.csv",
    header=["coefficient"]
)


# --------------------------------------------------
# TASK 3D: COEFFICIENT STABILITY
# --------------------------------------------------

linear_coefficients = []
ridge_coefficients = []

for k in range(5):
    sample_X = X_train.sample(
        frac=0.8,
        random_state=k
    )

    sample_y = y_train.loc[sample_X.index]

    # Linear Regression
    linear_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_model.fit(sample_X, sample_y)

    linear_coef = linear_model.named_steps["model"].coef_[
        regression_features.index("hours_watched_per_week")
    ]

    linear_coefficients.append(linear_coef)

    # Ridge with alpha 30
    ridge_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_model.fit(sample_X, sample_y)

    ridge_coef = ridge_model.named_steps["model"].coef_[
        regression_features.index("hours_watched_per_week")
    ]

    ridge_coefficients.append(ridge_coef)

linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nCOEFFICIENT STABILITY")
print("Linear Regression coefficients:", linear_coefficients)
print("Ridge coefficients:", ridge_coefficients)
print("Linear Regression population std:", linear_std)
print("Ridge population std:", ridge_std)


# --------------------------------------------------
# TASK 4: REVENUE AT RISK
# --------------------------------------------------

# Use the best Ridge model to predict recharge for all
# 480 Part B test subscribers, including churned subscribers.

priority_data = test_scores.merge(
    subscribers[
        ["subscriber_id", "segment_name", *regression_features]
    ],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

priority_data["predicted_next_recharge_inr"] = (
    best_ridge.predict(priority_data[regression_features])
)

priority_data["revenue_at_risk_inr"] = (
    priority_data["churn_probability"]
    * priority_data["predicted_next_recharge_inr"]
)

priority_data = priority_data.sort_values(
    "revenue_at_risk_inr",
    ascending=False
)

top_15 = priority_data.head(15).copy()

priority_columns = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned"
]

top_15[priority_columns].to_csv(
    "outputs/retention_priority.csv",
    index=False
)

risk_sum = top_15["revenue_at_risk_inr"].sum()
actual_churners = int(top_15["churned"].sum())

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(top_15[priority_columns].round(2).to_string(index=False))

print("\nTOTAL REVENUE AT RISK OF TOP 15:", round(risk_sum, 2))
print("Number who actually churned:", actual_churners)


# --------------------------------------------------
# SAVE REPORT AND UPDATE README
# --------------------------------------------------

report = f"""
# Part C - Segments, Spend Model and Revenue at Risk

## 1. K-means clustering

K-means was tested for K values from 2 to 8 using StandardScaler,
n_init=10 and random_state=42.

{cluster_table.round(3).to_string(index=False)}

The final choice was K=4. Inertia always decreases as K increases
because more clusters allow points to be closer to their centroids.
K=2 has the highest silhouette score here, but a single score does
not consider whether the resulting groups are useful for business
decisions. K=4 provides a useful balance between the elbow and
interpretable subscriber groups.

## 2. Segment profiles

{profile.round(2).to_string(index=False)}

Cluster numbers are only labels. They do not represent an order
or ranking. The segment with the highest recharge is Premium, and
the segment with the highest churn rate is At-Risk.

New subscriber: tenure 4 months, 15 weekly hours and INR 520
monthly recharge.

Distances to centroids: {np.round(distances, 4).tolist()}

Nearest cluster: {nearest_cluster}
Nearest segment: {segment_names[nearest_cluster]}
kmeans.predict result: {predicted_cluster}
Manual assignment agrees with predict: {nearest_cluster == predicted_cluster}

## 3. Collinearity and spend models

Correlation matrix:

{correlation_matrix.round(3).to_string()}

Pairs with absolute correlation above 0.9:

{chr(10).join([f"- {a} and {b}: {c:.3f}" for a, b, c in high_pairs])}

Regression results:

{regression_table.round(4).to_string(index=False)}

Lasso coefficients:

{lasso_coefficients.round(6).to_string()}

Features with exactly zero coefficients: {zero_features}

Lasso can set coefficients to zero when correlated features contain
overlapping information. It may keep one feature and remove another
redundant feature, so the selected feature does not necessarily mean
the removed feature is unimportant.

## 4. Coefficient stability

Linear Regression population standard deviation: {linear_std:.4f}

Ridge population standard deviation: {ridge_std:.4f}

Correlated features can make individual Linear Regression
coefficients unstable across samples. Ridge regularisation reduces
this variation, so individual coefficients should be interpreted
carefully when features are correlated.

## 5. Revenue at risk

Top 15 subscribers' revenue at risk sum: INR {risk_sum:.2f}

Actual churners among the top 15: {actual_churners}

This list is built from test-set subscribers whose outcome is already
known, so it illustrates the method and is not a forward-looking evaluation.
"""

with open("outputs/part_c_report.md", "w", encoding="utf-8") as f:
    f.write(report)

readme_sentence = (
    "\n\nPart C note: The retention priority list is built from test-set "
    "subscribers whose outcome is already known, so it illustrates "
    "the method and is not a forward-looking evaluation.\n"
)

readme_path = "README.md"

if os.path.exists(readme_path):
    with open(readme_path, "r", encoding="utf-8") as f:
        readme_text = f.read()

    if "not a forward-looking evaluation" not in readme_text:
        with open(readme_path, "a", encoding="utf-8") as f:
            f.write(readme_sentence)

print("\n" + "=" * 60)
print("PART C COMPLETED")
print("=" * 60)
print("Created:")
print("- outputs/kmeans_results.csv")
print("- outputs/segment_profile.csv")
print("- outputs/segments.csv")
print("- outputs/correlation_matrix.csv")
print("- outputs/regression_results.csv")
print("- outputs/lasso_coefficients.csv")
print("- outputs/retention_priority.csv")
print("- outputs/part_c_report.md")

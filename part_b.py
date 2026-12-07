
# ============================================================
# PART B - CHURN PREDICTION
# Tata Play Subscriber Retention & Support Copilot
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

os.makedirs("outputs", exist_ok=True)

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

print("\nPART B - CHURN PREDICTION")
print("=" * 55)

print("Subscribers:", subscribers.shape)
print("Recharges:", recharges.shape)

# Keep the original subscriber data unchanged.
df = subscribers.copy()

# Target column
y = df["churned"].astype(int)

print("\nTarget distribution:")
print(y.value_counts().sort_index())

print("Churn percentage:", round(y.mean() * 100, 2), "%")

# ------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------------------------------------

CUTOFF = pd.Timestamp("2026-03-31")
START_DATE = CUTOFF - pd.DateOffset(months=6) + pd.Timedelta(days=1)

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

recharges["status"] = (
    recharges["status"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Only use recharge records available on or before cutoff.
past_recharges = recharges[
    recharges["recharge_date"] <= CUTOFF
].copy()

# Six-month recharge window.
six_month_recharges = past_recharges[
    past_recharges["recharge_date"] >= START_DATE
].copy()

# Count successful and failed recharges.
counts = (
    six_month_recharges[
        six_month_recharges["status"].isin(["success", "failed"])
    ]
    .groupby(["subscriber_id", "status"])
    .size()
    .unstack(fill_value=0)
)

counts = counts.reindex(
    columns=["success", "failed"],
    fill_value=0
)

counts = counts.rename(columns={
    "success": "n_success_6m",
    "failed": "n_failed_6m"
})

# Last successful recharge date up to cutoff.
successful_recharges = past_recharges[
    past_recharges["status"] == "success"
]

last_success = (
    successful_recharges
    .groupby("subscriber_id")["recharge_date"]
    .max()
)

# Add engineered features to subscriber table.
df = df.set_index("subscriber_id")

df = df.join(counts, how="left")
df[["n_success_6m", "n_failed_6m"]] = (
    df[["n_success_6m", "n_failed_6m"]].fillna(0)
)

df["last_success_date"] = last_success

df["recency_days"] = (
    CUTOFF - df["last_success_date"]
).dt.days

df = df.drop(columns=["last_success_date"])

print("\nEngineered features:")
print("n_success_6m")
print("n_failed_6m")
print("recency_days")
print("Missing recency values:", df["recency_days"].isna().sum())

# ------------------------------------------------------------
# 3. SELECT FEATURES
# ------------------------------------------------------------

numeric_features = [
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

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# These columns are deliberately excluded from normal modelling.
leakage_features = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

X = df[numeric_features + categorical_features].copy()

# ------------------------------------------------------------
# 4. TRAIN / VALIDATION / TEST SPLIT
# ------------------------------------------------------------

# First separate test data: 20%.
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Split remaining 80% into train and validation.
# 25% of 80% = 20% of the complete dataset.
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval,
    y_trainval,
    test_size=0.25,
    stratify=y_trainval,
    random_state=42
)

print("\nData split sizes:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

print("\nChurners in each split:")
print("Training:", int(y_train.sum()))
print("Validation:", int(y_val.sum()))
print("Testing:", int(y_test.sum()))

# ------------------------------------------------------------
# 5. PREPROCESSING
# ------------------------------------------------------------

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Fit preprocessing only on training data.
preprocessor.fit(X_train)

X_train_processed = preprocessor.transform(X_train)
X_val_processed = preprocessor.transform(X_val)

feature_names = preprocessor.get_feature_names_out()

print("\nPreprocessing:")
print("Number of transformed features:", len(feature_names))

# Check for missing values after transformation.
if hasattr(X_train_processed, "data"):
    missing_after = np.isnan(X_train_processed.data).sum()
else:
    missing_after = np.isnan(X_train_processed).sum()

print("Missing values after transformation:", missing_after)

# ------------------------------------------------------------
# 6. LEAKAGE EXPERIMENT
# ------------------------------------------------------------

print("\nLEAKAGE EXPERIMENT")
print("-" * 55)

X_leak = X.copy()

# Add the two leakage columns only for this experiment.
X_leak["closure_request_logged"] = (
    df.loc[X.index, "closure_request_logged"].astype(object)
)

X_leak["next_cycle_recharge_inr"] = pd.to_numeric(
    df.loc[X.index, "next_cycle_recharge_inr"],
    errors="coerce"
)

leak_numeric = numeric_features + ["next_cycle_recharge_inr"]

leak_categorical = categorical_features + ["closure_request_logged"]

leak_preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), leak_numeric),

    ("cat", Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), leak_categorical)
])

leak_model = Pipeline(steps=[
    ("preprocessor", leak_preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# Use exactly the same train and validation subscriber rows.
leak_model.fit(X_leak.loc[X_train.index], y_train)

leak_predictions = leak_model.predict(X_leak.loc[X_val.index])

print(
    "Leaky validation accuracy:",
    round(accuracy_score(y_val, leak_predictions), 3)
)

print(
    "Leaky validation F1:",
    round(f1_score(y_val, leak_predictions), 3)
)

# Clean model for comparison.
clean_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

clean_model.fit(X_train, y_train)
clean_predictions = clean_model.predict(X_val)

print(
    "Clean validation accuracy:",
    round(accuracy_score(y_val, clean_predictions), 3)
)

print(
    "Clean validation F1:",
    round(f1_score(y_val, clean_predictions), 3)
)

# ------------------------------------------------------------
# 7. BASELINE AND SIMPLE MODELS
# ------------------------------------------------------------

print("\nBASELINE AND SIMPLE MODELS")
print("-" * 55)

# Majority class baseline: predict that everyone stays.
majority_predictions = np.zeros(len(y_val), dtype=int)

print(
    "Majority baseline accuracy:",
    round(accuracy_score(y_val, majority_predictions), 3)
)

print(
    "Majority baseline F1:",
    round(f1_score(y_val, majority_predictions), 3)
)

# Logistic Regression pipeline.
lr_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

lr_pipeline.fit(X_train, y_train)
lr_predictions = lr_pipeline.predict(X_val)

print("\nLogistic Regression:")
print("Accuracy:", round(accuracy_score(y_val, lr_predictions), 3))
print("Precision:", round(precision_score(y_val, lr_predictions), 3))
print("Recall:", round(recall_score(y_val, lr_predictions), 3))
print("F1:", round(f1_score(y_val, lr_predictions), 3))

# Unrestricted decision tree.
tree_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])

tree_pipeline.fit(X_train, y_train)

print(
    "\nUnrestricted Decision Tree training accuracy:",
    round(accuracy_score(y_train, tree_pipeline.predict(X_train)), 3)
)

print(
    "Unrestricted Decision Tree validation F1:",
    round(f1_score(y_val, tree_pipeline.predict(X_val)), 3)
)

# Unrestricted random forest.
rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

rf_pipeline.fit(X_train, y_train)

print(
    "\nUnrestricted Random Forest training accuracy:",
    round(accuracy_score(y_train, rf_pipeline.predict(X_train)), 3)
)

print(
    "Unrestricted Random Forest validation F1:",
    round(f1_score(y_val, rf_pipeline.predict(X_val)), 3)
)

# ------------------------------------------------------------
# 8. DECISION TREE DEPTH EXPERIMENT
# ------------------------------------------------------------

depth_results = []

for depth in range(1, 11):
    depth_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    depth_model.fit(X_train, y_train)

    train_predictions = depth_model.predict(X_train)
    validation_predictions = depth_model.predict(X_val)

    depth_results.append({
        "max_depth": depth,
        "train_accuracy": accuracy_score(y_train, train_predictions),
        "validation_f1": f1_score(y_val, validation_predictions)
    })

depth_df = pd.DataFrame(depth_results)

print("\nDecision Tree Depth Results:")
print(depth_df.round(3).to_string(index=False))

depth_df.to_csv(
    "outputs/tree_depth_results.csv",
    index=False
)

# ------------------------------------------------------------
# 9. HYPERPARAMETER TUNING WITH 5-FOLD CROSS VALIDATION
# ------------------------------------------------------------

print("\nHYPERPARAMETER TUNING")
print("-" * 55)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Logistic Regression grid.
lr_grid_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

lr_parameters = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

lr_search = GridSearchCV(
    lr_grid_pipeline,
    lr_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

lr_search.fit(X_train, y_train)

print("\nBest Logistic Regression parameters:")
print(lr_search.best_params_)
print("Best mean CV F1:", round(lr_search.best_score_, 3))

lr_best_index = lr_search.best_index_

print(
    "CV F1 standard deviation:",
    round(lr_search.cv_results_["std_test_score"][lr_best_index], 3)
)

# Random Forest grid.
rf_grid_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

rf_parameters = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    rf_grid_pipeline,
    rf_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

rf_search.fit(X_train, y_train)

print("\nBest Random Forest parameters:")
print(rf_search.best_params_)
print("Best mean CV F1:", round(rf_search.best_score_, 3))

rf_best_index = rf_search.best_index_

print(
    "CV F1 standard deviation:",
    round(rf_search.cv_results_["std_test_score"][rf_best_index], 3)
)

# ------------------------------------------------------------
# 10. THRESHOLD SELECTION USING BUSINESS COST
# ------------------------------------------------------------

print("\nTHRESHOLD SELECTION")
print("-" * 55)

FALSE_NEGATIVE_COST = 1200
FALSE_POSITIVE_COST = 300

def calculate_cost(actual, predicted):
    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    return cost, tn, fp, fn, tp


def find_best_threshold(model, validation_X, validation_y):
    probabilities = model.predict_proba(validation_X)[:, 1]

    results = []

    for threshold in np.arange(0.10, 0.91, 0.05):
        predictions = (
            probabilities >= threshold
        ).astype(int)

        cost, tn, fp, fn, tp = calculate_cost(
            validation_y,
            predictions
        )

        results.append({
            "threshold": round(float(threshold), 2),
            "cost": cost,
            "precision": precision_score(
                validation_y,
                predictions,
                zero_division=0
            ),
            "recall": recall_score(
                validation_y,
                predictions,
                zero_division=0
            ),
            "f1": f1_score(
                validation_y,
                predictions,
                zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    best_row = results_df.loc[
        results_df["cost"].idxmin()
    ]

    return float(best_row["threshold"]), results_df


best_lr = lr_search.best_estimator_
best_rf = rf_search.best_estimator_

lr_threshold, lr_cost_results = find_best_threshold(
    best_lr,
    X_val,
    y_val
)

rf_threshold, rf_cost_results = find_best_threshold(
    best_rf,
    X_val,
    y_val
)

print("\nLogistic Regression best threshold:", lr_threshold)
print(
    "Logistic Regression validation cost:",
    int(lr_cost_results["cost"].min())
)

print("\nRandom Forest best threshold:", rf_threshold)
print(
    "Random Forest validation cost:",
    int(rf_cost_results["cost"].min())
)

lr_cost_results.to_csv(
    "outputs/logistic_threshold_results.csv",
    index=False
)

rf_cost_results.to_csv(
    "outputs/random_forest_threshold_results.csv",
    index=False
)

# ------------------------------------------------------------
# 11. FINAL TEST EVALUATION
# ------------------------------------------------------------

print("\nFINAL TEST EVALUATION")
print("-" * 55)

# Thresholds have already been selected using validation data.
# Test data is used only now for final evaluation.

lr_test_probabilities = best_lr.predict_proba(X_test)[:, 1]
rf_test_probabilities = best_rf.predict_proba(X_test)[:, 1]

lr_test_predictions = (
    lr_test_probabilities >= lr_threshold
).astype(int)

rf_test_predictions = (
    rf_test_probabilities >= rf_threshold
).astype(int)


def print_test_results(name, actual, predicted):
    cost, tn, fp, fn, tp = calculate_cost(actual, predicted)

    print("\n", name)
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)
    print("Precision:", round(precision_score(actual, predicted), 3))
    print("Recall:", round(recall_score(actual, predicted), 3))
    print("F1:", round(f1_score(actual, predicted), 3))
    print("Business cost:", cost)

    return cost


lr_test_cost = print_test_results(
    "Logistic Regression Test Results",
    y_test,
    lr_test_predictions
)

rf_test_cost = print_test_results(
    "Random Forest Test Results",
    y_test,
    rf_test_predictions
)

# Business comparison baselines.
no_action_cost = FALSE_NEGATIVE_COST * int(y_test.sum())

offer_everyone_cost = (
    FALSE_POSITIVE_COST * int((y_test == 0).sum())
)

print("\nBusiness cost comparison:")
print("No action cost:", no_action_cost)
print("Offer everyone cost:", offer_everyone_cost)

# Select the model using validation cost, not test cost.
lr_validation_cost = int(lr_cost_results["cost"].min())
rf_validation_cost = int(rf_cost_results["cost"].min())

if rf_validation_cost <= lr_validation_cost:
    selected_model = best_rf
    selected_name = "Random Forest"
    selected_threshold = rf_threshold
    selected_test_probabilities = rf_test_probabilities
    selected_test_predictions = rf_test_predictions
else:
    selected_model = best_lr
    selected_name = "Logistic Regression"
    selected_threshold = lr_threshold
    selected_test_probabilities = lr_test_probabilities
    selected_test_predictions = lr_test_predictions

print("\nSelected model based on validation cost:", selected_name)
print("Selected threshold:", selected_threshold)

# ------------------------------------------------------------
# 12. FEATURE IMPORTANCE
# ------------------------------------------------------------

print("\nFEATURE IMPORTANCE")
print("-" * 55)

# Random Forest feature importance.
rf_feature_names = best_rf.named_steps[
    "preprocessor"
].get_feature_names_out()

rf_importances = best_rf.named_steps[
    "model"
].feature_importances_

importance_df = pd.DataFrame({
    "feature": rf_feature_names,
    "importance": rf_importances
}).sort_values(
    "importance",
    ascending=False
)

print("\nTop 5 Random Forest features:")
print(importance_df.head(5).to_string(index=False))

importance_df.to_csv(
    "outputs/random_forest_feature_importance.csv",
    index=False
)

# Logistic Regression coefficient signs.
lr_feature_names = best_lr.named_steps[
    "preprocessor"
].get_feature_names_out()

lr_coefficients = best_lr.named_steps[
    "model"
].coef_[0]

coefficient_df = pd.DataFrame({
    "feature": lr_feature_names,
    "coefficient": lr_coefficients
})

print("\nSelected Logistic Regression coefficients:")

for feature in [
    "num__support_calls_90d",
    "num__tenure_months",
    "num__n_failed_6m"
]:
    matching = coefficient_df[
        coefficient_df["feature"] == feature
    ]

    if not matching.empty:
        print(
            feature,
            round(float(matching.iloc[0]["coefficient"]), 3)
        )

coefficient_df.to_csv(
    "outputs/logistic_regression_coefficients.csv",
    index=False
)

# ------------------------------------------------------------
# 13. SAVE MODEL AND TEST SCORES
# ------------------------------------------------------------

joblib.dump(
    selected_model,
    "outputs/churn_model.joblib"
)

# Reload saved model to verify persistence.
loaded_model = joblib.load(
    "outputs/churn_model.joblib"
)

reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

reloaded_predictions = (
    reloaded_probabilities >= selected_threshold
).astype(int)

print(
    "\nSaved model reload check:",
    np.array_equal(
        selected_test_predictions,
        reloaded_predictions
    )
)

# Save test predictions.
test_scores = pd.DataFrame({
    "subscriber_id": X_test.index,
    "churn_probability": reloaded_probabilities,
    "churned": reloaded_predictions
})

test_scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)

print("\nTest scores saved.")
print("Number of test predictions:", len(test_scores))

# ------------------------------------------------------------
# 14. GENERATE PART B REPORT
# ------------------------------------------------------------

def make_markdown_table(dataframe):
    headers = list(dataframe.columns)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]

    for _, row in dataframe.iterrows():
        values = [
            str(round(float(value), 3))
            if isinstance(value, (float, np.floating))
            else str(value)
            for value in row
        ]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


report = f"""
## Part B - Churn Prediction

### 1. Problem framing

| Question | Answer |
|---|---|
| Decision | Identify subscribers who may churn and need retention attention |
| Who acts? | Retention team contacts high-risk subscribers with suitable offers |
| Target | churned |
| Target type | Binary classification |
| Cost of missed churner | Rs. 1200 |
| Cost of unnecessary offer | Rs. 300 |

The dataset contains {int(y.sum())} churners out of {len(y)} subscribers
({y.mean() * 100:.2f}%).

### 2. Feature engineering

The cutoff date is 2026-03-31. Three features were created:

- `n_success_6m`: successful recharge count in the six-month window.
- `n_failed_6m`: failed recharge count in the six-month window.
- `recency_days`: days since the last successful recharge.

Subscribers without recharge records receive zero for the two count features.
Subscribers without a successful recharge have a missing recency value.

The following leakage columns were excluded from the clean model:
`closure_request_logged` and `next_cycle_recharge_inr`.

### 3. Train, validation and test split

The data was split using stratification and random_state=42.

- Training rows: {len(X_train)}
- Validation rows: {len(X_val)}
- Test rows: {len(X_test)}

Training data fits models and preprocessing. Validation data compares models
and selects thresholds. Test data is used only for final evaluation.

### 4. Preprocessing

Numeric columns use median imputation and StandardScaler.
Categorical columns use most-frequent imputation and OneHotEncoder with
handle_unknown="ignore".

The preprocessing pipeline is fitted on training data only.
Number of transformed features: {len(feature_names)}.

### 5. Leakage experiment

Validation accuracy and F1 with leakage columns:

- Accuracy: {accuracy_score(y_val, leak_predictions):.3f}
- F1: {f1_score(y_val, leak_predictions):.3f}

Clean validation accuracy and F1:

- Accuracy: {accuracy_score(y_val, clean_predictions):.3f}
- F1: {f1_score(y_val, clean_predictions):.3f}

Leakage columns contain information that would not be available at the
time of prediction. Their high scores cannot be trusted for deployment.

### 6. Baseline and decision tree depth experiment

Majority baseline accuracy:
{accuracy_score(y_val, majority_predictions):.3f}

Majority baseline F1:
{f1_score(y_val, majority_predictions):.3f}

Logistic Regression validation metrics:

- Accuracy: {accuracy_score(y_val, lr_predictions):.3f}
- Precision: {precision_score(y_val, lr_predictions):.3f}
- Recall: {recall_score(y_val, lr_predictions):.3f}
- F1: {f1_score(y_val, lr_predictions):.3f}

Decision tree depth results:

{make_markdown_table(depth_df.round(3))}

A deeper decision tree can fit the training data very closely.
If training performance increases while validation performance does not,
the model is overfitting.

### 7. Hyperparameter tuning

Five-fold StratifiedKFold cross-validation was used with shuffle=True
and random_state=42. Grid search was performed on training rows only.

Logistic Regression:

- Best parameters: {lr_search.best_params_}
- Mean CV F1: {lr_search.best_score_:.3f}
- CV F1 standard deviation: {lr_search.cv_results_["std_test_score"][lr_best_index]:.3f}

Random Forest:

- Best parameters: {rf_search.best_params_}
- Mean CV F1: {rf_search.best_score_:.3f}
- CV F1 standard deviation: {rf_search.cv_results_["std_test_score"][rf_best_index]:.3f}

A lower standard deviation indicates more consistent results across folds.

### 8. Threshold selection and business cost

False negative cost = Rs. 1200.
False positive cost = Rs. 300.

Logistic Regression validation threshold: {lr_threshold:.2f}
Logistic Regression validation cost: Rs. {lr_validation_cost}

Random Forest validation threshold: {rf_threshold:.2f}
Random Forest validation cost: Rs. {rf_validation_cost}

The selected model is **{selected_name}**, chosen using validation cost.
The test set was not used to choose the model or threshold.

### 9. Final test results

Logistic Regression test cost: Rs. {lr_test_cost}
Random Forest test cost: Rs. {rf_test_cost}

No-action test cost: Rs. {no_action_cost}
Offer-everyone test cost: Rs. {offer_everyone_cost}

Selected model: {selected_name}
Selected threshold: {selected_threshold:.2f}

### 10. Model explanation and saved files

The top five Random Forest features are:

{make_markdown_table(importance_df.head(5).round(3))}

Logistic Regression coefficients are saved in
`outputs/logistic_regression_coefficients.csv`.
Positive coefficients increase the model's predicted churn tendency,
while negative coefficients decrease it, holding other features constant.

The selected pipeline was saved as `outputs/churn_model.joblib`.
It was reloaded and its test predictions were checked for consistency.

Test predictions were saved to `outputs/test_scores.csv`.
The file contains {len(test_scores)} test subscribers.
"""

with open("outputs/part_b_report.md", "w", encoding="utf-8") as file:
    file.write(report)

# Replace the Part B placeholder in README, if present.
readme_path = "README.md"

if os.path.exists(readme_path):
    with open(readme_path, "r", encoding="utf-8") as file:
        readme = file.read()

    if "## Part B" in readme:
        start = readme.index("## Part B")
        next_section = readme.find("\n## Part C", start)

        if next_section == -1:
            next_section = len(readme)

        readme = (
            readme[:start]
            + report
            + "\n"
            + readme[next_section:]
        )
    else:
        readme += "\n" + report

    with open(readme_path, "w", encoding="utf-8") as file:
        file.write(readme)

print("\n" + "=" * 55)
print("PART B COMPLETED")
print("=" * 55)

print("\nCreated files:")
print("outputs/part_b_report.md")
print("outputs/tree_depth_results.csv")
print("outputs/logistic_threshold_results.csv")
print("outputs/random_forest_threshold_results.csv")
print("outputs/random_forest_feature_importance.csv")
print("outputs/logistic_regression_coefficients.csv")
print("outputs/churn_model.joblib")
print("outputs/test_scores.csv")
print("README.md updated")

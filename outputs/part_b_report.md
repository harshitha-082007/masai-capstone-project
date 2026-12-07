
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

The dataset contains 514 churners out of 2400 subscribers
(21.42%).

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

- Training rows: 1440
- Validation rows: 480
- Test rows: 480

Training data fits models and preprocessing. Validation data compares models
and selects thresholds. Test data is used only for final evaluation.

### 4. Preprocessing

Numeric columns use median imputation and StandardScaler.
Categorical columns use most-frequent imputation and OneHotEncoder with
handle_unknown="ignore".

The preprocessing pipeline is fitted on training data only.
Number of transformed features: 31.

### 5. Leakage experiment

Validation accuracy and F1 with leakage columns:

- Accuracy: 0.983
- F1: 0.961

Clean validation accuracy and F1:

- Accuracy: 0.823
- F1: 0.514

Leakage columns contain information that would not be available at the
time of prediction. Their high scores cannot be trusted for deployment.

### 6. Baseline and decision tree depth experiment

Majority baseline accuracy:
0.785

Majority baseline F1:
0.000

Logistic Regression validation metrics:

- Accuracy: 0.833
- Precision: 0.646
- Recall: 0.495
- F1: 0.560

Decision tree depth results:

| max_depth | train_accuracy | validation_f1 |
| --- | --- | --- |
| 1.0 | 0.815 | 0.434 |
| 2.0 | 0.832 | 0.413 |
| 3.0 | 0.839 | 0.408 |
| 4.0 | 0.844 | 0.422 |
| 5.0 | 0.862 | 0.529 |
| 6.0 | 0.883 | 0.545 |
| 7.0 | 0.908 | 0.488 |
| 8.0 | 0.924 | 0.489 |
| 9.0 | 0.944 | 0.468 |
| 10.0 | 0.957 | 0.44 |

A deeper decision tree can fit the training data very closely.
If training performance increases while validation performance does not,
the model is overfitting.

### 7. Hyperparameter tuning

Five-fold StratifiedKFold cross-validation was used with shuffle=True
and random_state=42. Grid search was performed on training rows only.

Logistic Regression:

- Best parameters: {'model__C': 100}
- Mean CV F1: 0.507
- CV F1 standard deviation: 0.035

Random Forest:

- Best parameters: {'model__max_depth': 8, 'model__max_features': 5, 'model__n_estimators': 100}
- Mean CV F1: 0.439
- CV F1 standard deviation: 0.061

A lower standard deviation indicates more consistent results across folds.

### 8. Threshold selection and business cost

False negative cost = Rs. 1200.
False positive cost = Rs. 300.

Logistic Regression validation threshold: 0.20
Logistic Regression validation cost: Rs. 56400

Random Forest validation threshold: 0.30
Random Forest validation cost: Rs. 53100

The selected model is **Random Forest**, chosen using validation cost.
The test set was not used to choose the model or threshold.

### 9. Final test results

Logistic Regression test cost: Rs. 51000
Random Forest test cost: Rs. 54900

No-action test cost: Rs. 123600
Offer-everyone test cost: Rs. 113100

Selected model: Random Forest
Selected threshold: 0.30

### 10. Model explanation and saved files

The top five Random Forest features are:

| feature | importance |
| --- | --- |
| num__support_calls_90d | 0.196 |
| num__recency_days | 0.091 |
| num__tenure_months | 0.082 |
| num__n_success_6m | 0.079 |
| num__hd_hours_per_week | 0.067 |

Logistic Regression coefficients are saved in
`outputs/logistic_regression_coefficients.csv`.
Positive coefficients increase the model's predicted churn tendency,
while negative coefficients decrease it, holding other features constant.

The selected pipeline was saved as `outputs/churn_model.joblib`.
It was reloaded and its test predictions were checked for consistency.

Test predictions were saved to `outputs/test_scores.csv`.
The file contains 480 test subscribers.

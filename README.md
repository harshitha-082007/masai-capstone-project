# Tata Play Subscriber Retention & Support Copilot

## Overview

This project builds a subscriber retention and support copilot for Tata Play. It uses subscriber, recharge, plan and support data to understand customer churn, identify retention opportunities and assist with customer support.

The project is divided into four parts:

- Part A: Data Foundation
- Part B: Churn Prediction
- Part C: Customer Segmentation and Revenue Risk
- Part D: Support Copilot

## Reproduce

The project uses Python 3.12.

1. Clone the repository:
   ```bash
   git clone https://github.com/harshitha/masai-capstone-project.git
   cd masai-capstone-project
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```

3. Activate the virtual environment.

   Windows:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```

4. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

5. Generate the raw datasets:
   ```bash
   python generate_data.py
   ```

6. Run Part A:
   ```bash
   python part_a.py
   ```

Further reproduction commands for Parts B, C and D will be added after their implementation.

## Part A – Data Foundation

### 1. Data Generation

The supplied `generate_data.py` script was used without modification.

Generated datasets:

- Subscribers: 2,415 rows
- Raw recharges: 13,055 rows
- Support tickets: 150
- Policy files: 5

### 2. Raw Data Audit

**Subscribers dataset**

- Rows: 2,415
- Exact duplicate rows: 15
- Distinct subscriber IDs: 2,400
- Missing age values: 99 (4.10%)
- Age values outside the permitted 10–100 range: 6
- Missing payment modes: 116 (4.80%)
- Distinct raw city spellings: 22
- Distinct raw auto-renew spellings: 6
- Missing next-cycle recharge values: 516 (21.37%)

**Recharges dataset**

- Rows: 13,055
- Exact duplicate rows: 60
- Distinct recharge IDs: 12,995
- Amount values that were not plain numbers: 366 (2.80%)
- Distinct raw status spellings: 6
- Rows containing unknown subscriber IDs: 10

### 3. Subscriber Data Cleaning

The following cleaning rules were applied:

- Removed exact duplicate rows, leaving 2,400 subscribers.
- Trimmed spaces and standardized city names and casing.
- Mapped Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi and Hyd to Hyderabad.
- Standardized auto-renew values to Yes and No.
- Invalid age values outside the permitted range were treated as missing.
- Existing missing values were retained. No missing values were imputed in Part A.

**Final city counts**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

**Auto-renew counts**

| Auto-renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

After cleaning, missing age values were 104 and missing payment modes were 114. The cleaned subscriber dataset contained 2,400 rows.

There were 514 churned subscribers, representing 21.42% of the cleaned subscriber dataset.

### 4. Recharge Data Cleaning

The following rules were applied:

- Removed 60 exact duplicate recharge rows.
- Removed 10 rows containing subscriber IDs not present in the subscriber dataset.
- Standardized recharge status values to lowercase.
- Converted recharge amounts to numeric values.
- Rebuilt 364 invalid recharge amounts using the corresponding subscriber's monthly recharge amount.
- Converted recharge dates into date values.
- Saved the cleaned recharge dataset.

The final recharge dataset contained 12,985 rows.

**Final recharge status counts**

| Status | Rows |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |

The total amount from successful recharges was ₹6,457,573.

The plans dataset was copied unchanged into the clean data folder.

Missing values were not imputed in Part A. Imputation is performed inside the Part B machine-learning pipeline after splitting the data to prevent test-data leakage.

### 5. SQLite Database

The three cleaned datasets were stored in `data/tataplay.db` using Python's `sqlite3` library and pandas `DataFrame.to_sql()`.

The database contains:

- subscribers
- recharges
- plans

The four SQL queries are saved in `sql/queries.sql`.

### 6. SQL Query Results

**Q1. Revenue by plan**

Successful recharges were joined with subscriber and plan information. Revenue, average recharge amount and distinct subscriber count were calculated for each plan.

| Plan | Total Revenue (₹) | Average Recharge (₹) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

The Premium plan generated the highest total recharge revenue.

The SQL result was also checked using pandas groupby.

**Q2. Subscribers who never successfully recharged**

- Subscribers who never successfully recharged: 76
- Subscribers with zero tenure: 68

A LEFT JOIN was used to retain subscribers even when they had no successful recharge records. An INNER JOIN would silently exclude those 76 subscribers because they have no matching successful recharge row.

**Q3. Ranking subscribers within each city**

RANK(), DENSE_RANK() and ROW_NUMBER() were calculated using window functions.

| City | Subscribers with RANK() = 1 |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata's first four rows:

| Subscriber ID | Total (₹) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

RANK() is used to identify all top spenders, including ties. ROW_NUMBER() would select only one row, while DENSE_RANK() would not leave gaps after tied ranks.

**Q4. Running recharge total**

A running total was calculated for subscriber TP00010 using SUM() OVER (ORDER BY recharge_date, recharge_id).

The query returned five successful recharge rows. The final running total was ₹2,490.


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


## Part C – Customer Segmentation and Revenue Risk

Customer segmentation was performed using K-Means clustering. Segment profiles and revenue risk were analysed, and a retention priority list was generated.

## Part D – Support Copilot

Implemented a Support Copilot with LLM-based ticket classification, structured extraction, RAG policy retrieval, and automated retention briefs.

## Limitations and Next Steps

- Part A uses the supplied generated datasets.
- Missing values are intentionally retained in Part A.
- Churn prediction, customer segmentation, revenue risk analysis and support automation will be implemented in the remaining parts.


Part C note: The retention priority list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
## Part D — Task 1: Reliable LLM Client

Created `llm_client.py` with a reusable `call_llm()` function.

### Features
- Supports mock mode by default and live mode using environment variables.
- Sends the required model, messages, temperature and max_tokens.
- Includes Authorization and Content-Type headers.
- Retries HTTP 429 errors up to 3 times using exponential backoff.
- Raises clear errors for HTTP 400, 401 and 404.
- Detects responses truncated because of the token limit.
- Does not store conversation memory; previous messages must be included in the request.

### Test Results

| Test | Result |
|---|---|
| Missing Authorization header | HTTP 401 |
| Incorrect API URL | HTTP 404 |
| max_tokens = 3 | Response truncated (`finish_reason = length`) |
| No previous conversation | I do not know your name. |
| Previous conversation included | Your name is Asha. |
| 30 successful requests | 33 total API calls |
| Recovered rate limits | 3 |

### Live Mode

Mock mode is used by default. To use the live API, set `LLM_MODE=live` and provide `OPENROUTER_API_KEY` as an environment variable. The API key is never stored in the source code.
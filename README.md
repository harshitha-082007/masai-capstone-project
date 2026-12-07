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

## Part B – Churn Prediction

To be completed.

## Part C – Customer Segmentation and Revenue Risk

To be completed.

## Part D – Support Copilot

To be completed.

## Limitations and Next Steps

- Part A uses the supplied generated datasets.
- Missing values are intentionally retained in Part A.
- Churn prediction, customer segmentation, revenue risk analysis and support automation will be implemented in the remaining parts.

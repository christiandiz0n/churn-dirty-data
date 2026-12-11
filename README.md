# How Much Does Dirty Data Hurt a Churn Model? SQL Cleaning vs. Python Cleaning

CS 210 (Data Management for Data Science), Rutgers. Christian Dizon.

I take a clean bank churn dataset, break the training data on purpose with four kinds of errors (missing values, duplicate rows, wrong labels and inconsistent spellings), clean each dirty version inside PostgreSQL with SQL and in Python with Pandas, and train three models on the result. Every model is scored on the same clean test set, so any change in score comes from the error or the cleaning. I also time SQL cleaning against Pandas cleaning at up to about 1 million rows. The full write-up is in `report.md` (and `report.pdf`).

## STATUS:

Done. All four error types, 600 experiment runs over 5 seeds, the run time test in two settings, the queries file, and a grouped cross-validation check. I cut two things I had planned: missing values that depend on another column, and KNN imputation.

## DATA:

Kaggle "Churn Modelling" dataset: 10,000 bank customers, 14 columns, target `Exited` (20.4% churn), no missing values or duplicates.

- Source: https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling
- The CSV is not in the repo. Download `Churn_Modelling.csv` and put it at `data/Churn_Modelling.csv`.

## SETUP:

1. PostgreSQL 16 running on `localhost`, port `5433`, with a superuser role `postgres` and an empty database `churn`. I used Postgres.app on macOS, but any PostgreSQL 16 install works. Local connections use trust authentication, so there is no password anywhere in the code. The connection string is `DSN` in `code/lib.py`.

   ```
   createdb -h localhost -p 5433 -U postgres churn
   ```

2. Python 3.13 and the packages in `requirements.txt`:

   ```
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

My runs used scikit-learn 1.10, pandas 3.1, cleanlab 2.9 and psycopg 3.3 on an Apple M2 with 16 GB of memory.

## RUN ORDER:

Run from the repo root. Each script prints a short report, which I save to `results/`. All seeds are fixed, so a rerun gives the same model scores (run times will differ by machine).

```
.venv/bin/python code/01_load_clean.py  > results/load_output.txt
.venv/bin/python code/02_eda.py         > results/eda_output.txt
.venv/bin/python code/03_baselines.py   > results/baseline_output.txt
.venv/bin/python code/04_experiments.py > results/experiment_output.txt
.venv/bin/python code/05_summarize.py   > results/summary_output.txt
.venv/bin/python code/06_runtime.py     > results/runtime_output.txt
.venv/bin/python code/07_queries.py     > results/queries_output.txt
.venv/bin/python code/08_tuning.py      > results/tuning_output.txt
```

| Script | What it does | Other outputs |
|---|---|---|
| `01_load_clean.py` | Creates the tables from `schema.sql`, loads the CSV into `customers_clean`, stores 5 stratified 80/20 splits in `splits` | |
| `02_eda.py` | Summary statistics, chi-square and Mann-Whitney tests, EDA figures | `figs/class_balance.png`, `churn_by_age.png`, `churn_by_geo_products.png`, `balance_hist.png` |
| `03_baselines.py` | Majority-class guess, logistic regression, random forest and gradient boosting on clean data | `results/baseline_results.csv` |
| `04_experiments.py` | Injects each error into the training data, cleans it in SQL and Python, trains the 3 models, stores scores in `results`, and checks that SQL and Python cleaning give identical data | `results/experiment_results.csv` |
| `05_summarize.py` | Change vs the clean baseline, paired Wilcoxon tests, performance-change figure | `figs/performance_change.png` |
| `06_runtime.py` | SQL vs Pandas cleaning time at about 11k, 176k and 1M rows, in two settings | `results/runtime_results.csv`, `figs/runtime.png` |
| `07_queries.py` | Runs every query in `code/queries.sql` | |
| `08_tuning.py` | Plain K-fold vs GroupKFold on data with duplicates, and light tuning with GroupKFold. The experiments in 04 do not use these settings; they use defaults. | `results/cv_leakage_results.csv`, `results/tuning_results.csv` |

`04_experiments.py` takes about 3 minutes, `06_runtime.py` about 2 and `08_tuning.py` about 1 on my laptop.

## DATABASE SCHEMA:

Defined in `code/schema.sql`.

| Table | Contents | Key and constraints |
|---|---|---|
| `customers_clean` | The original 10,000 rows | PK `customer_id`; NOT NULL and CHECK on every feature (ranges, allowed countries and genders, 0/1 flags) |
| `versions` | One row per dirty version: error type, mechanism, amount | PK `version_id`; UNIQUE (error_type, mechanism, amount) |
| `customers_dirty` | Dirty training rows per version and seed | PK (version_id, seed, row_id); FK to `versions`; no other constraints, on purpose, so it can hold NULLs and bad spellings |
| `splits` | Train/test assignment per seed | PK (seed, customer_id); FK to `customers_clean` |
| `customers_cleaned` | Output of the SQL cleaning steps | Same CHECK constraints as `customers_clean`, so a cleaning step that leaves a bad value fails |
| `customers_quarantine` | Rows a cleaning step removed instead of fixing, with a reason | PK (version_id, method, seed, row_id) |
| `results` | One row per (version, cleaning method, model, seed): F1, precision, recall, ROC-AUC, PR-AUC, cleaning seconds | `version_id` NULL means the clean baseline |

The Python side talks to the database through `psycopg` (COPY for bulk loads, `pandas.read_sql` for reads). The SQL cleaning steps run inside the database and write straight into `customers_cleaned` and `customers_quarantine`.

## QUERIES:

`code/queries.sql` has 9 representative queries, from simple filtering and aggregation up to multi-table joins. Among them: churn rate by country and gender split by age, rows per dirty version, mean scores per error type and method, change against the clean baseline of the same model and seed, SQL vs Python cleaning time, and how well cleanlab found the flipped labels. Their output is in `results/queries_output.txt`.

## RESULTS AND FIGURES:

- `results/*_output.txt`: the printed output of each script, listed in the run order above.
- `results/baseline_results.csv`, `experiment_results.csv`: one row per model run.
- `results/runtime_results.csv`: run times for both settings.
- `results/cv_leakage_results.csv`, `tuning_results.csv`: output of `08_tuning.py`.
- `figs/class_balance.png`, `churn_by_age.png`, `churn_by_geo_products.png`, `balance_hist.png`: EDA figures.
- `figs/performance_change.png`: change in F1 and PR-AUC vs error amount for each error type and model.
- `figs/runtime.png`: cleaning time vs number of rows.

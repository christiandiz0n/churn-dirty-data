# How Much Does Dirty Data Hurt a Churn Model? SQL Cleaning vs. Python Cleaning

Christian Dizon. CS 210, Data Management for Data Science, Rutgers University. Final report, December 2026.

Code and run instructions: <https://github.com/christiandiz0n/cs210-churn-data>

## INTRODUCTION AND RESEARCH QUESTIONS:

Most machine learning examples start from a clean CSV. Real customer tables are messier. Some fields are blank, some customers were exported twice, some outcomes were recorded wrong, and the same country shows up as "France", "FR" and "france ". The usual advice is to clean everything before building a model, but cleaning takes time, and a cleaning step can also make things worse. Li et al. [2] found exactly that in CleanML: whether cleaning helps depends on the kind of error and on the model. I wanted to see how this plays out on one business problem, predicting which bank customers will leave (churn).

There is also a question of where to clean. One option is to clean inside the database with SQL. The other is to pull the data into Python and clean it with Pandas. The common view is that the database wins once the data gets big. I tested that by writing the same cleaning steps both ways and timing them.

I asked three questions:

1. Which kinds of dirty data actually hurt a churn model? I expected (H1) the damage to be uneven, with wrong labels and duplicate rows hurting more than a few missing values.
2. Does it matter whether I clean with SQL or with Python? I expected (H2) both to give about the same model quality, and SQL to get faster than Pandas as the data grows.
3. Is a random forest more tolerant of dirty data than logistic regression? That was H3.

## DATA:

**Source and access.** I used the Kaggle "Churn Modelling" dataset [1]: 10,000 customers of a European bank, 14 columns, and a target `Exited` (1 = the customer left). The README explains how to download it.

**Structure.** Besides the target, there is a row number, `CustomerId` (the primary key), `Surname` (stored but never used), and ten features: country (France, Spain or Germany), gender, and eight numeric columns such as age, balance and number of products.

**Quality.** The raw data is clean: 0 missing cells, 0 duplicate customer IDs, and every row passed the CHECK constraints in my schema when I loaded it. Starting clean was the point. Because I know the true value of every cell, I can create each error myself and check whether cleaning put things back.

**Preparation.** Country and gender are one-hot encoded, which means each value becomes its own 0/1 column, since a model can't do math on the word "France". The numeric columns are standardized. Both steps sit inside a scikit-learn pipeline that is fit on the training rows only. I made five 80/20 splits (seeds 0 to 4), each stratified so it keeps the 20.4% churn rate, which gives 8,000 training and 2,000 test customers per split. Errors go into the training rows only. The test rows stay clean, so for a given split every cleaning method is graded on the same 2,000 customers.

**Ethics and bias.** Kaggle gives little detail on where the data came from or whether it is real or synthetic. It includes gender and country, and the models use both. Women churn at 25.1% and men at 16.5%, so a model trained on this data will tend to score women as riskier. If a bank used those scores to decide who gets a retention offer, the offers would differ by gender for reasons the model can't explain. I kept the columns because I am measuring data quality, not deploying a model, but a real deployment would need a fairness check. Country has a similar problem: German customers have no zero balances (see EDA), which suggests their records were collected differently, so country may partly reflect how the data was gathered.

## DATABASE DESIGN:

PostgreSQL 16 holds every table in the workflow, from the raw customers to the final scores, and the SQL cleaning runs inside it. Table 1 summarizes the schema in `code/schema.sql`.

**Why the dirty table has no constraints.** It has to hold the errors themselves: NULLs, a second copy of a customer, "FR" in the country column. With constraints, the database would reject those rows and there would be nothing to clean. `row_id` keeps two copies of a customer apart. The clean table and the cleaned table carry the same CHECK constraints, which turns the cleaned table into a test: if my CASE mapping missed a spelling, the insert would fail on `geography IN ('France', 'Spain', 'Germany')` and the run would stop.

| Table | Purpose | Keys and constraints |
|---|---|---|
| `customers_clean` | The original 10,000 rows | PK `customer_id`; NOT NULL and CHECK on every feature (value ranges, allowed countries and genders, 0/1 flags) |
| `versions` | One row per dirty version: error type, mechanism, amount | PK `version_id`; UNIQUE (error type, mechanism, amount) |
| `customers_dirty` | Dirty training rows for each version and seed | PK (version_id, seed, row_id); FK to `versions`; nothing else |
| `splits` | Train/test assignment per seed | PK (seed, customer_id); FK to `customers_clean` |
| `customers_cleaned` | Output of the SQL cleaning steps | Same CHECK constraints as `customers_clean` |
| `customers_quarantine` | Rows a cleaning step removed, with the reason | PK (version_id, method, seed, row_id) |
| `results` | One row per version, method, model and seed: F1, precision, recall, ROC-AUC, PR-AUC, cleaning seconds | `version_id` NULL marks the clean baseline |

*Table 1. Database schema.*

**Quarantine.** Some cleaning steps remove rows instead of fixing them, and I wanted a record of what was removed and why. The format cleaning sends unmappable values there (none in my runs, since every injected spelling maps back). The wrong-label cleaning stores its 15,799 flagged rows there (all amounts and seeds; see METHODS). Keeping the flags in the database paid off later: query Q7 in `code/queries.sql` joins the quarantine, the dirty rows and the clean rows to count how many flagged rows had actually been flipped. The file has nine queries in all, from a filtered churn rate by country and age to multi-table joins like Q7. `code/07_queries.py` runs them, and the output is in `results/queries_output.txt`.

**Python integration.** Python bulk-loads with COPY through psycopg, runs the SQL cleaning as plain statements, and reads results with `pandas.read_sql`. Two details mattered more than I expected. First, row order. In my interim run, SQL and Python deduplication kept exactly the same rows, but random forest scored slightly differently on them. Random forest builds each tree from a bootstrap sample, a random draw of rows with repeats, and it picks rows by position. SQL had returned the rows in a different order, so the same draw picked different customers. Adding `ORDER BY row_id` made the two identical. Second, after each bulk load I now run `ANALYZE`. Without fresh table statistics, PostgreSQL picked a very slow plan for the group-median query on the rows that had just been loaded.

## EXPLORATORY DATA ANALYSIS:

Only 20.4% of customers churned, and that makes accuracy misleading. A model that always predicts "stayed" is right 79.6% of the time and never finds a single churner. So I use two other scores. F1 rewards a model for catching churners and penalizes it for false alarms, and it is 0 for that lazy model. PR-AUC measures how well a model ranks churners above everyone else; a model with no skill scores 0.203, the churn rate of the test sets (Table 3).

Age has the strongest correlation with churn of any numeric column (0.285), and the effect isn't a straight line. Churn rises from 7.5% for ages 18 to 30 to 56.2% for ages 51 to 60, then falls to 24.8% for 61 and over (Fig 1). The median age is 45 for churners and 36 for customers who stayed. A Mann-Whitney test, which checks whether one group's values tend to be larger without assuming a bell curve, says a gap this big is essentially impossible by chance (p = 3.2e-230). A straight-line model can't fit a rise and a fall, which is my first reason to expect logistic regression to trail the tree models.

Number of products has the largest effect, and it is also not a straight line. Customers with 1 product churn at 27.7%, with 2 products at 7.6%, with 3 at 82.7% (266 customers) and with 4 at 100% (60 customers) (Fig 3). A chi-square test checks whether churn depends on a category, and Cramér's V turns the result into a strength from 0 (no link) to 1 (a perfect link). Products has V = 0.388, the largest Cramér's V among the categorical columns.

<table><tr>
<td><img src="figs/churn_by_age.png" width="100%"></td>
<td><img src="figs/balance_hist.png" width="100%"></td>
</tr></table>

*Figure 1 (left). Churn rate by age band. Figure 2 (right). Balance distribution.*

Country, gender and activity matter, but less. Germany churns at 32.4% against 16.2% for France and 16.7% for Spain (chi-square = 301.3, p = 3.8e-66, V = 0.174). Women churn at 25.1% and men at 16.5% (V = 0.106), and inactive members at 26.9% against 14.3% for active ones (V = 0.156). Query Q2 combines two of these: German women aged 40 and over churn at 54.7%.

![Figure 3](figs/churn_by_geo_products.png)

*Figure 3. Churn rate by country and by number of products.*

Some columns carry almost nothing. Having a credit card (p = 0.49), estimated salary (p = 0.23) and tenure (p = 0.16) show no relation to churn. Credit score passes the test (p = 0.02), but the medians are 646 against 653, too close to matter.

Balance has a spike at 0 that hides a country effect. 36.2% of balances are exactly 0 (Fig 2), but that share is 48.2% in France, 48.4% in Spain and 0.0% in Germany. Churners have higher median balances (109,349 against 92,073), mostly because the high-churn country has no zero balances.

## METHODS:

**Error injection.** The amount is the share of training rows affected. Every combination of seed, error type and amount gets its own random number generator, so each dirty version can be rebuilt exactly.

- Missing values: in 5, 10, 20 or 30% of rows, one randomly chosen feature is set to NULL (missing completely at random).
- Duplicates: 5, 10 or 20% of rows are copied and appended as exact duplicates.
- Wrong labels: `Exited` is flipped (0 to 1 or 1 to 0) for 2, 5 or 10% of rows.
- Inconsistent formats: in 5, 10 or 20% of rows, the country or the gender is replaced by a messy spelling of its true value, such as "france ", "FR", "FEMALE" or "m".

**Cleaning methods.** Table 2 lists them. My interim report compared SQL's group median with a Python mean and mode fill, which isn't a fair test. So I added `py_group_median`, a Python version that does exactly what `sql_median` does. It fills a blank country or gender with the most common value, then fills each blank number with the median of customers who share that country and gender. When there are two middle values, both take the lower one, which is what PostgreSQL's `percentile_disc(0.5)` returns. Missing values have no "none" option because the models can't train on NULLs.

| Error | Methods |
|---|---|
| Missing values | `py_drop` (drop rows with a NULL), `py_mean_mode`, `py_group_median`, `sql_median` |
| Duplicates | `none`, `py_dedup` (`drop_duplicates`), `sql_dedup` (`ROW_NUMBER() OVER (PARTITION BY customer_id)`) |
| Wrong labels | `none`, `cleanlab_drop` |
| Formats | `none`, `py_map` (strip, lower case, dictionary), `sql_case` (`TRIM`, `LOWER`, `CASE`) |

*Table 2. Cleaning methods per error type.*

Wrong labels are not an SQL against Python comparison. SQL can't tell whether a label is wrong, so the method works in two steps: Python flags the rows with cleanlab, and the database quarantines and filters them. Cleanlab is a Python library based on confident learning [3]. It gets a churn probability for every row from a model that never saw that row in training (5-fold gradient boosting here), then flags rows whose recorded label strongly disagrees with that probability. Put simply, it looks for customers whose label doesn't fit their profile.

**Models.** I used logistic regression, a random forest with 100 trees, and scikit-learn's histogram gradient boosting [5]. Logistic regression is the simple, interpretable baseline that fits straight-line effects. The tree models can fit the curved patterns from the EDA. The majority-class guess sets the floor. Every experiment uses default settings, so score changes come only from the data. `08_tuning.py` is a separate check for leakage (test information sneaking into training) and light tuning, and its settings are never used in the experiments.

**Metrics and validation.** Each model outputs a churn probability, and at a 0.5 threshold anyone above 50% is called a churner. Precision is the share of those calls that were right. Recall is the share of real churners the model caught. F1 combines the two into one number. An easy way to keep them apart: precision asks "when I say churn, am I right?", and recall asks "did I find them all?". PR-AUC skips the threshold and grades the ranking instead, which suits a rare positive class better than ROC-AUC [6]. Every dirty run is compared with the clean run of the same model and split. The clean scores move a little from split to split, and I treat any change smaller than that spread as noise. For paired comparisons I use the Wilcoxon signed-rank test, which asks whether one method comes out ahead consistently across matched runs without assuming a bell curve. When SQL and Python give identical results in every pair, there is nothing to test, and I say so.

**Run time test.** I built tables of about 11,000, 176,000 and 1 million rows from copies of the clean rows, with one NULL in 10% of rows and 10% duplicated. I timed deduplication and group-median filling (the median of 3 runs) in two settings. Setting A matches the interim test: no index, and Pandas starts with the data already in memory. Setting B adds an index on `(customer_id, row_id)` and makes Pandas read the table from PostgreSQL first. SQL time is the server-side query that writes a new table; "SQL + fetch" also pulls the result into Pandas. All timings come from one Apple M2 laptop. The interim timings came from a different machine and can't be compared with these.

## RESULTS:

Gradient boosting is the best model and logistic regression is far behind (Table 3), as the EDA predicted. Across the five splits, F1 moves by a standard deviation of 0.010 to 0.026 and PR-AUC by 0.012 to 0.020. A change smaller than that can't be told apart from a different random split.

| Model | Accuracy | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Majority guess | 0.796 | 0.000 | 0.000 | 0.000 | 0.203 |
| Logistic regression | 0.810 | 0.594 | 0.207 | 0.307 | 0.480 |
| Random forest | 0.861 | 0.757 | 0.459 | 0.571 | 0.671 |
| Gradient boosting | 0.863 | 0.758 | 0.483 | 0.590 | 0.697 |

*Table 3. Clean-data baselines, mean of 5 seeds.*

Missing values did almost nothing. Every mean change stays inside the noise band (Fig 4). The largest drop was logistic regression after dropping rows at 30%, at −0.012 F1, even though that leaves only 5,600 training rows. The fill methods were no better than dropping (`sql_median` against `py_drop`: p = 0.83 on F1). `sql_median` and `py_mean_mode` differed slightly on F1 (mean −0.0025, p = 0.043) but not on PR-AUC (p = 0.18).

![Figure 4](figs/performance_change.png)

*Figure 4. Change in F1 (top) and PR-AUC (bottom) against the clean baseline, mean of 5 seeds. The gray band is the clean seed-to-seed standard deviation.*

Duplicates did nothing either. Without cleaning, no mean F1 change exceeded 0.008, and deduplicating against leaving them made no difference (p = 0.96 on F1). Deduplication restores the clean training data exactly, so the cleaned scores equal the baseline to every digit.

Inconsistent formats had a small but consistent cost. Left dirty, the worst case was random forest at 20%, at −0.013 F1. Each single change sits inside the noise band, but across all 45 pairs cleaning beat no cleaning on F1 (+0.0044, p = 0.017). It did not on PR-AUC (p = 0.45). Both cleaning methods restore the data exactly.

Wrong labels are the only error that clearly hurts, and the damage grows with the amount. At 10% flipped, logistic regression lost 0.041 F1, and random forest and gradient boosting lost 0.036 and 0.027 PR-AUC. Cleaning with cleanlab beat no cleaning on both F1 (+0.041, p = 5.7e-14) and PR-AUC (+0.010, p = 2.3e-9). The odd part is that after cleaning, F1 ended up above the clean baseline for every model (Table 4).

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Logistic regression | 0.611 / 0.567 | 0.170 / 0.255 | 0.265 / 0.351 | 0.471 / 0.476 |
| Random forest | 0.720 / 0.717 | 0.465 / 0.507 | 0.564 / 0.594 | 0.636 / 0.662 |
| Gradient boosting | 0.715 / 0.686 | 0.484 / 0.545 | 0.577 / 0.608 | 0.670 / 0.692 |

*Table 4. Wrong labels at 10% flipped, no cleaning / cleanlab: test-set scores at the 0.5 threshold, mean of 5 seeds. Clean values are in Table 3.*

SQL and Python cleaning gave identical results. For all three error types where both exist, the cleaned training data was identical row for row in every version and seed (20 of 20 for missing values, 15 of 15 for duplicates and for formats), so the scores were identical in all 60, 45 and 45 pairs.

Which one is faster depends on where the data starts. In setting A, Pandas was about 10 to 13 times faster than SQL at 1 million rows (Table 5). In setting B, SQL was faster, because Pandas first had to read the table out of PostgreSQL. The index cut SQL deduplication from 0.869 s to 0.762 s and barely changed the fill (Fig 5).

| Task (1,001,000 rows) | A: SQL, no index | A: SQL + fetch | A: Pandas, in memory | B: SQL, index | B: SQL + fetch | B: Pandas, read from DB |
|---|---|---|---|---|---|---|
| Deduplicate | 0.869 | 4.399 | 0.066 | 0.762 | 3.516 | 2.964 |
| Fill missing (group median) | 2.577 | 5.364 | 0.255 | 2.425 | 5.149 | 3.023 |

*Table 5. Cleaning time in seconds at about 1 million rows, median of 3 runs.*

![Figure 5](figs/runtime.png)

*Figure 5. Cleaning time against number of rows, log scale. Solid lines are setting A and dashed lines are setting B.*

Plain cross-validation is fooled by duplicates. Cross-validation estimates a model's score from the training data alone: plain 5-fold splits the rows into five parts, trains on four and tests on the fifth, in turn. With 20% duplicate rows, it put random forest's PR-AUC at 0.792. GroupKFold, which keeps every row of the same customer in the same part, gave 0.663, and the real test set gave 0.672 (Table 6). The problem is that a row and its copy can land in different parts, so the model is tested on customers it already saw. It is like studying with the answer key and then grading yourself on the same questions. Random forest memorizes its training rows, so it gains the most; logistic regression can't memorize, so its two estimates match. This is the leakage problem [7], and anyone comparing models this way on data with duplicates would pick the wrong model with confidence. The fix is simple: keep every copy of a customer on the same side of the split.

| Model | Plain K-fold CV | GroupKFold CV | Clean test set |
|---|---|---|---|
| Logistic regression | 0.468 | 0.467 | 0.481 |
| Random forest | 0.792 | 0.663 | 0.672 |
| Gradient boosting | 0.748 | 0.690 | 0.696 |

*Table 6. PR-AUC estimates when the training data has 20% duplicate rows, mean of 5 seeds.*

## DISCUSSION:

H1 was partly right. Wrong labels were the only error that really hurt. I expected duplicates to hurt too, and they didn't. That makes sense once you look at what each error does to the training data. An exact duplicate adds no false information. It just gives a customer a second vote, and 400 to 1,600 extra votes among 8,000 customers didn't move any model. The missing values were milder than they sound: each affected row lost one cell, so even at 30% only 2,400 of 80,000 feature cells were blank, and the other nine features in those rows were still there. Messy spellings act like a small missing-value problem. One-hot encoding gives "FR" its own column, which never shows up in the test set, so those rows lose their country or gender and nothing else. A wrong label is different. It teaches the model the wrong answer, and no other column can make up for that.

H2 was right about quality and half right about speed. SQL and Python produced exactly the same cleaned data, so they produced exactly the same models. That isn't luck. Once both sides use the same median and the same row order, there is nothing left to differ. Speed depends on where the data starts. If it is already in Python's memory, Pandas is about 10 to 13 times faster, because SQL has to write a new table. If it lives in the database, SQL wins, because pulling a million rows out of PostgreSQL takes longer than the cleaning itself. My rule of thumb is to clean the data where it already lives.

H3 depends on which score you look at. With wrong labels, random forest kept its F1 better than logistic regression but lost more PR-AUC, and both differences were well beyond noise (F1 −0.002 against −0.024, p = 0.0001; PR-AUC −0.018 against −0.004, p = 0.001; averaged over the three amounts). My reading is that the two scores catch different failures. F1 grades the yes or no calls at the 0.5 threshold; PR-AUC grades the ranking. Flipped labels pull logistic regression's probabilities toward the middle, so fewer churners cross 0.5 and its recall falls (0.207 to 0.170 at 10%), even though its ranking barely changes. Random forest's deep trees can memorize the flipped labels, which scrambles the ranking, but its probabilities don't all shift the same way, so its calls at 0.5 hold up. Whether random forest "holds up better" depends on whether you care about the calls or the ranking.

Error analysis: what cleanlab actually removed. Cleanlab found most of the flipped labels, but it threw out a lot of good rows with them. Here recall is the share of flipped rows it caught, and precision is the share of flagged rows that had really been flipped. Query Q7 gives a recall of 0.71, 0.76 and 0.73 at 2, 5 and 10% flipped, but a precision of only 0.13, 0.29 and 0.46. At 2%, it flagged 848 rows when only 160 had been flipped. Table 7 (query Q9) shows who the extra rows were.

Most flagged rows carry a churn label, and at 2% over half of them really did churn. These are customers who left even though they look like customers who stay. Their labels are right; they are just hard cases, and cleanlab removes them along with the flipped ones. After the drop, the training data has less churn than the clean data (Table 7).

| Flipped | Training churn | Flagged | Flagged with churn label | Truly churned | Churn after drop |
|---|---|---|---|---|---|
| 2% | 21.6% | 848 | 63.5% | 53.4% | 16.6% |
| 5% | 23.3% | 1,031 | 67.7% | 46.0% | 16.8% |
| 10% | 26.3% | 1,281 | 71.0% | 37.3% | 17.8% |

*Table 7. Rows flagged by cleanlab, mean of 5 seeds (from Q9).*

That explains the odd result: F1 went above the clean baseline, but the model didn't get better. With the borderline customers gone, the two groups look more separate, so the models get more confident about anyone who looks like a churner, and more of them cross 0.5. Recall goes up for every model (logistic regression from 0.207 to 0.255) and precision goes down a little, while PR-AUC, which ignores the threshold, stays at or just below the clean score (Tables 3 and 4). Think of a weather forecaster who starts saying "rain" more often. They catch more rainy days and raise more false alarms, but they are no better at telling which days will be rainy. Since only about 20% of customers churn, a 0.5 threshold is too strict, so anything that pushes the model toward saying "churn" raises F1. Cleanlab's real gain is the PR-AUC it wins back against not cleaning at all; the extra F1 is a threshold effect. I expect that tuning the threshold on clean data would close most of that F1 gap, but I didn't test it. The rule of thumb: when F1 jumps and PR-AUC doesn't, check the threshold before celebrating.

Limitations. I used one dataset of 10,000 rows, and I added every error at random. Real errors cluster. A field might be blank more often for one kind of customer, and mislabels tend to pile up on hard cases, which is a different problem from random flips [4]. I cut two planned experiments for time, missing values that depend on another column and KNN imputation, so my missing-value result only covers random gaps. F1 used a fixed 0.5 threshold, which made it sensitive to the churn rate in training, and every model used default settings. Effects smaller than the split-to-split noise could not be detected. The timings come from one laptop with default PostgreSQL settings.

Bias. Cleanlab removed real churners far more often than their share of the data would suggest. I didn't check whether the removed rows lean toward a particular country, gender or age group. If they do, cleaning would quietly erase that group's real behavior from the training data, and the model would get worse for them while the overall score looked better. That should be checked before using confident learning on customer data.

## CONCLUSION:

Most of the dirty data I added barely mattered. At the rates I tested, missing values, duplicates and messy spellings stayed within the normal noise between random splits, with messy spellings costing a little but consistently. Wrong labels were the one error that really hurt, because they teach the model the wrong answer. SQL and Python cleaned the data identically, so the choice between them comes down to speed, and speed depends on where the data lives: Pandas wins when the data is already in memory, and SQL wins when it is in the database. Two results surprised me. Duplicates didn't hurt the model, but they fooled plain cross-validation into overrating it. And cleaning wrong labels with cleanlab raised F1 above the clean baseline without making the model better, because it moved the threshold, not the ranking.

## REFERENCES:

[1] Kaggle. "Churn Modelling" dataset (`Churn_Modelling.csv`). <https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling>

[2] P. Li, X. Rao, J. Blase, Y. Zhang, X. Chu, and C. Zhang. "CleanML: A Study for Evaluating the Impact of Data Cleaning on ML Classification Tasks." *IEEE International Conference on Data Engineering (ICDE)*, 2021. <https://arxiv.org/abs/1904.09483>

[3] C. Northcutt, L. Jiang, and I. Chuang. "Confident Learning: Estimating Uncertainty in Dataset Labels." *Journal of Artificial Intelligence Research*, 70, 2021, pp. 1373-1411. <https://doi.org/10.1613/jair.1.12125>

[4] B. Frénay and M. Verleysen. "Classification in the Presence of Label Noise: A Survey." *IEEE Transactions on Neural Networks and Learning Systems*, 25(5), 2014, pp. 845-869. <https://doi.org/10.1109/TNNLS.2013.2292894>

[5] F. Pedregosa et al. "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, 12, 2011, pp. 2825-2830. <https://jmlr.org/papers/v12/pedregosa11a.html>

[6] T. Saito and M. Rehmsmeier. "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets." *PLoS ONE*, 10(3), 2015, e0118432. <https://doi.org/10.1371/journal.pone.0118432>

[7] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman. "Leakage in Data Mining: Formulation, Detection, and Avoidance." *ACM Transactions on Knowledge Discovery from Data*, 6(4), 2012. <https://doi.org/10.1145/2382577.2382579>

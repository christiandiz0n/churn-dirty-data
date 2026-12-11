-- Representative queries over the experiment database. Run them all with code/07_queries.py,
-- or one at a time in psql. Each query starts with a "-- Q<n>:" title line.

-- Q1: Size of each table, and train/test counts per split seed
select seed,
       count(*) filter (where is_train)     as train_rows,
       count(*) filter (where not is_train) as test_rows,
       (select count(*) from customers_clean) as clean_rows
from splits
group by seed
order by seed;

-- Q2: Churn rate by country and gender, for customers under 40 vs 40 and over (filter + aggregation)
select geography, gender, count(*) as customers,
       round(100.0 * avg(exited), 1)                            as churn_pct,
       round(100.0 * avg(exited) filter (where age < 40), 1)  as churn_pct_under_40,
       round(100.0 * avg(exited) filter (where age >= 40), 1) as churn_pct_40_plus
from customers_clean
group by geography, gender
order by churn_pct desc;

-- Q3: Rows stored per dirty version (mean over seeds), joined to the version description
select v.error_type, v.amount, count(distinct d.seed) as seeds,
       count(*) / count(distinct d.seed)                                   as dirty_rows_per_seed,
       sum((d.geography is null or d.gender is null or d.credit_score is null or d.age is null
            or d.tenure is null or d.balance is null or d.num_of_products is null
            or d.has_cr_card is null or d.is_active_member is null
            or d.estimated_salary is null)::int) / count(distinct d.seed)  as rows_with_null_per_seed,
       (count(*) - count(distinct (d.seed, d.customer_id))) / count(distinct d.seed) as extra_copies_per_seed
from customers_dirty d
join versions v using (version_id)
group by v.error_type, v.amount
order by v.error_type, v.amount;

-- Q4: Mean F1 and PR-AUC by error type, amount and cleaning method (results joined to versions)
select v.error_type, v.amount, r.method,
       round(avg(r.f1)::numeric, 3)     as mean_f1,
       round(avg(r.pr_auc)::numeric, 3) as mean_pr_auc,
       count(*)                         as runs
from results r
join versions v using (version_id)
group by v.error_type, v.amount, r.method
order by v.error_type, v.amount, r.method;

-- Q5: Mean change vs the clean baseline of the same model and seed, per error type, method and model
with base as (
  select model, seed, f1, pr_auc from results where version_id is null and method = 'clean'
)
select v.error_type, r.method, r.model,
       round(avg(r.f1 - b.f1)::numeric, 4)         as mean_d_f1,
       round(avg(r.pr_auc - b.pr_auc)::numeric, 4) as mean_d_pr_auc,
       round(min(r.f1 - b.f1)::numeric, 4)         as worst_d_f1
from results r
join versions v using (version_id)
join base b on b.model = r.model and b.seed = r.seed
group by v.error_type, r.method, r.model
order by v.error_type, r.method, r.model;

-- Q6: SQL vs Python cleaning time (one row per cleaning run, so take one model only)
select v.error_type, r.method,
       case when r.method like 'sql%' then 'SQL' when r.method = 'cleanlab_drop' then 'cleanlab + SQL'
            else 'Python' end as engine,
       round(avg(r.clean_secs)::numeric * 1000, 1) as mean_ms,
       round(max(r.clean_secs)::numeric * 1000, 1) as max_ms
from results r
join versions v using (version_id)
where r.model = 'logreg' and r.method <> 'none'
group by v.error_type, r.method
order by v.error_type, engine, r.method;

-- Q7: How well cleanlab found the flipped labels (quarantine joined to dirty and clean rows)
with per_seed as (
  select v.amount, d.seed,
         count(*) filter (where d.exited <> c.exited)                         as flipped,
         count(q.row_id)                                                      as flagged,
         count(*) filter (where q.row_id is not null and d.exited <> c.exited) as flagged_and_flipped
  from customers_dirty d
  join versions v using (version_id)
  join customers_clean c using (customer_id)
  left join customers_quarantine q
         on q.version_id = d.version_id and q.seed = d.seed and q.row_id = d.row_id
        and q.method = 'cleanlab_drop'
  where v.error_type = 'label'
  group by v.amount, d.seed
)
select amount, round(avg(flipped)) as flipped, round(avg(flagged)) as flagged,
       round(avg(flagged_and_flipped::numeric / nullif(flagged, 0)), 3) as precision,
       round(avg(flagged_and_flipped::numeric / flipped), 3)            as recall
from per_seed
group by amount
order by amount;

-- Q8: Quarantined rows by cleaning method and reason
select method, reason, count(*) as rows, count(distinct (version_id, seed)) as dirty_versions
from customers_quarantine
group by method, reason
order by method, reason;

-- Q9: Class make-up of the rows cleanlab flagged, and the churn rate left after dropping them
with per_seed as (
  select v.amount, d.seed,
         avg(d.exited)                                       as train_churn,
         count(q.row_id)                                     as flagged,
         count(q.row_id) filter (where d.exited = 1)         as flagged_labelled_churn,
         count(q.row_id) filter (where c.exited = 1)         as flagged_truly_churn,
         count(*) filter (where q.row_id is null)            as kept,
         avg(d.exited) filter (where q.row_id is null)       as kept_churn
  from customers_dirty d
  join versions v using (version_id)
  join customers_clean c using (customer_id)
  left join customers_quarantine q
         on q.version_id = d.version_id and q.seed = d.seed and q.row_id = d.row_id
        and q.method = 'cleanlab_drop'
  where v.error_type = 'label'
  group by v.amount, d.seed
)
select amount,
       round(100 * avg(train_churn), 1)                                    as train_churn_pct,
       round(avg(flagged))                                                 as flagged,
       round(avg(flagged_labelled_churn))                                  as flagged_labelled_churn,
       round(100 * avg(flagged_labelled_churn::numeric / flagged), 1)      as flagged_labelled_churn_pct,
       round(100 * avg(flagged_truly_churn::numeric / flagged), 1)         as flagged_truly_churn_pct,
       round(avg(kept))                                                    as kept_rows,
       round(100 * avg(kept_churn), 1)                                     as kept_churn_pct
from per_seed
group by amount
order by amount;

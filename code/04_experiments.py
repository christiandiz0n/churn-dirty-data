"""Inject errors into the training data only, clean each dirty version in SQL and in Python,
train the 3 models, and score them on the fixed clean test set. 'amount' = share of training rows hit."""
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lib import (CAT, COLS, FEATURES, INT_COLS, MODELS, NUM, RESULTS, SEEDS, TARGET,
                 connect, load_clean, make_model, score)

MISSING_LEVELS = [0.05, 0.10, 0.20, 0.30]
DUP_LEVELS = [0.05, 0.10, 0.20]
LABEL_LEVELS = [0.02, 0.05, 0.10]
FORMAT_LEVELS = [0.05, 0.10, 0.20]

# messy spellings a real export might contain; every one of them can be mapped back
VARIANTS = {
    "France": ["france", "FRANCE", "France ", " france", "FR", "fr"],
    "Spain": ["spain", "SPAIN", "Spain ", " spain", "ES", "es"],
    "Germany": ["germany", "GERMANY", "Germany ", " germany", "DE", "de"],
    "Female": ["female", "FEMALE", "Female ", "F", "f"],
    "Male": ["male", "MALE", " Male", "M", "m"],
}
# cleaning map, applied after trim + lower case (the Python twin of the SQL CASE below)
FORMAT_MAP = {"france": "France", "fr": "France", "spain": "Spain", "es": "Spain",
              "germany": "Germany", "de": "Germany", "female": "Female", "f": "Female",
              "male": "Male", "m": "Male"}

with connect() as conn:
    clean = load_clean(conn)
    splits = pd.read_sql("select * from splits", conn)
    conn.execute("delete from results where version_id is not null")
    for t in ["customers_dirty", "customers_cleaned", "customers_quarantine", "versions"]:
        conn.execute(f"delete from {t}")


def get_version(conn, etype, mech, amount):
    return conn.execute(
        "insert into versions (error_type, mechanism, amount) values (%s,%s,%s) "
        "on conflict (error_type, mechanism, amount) do update set amount=excluded.amount "
        "returning version_id", (etype, mech, amount)).fetchone()[0]


def inject_missing(train, amount, rng):
    # each hit row gets ONE randomly chosen feature set to NULL
    d = train.copy().reset_index(drop=True)
    d[INT_COLS] = d[INT_COLS].astype("Float64")
    idx = rng.choice(len(d), int(round(amount * len(d))), replace=False)
    cols = rng.choice(FEATURES, len(idx))
    for i, c in zip(idx, cols):
        d.loc[i, c] = pd.NA
    return d


def inject_duplicates(train, amount, rng):
    # exact copies of random rows appended at the end
    d = train.reset_index(drop=True)
    extra = d.iloc[rng.choice(len(d), int(round(amount * len(d))), replace=False)]
    return pd.concat([d, extra], ignore_index=True)


def inject_labels(train, amount, rng):
    # flip exited 0 <-> 1 for random rows (uniform noise, in both directions)
    d = train.copy().reset_index(drop=True)
    idx = rng.choice(len(d), int(round(amount * len(d))), replace=False)
    d.loc[idx, TARGET] = 1 - d.loc[idx, TARGET]
    return d


def inject_format(train, amount, rng):
    # each hit row gets a messy spelling in geography OR gender
    d = train.copy().reset_index(drop=True)
    idx = rng.choice(len(d), int(round(amount * len(d))), replace=False)
    cols = rng.choice(CAT, len(idx))
    for i, c in zip(idx, cols):
        d.loc[i, c] = rng.choice(VARIANTS[d.loc[i, c]])
    return d


INJECT = {"missing": inject_missing, "duplicate": inject_duplicates,
          "label": inject_labels, "format": inject_format}
SEED_OFFSET = {"missing": 0, "duplicate": 7, "label": 13, "format": 19}


def load_dirty(conn, vid, seed, d):
    with conn.cursor().copy(
            "copy customers_dirty (version_id,seed,row_id," + ",".join(COLS) + ") from stdin") as cp:
        for rid, row in enumerate(d[COLS].itertuples(index=False)):
            vals = [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row]
            vals = [int(v) if (c in INT_COLS + [TARGET] and v is not None) else v for c, v in zip(COLS, vals)]
            cp.write_row([vid, seed, rid] + vals)
    # refresh planner statistics after the bulk load; without it the group-median query picks a very slow plan
    conn.execute("analyze customers_dirty")


# column order used by every INSERT into customers_cleaned below
CLEANED_COLS = ("customer_id, credit_score, geography, gender, age, tenure, balance, num_of_products, "
                "has_cr_card, is_active_member, estimated_salary, exited")
DIRTY = "customers_dirty where version_id = %(v)s and seed = %(s)s"

# Fill categoricals with the mode, then numeric NULLs with the median of the same
# (geography, gender) group. percentile_disc returns a real value (the lower median).
SQL_MISSING = f"""
insert into customers_cleaned (version_id, method, seed, row_id, {CLEANED_COLS})
with d as (select * from {DIRTY}),
modes as (
  select (select geography from d where geography is not null group by 1 order by count(*) desc limit 1) g,
         (select gender    from d where gender    is not null group by 1 order by count(*) desc limit 1) ge),
f as (select d.row_id, d.customer_id, d.exited,
             coalesce(d.geography, m.g) geography, coalesce(d.gender, m.ge) gender,
             d.credit_score, d.age, d.tenure, d.balance, d.num_of_products, d.has_cr_card,
             d.is_active_member, d.estimated_salary
      from d cross join modes m),
med as (select geography, gender,
        percentile_disc(0.5) within group (order by credit_score) cs,
        percentile_disc(0.5) within group (order by age) ag,
        percentile_disc(0.5) within group (order by tenure) te,
        percentile_disc(0.5) within group (order by balance) ba,
        percentile_disc(0.5) within group (order by num_of_products) np,
        percentile_disc(0.5) within group (order by has_cr_card) hc,
        percentile_disc(0.5) within group (order by is_active_member) ia,
        percentile_disc(0.5) within group (order by estimated_salary) es
        from f group by geography, gender)
select %(v)s, 'sql_median', %(s)s, f.row_id, f.customer_id,
       coalesce(f.credit_score, med.cs), f.geography, f.gender, coalesce(f.age, med.ag),
       coalesce(f.tenure, med.te), coalesce(f.balance, med.ba), coalesce(f.num_of_products, med.np),
       coalesce(f.has_cr_card, med.hc), coalesce(f.is_active_member, med.ia),
       coalesce(f.estimated_salary, med.es), f.exited
from f join med using (geography, gender)
"""

# keep the first row (lowest row_id) of each customer_id
SQL_DEDUP = f"""
insert into customers_cleaned (version_id, method, seed, row_id, {CLEANED_COLS})
select %(v)s, 'sql_dedup', %(s)s, row_id, {CLEANED_COLS}
from (select *, row_number() over (partition by customer_id order by row_id) rn from {DIRTY}) t
where rn = 1
"""

# TRIM + LOWER, then CASE maps every known spelling; anything left NULL is unmappable
SQL_FORMAT_CTE = f"""
with d as (select *,
  case lower(trim(geography)) when 'france' then 'France' when 'fr' then 'France'
       when 'spain' then 'Spain' when 'es' then 'Spain'
       when 'germany' then 'Germany' when 'de' then 'Germany' end geo,
  case lower(trim(gender)) when 'female' then 'Female' when 'f' then 'Female'
       when 'male' then 'Male' when 'm' then 'Male' end gen
  from {DIRTY})
"""
SQL_FORMAT_QUARANTINE = SQL_FORMAT_CTE + """
insert into customers_quarantine (version_id, method, seed, row_id, reason)
select %(v)s, 'sql_case', %(s)s, row_id, 'unmappable geography/gender' from d where geo is null or gen is null
"""
SQL_FORMAT = SQL_FORMAT_CTE + f"""
insert into customers_cleaned (version_id, method, seed, row_id, {CLEANED_COLS})
select %(v)s, 'sql_case', %(s)s, row_id, customer_id, credit_score, geo, gen, age, tenure, balance,
       num_of_products, has_cr_card, is_active_member, estimated_salary, exited
from d where geo is not null and gen is not null
"""

# rows flagged by cleanlab are already in quarantine; keep everything else
SQL_LABEL = f"""
insert into customers_cleaned (version_id, method, seed, row_id, {CLEANED_COLS})
select %(v)s, 'cleanlab_drop', %(s)s, row_id, {CLEANED_COLS}
from {DIRTY}
  and row_id not in (select row_id from customers_quarantine
                     where version_id = %(v)s and seed = %(s)s and method = 'cleanlab_drop')
"""


def lower_median(s):
    # same value as SQL percentile_disc(0.5): the lower of the two middle values
    return s.quantile(0.5, interpolation="lower")


def python_clean(d, method):
    if method == "none":
        return d
    if method == "py_drop":
        return d.dropna(subset=FEATURES)
    if method in ("py_mean_mode", "py_group_median"):
        o = d.copy()
        for c in CAT:
            o[c] = o[c].fillna(o[c].mode().iloc[0])
        if method == "py_mean_mode":
            for c in NUM:
                o[c] = o[c].fillna(o[c].mean())
                if c in INT_COLS:
                    o[c] = o[c].round()
        else:
            g = o.groupby(CAT)
            for c in NUM:
                o[c] = o[c].fillna(g[c].transform(lower_median))
        return o
    if method == "py_dedup":
        return d.drop_duplicates(subset="customer_id")
    if method == "py_map":
        o = d.copy()
        for c in CAT:
            o[c] = o[c].str.strip().str.lower().map(FORMAT_MAP)
        return o.dropna(subset=CAT)
    raise ValueError(method)


def to_xy(df):
    df = df.copy()
    for c in NUM:
        df[c] = pd.to_numeric(df[c]).astype(float)
    return df[FEATURES].reset_index(drop=True), df[TARGET].astype(int).reset_index(drop=True)


def flag_label_issues(d, seed):
    """Out-of-fold probabilities from gradient boosting, then cleanlab picks likely wrong labels."""
    X, y = to_xy(d)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    proba = cross_val_predict(make_model("grad_boost", seed), X, y, cv=cv, method="predict_proba")
    return find_label_issues(y.values, proba, n_jobs=1)


def fit_score(train, test, seed, vid, method, secs, conn):
    Xtr, ytr = to_xy(train)
    Xte, yte = to_xy(test)
    for m in MODELS:
        r = score(make_model(m, seed).fit(Xtr, ytr), Xte, yte)
        conn.execute(
            "insert into results (version_id, method, model, seed, n_train, f1, precision, recall, roc_auc, pr_auc, "
            "clean_secs) values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (vid, method, m, seed, len(train), r["f1"], r["precision"], r["recall"], r["roc_auc"], r["pr_auc"], secs))


def run_sql(conn, method, vid, seed, dirty):
    """Run one SQL cleaning method; returns (seconds, cleaned rows read back in row_id order)."""
    p = {"v": vid, "s": seed}
    tt = time.perf_counter()
    if method == "sql_median":
        conn.execute(SQL_MISSING, p)
    elif method == "sql_dedup":
        conn.execute(SQL_DEDUP, p)
    elif method == "sql_case":
        conn.execute(SQL_FORMAT_QUARANTINE, p)
        conn.execute(SQL_FORMAT, p)
    elif method == "cleanlab_drop":
        # the flagging itself is Python (cleanlab); the database stores the flags and filters them out
        flags = flag_label_issues(dirty, seed)
        with conn.cursor().copy("copy customers_quarantine (version_id, method, seed, row_id, reason) from stdin") as cp:
            for rid in np.flatnonzero(flags):
                cp.write_row([vid, "cleanlab_drop", seed, int(rid), "label_issue"])
        conn.execute(SQL_LABEL, p)
    secs = time.perf_counter() - tt
    # ORDER BY matters: random forest bootstraps by row position, so row order changes its scores
    cleaned = pd.read_sql("select * from customers_cleaned where version_id=%s and method=%s and seed=%s "
                          "order by row_id", conn, params=(vid, method, seed))
    return secs, cleaned


# SQL methods whose Python twin should give exactly the same training data
TWINS = {"sql_median": "py_group_median", "sql_dedup": "py_dedup", "sql_case": "py_map"}

t0 = time.time()
checks = []
with connect() as conn:
    plan = ([("missing", "random_row", a, ["py_drop", "py_mean_mode", "py_group_median", "sql_median"])
             for a in MISSING_LEVELS] +
            [("duplicate", "exact_copy", a, ["none", "py_dedup", "sql_dedup"]) for a in DUP_LEVELS] +
            [("label", "random_flip", a, ["none", "cleanlab_drop"]) for a in LABEL_LEVELS] +
            [("format", "variant_spelling", a, ["none", "py_map", "sql_case"]) for a in FORMAT_LEVELS])
    vids = {(e, a): get_version(conn, e, mech, a) for e, mech, a, _ in plan}

    for seed in SEEDS:
        s = splits[splits.seed == seed].set_index("customer_id").is_train
        train = clean[clean.customer_id.map(s)].reset_index(drop=True)
        test = clean[~clean.customer_id.map(s)]
        for etype, mech, amount, methods in plan:
            vid = vids[(etype, amount)]
            # one RNG per (seed, error type, amount) so every dirty version can be rebuilt exactly
            rng = np.random.default_rng(1000 * seed + int(amount * 100) + SEED_OFFSET[etype])
            dirty = INJECT[etype](train, amount, rng)
            load_dirty(conn, vid, seed, dirty)
            cleaned_by = {}
            for method in methods:
                if method.startswith("sql") or method == "cleanlab_drop":
                    secs, cleaned = run_sql(conn, method, vid, seed, dirty)
                else:
                    tt = time.perf_counter()
                    cleaned = python_clean(dirty, method)
                    secs = time.perf_counter() - tt
                cleaned_by[method] = cleaned
                fit_score(cleaned, test, seed, vid, method, secs, conn)
            for a, b in TWINS.items():
                if a in cleaned_by:
                    xa, ya = to_xy(cleaned_by[a])
                    xb, yb = to_xy(cleaned_by[b])
                    same = xa.astype(object).equals(xb.astype(object)) and ya.equals(yb)
                    checks.append(dict(sql=a, python=b, amount=amount, seed=seed, identical=same))
        print(f"seed {seed} done, {time.time()-t0:.0f}s elapsed", flush=True)

    out = pd.read_sql("select r.*, v.error_type, v.amount from results r join versions v using (version_id) "
                      "order by r.result_id", conn)
out.to_csv(RESULTS / "experiment_results.csv", index=False)
print("rows in results:", len(out))
ck = pd.DataFrame(checks).groupby(["sql", "python"]).identical.agg(["sum", "size"])
print("\nSQL vs Python cleaned training data identical (versions x seeds):")
print(ck.rename(columns={"sum": "identical", "size": "compared"}).to_string())

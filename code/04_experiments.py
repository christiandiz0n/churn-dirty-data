import io
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lib import FEATURES, INJECT_COLS, MODELS, NUM, CAT, SEEDS, TARGET, connect, make_model, score

COLS = ["customer_id", "surname", "credit_score", "geography", "gender", "age", "tenure", "balance",
        "num_of_products", "has_cr_card", "is_active_member", "estimated_salary", "exited"]
INT_COLS = ["credit_score", "age", "tenure", "num_of_products", "has_cr_card", "is_active_member"]

MISSING_LEVELS = [0.05, 0.10, 0.20, 0.30]
DUP_LEVELS = [0.05, 0.10, 0.20]

with connect() as conn:
    clean = pd.read_sql("select * from customers_clean", conn)
    splits = pd.read_sql("select * from splits", conn)
    conn.execute("delete from results where version_id is not null")
    conn.execute("delete from customers_dirty")
    conn.execute("delete from customers_cleaned")
    conn.execute("delete from customers_quarantine")
    conn.execute("delete from versions")


def get_version(conn, etype, mech, amount):
    return conn.execute(
        "insert into versions (error_type, mechanism, amount, gen_seed) values (%s,%s,%s,0) "
        "on conflict (error_type, mechanism, amount) do update set amount=excluded.amount "
        "returning version_id", (etype, mech, amount)).fetchone()[0]


def inject_missing(train, amount, rng):
    d = train.copy().reset_index(drop=True)
    d[INT_COLS] = d[INT_COLS].astype("Float64")
    idx = rng.choice(len(d), int(round(amount * len(d))), replace=False)
    cols = rng.choice(INJECT_COLS, len(idx))
    for i, c in zip(idx, cols):
        d.loc[i, c] = pd.NA
    return d


def inject_duplicates(train, amount, rng):
    d = train.reset_index(drop=True)
    extra = d.iloc[rng.choice(len(d), int(round(amount * len(d))), replace=False)]
    return pd.concat([d, extra], ignore_index=True)


def load_dirty(conn, vid, d):
    conn.execute("delete from customers_dirty where version_id=%s", (vid,))
    with conn.cursor().copy(
            "copy customers_dirty (version_id,row_id," + ",".join(COLS) + ") from stdin") as cp:
        for rid, row in enumerate(d[COLS].itertuples(index=False)):
            vals = [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row]
            vals = [int(v) if (c in INT_COLS and v is not None) else v for c, v in zip(COLS, vals)]
            cp.write_row([vid, rid] + vals)


SQL_COLS = ",".join(COLS)

SQL_MISSING = f"""
insert into customers_cleaned (version_id, method, seed, row_id, {SQL_COLS.replace('surname,', '')})
with d as (select * from customers_dirty where version_id = %(v)s),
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

SQL_DEDUP = f"""
insert into customers_cleaned (version_id, method, seed, row_id, {SQL_COLS.replace('surname,', '')})
select %(v)s, 'sql_dedup', %(s)s, row_id, customer_id, credit_score, geography, gender, age, tenure,
       balance, num_of_products, has_cr_card, is_active_member, estimated_salary, exited
from (select *, row_number() over (partition by customer_id order by row_id) rn
      from customers_dirty where version_id = %(v)s) t
where rn = 1
"""


def python_clean(d, method):
    if method == "py_drop":
        return d.dropna(subset=FEATURES)
    if method == "py_mean_mode":
        o = d.copy()
        for c in CAT:
            o[c] = o[c].fillna(o[c].mode().iloc[0])
        for c in NUM:
            o[c] = o[c].fillna(o[c].mean())
            if c in INT_COLS:
                o[c] = o[c].round()
        return o
    if method == "py_dedup":
        return d.drop_duplicates(subset="customer_id")
    if method == "none":
        return d
    raise ValueError(method)


def to_xy(df):
    df = df.copy()
    for c in INT_COLS + ["balance", "estimated_salary"]:
        df[c] = pd.to_numeric(df[c]).astype(float)
    return df[FEATURES], df[TARGET].astype(int)


def fit_score(train, test, seed, vid, method, secs, conn, log):
    Xtr, ytr = to_xy(train)
    Xte, yte = to_xy(test)
    for m in MODELS:
        r = score(make_model(m, seed).fit(Xtr, ytr), Xte, yte)
        conn.execute(
            "insert into results (version_id, method, model, seed, n_train, f1, roc_auc, pr_auc, clean_secs) "
            "values (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (vid, method, m, seed, len(train), r["f1"], r["roc_auc"], r["pr_auc"], secs))


t0 = time.time()
with connect() as conn:
    plan = ([("missing", "random_row", a, ["py_drop", "py_mean_mode", "sql_median"]) for a in MISSING_LEVELS] +
            [("duplicate", "exact_copy", a, ["none", "py_dedup", "sql_dedup"]) for a in DUP_LEVELS])
    vids = {(e, a): get_version(conn, e, mech, a) for e, mech, a, _ in plan}

    for seed in SEEDS:
        s = splits[splits.seed == seed].set_index("customer_id").is_train
        train = clean[clean.customer_id.map(s)].reset_index(drop=True)
        test = clean[~clean.customer_id.map(s)]
        for etype, mech, amount, methods in plan:
            vid = vids[(etype, amount)]
            rng = np.random.default_rng(1000 * seed + int(amount * 100) + (0 if etype == "missing" else 7))
            dirty = (inject_missing if etype == "missing" else inject_duplicates)(train, amount, rng)
            load_dirty(conn, vid, dirty)
            for method in methods:
                tt = time.perf_counter()
                if method.startswith("sql"):
                    conn.execute(SQL_MISSING if method == "sql_median" else SQL_DEDUP, {"v": vid, "s": seed})
                    secs = time.perf_counter() - tt
                    cleaned = pd.read_sql(
                        "select * from customers_cleaned where version_id=%s and method=%s and seed=%s",
                        conn, params=(vid, method, seed))
                else:
                    cleaned = python_clean(dirty, method)
                    secs = time.perf_counter() - tt
                fit_score(cleaned, test, seed, vid, method, secs, conn, None)
        print(f"seed {seed} done, {time.time()-t0:.0f}s elapsed", flush=True)

    out = pd.read_sql("select r.*, v.error_type, v.amount from results r join versions v using (version_id)", conn)
out.to_csv(pathlib.Path(__file__).parent.parent / "experiment_results.csv", index=False)
print("rows in results:", len(out))

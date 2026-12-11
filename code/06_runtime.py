"""Run time of SQL vs Pandas cleaning at about 11k, 176k and 1M rows, in two settings, plus the run time figure.
Data = the clean rows copied with new customer_ids; 10% of rows get one NULL and 10% are duplicated.
Setting A: no index, Pandas data already in memory. Setting B: index on (customer_id, row_id) and
Pandas time includes reading the table from PostgreSQL. Each timing is the median of 3 runs."""
import io
import pathlib
import statistics
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lib import COLS, FEATURES, FIGS, INT_COLS, NUM, RESULTS, connect, load_clean

conn = connect()
base = load_clean(conn)


def build(n_target, rng):
    # k copies of the 10k rows, then 10% duplicates on top, so the total is about n_target
    k = max(1, round(n_target / 1.1 / len(base)))
    d = pd.concat([base.assign(customer_id=base.customer_id + i * 10_000_000) for i in range(k)], ignore_index=True)
    d[INT_COLS] = d[INT_COLS].astype("Int64")
    idx = rng.choice(len(d), int(0.10 * len(d)), replace=False)
    cols = rng.choice(FEATURES, len(idx))
    for c in FEATURES:
        d.loc[idx[cols == c], c] = pd.NA
    dup = d.iloc[rng.choice(len(d), int(0.10 * len(d)), replace=False)]
    return pd.concat([d, dup], ignore_index=True)


def load(d):
    conn.execute("drop table if exists rt_dirty")
    conn.execute("create table rt_dirty (row_id int, customer_id int, surname text, geography text, gender text, "
                 "credit_score int, age int, tenure int, balance numeric(12,2), num_of_products int, has_cr_card smallint, "
                 "is_active_member smallint, estimated_salary numeric(12,2), exited smallint)")
    buf = io.StringIO()
    d.assign(row_id=range(len(d)))[["row_id"] + COLS].to_csv(buf, index=False, header=False)
    buf.seek(0)
    with conn.cursor().copy("copy rt_dirty from stdin with csv") as cp:
        while chunk := buf.read(1 << 20):
            cp.write(chunk)
    conn.execute("analyze rt_dirty")


SQL_DEDUP = ("create temp table out_d as select * from (select *, row_number() over "
             "(partition by customer_id order by row_id) rn from rt_dirty) t where rn = 1")
# geography/gender NULLs get the overall mode (France, Male), then numeric NULLs get the group median
SQL_FILL = """create temp table out_f as
with f as (select * , coalesce(geography,'France') g2, coalesce(gender,'Male') ge2 from rt_dirty),
med as (select g2, ge2,
  percentile_disc(0.5) within group (order by credit_score) cs, percentile_disc(0.5) within group (order by age) ag,
  percentile_disc(0.5) within group (order by tenure) te, percentile_disc(0.5) within group (order by balance) ba,
  percentile_disc(0.5) within group (order by num_of_products) np, percentile_disc(0.5) within group (order by has_cr_card) hc,
  percentile_disc(0.5) within group (order by is_active_member) ia, percentile_disc(0.5) within group (order by estimated_salary) es
  from f group by g2, ge2)
select f.row_id, f.customer_id, coalesce(f.credit_score,cs) credit_score, g2 geography, ge2 gender, coalesce(f.age,ag) age,
 coalesce(f.tenure,te) tenure, coalesce(f.balance,ba) balance, coalesce(f.num_of_products,np) num_of_products,
 coalesce(f.has_cr_card,hc) has_cr_card, coalesce(f.is_active_member,ia) is_active_member,
 coalesce(f.estimated_salary,es) estimated_salary, f.exited
from f join med using (g2, ge2)"""


def py_dedup(d):
    return d.drop_duplicates(subset="customer_id")


def py_fill(d):
    o = d.copy()
    o["geography"] = o.geography.fillna("France")
    o["gender"] = o.gender.fillna("Male")
    g = o.groupby(["geography", "gender"])
    for c in NUM:
        o[c] = o[c].fillna(g[c].transform("median"))
    return o


def read_db():
    # what Pandas has to do first when the data lives in the database
    d = pd.read_sql("select * from rt_dirty", conn)
    d[["balance", "estimated_salary"]] = d[["balance", "estimated_salary"]].astype(float)
    return d


def timeit(fn, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def sql_run(q, tbl, fetch=False):
    def f():
        conn.execute(f"drop table if exists {tbl}")
        conn.execute(q)
        if fetch:
            pd.read_sql(f"select * from {tbl}", conn)
    return f


rows = []
for target in [10_000, 180_000, 1_000_000]:
    d = build(target, np.random.default_rng(0))
    load(d)
    n = len(d)
    # both methods must agree on the deduplicated row count
    conn.execute("drop table if exists out_d")
    conn.execute(SQL_DEDUP)
    assert conn.execute("select count(*) from out_d").fetchone()[0] == len(py_dedup(d))
    for setting in ["A_no_index_in_memory", "B_index_read_from_db"]:
        if setting.startswith("B"):
            conn.execute("create index rt_idx on rt_dirty (customer_id, row_id)")
            conn.execute("analyze rt_dirty")
        for task, sq, tb, pf in [("dedup", SQL_DEDUP, "out_d", py_dedup), ("fill_missing", SQL_FILL, "out_f", py_fill)]:
            pandas_fn = (lambda: pf(d)) if setting.startswith("A") else (lambda: pf(read_db()))
            rows.append(dict(setting=setting, rows=n, task=task, method="sql", secs=timeit(sql_run(sq, tb))))
            rows.append(dict(setting=setting, rows=n, task=task, method="sql+fetch", secs=timeit(sql_run(sq, tb, True))))
            rows.append(dict(setting=setting, rows=n, task=task, method="pandas", secs=timeit(pandas_fn)))
    print(f"done {n:,} rows", flush=True)
conn.execute("drop table if exists rt_dirty")

out = pd.DataFrame(rows)
out.to_csv(RESULTS / "runtime_results.csv", index=False)
pd.set_option("display.width", 200)
print(out.pivot_table(index=["task", "rows"], columns=["setting", "method"], values="secs").round(3).to_string())

# run time figure: seconds vs rows on log-log axes, one panel per task
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
style = {("A_no_index_in_memory", "sql"): ("#4C72B0", "-", "SQL, no index"),
         ("A_no_index_in_memory", "pandas"): ("#C44E52", "-", "Pandas, in memory"),
         ("B_index_read_from_db", "sql"): ("#4C72B0", "--", "SQL, with index"),
         ("B_index_read_from_db", "pandas"): ("#C44E52", "--", "Pandas, incl. read from DB")}
for ax, task in zip(axes, ["dedup", "fill_missing"]):
    for (setting, meth), (c, ls, lab) in style.items():
        g = out[(out.task == task) & (out.setting == setting) & (out.method == meth)]
        ax.plot(g.rows, g.secs, color=c, ls=ls, marker="o", label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Rows"); ax.set_title("Deduplicate" if task == "dedup" else "Fill missing (group median)")
axes[0].set_ylabel("Seconds (median of 3)"); axes[0].legend(fontsize=9)
fig.suptitle("Cleaning run time vs number of rows")
fig.tight_layout()
fig.savefig(FIGS / "runtime.png", dpi=160)

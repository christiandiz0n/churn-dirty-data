import io, pathlib, statistics, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lib import FEATURES, connect
R = pathlib.Path(__file__).parent.parent
INT = ["credit_score","age","tenure","num_of_products","has_cr_card","is_active_member"]
NUMC = ["credit_score","age","tenure","balance","num_of_products","has_cr_card","is_active_member","estimated_salary"]
COLS = ["customer_id","surname"] + FEATURES + ["exited"]
conn = connect()
base = pd.read_sql("select * from customers_clean", conn)

def build(n_target, rng):
    k = max(1, round(n_target / 1.1 / len(base)))
    d = pd.concat([base.assign(customer_id=base.customer_id + i * 10_000_000) for i in range(k)], ignore_index=True)
    d[INT] = d[INT].astype("Int64")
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
    buf = io.StringIO(); d.assign(row_id=range(len(d)))[["row_id"] + COLS].to_csv(buf, index=False, header=False)
    buf.seek(0)
    with conn.cursor().copy("copy rt_dirty from stdin with csv") as cp:
        while chunk := buf.read(1 << 20):
            cp.write(chunk)
    conn.execute("analyze rt_dirty")

SQL_DEDUP = "create temp table out_d as select * from (select *, row_number() over (partition by customer_id order by row_id) rn from rt_dirty) t where rn = 1"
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

def py_dedup(d): return d.drop_duplicates(subset="customer_id")
def py_fill(d):
    o = d.copy(); o["geography"] = o.geography.fillna("France"); o["gender"] = o.gender.fillna("Male")
    g = o.groupby(["geography", "gender"])
    for c in NUMC:
        o[c] = o[c].fillna(g[c].transform("median"))
    return o

def timeit(fn, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)
def sql_run(q, tbl):
    def f():
        conn.execute(f"drop table if exists {tbl}"); conn.execute(q)
    return f
def sql_fetch(q, tbl):
    def f():
        conn.execute(f"drop table if exists {tbl}"); conn.execute(q); pd.read_sql(f"select * from {tbl}", conn)
    return f

rows = []
for target in [10_000, 180_000, 1_000_000]:
    d = build(target, np.random.default_rng(0)); load(d)
    n = len(d)
    conn.execute("drop table if exists out_d"); conn.execute(SQL_DEDUP)
    assert conn.execute("select count(*) from out_d").fetchone()[0] == len(py_dedup(d))
    for task, sq, tb, pf in [("dedup", SQL_DEDUP, "out_d", py_dedup), ("fill_missing", SQL_FILL, "out_f", py_fill)]:
        rows.append(dict(rows=n, task=task, method="sql", secs=timeit(sql_run(sq, tb))))
        rows.append(dict(rows=n, task=task, method="sql+fetch", secs=timeit(sql_fetch(sq, tb))))
        rows.append(dict(rows=n, task=task, method="pandas", secs=timeit(lambda: pf(d))))
    print(f"done {n:,} rows", flush=True)
conn.execute("drop table if exists rt_dirty")
out = pd.DataFrame(rows)
out.to_csv(R / "runtime_results.csv", index=False)
print(out.pivot_table(index=["task", "rows"], columns="method", values="secs").round(3).to_string())

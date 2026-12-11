"""Create the schema, load the Kaggle CSV into customers_clean, and store 5 seeded 80/20 splits."""
import io
import pathlib
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lib import ROOT, SEEDS, connect

HERE = pathlib.Path(__file__).parent
CSV = ROOT / "data" / "Churn_Modelling.csv"

df = pd.read_csv(CSV)
df = df.rename(columns={
    "CustomerId": "customer_id", "Surname": "surname", "CreditScore": "credit_score",
    "Geography": "geography", "Gender": "gender", "Age": "age", "Tenure": "tenure",
    "Balance": "balance", "NumOfProducts": "num_of_products", "HasCrCard": "has_cr_card",
    "IsActiveMember": "is_active_member", "EstimatedSalary": "estimated_salary",
    "Exited": "exited"}).drop(columns=["RowNumber"])
assert df.customer_id.is_unique

with connect() as conn:
    conn.execute((HERE / "schema.sql").read_text())
    cols = list(df.columns)
    buf = io.StringIO()
    df[cols].to_csv(buf, index=False, header=False)
    with conn.cursor().copy(f"COPY customers_clean ({', '.join(cols)}) FROM STDIN WITH CSV") as cp:
        cp.write(buf.getvalue())

    # stratified so every test set keeps the 20.4% churn rate; the same test customers are used by every method
    rows = []
    for seed in SEEDS:
        train_ids, test_ids = train_test_split(
            df.customer_id, test_size=0.2, stratify=df.exited, random_state=seed)
        rows += [(seed, int(c), True) for c in train_ids]
        rows += [(seed, int(c), False) for c in test_ids]
    with conn.cursor().copy("COPY splits (seed, customer_id, is_train) FROM STDIN") as cp:
        for r in rows:
            cp.write_row(r)

    n = conn.execute("select count(*) from customers_clean").fetchone()[0]
    s = conn.execute("select seed, count(*) filter (where is_train), count(*) filter (where not is_train) "
                     "from splits group by seed order by seed").fetchall()
    print("customers_clean rows:", n)
    print("splits (seed, train, test):", s)

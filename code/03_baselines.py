import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lib import FEATURES, MODELS, SEEDS, TARGET, connect, make_model, score

with connect() as conn:
    clean = pd.read_sql("select * from customers_clean", conn)
    splits = pd.read_sql("select * from splits", conn)
    conn.execute("delete from results where version_id is null")

rows = []
for seed in SEEDS:
    s = splits[splits.seed == seed].set_index("customer_id").is_train
    tr = clean[clean.customer_id.map(s)]
    te = clean[~clean.customer_id.map(s)]
    dummy = DummyClassifier(strategy="most_frequent").fit(tr[FEATURES], tr[TARGET])
    proba = np.zeros(len(te))
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    rows.append(dict(model="majority", seed=seed, n_train=len(tr),
                     f1=f1_score(te[TARGET], np.zeros(len(te)), zero_division=0),
                     roc_auc=roc_auc_score(te[TARGET], proba),
                     pr_auc=average_precision_score(te[TARGET], proba),
                     accuracy=float((te[TARGET] == 0).mean())))
    for m in MODELS:
        model = make_model(m, seed).fit(tr[FEATURES], tr[TARGET])
        r = score(model, te[FEATURES], te[TARGET])
        r.update(model=m, seed=seed, n_train=len(tr),
                 accuracy=float((model.predict(te[FEATURES]) == te[TARGET]).mean()))
        rows.append(r)

res = pd.DataFrame(rows)
with connect() as conn:
    for r in res.itertuples():
        conn.execute(
            "insert into results (version_id, method, model, seed, n_train, f1, roc_auc, pr_auc) "
            "values (NULL, 'clean', %s, %s, %s, %s, %s, %s)",
            (r.model, r.seed, r.n_train, r.f1, r.roc_auc, r.pr_auc))

summary = res.groupby("model")[["accuracy", "f1", "roc_auc", "pr_auc"]].agg(["mean", "std"]).round(3)
print(summary.to_string())
print("\nchurn prevalence in test sets: %.3f" % (res[res.model == "majority"].pr_auc.mean()))
res.to_csv(pathlib.Path(__file__).parent.parent / "baseline_results.csv", index=False)

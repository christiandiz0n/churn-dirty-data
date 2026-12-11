"""Baselines on the clean data: a majority-class guess and the three models, over 5 seeds."""
import pathlib
import sys

import pandas as pd
from sklearn.dummy import DummyClassifier

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lib import FEATURES, MODELS, RESULTS, SEEDS, TARGET, connect, load_clean, make_model, score

with connect() as conn:
    clean = load_clean(conn)
    splits = pd.read_sql("select * from splits", conn)
    conn.execute("delete from results where version_id is null")

rows = []
for seed in SEEDS:
    s = splits[splits.seed == seed].set_index("customer_id").is_train
    tr = clean[clean.customer_id.map(s)]
    te = clean[~clean.customer_id.map(s)]
    # majority-class guess (always predicts "stayed"), the floor every model has to beat
    models = {"majority": DummyClassifier(strategy="most_frequent")}
    models.update({m: make_model(m, seed) for m in MODELS})
    for name, model in models.items():
        model.fit(tr[FEATURES], tr[TARGET])
        r = score(model, te[FEATURES], te[TARGET])
        r.update(model=name, seed=seed, n_train=len(tr),
                 accuracy=float((model.predict(te[FEATURES]) == te[TARGET]).mean()))
        rows.append(r)

res = pd.DataFrame(rows)
with connect() as conn:
    for r in res.itertuples():
        conn.execute(
            "insert into results (version_id, method, model, seed, n_train, f1, precision, recall, roc_auc, pr_auc) "
            "values (NULL, 'clean', %s, %s, %s, %s, %s, %s, %s, %s)",
            (r.model, r.seed, r.n_train, r.f1, r.precision, r.recall, r.roc_auc, r.pr_auc))

summary = res.groupby("model")[["accuracy", "f1", "precision", "recall", "roc_auc", "pr_auc"]].agg(["mean", "std"]).round(3)
print(summary.to_string())
print("\nchurn prevalence in test sets: %.3f" % (res[res.model == "majority"].pr_auc.mean()))
res[["model", "seed", "n_train", "f1", "precision", "recall", "roc_auc", "pr_auc", "accuracy"]].to_csv(RESULTS / "baseline_results.csv", index=False)

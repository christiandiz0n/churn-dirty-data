"""Cross-validation grouped by customer_id: (1) how much plain K-fold overrates a model when the
training data has duplicates, (2) light tuning of each model with GroupKFold, scored on the test set."""
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lib import FEATURES, MODELS, RESULTS, SEEDS, TARGET, connect, load_clean, make_model, score

GRID = {"logreg": [{"C": c} for c in [0.1, 1.0, 10.0]],
        "random_forest": [{"min_samples_leaf": k} for k in [1, 5, 10]],
        "grad_boost": [{"learning_rate": lr, "max_leaf_nodes": n} for lr in [0.05, 0.1] for n in [15, 31]]}

with connect() as conn:
    clean = load_clean(conn)
    splits = pd.read_sql("select * from splits", conn)

leak, tune = [], []
for seed in SEEDS:
    s = splits[splits.seed == seed].set_index("customer_id").is_train
    train = clean[clean.customer_id.map(s)].reset_index(drop=True)
    test = clean[~clean.customer_id.map(s)]

    # (1) 20% duplicate rows: plain K-fold can put a row and its copy on both sides of a fold
    rng = np.random.default_rng(1000 * seed + 27)
    dup = pd.concat([train, train.iloc[rng.choice(len(train), int(0.2 * len(train)), replace=False)]],
                    ignore_index=True)
    for m in MODELS:
        model = make_model(m, seed)
        kf = cross_val_score(model, dup[FEATURES], dup[TARGET], scoring="average_precision",
                             cv=KFold(5, shuffle=True, random_state=seed)).mean()
        gkf = cross_val_score(model, dup[FEATURES], dup[TARGET], scoring="average_precision",
                              cv=GroupKFold(5), groups=dup.customer_id).mean()
        test_pr = score(make_model(m, seed).fit(dup[FEATURES], dup[TARGET]), test[FEATURES], test[TARGET])["pr_auc"]
        leak.append(dict(seed=seed, model=m, kfold_cv=kf, groupkfold_cv=gkf, test=test_pr))

    # (2) light tuning on the clean training data, choosing by grouped CV PR-AUC
    for m in MODELS:
        cv = [(p, cross_val_score(make_model(m, seed, **p), train[FEATURES], train[TARGET],
                                  scoring="average_precision", cv=GroupKFold(5),
                                  groups=train.customer_id).mean()) for p in GRID[m]]
        best, best_cv = max(cv, key=lambda t: t[1])
        r = score(make_model(m, seed, **best).fit(train[FEATURES], train[TARGET]), test[FEATURES], test[TARGET])
        tune.append(dict(seed=seed, model=m, best_params=str(best), cv_pr_auc=best_cv,
                         test_f1=r["f1"], test_pr_auc=r["pr_auc"]))
    print(f"seed {seed} done", flush=True)

leak, tune = pd.DataFrame(leak), pd.DataFrame(tune)
pd.set_option("display.width", 200)
print("\nPR-AUC WITH 20% DUPLICATES: plain K-fold CV vs GroupKFold CV vs the real test set (mean of 5 seeds)")
print(leak.groupby("model")[["kfold_cv", "groupkfold_cv", "test"]].mean().round(3).to_string())

base = pd.read_csv(RESULTS / "baseline_results.csv").groupby("model")[["f1", "pr_auc"]].mean()
print("\nTUNED (GroupKFold) vs DEFAULT SETTINGS on the clean test set (mean of 5 seeds)")
t = tune.groupby("model")[["test_f1", "test_pr_auc"]].mean()
t["default_f1"] = base.f1
t["default_pr_auc"] = base.pr_auc
print(t.round(3).to_string())
print("\nchosen settings (count over 5 seeds):")
print(tune.groupby(["model", "best_params"]).size().to_string())
leak.to_csv(RESULTS / "cv_leakage_results.csv", index=False)
tune.to_csv(RESULTS / "tuning_results.csv", index=False)

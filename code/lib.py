import psycopg
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DSN = "host=localhost port=5433 user=postgres dbname=churn"

CAT = ["geography", "gender"]
NUM = ["credit_score", "age", "tenure", "balance", "num_of_products",
       "has_cr_card", "is_active_member", "estimated_salary"]
FEATURES = CAT + NUM
TARGET = "exited"
INJECT_COLS = FEATURES


def connect():
    return psycopg.connect(DSN, autocommit=True)


def make_model(name, seed):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), NUM),
    ])
    if name == "logreg":
        clf = LogisticRegression(max_iter=1000)
    elif name == "random_forest":
        clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    elif name == "grad_boost":
        clf = HistGradientBoostingClassifier(random_state=seed)
    else:
        raise ValueError(name)
    return Pipeline([("pre", pre), ("clf", clf)])


def score(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return dict(
        f1=f1_score(y_test, pred, zero_division=0),
        roc_auc=roc_auc_score(y_test, proba),
        pr_auc=average_precision_score(y_test, proba),
    )


MODELS = ["logreg", "random_forest", "grad_boost"]
SEEDS = [0, 1, 2, 3, 4]

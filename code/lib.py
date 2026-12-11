"""Shared helpers: database connection, paths, feature lists, model factory, scoring."""
import pathlib
import warnings

import pandas as pd
import psycopg
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# keep output files clean (pandas warns on every read from a raw psycopg connection)
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figs"

DSN = "host=localhost port=5433 user=postgres dbname=churn"

CAT = ["geography", "gender"]
NUM = ["credit_score", "age", "tenure", "balance", "num_of_products",
       "has_cr_card", "is_active_member", "estimated_salary"]
FEATURES = CAT + NUM
TARGET = "exited"
COLS = ["customer_id", "surname"] + FEATURES + [TARGET]
INT_COLS = ["credit_score", "age", "tenure", "num_of_products", "has_cr_card", "is_active_member"]

MODELS = ["logreg", "random_forest", "grad_boost"]
SEEDS = [0, 1, 2, 3, 4]


def connect():
    return psycopg.connect(DSN, autocommit=True)


def load_clean(conn):
    """Read customers_clean in a fixed order; NUMERIC columns come back as Decimal, so cast to float."""
    df = pd.read_sql("select * from customers_clean order by customer_id", conn)
    df[["balance", "estimated_salary"]] = df[["balance", "estimated_salary"]].astype(float)
    return df


def make_model(name, seed, **params):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", StandardScaler(), NUM),
    ])
    if name == "logreg":
        clf = LogisticRegression(max_iter=1000, **params)
    elif name == "random_forest":
        clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1, **params)
    elif name == "grad_boost":
        clf = HistGradientBoostingClassifier(random_state=seed, **params)
    else:
        raise ValueError(name)
    return Pipeline([("pre", pre), ("clf", clf)])


def score(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return dict(
        f1=f1_score(y_test, pred, zero_division=0),
        precision=precision_score(y_test, pred, zero_division=0),
        recall=recall_score(y_test, pred, zero_division=0),
        roc_auc=roc_auc_score(y_test, proba),
        pr_auc=average_precision_score(y_test, proba),
    )

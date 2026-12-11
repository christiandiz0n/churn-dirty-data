"""EDA straight from PostgreSQL: summary stats, simple significance tests, and the EDA figures."""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lib import FIGS as OUT, connect, load_clean

OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="talk")

with connect() as conn:
    df = load_clean(conn)

print("rows, cols:", df.shape)
print("churn rate: %.1f%%" % (100 * df.exited.mean()))
print("missing cells:", int(df.isna().sum().sum()))
print("duplicate customer_id:", int(df.customer_id.duplicated().sum()))
print("zero balance share: %.1f%%" % (100 * (df.balance == 0).mean()))
print("\nchurn rate by geography (%):\n", (100 * df.groupby("geography").exited.mean()).round(1).to_string())
print("\nchurn rate by gender (%):\n", (100 * df.groupby("gender").exited.mean()).round(1).to_string())
print("\nchurn rate by active member (%):\n", (100 * df.groupby("is_active_member").exited.mean()).round(1).to_string())
print("\nchurn rate by num_of_products (%) and counts:")
g = df.groupby("num_of_products").exited.agg(["mean", "size"])
g["mean"] = (100 * g["mean"]).round(1)
print(g.to_string())
df["age_band"] = pd.cut(df.age, [17, 30, 40, 50, 60, 100], labels=["18-30", "31-40", "41-50", "51-60", "61+"])
print("\nchurn rate by age band (%):\n", (100 * df.groupby("age_band", observed=True).exited.mean()).round(1).to_string())
print("\nmedian age churned vs stayed:", df.groupby("exited").age.median().to_dict())
print("\nbalance zero share by geography (%):\n", (100 * df.groupby("geography").balance.apply(lambda s: (s == 0).mean())).round(1).to_string())
num = ["credit_score", "age", "tenure", "balance", "num_of_products", "has_cr_card",
       "is_active_member", "estimated_salary", "exited"]
corr = df[num].corr()["exited"].drop("exited").sort_values()
print("\ncorrelation with exited:\n", corr.round(3).to_string())

# chi-square test of independence for churn vs each categorical column; Cramer's V gives the effect size
print("\nchi-square tests, churn vs category:")
for c in ["geography", "gender", "is_active_member", "has_cr_card", "num_of_products"]:
    tab = pd.crosstab(df[c], df.exited)
    chi2, p, dof, _ = chi2_contingency(tab)
    v = np.sqrt(chi2 / (len(df) * (min(tab.shape) - 1)))
    ps = f"{p:.2g}" if p > 0 else "<1e-300"  # p underflows to 0 for very large chi2
    print(f"  {c:17s} chi2={chi2:8.1f}  dof={dof}  p={ps}  cramers_v={v:.3f}")

# Mann-Whitney U (no normality assumption) for numeric columns, churned vs stayed
print("\nMann-Whitney U tests, churned vs stayed (medians):")
for c in ["age", "balance", "credit_score", "estimated_salary", "tenure"]:
    a, b = df.loc[df.exited == 1, c], df.loc[df.exited == 0, c]
    p = mannwhitneyu(a, b).pvalue
    print(f"  {c:17s} churned={a.median():10.1f}  stayed={b.median():10.1f}  p={p:.2g}")

# class balance
fig, ax = plt.subplots(figsize=(6, 5))
counts = df.exited.value_counts().sort_index()
ax.bar(["Stayed (0)", "Churned (1)"], counts.values, color=["#4C72B0", "#C44E52"])
for i, v in enumerate(counts.values):
    ax.text(i, v + 80, f"{v:,}\n({100*v/len(df):.1f}%)", ha="center", fontsize=13)
ax.set_ylabel("Customers"); ax.set_ylim(0, counts.max() * 1.18)
ax.set_title("Class balance")
fig.tight_layout(); fig.savefig(OUT / "class_balance.png", dpi=160); plt.close(fig)

# churn rate by age band
fig, ax = plt.subplots(figsize=(7, 5))
r = 100 * df.groupby("age_band", observed=True).exited.mean()
ax.bar(r.index.astype(str), r.values, color="#4C72B0")
for i, v in enumerate(r.values):
    ax.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=13)
ax.axhline(100 * df.exited.mean(), ls="--", color="gray")
ax.set_ylabel("Churn rate (%)"); ax.set_xlabel("Age band"); ax.set_ylim(0, r.max() * 1.2)
ax.set_title("Churn rate by age")
fig.tight_layout(); fig.savefig(OUT / "churn_by_age.png", dpi=160); plt.close(fig)

# churn rate by country and by number of products
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
r = 100 * df.groupby("geography").exited.mean().sort_values()
axes[0].bar(r.index, r.values, color="#4C72B0")
for i, v in enumerate(r.values):
    axes[0].text(i, v + 0.6, f"{v:.0f}%", ha="center", fontsize=13)
axes[0].set_ylabel("Churn rate (%)"); axes[0].set_title("By country"); axes[0].set_ylim(0, r.max() * 1.2)
g = df.groupby("num_of_products").exited.agg(["mean", "size"])
axes[1].bar(g.index.astype(str), 100 * g["mean"], color="#55A868")
for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
    axes[1].text(i, 100 * m + 2, f"{100*m:.0f}%\n(n={n:,})", ha="center", fontsize=11)
axes[1].set_xlabel("Number of products"); axes[1].set_title("By number of products")
axes[1].set_ylim(0, 125)
fig.suptitle("Churn rate by country and by number of products")
fig.tight_layout(); fig.savefig(OUT / "churn_by_geo_products.png", dpi=160); plt.close(fig)

# balance distribution (spike at exactly 0)
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df.balance / 1000, bins=50, color="#8172B3")
z = (df.balance == 0).mean()
ax.set_xlabel("Balance (thousands)"); ax.set_ylabel("Customers")
ax.set_title(f"Balance ({100*z:.0f}% of customers are exactly 0)", fontsize=15)
fig.tight_layout(); fig.savefig(OUT / "balance_hist.png", dpi=160); plt.close(fig)
print("\nfigures written: 4 EDA figures")

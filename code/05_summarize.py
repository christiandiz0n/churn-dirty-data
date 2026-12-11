"""Compare every run to its clean baseline, run paired Wilcoxon tests, and draw the performance-change figure."""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lib import FIGS, RESULTS

pd.set_option("display.width", 200)
ex = pd.read_csv(RESULTS / "experiment_results.csv")
base = pd.read_csv(RESULTS / "baseline_results.csv")
b = base[base.model != "majority"].set_index(["model", "seed"])

# change vs the clean-data score of the SAME model and seed
ex = ex.join(b[["f1", "pr_auc"]].rename(columns={"f1": "f1_clean", "pr_auc": "pr_clean"}), on=["model", "seed"])
ex["d_f1"] = ex.f1 - ex.f1_clean
ex["d_pr"] = ex.pr_auc - ex.pr_clean

print("SEED-TO-SEED SPREAD ON CLEAN DATA (std over 5 seeds):")
print(base[base.model != "majority"].groupby("model")[["f1", "pr_auc"]].std().round(3).to_string())

print("\nMEAN CHANGE vs CLEAN BASELINE (F1, PR-AUC), per model:")
t = ex.groupby(["error_type", "method", "amount", "model"])[["d_f1", "d_pr"]].mean().round(3)
print(t.unstack("model").to_string())

print("\nMEAN n_train:")
print(ex.groupby(["error_type", "method", "amount"]).n_train.mean().round(0).to_string())

print("\nCLEANING SECONDS (mean over seeds):")
print(ex.drop_duplicates(["version_id", "method", "seed"])
        .groupby(["error_type", "method", "amount"]).clean_secs.mean().round(4).to_string())


def wil(a, b, col):
    """Paired Wilcoxon signed-rank test, a vs b; pairs = same version, model and seed."""
    m = ex[ex.method == a].merge(ex[ex.method == b], on=["version_id", "model", "seed"], suffixes=("_a", "_b"))
    diff = m[col + "_a"] - m[col + "_b"]
    if (diff == 0).all():
        return f"identical in all {len(m)} pairs"
    return (f"n={len(m):3d}  mean diff={diff.mean():+.4f}  share identical={(diff == 0).mean():.2f}  "
            f"p={wilcoxon(diff).pvalue:.3g}")


print("\nPAIRED WILCOXON TESTS (mean diff = first minus second):")
pairs = [("sql_median", "py_group_median"), ("sql_median", "py_mean_mode"), ("sql_median", "py_drop"),
         ("sql_dedup", "py_dedup"), ("sql_case", "py_map"),
         ("py_dedup", "none"), ("cleanlab_drop", "none"), ("py_map", "none")]
for a, bb in pairs:
    for col in ["f1", "pr_auc"]:
        print(f"  {a:14s} vs {bb:15s} {col:6s}: {wil(a, bb, col)}")

print("\nWRONG LABELS: test-set precision and recall at the 0.5 threshold (mean of 5 seeds)")
bl = base[base.model != "majority"].assign(method="clean", amount=0.0)
lab = pd.concat([bl, ex[ex.error_type == "label"]])
print(lab.groupby(["model", "amount", "method"])[["precision", "recall", "f1", "pr_auc"]].mean().round(3).to_string())

print("\nH3, RANDOM FOREST vs LOGISTIC REGRESSION: paired difference in the CHANGE vs clean")
print("(positive = random forest lost less), uncleaned dirty data only:")
for et, meth in [("missing", "py_drop"), ("duplicate", "none"), ("label", "none"), ("format", "none")]:
    sub = ex[(ex.error_type == et) & (ex.method == meth)]
    for col in ["d_f1", "d_pr"]:
        m = sub[sub.model == "random_forest"].merge(sub[sub.model == "logreg"], on=["version_id", "seed"])
        diff = m[col + "_x"] - m[col + "_y"]
        p = wilcoxon(diff).pvalue
        print(f"  {et:9s} ({meth:7s}) {col}: n={len(m):2d}  RF mean={m[col + '_x'].mean():+.4f}  "
              f"LR mean={m[col + '_y'].mean():+.4f}  p={p:.3g}")

# performance-change figure: one column per error type, top row F1, bottom row PR-AUC; solid = left dirty, dashed = cleaned
SHOW = {"missing": ("py_drop", "sql_median", "Missing values"),
        "duplicate": ("none", "sql_dedup", "Duplicate rows"),
        "label": ("none", "cleanlab_drop", "Wrong labels"),
        "format": ("none", "sql_case", "Inconsistent formats")}
COLORS = {"logreg": "#4C72B0", "random_forest": "#55A868", "grad_boost": "#C44E52"}
spread = base[base.model != "majority"].groupby("model")[["f1", "pr_auc"]].std().mean()
fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharey="row")
for j, (et, (dirty_m, clean_m, title)) in enumerate(SHOW.items()):
    for i, (col, lab, sp) in enumerate([("d_f1", "Change in F1", spread.f1), ("d_pr", "Change in PR-AUC", spread.pr_auc)]):
        ax = axes[i, j]
        ax.axhspan(-sp, sp, color="lightgray", alpha=0.5, lw=0)
        ax.axhline(0, color="gray", lw=1)
        for meth, ls in [(dirty_m, "-"), (clean_m, "--")]:
            g = ex[(ex.error_type == et) & (ex.method == meth)].groupby(["model", "amount"])[col].mean().unstack("model")
            for m in g.columns:
                ax.plot(100 * g.index, g[m], ls=ls, marker="o", color=COLORS[m])
        if i == 0:
            ax.set_title(f"{title}\nsolid: {dirty_m}, dashed: {clean_m}", fontsize=11)
        else:
            ax.set_xlabel("% of training rows affected")
        if j == 0:
            ax.set_ylabel(lab)
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=c, marker="o", label=m) for m, c in COLORS.items()]
handles += [Line2D([], [], color="black", ls="-", label="left dirty (missing: rows dropped)"),
            Line2D([], [], color="black", ls="--", label="cleaned")]
fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=10, frameon=False)
fig.suptitle("Change vs the clean-data score (mean of 5 seeds). Gray band = clean seed-to-seed std.",
             fontsize=12)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(FIGS / "performance_change.png", dpi=160)
print("\nfigure written: performance_change.png")

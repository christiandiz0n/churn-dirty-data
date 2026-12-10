import pathlib, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon
R = pathlib.Path(__file__).parent.parent
ex = pd.read_csv(R / "experiment_results.csv")
base = pd.read_csv(R / "baseline_results.csv")
b = base[base.model != "majority"].set_index(["model", "seed"])
ex = ex.join(b[["f1", "pr_auc"]].rename(columns={"f1": "f1_clean", "pr_auc": "pr_clean"}), on=["model", "seed"])
ex["d_f1"] = ex.f1 - ex.f1_clean
ex["d_pr"] = ex.pr_auc - ex.pr_clean
pd.set_option("display.width", 200)
t = ex.groupby(["error_type", "method", "amount", "model"])[["d_f1", "d_pr"]].mean().round(3)
print("MEAN CHANGE vs CLEAN BASELINE (F1, PR-AUC), per model:")
print(t.unstack("model").to_string())
print("\nMEAN n_train:")
print(ex.groupby(["error_type", "method", "amount"]).n_train.mean().round(0).to_string())
print("\nCLEANING SECONDS (mean over seeds):")
print(ex.drop_duplicates(["version_id", "method", "seed"]).groupby(["error_type", "method", "amount"]).clean_secs.mean().round(4).to_string())
def wil(a, b, col):
    k = ["version_id", "model", "seed"]
    m = ex[ex.method == a].merge(ex[ex.method == b], on=k, suffixes=("_a", "_b"))
    diff = m[col + "_a"] - m[col + "_b"]
    p = wilcoxon(diff).pvalue if (diff != 0).any() else float("nan")
    return len(m), diff.mean(), (diff == 0).mean(), p
for a, bb in [("sql_median", "py_mean_mode"), ("sql_dedup", "py_dedup")]:
    for col in ["f1", "pr_auc"]:
        n, md, z, p = wil(a, bb, col)
        print(f"\nWilcoxon {a} vs {bb} on {col}: n={n}, mean diff={md:.4f}, share identical={z:.2f}, p={p:.3g}")
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, et in zip(axes, ["missing", "duplicate"]):
    for (m, meth), g in ex[ex.error_type == et].groupby(["model", "method"]):
        pass
    g = ex[ex.error_type == et].groupby(["model", "amount"]).d_pr.mean().unstack("model")
    for m in g.columns:
        ax.plot(100 * g.index, g[m], marker="o", label=m)
    ax.axhline(0, color="gray", ls="--")
    ax.set_title("Missing values (avg over cleaning methods)" if et == "missing" else "Duplicate rows (avg over cleaning methods)", fontsize=12)
    ax.set_xlabel("% of training rows affected")
axes[0].set_ylabel("Change in PR-AUC vs clean"); axes[0].legend()
fig.suptitle("Fig 5. Change in PR-AUC after cleaning, vs the clean-data score")
fig.tight_layout(); fig.savefig(R / "figs" / "fig5_prelim_results.png", dpi=160)
ex.to_csv(R / "experiment_results_with_deltas.csv", index=False)

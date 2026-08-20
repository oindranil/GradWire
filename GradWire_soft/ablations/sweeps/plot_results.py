import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Load results
# ============================================================

df = pd.read_csv("d:/tmp/results_lambda_sweep.csv")

# ============================================================
# Fairness metric
# ============================================================

df["fairness"] = np.sqrt(
    df["D_sp"]**2 +
    df["D_eo"]**2
)

# ============================================================
# Scenarios to plot
# ============================================================

scenarios = [
#    ("german", "appnp"),
#    ("german", "gcn"),
    ("german", "sage"),
    ("credit", "appnp"),
#    ("credit", "gcn"),
#    ("credit", "sage"),
#    ("bail", "appnp"),
    ("bail", "gcn"),
#    ("bail", "sage")
]

# ============================================================
# Utility metric
# ============================================================

df["utility"] = (
    df["Acc"] +
    df["F1"]
) / 2.0

# ============================================================
# Two subplots
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(10, 4)
)

ax_util = axes[0]
ax_fair = axes[1]

markers = {
    ("german", "appnp"): "^",
    ("german", "gcn"):   "s",
    ("german", "sage"):  "o",
    ("credit", "appnp"): "X",
    ("credit", "gcn"):   "D",
    ("credit", "sage"):  "P",
    ("bail", "appnp"):   "v",
    ("bail", "gcn"):     "*",
    ("bail", "sage"):    "<",
}

for dataset, model in scenarios:

    sub = df[
        (df["dataset"] == dataset) &
        (df["model"] == model)
    ].copy()

    sub = sub.sort_values("lambda_fair")

    label = f"{dataset.upper()}-{model.upper()}"

    # ---------------- Utility ----------------

    ax_util.plot(
        sub["lambda_fair"],
        sub["utility"],
        marker=markers[(dataset, model)],
        linewidth=2,
        markersize=6,
        label=label
    )

    # ---------------- Fairness ----------------

    ax_fair.plot(
        sub["lambda_fair"],
        sub["fairness"],
        marker=markers[(dataset, model)],
        linewidth=2,
        markersize=6,
        label=label
    )

# ============================================================
# Utility subplot
# ============================================================

ax_util.set_xscale("log")
ax_util.set_xlabel(r"$\lambda_{fair}$", fontsize=16)
ax_util.set_ylabel("Utility", fontsize=16)
ax_util.set_title("Utility", fontsize=18)
ax_util.grid(True, alpha=0.3)
ax_util.tick_params(axis="both", labelsize=15)

# ============================================================
# Fairness subplot
# ============================================================

ax_fair.set_xscale("log")
ax_fair.set_xlabel(r"$\lambda_{fair}$", fontsize=16)
ax_fair.set_ylabel("Fairness", fontsize=16)
ax_fair.set_title("Fairness", fontsize=18)
ax_fair.grid(True, alpha=0.3)
ax_fair.tick_params(axis="both", labelsize=15)

# ============================================================
# Single legend for whole figure
# ============================================================

handles, labels = ax_util.get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.1),
    ncol=3,
    prop={"size": 14, "weight": "bold"}
)

plt.tight_layout()

plt.savefig(
    "d:/tmp/lambda_sensitivity.pdf",
    bbox_inches="tight",
    dpi=600
)

plt.show()
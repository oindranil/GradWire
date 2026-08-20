import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Load spreadsheet
# ============================================================

FILE = r"d:/tmp/perf dashboard.xlsx"

df_raw = pd.read_excel(
    FILE,
    sheet_name="ablations",
    header=None
)

# ============================================================
# Convert dashboard layout to tidy dataframe
# ============================================================

records = []

dataset_cols = {
    "bail":   (1, 4),
    "credit": (5, 8),
    "german": (9, 12)
}

blocks = {
    "gcn":   0,
    "appnp": 7,
    "sage":  14
}

for model, start_row in blocks.items():

    methods = df_raw.iloc[start_row+2:start_row+6, 0].tolist()

    for dataset, (c1, c2) in dataset_cols.items():

        for r, method in enumerate(methods):

            row = start_row + 2 + r

            acc = float(df_raw.iloc[row, c1])
            f1  = float(df_raw.iloc[row, c1+1])
            sp  = float(df_raw.iloc[row, c1+2])
            eo  = float(df_raw.iloc[row, c1+3])

            records.append([
                dataset,
                model,
                method,
                acc,
                f1,
                sp,
                eo
            ])

df = pd.DataFrame(
    records,
    columns=[
        "dataset",
        "model",
        "method",
        "acc",
        "f1",
        "sp",
        "eo"
    ]
)

# ============================================================
# Fix percentage values accidentally stored as 87.75 etc.
# ============================================================

for col in ["acc", "f1", "sp", "eo"]:
    df.loc[df[col] > 1.0, col] /= 100.0

# ============================================================
# Pareto coordinates
# ============================================================

df["utility"] = (df["acc"] + df["f1"]) / 2.0

df["fairness"] = np.sqrt(
    df["sp"]**2 +
    df["eo"]**2
)

# ============================================================
# Plot settings
# ============================================================

datasets = ["bail", "credit", "german"]
models = ["appnp", "gcn", "sage"]

markers = {
    "Ours": "o",
    "CF": "^",
    "Hard rewire": "s",
    "No fairness": "X"
}

colors = {
    "Ours": "red",
    "CF": "blue",
    "Hard rewire": "green",
    "No fairness": "black"
}

method_order = [
    "No fairness",
    "CF",
    "Hard rewire",
    "Ours"
]

# ============================================================
# Create figure
# ============================================================

fig, axes = plt.subplots(
    3, 3,
    figsize=(12,9)
)
for ax in axes.flat:
    ax.tick_params(axis='both', labelsize=12)
    
for r, dataset in enumerate(datasets):

    for c, model in enumerate(models):

        ax = axes[r, c]

        sub = df[
            (df["dataset"] == dataset) &
            (df["model"] == model)
        ].copy()

        sub["method"] = pd.Categorical(
            sub["method"],
            categories=method_order,
            ordered=True
        )

        sub = sub.sort_values("method")

        for _, row in sub.iterrows():

            ax.scatter(
                row["fairness"],
                row["utility"],
                marker=markers[row["method"]],
                color=colors[row["method"]],
                s=140
            )


        ax.set_title(
            f"{dataset.upper()} - {model.upper()}",
            fontsize=18
        )

        ax.set_xlabel("Fairness", fontsize=18)
        ax.set_ylabel("Utility", fontsize=18)

        ax.set_xlim(0.0, 0.2)
        ax.set_ylim(0.7, 1.0)
        ax.set_xticks([0.0, 0.1, 0.2])
        ax.set_yticks([0.50, 0.75, 1.00])
        if dataset == "credit" and model == "appnp":
            ax.set_xlim(0.0, 0.02)
            ax.set_xticks([0.0, 0.01, 0.02])


        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=11)

# ============================================================
# Legend
# ============================================================

handles = []

for method in method_order:
    handles.append(
        plt.Line2D(
            [],
            [],
            marker=markers[method],
            color=colors[method],
            linestyle='',
            markersize=8,
            label=method
        )
    )

fig.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.03),
    ncol=4,
    prop={"size": 20, "weight": "bold"}

)


plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    "d:/tmp/pareto_dashboard.pdf",
    bbox_inches="tight",
    dpi=300
)

plt.show()
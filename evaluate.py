from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
CURVE_EPOCH = 3


def plot_learning_curve():
    results = pd.read_csv(REPORTS_DIR / "results.csv")
    curve_rows = results[results["epoch"].isna() | results["epoch"].eq(CURVE_EPOCH)]
    summary = (
        curve_rows.groupby(["method", "training_size"])["validation_accuracy"]
        .agg(mean="mean", minimum="min", maximum="max", runs="count")
        .reset_index()
    )
    if len(summary) != 12 or not summary["runs"].eq(3).all():
        raise ValueError("Expected four methods, three sample sizes, and three seeds.")

    fig, ax = plt.subplots(figsize=(9, 5))
    for method, rows in summary.groupby("method"):
        sizes = rows["training_size"].to_numpy()
        mean = rows["mean"].to_numpy() * 100
        minimum = rows["minimum"].to_numpy() * 100
        maximum = rows["maximum"].to_numpy() * 100

        ax.errorbar(
            sizes,
            mean,
            yerr=[mean - minimum, maximum - mean],
            marker="o",
            capsize=4,
            label=method,
        )

    ax.set(
        title=f"Ticket classification learning curve (DistilBERT epoch {CURVE_EPOCH})",
        xlabel="Number of training tickets",
        ylabel="Validation accuracy (%)",
        xticks=sorted(summary["training_size"].unique()),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "learning_curve.png", dpi=180)
    plt.close(fig)

    for column in ["mean", "minimum", "maximum"]:
        summary[column] = summary[column].map("{:.2%}".format)
    print(summary.to_string(index=False))
    print("\nSaved reports/learning_curve.png")


if __name__ == "__main__":
    plot_learning_curve()

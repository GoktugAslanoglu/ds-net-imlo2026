"""Plot archived or freshly generated held-out recovery results."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CONDITIONS = {
    "clean": "Clean",
    "in_range_offsets_0.75": "Offsets\n0.75",
    "strong_offsets_1.5": "Offsets\n1.5",
    "localized_bump": "Localized\nbump",
    "valid_axis_signal": "Preserve\naxis signal",
}
MODELS = {
    "Identity": "#9c9c9c",
    "Two-way mean": "#4a4a4a",
    "Direct DS (fixed)": "#da9236",
    "Plain CNN": "#54708a",
    "Mean CNN": "#008472",
    "DS CNN": "#b84865",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("results/offset_recovery/summary.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/offset_recovery/held_out_mse.png"))
    args = parser.parse_args()
    with args.summary.open(newline="", encoding="utf-8") as file:
        rows = {(row["model"], row["condition"]): row for row in csv.DictReader(file)}
    fig, ax = plt.subplots(figsize=(6.5, 3.65), layout="constrained")
    width = 0.125
    for index, (model, color) in enumerate(MODELS.items()):
        values = [rows[model, key] for key in CONDITIONS]
        x = [i + (index - 2.5) * width for i in range(len(CONDITIONS))]
        mse = [float(row["mse_mean"]) for row in values]
        sd = [float(row["mse_sample_sd"] or 0) for row in values]
        ax.bar(x, mse, width, yerr=sd, color=color, label=model, capsize=1.8, zorder=3)
    ax.set_yscale("symlog", linthresh=0.001)
    ax.set_ylim(0, 3)
    ax.set_xticks(range(len(CONDITIONS)), list(CONDITIONS.values()))
    ax.set_ylabel("Held-out mean squared error")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 1.23))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=225)


if __name__ == "__main__":
    main()

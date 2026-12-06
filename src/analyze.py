import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from dataset import DEFAULT_DATA_ROOT, STYLES, STYLE_INDEX, FashionDataset
from metrics import classification_metrics
from model import EXPERIMENTS
from training import DEFAULT_OUTPUT


COLORS = {1: "#1e63a7", 2: "#1e63a7", 3: "#17806a", 4: "#b45819", 5: "#98549d"}
COMPARISON_METRICS = ("accuracy", "macro_f1", "mae", "rmse", "acc_at_1")
BASELINE_EPOCH = 30


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_curves(output, runs, metric, label, filename, *, percentage=False):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4), sharey=True, layout="constrained")
    observed = []
    last_epoch = max(int(rows[-1]["epoch"]) for rows, _ in runs.values())
    for split, title, axis in zip(("train", "test"), ("Training set", "Test set"), axes):
        for exp, (rows, _) in runs.items():
            name = f"{split}_{metric}"
            if not rows[-1][name]:
                continue
            epochs = [int(row["epoch"]) for row in rows]
            values = [float(row[name]) for row in rows]
            observed.extend(values)
            axis.plot(epochs, values, lw=1.9, color=COLORS[exp], label=f"Exp {exp} · {EXPERIMENTS[exp]}")
            axis.scatter(epochs[-1], values[-1], color=COLORS[exp], s=15, zorder=3)
        axis.set(title=title, xlabel="Epoch")
        if last_epoch > BASELINE_EPOCH:
            axis.axvline(BASELINE_EPOCH, color="#72909e", linewidth=1, linestyle="--")
            axis.text(BASELINE_EPOCH, 0.97, f" Epoch {BASELINE_EPOCH}",
                      transform=axis.get_xaxis_transform(), va="top", fontsize=9, color="#476170")
        axis.grid(axis="y", color="#dce3e9", alpha=0.75)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(label)
    if percentage:
        low = max(0, np.floor((min(observed) - 0.01) * 20) / 20)
        high = min(1, np.ceil((max(observed) + 0.01) * 20) / 20)
        axes[0].set_ylim(low, high)
        axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    elif axes[0].get_ylim()[0] < 0:
        axes[0].set_ylim(bottom=0)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(output / filename, dpi=180)
    plt.close(fig)


def plot_confusion(output, matrix):
    support = matrix.sum(axis=1, keepdims=True)
    shares = np.divide(matrix, support, out=np.zeros_like(matrix, dtype=float), where=support > 0)
    fig, axis = plt.subplots(figsize=(7.4, 6.1), layout="constrained")
    image = axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    axis.set(
        title="Exp 3 · Test confusion matrix",
        xlabel="Predicted style", ylabel="True style",
        xticks=range(len(STYLES)), yticks=range(len(STYLES)),
        xticklabels=STYLES, yticklabels=STYLES,
    )
    axis.tick_params(axis="x", labelrotation=35)
    for (row, col), count in np.ndenumerate(matrix):
        color = "white" if shares[row, col] >= 0.55 else "#162c3e"
        axis.text(col, row, str(count), ha="center", va="center", color=color)
    bar = fig.colorbar(image, ax=axis, shrink=0.85, label="Share of true class")
    bar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.savefig(output / "confusion_exp3.png", dpi=180)
    plt.close(fig)


def plot_data_distribution(output, data_root):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4), layout="constrained")
    width = 0.39
    for offset, split, color in ((-width / 2, "train", "#1e63a7"), (width / 2, "test", "#17806a")):
        samples = FashionDataset(data_root, split).samples
        styles = np.bincount([style for _, style, _ in samples], minlength=len(STYLES))
        scores = np.bincount([int(score) for _, _, score in samples], minlength=11)[1:]
        for axis, counts in zip(axes, (styles, scores)):
            axis.bar(np.arange(len(counts)) + offset, counts / len(samples), width, color=color, label=split.title())
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            axis.grid(axis="y", color="#dce3e9", alpha=0.75)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0].set(title="Style distribution", ylabel="Share of split", xticks=range(len(STYLES)), xticklabels=STYLES)
    axes[0].tick_params(axis="x", labelrotation=35)
    axes[1].set(title="Fashion score distribution", xlabel="Score", xticks=range(10), xticklabels=range(1, 11))
    axes[1].legend(frameon=False)
    fig.savefig(output / "data_distribution.png", dpi=180)
    plt.close(fig)


def make_results(output, data_root):
    runs = {}
    for exp in EXPERIMENTS:
        directory = output / f"exp{exp}"
        if (directory / "run.json").is_file():
            metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
            rows = read_csv(directory / "metrics.csv")
            if len(rows) != metadata["epochs"] or int(rows[-1]["epoch"]) != metadata["epochs"]:
                raise ValueError(f"Incomplete metrics: {directory / 'metrics.csv'}")
            runs[exp] = rows, metadata
    if not runs:
        raise ValueError(f"No completed experiments in {output}")

    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("experiment", "model", "epoch", *COMPARISON_METRICS, "parameters", "seconds"))
        for exp, (rows, metadata) in runs.items():
            final = rows[-1]
            writer.writerow((exp, EXPERIMENTS[exp], final["epoch"],
                             *(final[f"test_{key}"] for key in COMPARISON_METRICS),
                             metadata["parameters"], metadata["seconds"]))

    with (output / "per_style.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("experiment", "style", "support", "precision", "recall", "f1"))
        for exp, (rows, _) in runs.items():
            if not rows[-1]["test_accuracy"]:
                continue
            predictions = read_csv(output / f"exp{exp}" / "test_predictions.csv")
            targets = np.array([STYLE_INDEX[row["style"]] for row in predictions])
            classes = np.array([STYLE_INDEX[row["predicted_style"]] for row in predictions])
            _, matrix, per_style = classification_metrics(targets, classes)
            writer.writerows((exp, style, *values) for style, values in per_style.items())
            if exp == 3:
                plot_confusion(output, matrix)
                with (output / "confusion_exp3.csv").open("w", newline="", encoding="utf-8") as matrix_file:
                    matrix_writer = csv.writer(matrix_file)
                    matrix_writer.writerow(("true / predicted", *STYLES))
                    matrix_writer.writerows((style, *counts) for style, counts in zip(STYLES, matrix))

    curves = (
        ("accuracy", "Style accuracy", "accuracy.png", True),
        ("acc_at_1", "Score Acc@1", "acc_at_1.png", True),
        ("cross_entropy", "Style cross-entropy", "cross_entropy.png", False),
        ("mse", "Normalized score MSE", "score_mse.png", False),
    )
    for metric, label, filename, percentage in curves:
        if any(rows[-1][f"test_{metric}"] for rows, _ in runs.values()):
            plot_curves(output, runs, metric, label, filename, percentage=percentage)
    plot_data_distribution(output, data_root)
    print(f"Saved the final comparison, per-style metrics and figures to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize completed Fashion10k experiments.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "fashion10k")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    make_results(args.output_dir, args.data_root)

import argparse
import json
import shutil
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from records import read_csv, write_csv
from settings import DEFAULT_CONFIG, DEFAULT_OUTPUT, SCORE_METRICS, load_experiments


SUMMARY_METRICS = (*SCORE_METRICS, "objective", "formal_recall", "sports_recall", "hard_accuracy",
                   "low_mae", "high_mae", "predicted_score_std", "selected_epoch", "seconds", "peak_allocated_mib")


def collect(path, split, group_names):
    runs, styles, history, predictions, choices = [], [], [], [], {}
    for directory in sorted(path.glob("*/seed-*/run.json")):
        run = json.loads(directory.read_text(encoding="utf-8"))
        name, seed = run["variant"], run["seed"]
        context = {"split": split, "variant": name, "seed": seed}
        for row in read_csv(directory.parent / "per_style.csv"):
            styles.append({**context, **row})
        for phase, metrics in (("supervised", "metrics.csv"), ("pretrain", "pretrain/metrics.csv")):
            metric_path = directory.parent / metrics
            if metric_path.is_file():
                history.extend({**context, "phase": phase, **row} for row in read_csv(metric_path))
        if split == "test":
            predictions.extend({**context, **row} for row in read_csv(directory.parent / "predictions.csv"))
        run["groups"] = group_names.get(name, "")
        run["config"] = json.dumps(run["config"], separators=(",", ":"))
        runs.append(run)
        choices.setdefault(name, []).append(run)

    summaries = []
    for name, variants in choices.items():
        first = variants[0]
        row = {
            "variant": name, "groups": first["groups"], "n": len(variants),
            "parameters": first["parameters"], "trainable_parameters": first["trainable_parameters"],
            "inference_macs": first["inference_macs"],
        }
        for metric in SUMMARY_METRICS:
            values = [run[metric] for run in variants if run.get(metric) is not None]
            row[metric] = mean(values) if values else None
            row[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(row)
    summaries.sort(key=lambda row: row["objective"], reverse=True)
    return runs, summaries, styles, history, predictions


def plot_validation(path, rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, max(5, 0.26 * len(rows) + 1.1)), sharey=True, layout="constrained")
    positions = range(len(rows))
    for axis, key, label in zip(axes, ("macro_f1", "mae"), ("Macro-F1 ↑", "MAE ↓ (points)")):
        axis.errorbar([row[key] for row in rows], positions, xerr=[row[f"{key}_sd"] or 0 for row in rows],
                      fmt="o", color="#276189", capsize=2.5, markersize=4)
        axis.set_xlabel(label)
        axis.grid(axis="x", color="#d7e1e7")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(positions, [row["variant"] for row in rows])
    axes[0].invert_yaxis()
    fig.suptitle("Fashion10k validation  ·  mean ± sample SD")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_curves(path, history, variants, measurements):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), layout="constrained")
    for name in variants:
        rows = [row for row in history if row["variant"] == name and row["phase"] == "supervised"]
        epochs = sorted({int(row["epoch"]) for row in rows})
        for axis, (key, _) in zip(axes, measurements):
            if epochs:
                axis.plot(epochs, [
                    mean(float(row[key]) for row in rows if int(row["epoch"]) == epoch) for epoch in epochs
                ], label=name)
    for axis, (key, title) in zip(axes, measurements):
        axis.set(xlabel="Epoch", ylabel=title)
        axis.grid(color="#d7e1e7", alpha=0.65)
        axis.spines[["top", "right"]].set_visible(False)
        if key.endswith("macro_f1"):
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0].legend(frameon=False, ncols=2, fontsize=8)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Collect tables and plots for the Fashion10k report.")
    parser.add_argument("--runs", type=Path, default=DEFAULT_OUTPUT / "fashion10k")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups, _ = load_experiments(args.config)
    memberships = {name: ",".join(group for group, names in groups.items() if name in names)
                   for name in {name for names in groups.values() for name in names}}
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test"):
        runs, summaries, styles, history, predictions = collect(args.runs / split, split, memberships)
        if not runs:
            continue
        write_csv(args.output / f"{split}_runs.csv", runs)
        write_csv(args.output / f"{split}_comparison.csv", summaries)
        write_csv(args.output / f"{split}_per_style.csv", styles)
        write_csv(args.output / f"{split}_history.csv", history)
        write_csv(args.output / f"{split}_predictions.csv", predictions)
        if split == "validation":
            plot_validation(args.output / "validation_tradeoffs.png", summaries)
            recorded = {row["variant"] for row in summaries}
            if recorded.intersection(set(groups.get("depth", ())) - {"cnn4"}):
                plot_curves(
                    args.output / "depth_curves.png", history,
                    ("cnn4", "depth7", "depth12", "depth16", "depth12_bn", "depth12_res"),
                    (("train_cross_entropy", "Training cross-entropy"), ("validation_macro_f1", "Validation Macro-F1")),
                )
            if recorded.intersection(groups.get("vit", ())):
                plot_curves(
                    args.output / "vit_curves.png", history, groups["vit"],
                    (("validation_macro_f1", "Validation Macro-F1"), ("validation_mae", "Validation MAE (points)")),
                )
    if (args.runs / "batch_benchmark.csv").is_file():
        shutil.copyfile(args.runs / "batch_benchmark.csv", args.output / "batch_benchmark.csv")


if __name__ == "__main__":
    main()

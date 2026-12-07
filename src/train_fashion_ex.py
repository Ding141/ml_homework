import argparse
import time

import torch
from torch.utils.data import Subset

from dataset import FashionDataset, stratified_indices
from metrics import write_classification
from model import OutfitModel, resnet18_backbone
from records import read_csv, write_csv, write_json, write_predictions
from settings import DEFAULT_OUTPUT, EXPANDED_DATA_ROOT, LEARNING_RATE, SEED
from training import (
    cache_split, configure_device, fit_model, parse_training_args, run_epoch, save_weights,
)


EXPERIMENT = 5
BACKBONES = {"cnn": "Four-layer CNN", "resnet18": "ResNet-18"}


def make_model(backbone):
    model = OutfitModel(EXPERIMENT)
    if backbone == "resnet18":
        model.backbone = resnet18_backbone()
    return model


def load_splits(root, device, workers):
    train = FashionDataset(root, "train")
    if (root / "validation.csv").is_file():
        validation = FashionDataset(root, "validation")
    else:
        training_rows, validation_rows = stratified_indices([style for _, style, _ in train.samples], SEED)
        train, validation = Subset(train, training_rows), Subset(train, validation_rows)
    test = FashionDataset(root, "test")
    return (
        cache_split(train, device, workers),
        cache_split(validation, device, workers),
        cache_split(test, device, workers),
        test,
    )


def fit(backbone, training, validation, test, test_dataset, args, device, amp):
    directory = args.output_dir / backbone
    torch.manual_seed(SEED)
    model = make_model(backbone).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, fused=device.type == "cuda")
    training_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"{BACKBONES[backbone]} | random initialization | batch={args.batch_size}", flush=True)
    fitted = fit_model(
        model, optimizer, training, directory, args.epochs, amp,
        evaluation=validation, patience=args.patience, min_epochs=12, batch_size=args.batch_size,
    )
    save_weights(directory / "selected.pt", model, fitted.epoch, backbone=backbone)
    measured, predictions = run_epoch(model, test, amp, batch_size=args.batch_size)
    write_predictions(directory / "test_predictions.csv", test_dataset, args.data_root, predictions)
    write_classification(directory, test[1].cpu().numpy(), predictions["style"])
    summary = {
        "dataset": args.data_root.name, "backbone": backbone, "selected_epoch": fitted.epoch,
        "epochs_run": fitted.epochs_run, "batch_size": args.batch_size, "train_images": len(training[0]),
        "validation_images": len(validation[0]), "test_images": len(test[0]),
        **{key: float(value) for key, value in measured.items()},
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "seconds": round(time.perf_counter() - training_start, 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else None,
    }
    write_json(directory / "run.json", {
        **summary, "seed": SEED, "optimizer": "Adam", "learning_rate": LEARNING_RATE,
        "initialization": "random", "experiment": EXPERIMENT,
        "selection": "validation macro_f1 - mae / 9",
        "precision": "bf16 autocast" if amp else "float32",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
    })
    print(f"  {backbone} test at epoch {fitted.epoch}  "
          + "  ".join(f"{name}={value:.4f}" for name, value in measured.items()), flush=True)
    return summary


def plot_history(output, summaries):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    panels = (
        ("train_accuracy", "Training Accuracy"), ("validation_accuracy", "Validation Accuracy"),
        ("train_acc_at_1", "Training Acc@1"), ("validation_acc_at_1", "Validation Acc@1"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharey="row", layout="constrained")
    for summary in summaries:
        name = summary["backbone"]
        rows = read_csv(output / name / "metrics.csv")
        epoch = summary["selected_epoch"]
        for axis, (metric, title) in zip(axes.flat, panels):
            history = [float(row[metric]) for row in rows]
            line, = axis.plot(range(1, len(rows) + 1), history, label=BACKBONES[name], lw=1.9)
            axis.scatter(epoch, history[epoch - 1], s=24, color=line.get_color(), zorder=3)
            axis.set(title=title, xlabel="Epoch")
            axis.grid(axis="y", color="#dce3e9", alpha=0.8)
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0, 0].legend(frameon=False)
    fig.savefig(output / "learning_curves.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train the four-layer CNN and ResNet-18 from scratch.")
    parser.add_argument("--models", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument("--patience", type=int, default=8)
    args = parse_training_args(
        parser, data_root=EXPANDED_DATA_ROOT, output_dir=DEFAULT_OUTPUT / "fashion_ex",
        epochs=30, batch_size=384, workers=12,
    )
    if args.patience < 1:
        parser.error("patience must be positive")
    device, amp = configure_device(args.device)

    start = time.perf_counter()
    training, validation, test, test_dataset = load_splits(args.data_root, device, args.workers)
    print(f"Cached {len(training[0]):,} train, {len(validation[0]):,} validation, and {len(test[0]):,} test images"
          f" in {time.perf_counter()-start:.1f}s", flush=True)
    summaries = [fit(name, training, validation, test, test_dataset, args, device, amp) for name in args.models]
    write_csv(args.output_dir / "comparison.csv", summaries)
    plot_history(args.output_dir, summaries)


if __name__ == "__main__":
    main()

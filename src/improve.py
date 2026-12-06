import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dataset import DEFAULT_DATA_ROOT, STYLES, FashionDataset, stratified_indices
from metrics import classification_metrics
from model import OutfitCNN, resnet18_backbone
from training import (
    DEFAULT_OUTPUT, LEARNING_RATE, SEED, cache_split, configure_device,
    fit_model, run_epoch, save_weights, write_csv, write_predictions,
)


@dataclass(frozen=True)
class Variant:
    label: str
    stem_kernel: int = 3
    stage_depths: tuple = (1, 1, 1, 1)
    regularized: bool = False
    balanced: bool = False
    resnet: bool = False
    pretrained: bool = False
    score_weight: float = 1.0


VARIANTS = {
    "baseline": Variant("Exp 3 baseline"),
    "kernel5": Variant("5×5 first convolution", stem_kernel=5),
    "deep7": Variant("Seven convolutions", stage_depths=(1, 2, 2, 2)),
    "regularized": Variant("Augmentation and regularization", regularized=True),
    "balanced": Variant("Regularization and class weights", regularized=True, balanced=True),
    "resnet_scratch": Variant("ResNet-18 from scratch", regularized=True, resnet=True),
    "resnet_imagenet": Variant("ResNet-18 ImageNet", regularized=True, resnet=True, pretrained=True),
    "resnet_score4": Variant(
        "ImageNet ResNet-18, 4× MSE", regularized=True, resnet=True, pretrained=True, score_weight=4.0,
    ),
}
SCORES = ("accuracy", "macro_f1", "mae", "rmse", "acc_at_1")


def make_model(name, *, initialize_pretrained=False):
    variant = VARIANTS[name]
    model = OutfitCNN(3, stem_kernel=variant.stem_kernel, stage_depths=variant.stage_depths)
    if variant.resnet:
        model.backbone = resnet18_backbone(pretrained=variant.pretrained and initialize_pretrained)
    if variant.regularized:
        model.backbone.append(nn.Dropout(0.25))
    return model


def stratified_split(dataset):
    return stratified_indices([style for _, style, _ in dataset.samples], SEED)


def select_data(split, indices):
    indices = torch.as_tensor(indices, device=split[0].device)
    return tuple(tensor.index_select(0, indices) for tensor in split)


def make_augmentation(device):
    generator = torch.Generator(device=device).manual_seed(SEED + 1)

    def augment(images):
        params = torch.rand((len(images), 5), generator=generator, device=device) - 0.5
        scale = 1.0 + 0.16 * params[:, 0]
        zeros = torch.zeros_like(scale)
        matrix = torch.stack((
            scale, zeros, 0.16 * params[:, 1],
            zeros, scale, 0.16 * params[:, 2],
        ), dim=1).reshape(-1, 2, 3)
        grid = F.affine_grid(matrix, images.shape, align_corners=False)
        moved = F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)
        gain = (1.0 + 0.24 * params[:, 3]).view(-1, 1, 1, 1)
        offset = (0.10 * params[:, 4]).view(-1, 1, 1, 1)
        return (gain * moved + offset).clamp_(0, 1).contiguous(memory_format=torch.channels_last)

    return augment


def make_optimizer(model, variant, device):
    fused = device.type == "cuda"
    parameters = model.parameters()
    if variant.resnet:
        encoder = list(model.backbone[0].parameters())
        encoder_ids = {id(parameter) for parameter in encoder}
        other = [parameter for parameter in parameters if id(parameter) not in encoder_ids]
        parameters = [{"params": encoder, "lr": 3e-4}, {"params": other}]
    if variant.regularized:
        return torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=1e-2, fused=fused)
    return torch.optim.Adam(parameters, lr=LEARNING_RATE, fused=fused)


def fit(name, training, output, epochs, amp, validation=None, patience=12):
    device = training[0].device
    variant = VARIANTS[name]
    torch.manual_seed(SEED)
    model = make_model(name, initialize_pretrained=True).to(device, memory_format=torch.channels_last)
    optimizer = make_optimizer(model, variant, device)
    augment = make_augmentation(device) if variant.regularized else None
    weights = None
    if variant.balanced:
        counts = torch.bincount(training[1], minlength=len(STYLES)).float().clamp_min_(1)
        weights = (counts.mean() / counts).sqrt()

    stage = "validation" if validation is not None else "refit"
    print(f"{name} ({stage}) | {epochs} epochs at most | {len(training[0])} images", flush=True)
    fitted = fit_model(
        model, optimizer, training, output, epochs, amp, evaluation=validation, patience=patience,
        augment=augment, style_weights=weights, score_weight=variant.score_weight,
    )
    save_weights(output / "selected.pt", model, fitted.epoch, variant=name)
    summary = {
        "variant": name, "label": variant.label, "epoch": fitted.epoch, "epochs_run": fitted.epochs_run,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "seconds": round(fitted.seconds, 3),
    }
    if validation is not None:
        summary["objective"] = fitted.objective
        summary.update({key: float(fitted.metrics[key]) for key in SCORES})
    (output / "run.json").write_text(
        json.dumps({**summary, "config": asdict(variant)}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary, model, fitted.predictions


def style_rows(name, targets, predictions):
    _, _, per_style = classification_metrics(targets.cpu().numpy(), predictions)
    return [
        {"variant": name, "style": style, "support": support, "precision": precision, "recall": recall, "f1": f1}
        for style, (support, precision, recall, f1) in per_style.items()
    ]


def plot_validation(output, ranked):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [row["label"] for row in ranked]
    colors = ["#007d68" if VARIANTS[row["variant"]].pretrained else "#315f90" for row in ranked]
    baseline = next((row for row in ranked if row["variant"] == "baseline"), None)
    positions = np.arange(len(ranked))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.7), layout="constrained")
    for axis, metric, label in zip(axes, ("macro_f1", "mae"), ("Macro-F1 ↑", "MAE ↓ (points)")):
        values = np.array([float(row[metric]) for row in ranked])
        axis.scatter(values, positions, color=colors, s=54, zorder=3)
        if baseline is not None:
            axis.axvline(float(baseline[metric]), color="#8a9eaa", linestyle="--", lw=1.1)
        span = max(np.ptp(values), 0.06)
        for value, position in zip(values, positions):
            axis.text(value + 0.025 * span, position, f"{value:.3f}", va="center", fontsize=9)
        axis.set(xlabel=label,
                 xlim=(max(0, values.min() - span * 0.15), values.max() + span * 0.25))
        axis.grid(axis="x", color="#dce3e9", alpha=0.85)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(positions, labels=labels)
    axes[0].invert_yaxis()
    fig.suptitle("Validation results at selected checkpoints", fontsize=15)
    fig.savefig(output / "validation_tradeoffs.png", dpi=180)
    plt.close(fig)


def refit_and_test(selected, full, args, device, amp):
    test_dataset = FashionDataset(args.data_root, "test")
    test = cache_split(test_dataset, device, args.workers)
    test_results, style_results = [], []
    for candidate in selected:
        name = candidate["variant"]
        directory = args.output_dir / "test" / name
        summary, model, _ = fit(name, full, directory, candidate["epoch"], amp)
        scores, predictions = run_epoch(model, test, amp)
        test_results.append({**summary, **{key: float(scores[key]) for key in SCORES}})
        write_predictions(directory / "test_predictions.csv", test_dataset, args.data_root, predictions)
        style_results.extend(style_rows(name, test[1], predictions["style"]))
        print(f"  test ({len(test_dataset)} images)  {name}  ", test_results[-1], flush=True)
    return test_results, style_results


def main():
    parser = argparse.ArgumentParser(description="Compare Fashion10k CNN changes on a stratified validation holdout.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "improvements")
    parser.add_argument("--variants", choices=VARIANTS, nargs="+",
                        default=[name for name, value in VARIANTS.items() if not value.pretrained])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.workers < 0:
        parser.error("epochs and patience must be positive, and workers must be nonnegative")
    device, amp = configure_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = FashionDataset(args.data_root, "train")
    train_indices, validation_indices = stratified_split(dataset)
    full = cache_split(dataset, device, args.workers)
    training, validation = select_data(full, train_indices), select_data(full, validation_indices)
    write_csv(args.output_dir / "validation_split.csv", [
        {"image_path": path.relative_to(args.data_root).as_posix(), "style": STYLES[style], "fashion_score": score}
        for path, style, score in (dataset.samples[index] for index in validation_indices)
    ])
    (args.output_dir / "design.json").write_text(json.dumps({
        "seed": SEED, "training_images": len(train_indices), "validation_images": len(validation_indices),
        "max_epochs": args.epochs, "patience": args.patience, "variants": args.variants,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "precision": "bf16 autocast" if amp else "float32",
        "selection": "macro_f1 - mae / 9",
    }, indent=2) + "\n", encoding="utf-8")

    results, per_style = [], []
    for name in args.variants:
        summary, _, predictions = fit(name, training, args.output_dir / "validation" / name,
                             args.epochs, amp, validation, args.patience)
        results.append(summary)
        per_style.extend(style_rows(name, validation[1], predictions["style"]))
    ranked = sorted(results, key=lambda row: row["objective"], reverse=True)
    write_csv(args.output_dir / "validation_comparison.csv", ranked)
    write_csv(args.output_dir / "validation_per_style.csv", per_style)
    plot_validation(args.output_dir, ranked)
    if not args.validation_only:
        best_scratch = next((row for row in ranked if not VARIANTS[row["variant"]].pretrained), None)
        baseline = next((row for row in results if row["variant"] == "baseline"), None)
        best_regression = min(results, key=lambda row: row["mae"])
        candidates = (baseline, best_scratch, ranked[0], best_regression)
        selected = {row["variant"]: row for row in candidates if row is not None}
        test_results, test_styles = refit_and_test(selected.values(), full, args, device, amp)
        write_csv(args.output_dir / "test_comparison.csv", test_results)
        write_csv(args.output_dir / "test_per_style.csv", test_styles)


if __name__ == "__main__":
    main()

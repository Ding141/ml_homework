import argparse
import csv
import hashlib
import json
import math
import os
import time
import tomllib
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torchvision
from filelock import FileLock

from dataset import DEFAULT_DATA_ROOT, PROJECT_ROOT, STYLES, FashionDataset, stratified_indices
from fashion10k_models import DINO_REVISION, Experiment, build_model, inference_macs, pixel_decoder, reconstruction_batch
from metrics import classification_metrics
from sampling import class_order, curriculum_order, curriculum_scores
from training import (
    DEFAULT_OUTPUT, SEED, cache_split, configure_device, fit_model, make_augmentation, run_epoch,
    save_weights, select_data, write_csv, write_predictions,
)


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "fashion10k.toml"
METRICS = ("accuracy", "macro_f1", "mae", "rmse", "acc_at_1")


def load_experiments(path):
    with path.open("rb") as file:
        spec = tomllib.load(file)
    definitions = spec["experiments"]

    def properties(name, parents=()):
        if name in parents:
            raise ValueError(f"Recursive experiment inheritance: {' -> '.join((*parents, name))}")
        fields = dict(definitions[name])
        parent = fields.pop("extends", None)
        return {**(properties(parent, (*parents, name)) if parent else {}), **fields}

    return spec["groups"], {name: Experiment(**properties(name)) for name in definitions}


def matches_settings(record, settings, config):
    recorded_config = Experiment(**record["config"])
    normalized = json.loads(json.dumps(asdict(recorded_config)))
    expected = json.loads(json.dumps(asdict(config)))
    return normalized == expected and all(record.get(key) == value for key, value in settings.items())


def completed_run(folder, settings, config):
    try:
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    if not matches_settings(record, settings, config):
        raise ValueError(f"{folder} already contains a run with different settings")
    print(f"Skip completed {record['variant']}, seed {record['seed']}", flush=True)
    return True


def optimizer_for(model, config, device, extra_parameters=()):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    parameters.extend(extra_parameters)
    if config.backbone in {"resnet18", "dinov2"} and not config.frozen:
        encoder = [parameter for parameter in model.backbone.features.parameters() if parameter.requires_grad]
        encoder_ids = {id(parameter) for parameter in encoder}
        parameters = [
            {"params": encoder, "lr": config.learning_rate * (0.05 if config.backbone == "dinov2" else 0.3)},
            {"params": [parameter for parameter in parameters if id(parameter) not in encoder_ids]},
        ]
    optimizer = torch.optim.AdamW if config.optimizer == "adamw" else torch.optim.Adam
    return optimizer(parameters, lr=config.learning_rate, weight_decay=config.weight_decay,
                     fused=device.type == "cuda")


def train_experiment(model, config, training, validation, folder, settings, amp, difficulty):
    seed, batch_size = settings["seed"], settings["batch_size"]
    supervised_budget = settings["epochs"] - settings["pretrain_epochs"]
    device = training[0].device
    generator = torch.Generator(device=device).manual_seed(seed + 2)
    augmentation = make_augmentation(device, seed) if config.augment else None

    pretrain_seconds = 0.0
    if settings["pretrain_epochs"]:
        decoder = pixel_decoder().to(device=device, memory_format=torch.channels_last)
        fill = training[0].mean(dim=(0, 1, 2), dtype=torch.float32).view(1, 3, 1, 1) / 255
        reconstruct = partial(reconstruction_batch, decoder=decoder, ratio=config.mask_ratio,
                              generator=generator, fill=fill)
        print(f"  reconstruction pretraining | {settings['pretrain_epochs']} epochs", flush=True)
        fitted = fit_model(
            model, optimizer_for(model, config, device, decoder.parameters()), training,
            folder / "pretrain", settings["pretrain_epochs"], amp, batch_size=batch_size,
            seed=seed, augment=augmentation, epoch_options=lambda *_: {"train_forward": reconstruct},
        )
        pretrain_seconds = fitted.seconds
        del reconstruct, decoder

    weights = None
    if config.balance:
        counts = torch.bincount(training[1], minlength=len(STYLES)).float().clamp_min(1)
        weights = (counts.mean() / counts).sqrt()

    ranking = None
    if config.curriculum == "easy":
        ranking = class_order(training[1], difficulty)
    elif config.curriculum == "random":
        scores = torch.rand(len(training[1]), device=device, generator=generator)
        ranking = class_order(training[1], scores)

    def epoch_options(epoch, rng):
        options = {}
        if config.balance == "sampling":
            options["sample_order"] = torch.multinomial(
                weights[training[1]], len(training[1]), replacement=True, generator=rng,
            )
        if ranking is not None:
            options["sample_order"] = curriculum_order(ranking, epoch, supervised_budget, len(training[1]), rng)
        if config.reconstruction:
            beta = 0.01 * min(1.0, epoch / 10)

            def reconstruct_and_predict(network, images):
                return network.supervised_with_reconstruction(images, generator, beta)

            options["train_forward"] = reconstruct_and_predict
        return options

    epochs = settings["supervised_epochs"]
    fitted = fit_model(
        model, optimizer_for(model, config, device), training, folder, epochs, amp,
        evaluation=validation, patience=epochs, batch_size=batch_size, augment=augmentation,
        style_weights=weights if config.balance == "loss" else None, score_weight=config.score_weight,
        seed=seed, epoch_options=epoch_options,
        selection_start=2 * supervised_budget // 5 + 1 if config.curriculum else 1,
    )
    return fitted, pretrain_seconds


def write_evaluation(folder, split, predictions, hard):
    labels = split[1].cpu().numpy()
    scores = split[2].cpu().numpy()
    predictions_style = predictions["style"]
    _, matrix, per_style = classification_metrics(labels, predictions_style)
    write_csv(folder / "per_style.csv", [
        dict(zip(("style", "support", "precision", "recall", "f1"), (style, *measures)))
        for style, measures in per_style.items()
    ])
    with (folder / "confusion.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("true / predicted", *STYLES))
        writer.writerows((style, *row) for style, row in zip(STYLES, matrix))
    errors = np.abs(scores - predictions["score"])
    summary = {
        "formal_recall": float(per_style["Formal"][2]),
        "sports_recall": float(per_style["Sports"][2]),
        "predicted_score_std": float(predictions["score"].std()),
        "low_mae": float(errors[scores <= 3].mean()) if (scores <= 3).any() else None,
        "high_mae": float(errors[scores >= 8].mean()) if (scores >= 8).any() else None,
    }
    if hard is not None and len(hard):
        summary["hard_accuracy"] = float((predictions_style[hard] == labels[hard]).mean())
        summary["hard_count"] = len(hard)
    return summary


def fit_one(name, config, folder, settings, training, evaluation, dataset, indices, root, amp, difficulty, hard):
    device = training[0].device
    refit = settings["split"] == "test"
    torch.manual_seed(settings["seed"])
    model = build_model(config)
    macs = inference_macs(model, config.image_size)
    model.to(device=device, memory_format=torch.channels_last)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"{name} | {settings['split']} | seed {settings['seed']} | batch {settings['batch_size']}", flush=True)
    fitted, pretrain_seconds = train_experiment(
        model, config, training, None if refit else evaluation, folder, settings, amp, difficulty,
    )
    if refit:
        metrics, predictions = run_epoch(model, evaluation, amp, batch_size=settings["batch_size"])
    else:
        metrics, predictions = fitted.metrics, fitted.predictions

    save_weights(folder / "selected.pt", model, fitted.epoch, fashion10k_config=asdict(config),
                 image_size=config.image_size, keep_aspect=config.keep_aspect, seed=settings["seed"])
    write_predictions(folder / "predictions.csv", dataset, root, predictions, indices=indices)
    details = write_evaluation(folder, evaluation, predictions, hard)
    pretrained_weights = None
    if config.pretrained:
        pretrained_weights = (
            f"DINOv2 ViT-S/14 LVD-142M ({DINO_REVISION})" if config.backbone == "dinov2"
            else "ResNet18_Weights.IMAGENET1K_V1"
        )
    summary = {
        "variant": name, **settings, "selected_epoch": fitted.epoch, "epochs_run": fitted.epochs_run,
        "training_images": len(training[1]), "evaluation_images": len(evaluation[1]),
        **{key: float(metrics[key]) for key in METRICS}, **details,
        "objective": float(metrics["macro_f1"] - metrics["mae"] / 9),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "inference_macs": macs, "seconds": round(fitted.seconds + pretrain_seconds, 3),
        "pretrain_seconds": round(pretrain_seconds, 3),
        "steps_per_epoch": math.ceil(len(training[1]) / settings["batch_size"]),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "precision": "bf16" if amp else "float32",
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "pretrained_weights": pretrained_weights,
        "config": asdict(config),
    }
    staging = folder / "run.json.tmp"
    staging.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    staging.replace(folder / "run.json")
    print(f"  selected {fitted.epoch} | {settings['split']} F1 {metrics['macro_f1']:.4f} "
          f"| MAE {metrics['mae']:.4f} | {summary['seconds']:.1f}s", flush=True)


def run_jobs(jobs, args, device, amp):
    profiles = {}
    for job in jobs:
        cfg = job[1]
        profiles.setdefault((cfg.image_size, cfg.keep_aspect), []).append(job)

    for (size, keep_aspect), profile in profiles.items():
        kwargs = {"image_size": size, "keep_aspect": keep_aspect}
        train_data = FashionDataset(args.data_root, "train", **kwargs)
        all_train = cache_split(train_data, device, args.workers)
        indices = None
        if args.refit:
            dataset = FashionDataset(args.data_root, "test", **kwargs)
            training = all_train
            evaluation = cache_split(dataset, device, args.workers)
        else:
            dataset = train_data
            fit_rows, indices = stratified_indices([style for _, style, _ in dataset.samples], SEED)
            training = select_data(all_train, fit_rows)
            evaluation = select_data(all_train, indices)
        del all_train
        print(f"Cached {len(training[1])} fit and {len(evaluation[1])} evaluation images at {size}px", flush=True)
        difficulty, hard = None, None
        if any(cfg.curriculum for _, cfg, _, _ in profile):
            difficulty, hard = curriculum_scores(training, None if args.refit else evaluation, amp)
        for name, cfg, folder, settings in profile:
            folder.mkdir(parents=True, exist_ok=True)
            with FileLock(str(folder / ".lock")):
                if not completed_run(folder, settings, cfg):
                    fit_one(name, cfg, folder, settings, training, evaluation, dataset, indices,
                            args.data_root, amp, difficulty, hard if cfg.curriculum else None)


def main():
    parser = argparse.ArgumentParser(description="Run grouped Fashion10k ablations and improvements.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--group", nargs="+")
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "fashion10k")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    if not (args.group or args.variants):
        parser.error("select one or more --group or --variants")
    if min(args.epochs, args.pretrain_epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error("epochs, pretrain-epochs and batch-size must be positive, and workers must be nonnegative")

    groups, experiments = load_experiments(args.config)
    unknown = (set(args.group or []) - groups.keys()) | (set(args.variants or []) - experiments.keys())
    if unknown:
        parser.error(f"unknown experiment or group: {', '.join(sorted(unknown))}")
    variants = dict.fromkeys([name for group in (args.group or []) for name in groups[group]] + (args.variants or []))
    train_hash = hashlib.sha256((args.data_root / "train.csv").read_bytes()).hexdigest()
    split = "test" if args.refit else "validation"
    jobs = []
    for name in variants:
        config = experiments[name]
        pretrain = args.pretrain_epochs if config.mask_ratio is not None else 0
        supervised = args.epochs - pretrain
        if supervised < 1:
            parser.error(f"{name} requires at least one supervised epoch after pretraining")
        for seed in dict.fromkeys(args.seeds):
            folder = args.output_dir / split / name / f"seed-{seed}"
            settings = {
                "seed": seed, "split": split, "batch_size": args.batch_size, "epochs": args.epochs,
                "pretrain_epochs": pretrain, "supervised_epochs": supervised, "train_manifest_sha256": train_hash,
            }
            if args.refit:
                selected_path = args.output_dir / "validation" / name / f"seed-{seed}" / "run.json"
                selected = json.loads(selected_path.read_text(encoding="utf-8"))
                if not matches_settings(selected, {**settings, "split": "validation"}, config):
                    parser.error(f"refit does not match the validated configuration in {selected_path}")
                settings["supervised_epochs"] = selected["selected_epoch"]
                settings["test_manifest_sha256"] = hashlib.sha256((args.data_root / "test.csv").read_bytes()).hexdigest()
            if not completed_run(folder, settings, config):
                jobs.append((name, config, folder, settings))

    if jobs:
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        device, amp = configure_device(args.device)
        start = time.perf_counter()
        run_jobs(jobs, args, device, amp)
        print(f"Completed {len(jobs)} runs in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

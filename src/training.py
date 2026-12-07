import csv
import math
import os
import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataset import IMAGE_SIZE, PROJECT_ROOT, STYLES, prepare_images
from metrics import classification_metrics, regression_metrics


DEFAULT_OUTPUT = PROJECT_ROOT / "runs"
SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
METRICS = ("loss", "cross_entropy", "mse", "accuracy", "macro_f1", "mae", "rmse", "acc_at_1")


def configure_device(name):
    device = torch.device(name)
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.backends.cudnn.deterministic = True
    elif device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    return device, device.type == "cuda" and torch.cuda.is_bf16_supported()


def cache_split(dataset, device, workers):
    loader = DataLoader(dataset, batch_size=256, num_workers=workers)
    batches = [[], [], []]
    for batch in loader:
        for parts, tensor in zip(batches, batch):
            parts.append(tensor)
    return tuple(torch.cat(parts).to(device) for parts in batches)


def select_data(split, indices):
    indices = torch.as_tensor(indices, device=split[0].device)
    return tuple(tensor.index_select(0, indices) for tensor in split)


def make_augmentation(device, seed=SEED):
    generator = torch.Generator(device=device).manual_seed(seed + 1)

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


def run_epoch(model, split, amp, optimizer=None, order_generator=None, flip_generator=None, *,
              augment=None, style_weights=None, score_weight=1.0, batch_size=BATCH_SIZE,
              sample_order=None, train_forward=None):
    images, styles, scores = split
    training = optimizer is not None
    model.train(training)
    device = images.device
    if sample_order is not None:
        order = sample_order
    elif training:
        order = torch.randperm(len(images), generator=order_generator, device=device)
    else:
        order = torch.arange(len(images), device=device)

    loss_batches = {key: [] for key in ("loss", "cross_entropy", "mse")}
    style_batches, score_batches = [], []
    with torch.set_grad_enabled(training):
        for indices in order.split(batch_size):
            inputs = prepare_images(images[indices], flip_generator)
            if training and augment is not None:
                inputs = augment(inputs)
            targets = styles[indices]
            score_targets = (scores[indices] - 1.0) / 9.0
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                if training and train_forward is not None:
                    logits, normalized_scores, auxiliary_losses = train_forward(model, inputs)
                else:
                    logits, normalized_scores = model(inputs)
                    auxiliary_losses = {}

            losses = {}
            if logits is not None:
                losses["cross_entropy"] = nn.functional.cross_entropy(logits.float(), targets)
                style_batches.append(logits.detach().argmax(dim=1))
            if normalized_scores is not None:
                losses["mse"] = nn.functional.mse_loss(normalized_scores, score_targets)
                score_batches.append(normalized_scores.detach() * 9.0 + 1.0)
            auxiliary = sum(auxiliary_losses.values())
            loss = sum(losses.values()) + auxiliary
            if training:
                objective = loss
                if logits is not None and style_weights is not None:
                    weighted_ce = nn.functional.cross_entropy(logits.float(), targets, weight=style_weights)
                    objective = weighted_ce + score_weight * losses.get("mse", 0.0) + auxiliary
                elif normalized_scores is not None and score_weight != 1.0:
                    objective = losses.get("cross_entropy", 0.0) + score_weight * losses["mse"] + auxiliary
                objective.backward()
                optimizer.step()

            losses["loss"] = loss
            for name, value in {**losses, **auxiliary_losses}.items():
                loss_batches.setdefault(name, []).append(value.detach() * len(indices))

    metrics = {
        name: torch.stack(values).sum().item() / len(order)
        for name, values in loss_batches.items() if values
    }
    predictions = {}
    if style_batches:
        predictions["style"] = torch.cat(style_batches).cpu().numpy()
        results, _, _ = classification_metrics(styles[order].cpu().numpy(), predictions["style"])
        metrics.update(results)
    if score_batches:
        predictions["score"] = torch.cat(score_batches).cpu().numpy()
        metrics.update(regression_metrics(scores[order].cpu().numpy(), predictions["score"]))
    return metrics, predictions


def write_predictions(path, dataset, data_root, predictions, *, indices=None):
    samples = dataset.samples if indices is None else (dataset.samples[index] for index in indices)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image_path", "style", "predicted_style", "fashion_score", "predicted_score"))
        for index, (image_path, style, score) in enumerate(samples):
            predicted_style = STYLES[predictions["style"][index]] if "style" in predictions else ""
            predicted_score = float(predictions["score"][index]) if "score" in predictions else ""
            writer.writerow((image_path.relative_to(data_root).as_posix(), STYLES[style],
                             predicted_style, score, predicted_score))


@dataclass
class FitResult:
    epoch: int
    epochs_run: int
    seconds: float
    objective: float | None
    metrics: dict
    predictions: dict


def fit_model(model, optimizer, training, output, epochs, amp, *, evaluation=None,
              split="validation", patience=12, min_epochs=1, batch_size=BATCH_SIZE,
              augment=None, style_weights=None, score_weight=1.0, seed=SEED,
              epoch_options=None, selection_start=1):
    output.mkdir(parents=True, exist_ok=True)
    device = training[0].device
    order = torch.Generator(device=device).manual_seed(seed)
    flip = torch.Generator(device=device).manual_seed(seed)
    start = time.perf_counter()
    select = evaluation is not None and split == "validation"
    best_score = float("-inf")
    selected_epoch, metrics, predictions = epochs, {}, {}
    splits = ("train", split) if evaluation is not None else ("train",)
    fields = ["epoch", "seconds"] + [
        f"{name}_{key}" for name in splits for key in METRICS
    ]
    if select:
        fields.append("objective")
    if epoch_options is not None:
        fields.extend(("train_reconstruction", "train_kl"))
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            step = time.perf_counter()
            trained, _ = run_epoch(
                model, training, amp, optimizer, order, flip, batch_size=batch_size,
                augment=augment, style_weights=style_weights, score_weight=score_weight,
                **(epoch_options(epoch, order) if epoch_options is not None else {}),
            )
            row = {"epoch": epoch, **{f"train_{key}": value for key, value in trained.items()}}
            message = f"train loss={trained['loss']:.4f}"
            if evaluation is not None:
                measured, guesses = run_epoch(model, evaluation, amp, batch_size=batch_size)
                row.update({f"{split}_{key}": value for key, value in measured.items()})
                if select:
                    objective = float(measured["macro_f1"] - measured["mae"] / 9)
                    if not math.isfinite(objective):
                        raise FloatingPointError(f"Invalid validation metrics at epoch {epoch}")
                    row["objective"] = objective
                    message += (f"  val acc={measured['accuracy']:.4f}"
                                f"  f1={measured['macro_f1']:.4f}  mae={measured['mae']:.4f}")
                    if epoch >= selection_start and objective > best_score:
                        selected_epoch, best_score = epoch, objective
                        metrics, predictions = measured, guesses
                        best_weights = {key: value.detach().to("cpu", copy=True)
                                        for key, value in model.state_dict().items()}
                        message += " *"
                else:
                    metrics, predictions = measured, guesses
                    message += "  " + split + " " + "  ".join(
                        f"{key}={value:.4f}" for key, value in measured.items()
                    )
            elapsed = time.perf_counter() - step
            writer.writerow({**row, "seconds": f"{elapsed:.3f}"})
            file.flush()
            print(f"  {epoch:02d}/{epochs:02d}  {elapsed:4.1f}s  {message}", flush=True)
            if select and epoch >= min_epochs and epoch - selected_epoch >= patience:
                break

    if select:
        model.load_state_dict(best_weights)
    return FitResult(
        selected_epoch, epoch, time.perf_counter() - start,
        best_score if select else None, metrics, predictions,
    )


def save_weights(path, model, epoch, **metadata):
    staged = path.with_suffix(".pt.tmp")
    torch.save({
        "epoch": epoch, "experiment": model.experiment, "styles": list(STYLES),
        "image_size": IMAGE_SIZE, **metadata,
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }, staged)
    staged.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

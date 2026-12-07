import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dataset import IMAGE_SIZE, PROJECT_ROOT, STYLES, prepare_images, read_rgb, resize_image
from model import OutfitCNN, resnet18_backbone
from training import DEFAULT_OUTPUT, configure_device


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def collect_images(inputs):
    paths = []
    for path in inputs:
        if path.is_file():
            paths.append(path)
        elif path.is_dir():
            paths.extend(sorted(
                child for child in path.iterdir()
                if child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES
            ))
        else:
            raise ValueError(f"Image or directory does not exist: {path}")
    if not paths:
        raise ValueError("No supported images in the input directories")
    return paths


def predict(paths, checkpoint_path, device):
    device, amp = configure_device(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["experiment"] not in (3, 4, 5) or tuple(checkpoint["styles"]) != STYLES:
        raise ValueError("The demo requires a compatible two-task checkpoint")
    image_size = checkpoint["image_size"]
    keep_aspect = checkpoint.get("keep_aspect", False)
    if "fashion10k_config" in checkpoint:
        from fashion10k_models import Experiment, build_model

        config = Experiment(**checkpoint["fashion10k_config"])
        if (config.image_size, config.keep_aspect) != (image_size, keep_aspect):
            raise ValueError("Checkpoint preprocessing metadata disagrees with the model configuration")
        model = build_model(config, initialize=False)
    elif image_size != IMAGE_SIZE:
        raise ValueError("The demo requires a compatible image size for a legacy checkpoint")
    elif "variant" in checkpoint:
        from improve import make_model

        model = make_model(checkpoint["variant"])
    else:
        model = OutfitCNN(checkpoint["experiment"])
        if checkpoint.get("backbone") == "resnet18":
            model.backbone = resnet18_backbone()
    model.to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    previews, predictions = [], []
    with torch.inference_mode():
        for start in range(0, len(paths), 64):
            batch = paths[start:start + 64]
            images = [read_rgb(path) for path in batch]
            pixels = torch.stack([
                resize_image(image, image_size, keep_aspect=keep_aspect) for image in images
            ]).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits, normalized = model(prepare_images(pixels))
            classes = logits.argmax(dim=1).tolist()
            scores = (normalized * 9.0 + 1.0).tolist()
            predictions.extend((path, STYLES[style], score) for path, style, score in zip(batch, classes, scores))
            for image in images:
                image.thumbnail((700, 900))
                previews.append(image)
    return previews, predictions


def save_examples(output, title, previews, predictions):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image_path", "predicted_style", "predicted_score"))
        writer.writerows(predictions)

    columns = min(3, len(previews))
    rows = math.ceil(len(previews) / columns)
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(3.2 * columns, 4.5 * rows), layout="constrained")
    fig.suptitle(title, fontsize=16)
    for axis in axes.flat:
        axis.axis("off")
    for axis, preview, (_, style, score) in zip(axes.flat, previews, predictions):
        axis.imshow(preview)
        axis.set_title(f"{style}   |   {score:.2f} / 10", fontsize=12, pad=10)
    fig.savefig(output / "examples.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Predict clothing style and fashion score with a two-task model.")
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "weights" / "cnn_fashion_ex.pt")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "demo")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--title", default="Outfit predictions")
    args = parser.parse_args()
    try:
        paths = collect_images(args.input)
    except ValueError as error:
        parser.error(str(error))

    previews, predictions = predict(paths, args.checkpoint, args.device)
    save_examples(args.output_dir, args.title, previews, predictions)
    for path, style, score in predictions:
        print(f"{path.name}\t{style}\t{score:.2f}/10")
    print(f"Saved predictions.csv and examples.png to {args.output_dir}")


if __name__ == "__main__":
    main()

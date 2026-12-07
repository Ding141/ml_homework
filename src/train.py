import argparse
import time
from datetime import datetime, timezone

import torch

from dataset import FashionDataset
from model import OutfitModel
from records import write_json, write_predictions
from settings import BATCH_SIZE, DEFAULT_DATA_ROOT, DEFAULT_OUTPUT, EXPERIMENTS, LEARNING_RATE, SEED
from training import cache_split, configure_device, fit_model, parse_training_args, save_weights


def run_experiment(experiment, train_split, test_split, test_dataset, args, device, amp):
    output = args.output_dir / f"exp{experiment}"
    output.mkdir(parents=True, exist_ok=True)
    completion = output / "run.json"
    completion.unlink(missing_ok=True)

    torch.manual_seed(SEED)
    model = OutfitModel(experiment).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, fused=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = datetime.now(timezone.utc)
    start = time.perf_counter()
    print(f"Exp {experiment}: {EXPERIMENTS[experiment]} | {len(train_split[0])}/{len(test_split[0])} images")
    fitted = fit_model(
        model, optimizer, train_split, output, args.epochs, amp,
        evaluation=test_split, split="test", batch_size=args.batch_size,
    )
    write_predictions(output / "test_predictions.csv", test_dataset, args.data_root, fitted.predictions)
    checkpoint = output / "final.pt"
    save_weights(checkpoint, model, fitted.epoch)
    metadata = {
        "experiment": experiment,
        "epochs": args.epochs,
        "seed": SEED,
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "train_images": len(train_split[0]),
        "test_images": len(test_split[0]),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "precision": "bf16 autocast" if amp else "float32",
        "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else None,
        "started_utc": started.isoformat(timespec="seconds"),
        "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - start, 3),
    }
    write_json(completion, metadata)
    print(f"  Saved {checkpoint} ({metadata['seconds']:.1f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train Fashion10k CNN experiments from scratch.")
    parser.add_argument("--exp", required=True, choices=[*(str(exp) for exp in EXPERIMENTS), "all"])
    args = parse_training_args(
        parser, data_root=DEFAULT_DATA_ROOT, output_dir=DEFAULT_OUTPUT / "fashion10k", epochs=30, batch_size=BATCH_SIZE,
    )

    device, amp = configure_device(args.device)
    print(f"PyTorch {torch.__version__} | {device} | {'BF16 autocast' if amp else 'FP32'}", flush=True)

    cache_start = time.perf_counter()
    train_dataset = FashionDataset(args.data_root, "train")
    test_dataset = FashionDataset(args.data_root, "test")
    train_split = cache_split(train_dataset, device, args.workers)
    test_split = cache_split(test_dataset, device, args.workers)
    print(f"Cached {len(train_dataset)} train and {len(test_dataset)} test images in {time.perf_counter() - cache_start:.1f}s", flush=True)

    experiments = EXPERIMENTS if args.exp == "all" else (int(args.exp),)
    for experiment in experiments:
        run_experiment(experiment, train_split, test_split, test_dataset, args, device, amp)

    if args.exp == "all":
        from analyze import make_results

        make_results(args.output_dir, args.data_root)


if __name__ == "__main__":
    main()

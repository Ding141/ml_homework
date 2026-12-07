import torch
from torch.nn import functional as F

from dataset import prepare_images
from model import ResNetFeatures
from settings import SEED, STYLES


def _extract_features(encoder, split, amp):
    features = []
    with torch.inference_mode(), torch.autocast(split[0].device.type, dtype=torch.bfloat16, enabled=amp):
        for pixels in split[0].split(128):
            features.append(encoder(prepare_images(pixels)).float().cpu())
    return torch.cat(features)


def _teacher_margin(features, labels, held_out, held_labels):
    # Ridge regression on one-hot labels gives a cheap, deterministic scoring model.
    mean = features.mean(dim=0)
    train = features - mean
    targets = F.one_hot(labels, num_classes=len(STYLES)).float()
    system = train.T @ train + 5.0 * torch.eye(train.shape[1])
    weights = torch.linalg.solve(system, train.T @ targets)
    probabilities = ((held_out - mean) @ weights + targets.mean(dim=0)).softmax(dim=1)
    correct = probabilities.gather(1, held_labels[:, None]).flatten()
    other = probabilities.masked_fill(F.one_hot(held_labels, len(STYLES)).bool(), -1).amax(dim=1)
    return correct - other


def curriculum_scores(training, validation, amp):
    device = training[0].device
    encoder = ResNetFeatures(pretrained=True).eval().to(device=device, memory_format=torch.channels_last)
    features = _extract_features(encoder, training, amp)
    labels = training[1].cpu()
    rng = torch.Generator().manual_seed(SEED)
    folds = torch.empty_like(labels)
    for style in range(len(STYLES)):
        indices = (labels == style).nonzero().flatten()
        folds[indices[torch.randperm(len(indices), generator=rng)]] = torch.arange(len(indices)) % 3
    scores = torch.empty(len(labels))
    for fold in range(3):
        train = folds != fold
        scores[~train] = _teacher_margin(features[train], labels[train], features[~train], labels[~train])
    hard = None
    if validation is not None:
        val_labels = validation[1].cpu()
        val_scores = _teacher_margin(features, labels, _extract_features(encoder, validation, amp), val_labels)
        hard = torch.cat([
            indices[val_scores[indices].argsort()[:max(1, len(indices) // 4)]]
            for style in range(len(STYLES))
            if len(indices := (val_labels == style).nonzero().flatten())
        ]).sort().values.numpy()
    return scores.to(device), hard


def class_order(labels, scores):
    return [
        indices[scores[indices].argsort(descending=True, stable=True)]
        for style in range(len(STYLES))
        if len(indices := (labels == style).nonzero().flatten())
    ]


def curriculum_order(ranking, epoch, epochs, samples, rng):
    if epoch <= epochs // 5:
        fraction = 0.5
    elif epoch <= 2 * epochs // 5:
        fraction = 0.75
    else:
        return torch.randperm(samples, generator=rng, device=ranking[0].device)
    pool = torch.cat([indices[:max(1, round(len(indices) * fraction))] for indices in ranking])
    repeated = [
        pool[torch.randperm(len(pool), generator=rng, device=pool.device)]
        for _ in range((samples + len(pool) - 1) // len(pool))
    ]
    return torch.cat(repeated)[:samples]

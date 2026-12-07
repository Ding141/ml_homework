import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "datasets" / "fashion10k"
EXPANDED_DATA_ROOT = DEFAULT_DATA_ROOT.with_name("fashion_ex")
IMAGE_SIZE = 128
STYLES = ("Bohemian", "Casual", "Chic", "Classic", "Formal", "Sports", "Urban", "Vintage")
STYLE_INDEX = {style: index for index, style in enumerate(STYLES)}


def stratified_indices(styles, seed):
    styles = np.asarray(styles, dtype=np.int64)
    counts = np.bincount(styles, minlength=len(STYLES))
    size = len(styles) // 10
    quotas, remainders = np.divmod(counts * size, len(styles))
    remaining = size - quotas.sum()
    quotas[np.argsort(-remainders, kind="stable")[:remaining]] += 1
    rng = np.random.default_rng(seed)
    validation = np.sort(np.concatenate([
        rng.permutation(np.flatnonzero(styles == style))[:count]
        for style, count in enumerate(quotas)
    ]))
    training = np.setdiff1d(np.arange(len(styles)), validation)
    return training, validation


def read_rgb(path):
    with Image.open(path) as image:
        try:
            upright = ImageOps.exif_transpose(image)
        except UnicodeDecodeError:
            # Some source JPEGs have invalid XMP text but readable pixels.
            upright = image
        return upright.convert("RGB")


def resize_image(rgb, image_size=IMAGE_SIZE, *, keep_aspect=False):
    size = (image_size, image_size)
    if keep_aspect:
        resized = ImageOps.pad(rgb, size, Image.Resampling.BILINEAR, color=(124, 116, 104))
    else:
        resized = rgb.resize(size, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(resized, dtype=np.uint8))


def prepare_images(images, flip_generator=None):
    # The input is batched uint8 RGB in NHWC layout.
    if flip_generator is not None:
        flip = torch.rand(
            (len(images), 1, 1, 1), device=images.device, generator=flip_generator
        ) < 0.5
        images = torch.where(flip, images.flip(dims=(2,)), images)
    return images.permute(0, 3, 1, 2).to(dtype=torch.float32).div_(255.0)


class FashionDataset(Dataset):
    def __init__(self, root, split, *, image_size=IMAGE_SIZE, keep_aspect=False):
        root = Path(root)
        self.image_size = image_size
        self.keep_aspect = keep_aspect
        self.samples = []
        manifest = root / f"{split}.csv"
        with manifest.open(newline="", encoding="utf-8-sig") as file:
            for line, row in enumerate(csv.DictReader(file), start=2):
                style = STYLE_INDEX[row["style"]]
                score = float(row["fashion_score"])
                if not 1 <= score <= 10:
                    raise ValueError(f"{manifest}:{line}: fashion_score must be between 1 and 10")
                self.samples.append((root / row["image_path"], style, score))
        if not self.samples:
            raise ValueError(f"Empty dataset: {manifest}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, style, score = self.samples[index]
        rgb = read_rgb(path)
        return resize_image(rgb, self.image_size, keep_aspect=self.keep_aspect), style, np.float32(score)

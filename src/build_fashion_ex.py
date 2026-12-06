import argparse
import csv
import errno
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dataset import (
    DEFAULT_DATA_ROOT, EXPANDED_DATA_ROOT, STYLE_INDEX, STYLES, read_rgb, stratified_indices,
)
from training import SEED


TAG_STYLES = {32: "Bohemian", 47: "Casual", 49: "Chic", 51: "Classic",
              91: "Formal", 197: "Sports", 217: "Urban", 221: "Vintage"}
METADATA_FILES = ("photos.txt", "tag_cco.mat", "relvotes.mat")
MANIFEST_FIELDS = ("image_path", "style", "fashion_score")


@dataclass(frozen=True)
class Photo:
    row: int
    name: str
    style: str
    score: int


@dataclass(frozen=True)
class Reference:
    path: Path
    split: str
    index: int


@dataclass(frozen=True)
class ImageSource:
    photo: Photo
    path: Path
    origin: str


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_rows(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def eligible_photos(metadata):
    from scipy.io import loadmat

    names = [Path(line).name for line in (metadata / "photos.txt").read_text().splitlines()]
    name_counts = Counter(names)
    id_counts = Counter(name.split("-", 1)[0] for name in names)
    labels = loadmat(metadata / "tag_cco.mat")
    scores = loadmat(metadata / "relvotes.mat")["X"].ravel()
    if len(scores) != len(names):
        raise ValueError("Fashion144k image and score lists are not aligned")

    styles = defaultdict(set)
    for row, column, value in zip(labels["rows"].ravel(), labels["cols"].ravel(),
                                  labels["data"].ravel(), strict=True):
        if value == 1 and column in TAG_STYLES:
            styles[int(row)].add(TAG_STYLES[column])
    photos = {}
    for row, (name, score) in enumerate(zip(names, scores, strict=True)):
        tags = styles.get(row)
        if tags is None or len(tags) != 1 or not np.isfinite(score) or not 1 <= score <= 10:
            continue
        if name_counts[name] != 1 or id_counts[name.split("-", 1)[0]] != 1:
            continue
        style, = tags
        photos[name] = Photo(row, name, style, int(score))
    return len(names), photos


def read_reference(root, mapping, photos):
    mapped = defaultdict(list)
    for row in read_rows(mapping):
        mapped[row["split"]].append(row)

    references = {}
    for split in ("train", "test"):
        rows = read_rows(root / f"{split}.csv")
        _, validation_indices = stratified_indices([STYLE_INDEX[row["style"]] for row in rows], SEED)
        validation = set(validation_indices.tolist()) if split == "train" else set()
        for index, (row, record) in enumerate(zip(rows, mapped[split], strict=True)):
            name = Path(record["image_path"]).name
            photo = photos[name]
            label = (photo.style, photo.score)
            if (label != (row["style"], float(row["fashion_score"]))
                    or label != (record["style"], float(record["fashion_score"]))
                    or photo.row != int(record["fashion144k_row"])):
                raise ValueError(f"Fashion10k reference and Fashion144k metadata differ for {name}")
            destination = "validation" if split == "train" and index in validation else split
            references[name] = Reference(root / row["image_path"], destination, index)
    return references


def source_images(photos, references, stylenet, archive, staging):
    paths = {name: ImageSource(photos[name], ref.path, "Fashion10k") for name, ref in references.items()}
    for line in (stylenet / "photos.txt").read_text().splitlines():
        name = Path(line).name
        if name in photos and name not in paths and (stylenet / line).is_file():
            paths[name] = ImageSource(photos[name], stylenet / line, "StyleNet")
    needed = photos.keys() - paths.keys()
    print(f"Using {len(paths):,} local images and looking up {len(needed):,} images in the full release", flush=True)
    if archive.is_dir():
        for name in needed:
            path = archive / "photos" / name
            if path.is_file():
                paths[name] = ImageSource(photos[name], path, "Fashion144k")
    else:
        staging.mkdir()
        with gzip.open(archive, "rb") as compressed, tarfile.open(fileobj=compressed, mode="r|") as full:
            count = 0
            for entry in full:
                path = Path(entry.name)
                name = path.name
                if not entry.isfile() or path.parent.name != "photos" or name not in needed or name in paths:
                    continue
                target = staging / name
                with full.extractfile(entry) as raw, target.open("wb") as output:
                    shutil.copyfileobj(raw, output)
                paths[name] = ImageSource(photos[name], target, "Fashion144k")
                count += 1
                if count % 10000 == 0:
                    print(f"Extracted {count:,} Fashion144k images", flush=True)
            while compressed.read(1024 * 1024):
                pass
    return paths


def fingerprint(source):
    try:
        image = read_rgb(source.path)
    except (OSError, SyntaxError, ValueError):
        return None
    digest = hashlib.sha256(f"{image.width}x{image.height}:".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def deduplicate(sources, references, workers):
    groups = defaultdict(list)
    unreadable = []
    checked = sorted(sources.values(), key=lambda item: item.photo.row)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (image, digest) in enumerate(zip(checked, pool.map(fingerprint, checked), strict=True), 1):
            if digest is None:
                unreadable.append(image.photo.name)
            else:
                groups[digest].append(image)
            if index % 10000 == 0:
                print(f"Checked {index:,}/{len(checked):,} images", flush=True)
    unique = {}
    conflicts = 0
    for digest, group in groups.items():
        reference = [item for item in group if item.photo.name in references]
        if len(reference) > 1:
            raise ValueError("Two Fashion10k reference images have identical decoded pixels")
        if reference:
            chosen = reference[0]
        elif len({(item.photo.style, item.photo.score) for item in group}) == 1:
            chosen = group[0]
        else:
            conflicts += len(group)
            continue
        unique[chosen.photo.name] = (chosen, digest)
    missing_reference = references.keys() - unique.keys()
    if missing_reference:
        raise ValueError(f"{len(missing_reference)} Fashion10k reference images were lost")
    return unique, unreadable, conflicts


def prepare_splits(unique, references):
    splits = defaultdict(list)
    for name, ref in sorted(references.items(), key=lambda item: item[1].index):
        splits[ref.split].append(unique[name])
    additional = [item for name, item in unique.items() if name not in references]
    additional.sort(key=lambda item: item[0].photo.row)
    if additional:
        train, validation = stratified_indices([STYLE_INDEX[item.photo.style] for item, _ in additional], SEED)
        for split, indices in (("train", train), ("validation", validation)):
            splits[split].extend(additional[index] for index in indices)
    return splits


def publish(output, splits, references):
    provenance = []
    for split in ("train", "validation", "test"):
        manifest = []
        folder = output / "images" / split
        folder.mkdir(parents=True)
        for image, digest in splits[split]:
            name = image.photo.name
            reference = references.get(name)
            filename = reference.path.name if split == "test" else name
            destination = folder / filename
            try:
                os.link(image.path, destination)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                shutil.copy2(image.path, destination)
            row = {"image_path": destination.relative_to(output).as_posix(),
                   "style": image.photo.style, "fashion_score": image.photo.score}
            manifest.append(row)
            provenance.append({
                **row, "split": split, "fashion144k_row": image.photo.row, "source_name": name,
                "source": image.origin, "rgb_sha256": digest,
                "fashion10k_image": reference.path.name if reference else "",
            })
        write_rows(output / f"{split}.csv", MANIFEST_FIELDS, manifest)
    write_rows(output / "provenance.csv", list(provenance[0]), provenance)


def build(args):
    total, photos = eligible_photos(args.metadata)
    references = read_reference(args.reference, args.reference_mapping, photos)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    warnings.filterwarnings("ignore", message="Corrupt EXIF data.*")
    with tempfile.TemporaryDirectory(prefix=".fashion_ex-", dir=args.output_dir.parent) as temporary:
        staged = Path(temporary) / "dataset"
        sources = source_images(photos, references, args.stylenet, args.archive, Path(temporary) / "extracted")
        unique, unreadable, conflicts = deduplicate(sources, references, args.workers)
        splits = prepare_splits(unique, references)
        publish(staged, splits, references)
        metadata = staged / "metadata"
        metadata.mkdir()
        for filename in METADATA_FILES:
            shutil.copy2(args.metadata / filename, metadata / filename)
        audit = {
            "seed": SEED, "original_rows": total, "eligible_labels": len(photos),
            "available_images": len(sources), "missing_images": len(photos) - len(sources),
            "unreadable_images": len(unreadable), "conflicting_duplicate_images": conflicts,
            "other_duplicate_images_removed": len(sources) - len(unreadable) - conflicts - len(unique),
            "total": len(unique),
            "source_counts": dict(Counter(item.origin for item, _ in unique.values())),
            "splits": {split: len(rows) for split, rows in splits.items()},
            "by_style": {split: {style: sum(item.photo.style == style for item, _ in rows)
                                 for style in STYLES} for split, rows in splits.items()},
        }
        (staged / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        (staged / "README.md").write_text(
            "# FashionEx\n\n"
            "FashionEx 使用 Fashion144k 中恰好命中八个目标风格之一、评分有效且像素可解码的照片。"
            "StyleNet 有同名照片时沿用其版本。按解码后的 RGB 像素去重，保留 Fashion10k 原测试集。"
            "新增照片按风格分层划分训练和验证。 [Fashion144k](https://esslab.jp/~ess/data/fashion144k/)"
            " · [StyleNet](https://esslab.jp/~ess/data/fashion144k_stylenet/)\n\n"
            f"共 {audit['total']:,} 张。训练 {audit['splits']['train']:,} 张，"
            f"验证 {audit['splits']['validation']:,} 张，测试 {audit['splits']['test']:,} 张。"
            "各清单采用 `image_path,style,fashion_score` 三列。"
            "完整来源、原始行号和像素校验值保存在 `provenance.csv`，筛选计数保存在 `audit.json`。\n\n"
            "构建脚本为 `build_fashion_ex.py`。将 `--archive` 指向官方压缩包或已解压目录，"
            "将 `--metadata` 指向本目录的 `metadata/`，并通过 `--output-dir` 指定新目录。\n",
            encoding="utf-8",
        )
        staged.rename(args.output_dir)
    print(json.dumps(audit, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Build FashionEx from all eligible Fashion144k photos.")
    parser.add_argument("--metadata", type=Path, required=True, help="Directory containing the three Fashion144k label files.")
    parser.add_argument("--archive", type=Path, required=True, help="Fashion144k tar.gz or extracted directory.")
    parser.add_argument("--stylenet", type=Path, default=DEFAULT_DATA_ROOT.with_name("Fashion144k_stylenet_v1"))
    parser.add_argument("--reference", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--reference-mapping", type=Path,
                        default=DEFAULT_DATA_ROOT / "official_scores.csv")
    parser.add_argument("--output-dir", type=Path, default=EXPANDED_DATA_ROOT)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    build(args)


if __name__ == "__main__":
    main()

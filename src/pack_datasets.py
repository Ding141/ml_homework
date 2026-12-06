import argparse
import csv
import hashlib
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def entries(parent, name):
    root = parent / name
    splits = ("train", "test") if name == "fashion10k" else ("train", "validation", "test")
    files = {"README.md": root / "README.md"}
    for split in splits:
        manifest = root / f"{split}.csv"
        files[manifest.name] = manifest
        with manifest.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                relative = PurePosixPath(row["image_path"])
                if relative.is_absolute() or ".." in relative.parts or relative.as_posix() in files:
                    raise ValueError(f"Invalid or repeated image path {relative} in {manifest}")
                files[relative.as_posix()] = root / relative

    if name == "fashion10k":
        mapping = root / "official_scores.csv"
        files[mapping.name] = mapping if mapping.is_file() else parent / "fashion10k_official_scores.csv"
    else:
        for relative in ("audit.json", "provenance.csv", "metadata/photos.txt",
                         "metadata/relvotes.mat", "metadata/tag_cco.mat"):
            files[relative] = root / relative
    return files


def pack(parent, output, name):
    archive = output / f"{name}.zip"
    staged = archive.with_suffix(".zip.tmp")
    files = entries(parent, name)
    with ZipFile(staged, "w", compresslevel=1) as handle:
        for relative, path in sorted(files.items()):
            compression = ZIP_STORED if path.suffix.lower() in {".jpg", ".jpeg", ".png"} else ZIP_DEFLATED
            handle.write(path, f"{name}/{relative}", compress_type=compression)
    with ZipFile(staged) as handle:
        bad = handle.testzip()
        if bad is not None or len(handle.infolist()) != len(files):
            raise ValueError(f"ZIP verification failed for {archive.name}, member {bad}")
    staged.replace(archive)
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    print(f"{archive.name}  {len(files):,} files  {archive.stat().st_size / 2**30:.2f} GiB", flush=True)
    return f"{digest}  {archive.name}\n"


def main():
    parser = argparse.ArgumentParser(description="Package the prepared Fashion10k and FashionEx datasets.")
    parser.add_argument("--source-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checksums = [pack(args.source_root, args.output_dir, name) for name in ("fashion10k", "fashion_ex")]
    (args.output_dir / "SHA256SUMS").write_text("".join(checksums), encoding="ascii")


if __name__ == "__main__":
    main()

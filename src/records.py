import csv
import json

from settings import STYLES


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, *, fields=None):
    if fields is None:
        rows = list(rows)
        fields = list(dict.fromkeys(key for row in rows for key in row))
    if fields:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def write_json(path, contents):
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)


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

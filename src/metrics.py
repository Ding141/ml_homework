import numpy as np

from records import write_csv
from settings import STYLES


STYLE_FIELDS = ("style", "support", "precision", "recall", "f1")


def classification_metrics(targets, predictions):
    size = len(STYLES)
    matrix = np.bincount(targets * size + predictions, minlength=size**2).reshape(size, size)
    correct = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = np.divide(correct, predicted, out=np.zeros(size), where=predicted > 0)
    recall = np.divide(correct, support, out=np.zeros(size), where=support > 0)
    f1 = np.divide(2 * correct, support + predicted, out=np.zeros(size), where=support + predicted > 0)
    overall = {"accuracy": correct.sum() / matrix.sum(), "macro_f1": f1.mean()}
    per_style = dict(zip(STYLES, zip(support, precision, recall, f1)))
    return overall, matrix, per_style


def regression_metrics(targets, predictions):
    errors = np.abs(predictions - targets)
    return {
        "mae": errors.mean(),
        "rmse": np.sqrt(np.mean(errors**2)),
        "acc_at_1": (errors <= 1.0).mean(),
    }


def selection_score(metrics):
    return float(metrics["macro_f1"] - metrics["mae"] / 9)


def write_classification(directory, targets, predictions):
    _, matrix, per_style = classification_metrics(targets, predictions)
    write_csv(directory / "per_style.csv", (
        dict(zip(STYLE_FIELDS, (style, *values))) for style, values in per_style.items()
    ), fields=STYLE_FIELDS)
    columns = ("true / predicted", *STYLES)
    write_csv(directory / "confusion.csv", (
        dict(zip(columns, (style, *counts))) for style, counts in zip(STYLES, matrix)
    ), fields=columns)
    return per_style

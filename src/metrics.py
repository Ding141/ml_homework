import numpy as np

from dataset import STYLES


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

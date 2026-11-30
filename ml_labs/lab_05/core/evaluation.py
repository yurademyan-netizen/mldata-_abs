"""Метрики та вимірювання часу для трьох підходів на тих самих вікнах."""
import platform
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from core.predictors import METHODS


def evaluate_predictions(y_true, y_pred, labels):
    """labels — класи моделі; 'unknown' статистичного методу рахується як помилка й показується окремим стовпцем."""
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm_labels = list(labels) + ["unknown"]
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "per_class": {c: {k: round(float(v), 4) for k, v in report[c].items()} for c in labels},
            "labels": cm_labels,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=cm_labels).tolist(),
            "n_windows": int(len(y_true)),
            "no_predictions_for": [c for c in labels if c not in set(y_pred)],
            "no_examples_for": [c for c in labels if c not in set(y_true)]}


def benchmark(registry, windows, method, reps=10):
    """processing_ms: підготовка входу методу + прогноз для вже сформованих вікон.
    Прогрів, потім 10 проходів по тому самому пакету; медіана часу проходу / кількість вікон."""
    fn = registry.predictor(method)
    for w in windows[:5]:
        fn(w)
    times = []
    for _ in range(reps):
        t0 = perf_counter()
        for w in windows:
            fn(w)
        times.append(perf_counter() - t0)
    return round(float(np.median(times) / len(windows) * 1000.0), 4)


def hardware():
    return {"cpu": platform.processor() or platform.machine(), "system": platform.platform(), "device": "CPU",
            "python": platform.python_version()}


def evaluate_all(registry, windows, reps=10):
    y_true = [w.label for w in windows]
    rows, metrics, preds = [], {}, {m: [] for m in METHODS}
    for m in METHODS:
        fn = registry.predictor(m)
        preds[m] = [fn(w)["predicted_label"] for w in windows]
        metrics[m] = evaluate_predictions(y_true, preds[m], registry.classes)
        rows.append({"method": m, "version": registry.versions[m], "test_windows": len(windows),
                     "accuracy": metrics[m]["accuracy"], "macro_f1": metrics[m]["macro_f1"],
                     "median_ms_per_window": benchmark(registry, windows, m, reps)})
    return {"summary": rows, "metrics": metrics, "predictions": preds, "y_true": y_true,
            "timing_protocol": {"warmup_windows": 5, "passes": reps, "batch_windows": len(windows),
                                "measured": "підготовка входу методу + прогноз; без читання CSV, HTTP, графіків і метрик",
                                **hardware()}}

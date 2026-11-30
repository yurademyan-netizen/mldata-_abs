"""Фінальне порівняння трьох підходів на спільному test без HTTP (прямий виклик функцій сервісу).
Запуск з кореня lab_05:  python scripts/run_evaluation.py
Результати: results/summary_table.csv, per_class_<method>.csv, confusion_<method>.csv, predictions_test.csv,
            disagreements.csv, evaluation.json."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.evaluation import evaluate_all  # noqa: E402
from core.predictors import METHODS, Registry  # noqa: E402
from core.preprocessing import extract_features, prepare  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
reg = Registry().load()
missing = [m for m in METHODS if not reg.available.get(m)]
if missing:
    sys.exit(f"Недоступні методи {missing}: {reg.errors}. Спершу виконайте ЛР4 і scripts/prepare_artifacts.py")

prep = prepare((ROOT / "data/test_labeled.csv").read_bytes(), reg.meta, for_evaluation=True)
ev = evaluate_all(reg, prep.windows, reps=10)
summary = pd.DataFrame(ev["summary"])
summary.to_csv(RES / "summary_table.csv", index=False)
print(summary.to_string(index=False))
for m in METHODS:
    mt = ev["metrics"][m]
    pd.DataFrame(mt["per_class"]).T.to_csv(RES / f"per_class_{m}.csv")
    pd.DataFrame(mt["confusion_matrix"], index=mt["labels"], columns=mt["labels"]).to_csv(RES / f"confusion_{m}.csv")
    print(f"\n{m}: confusion (рядки — справжній клас)\n", pd.DataFrame(mt["confusion_matrix"], index=mt["labels"], columns=mt["labels"]))

rows = []
for i, w in enumerate(prep.windows):
    row = {"window_id": w.window_id, "session_id": w.session_id, "t_start_ms": w.t_start, "true": w.label}
    for m in METHODS:
        row[m] = ev["predictions"][m][i]
    f = extract_features(w.acc)[0]
    row["amag_std"], row["ax_mean"] = round(float(f[10]), 3), round(float(f[0]), 3)
    d = reg.statistical_predict(w)["diagnostics"]
    row["gyro_mag_rms"] = d.get("gyro_mag_rms")
    rows.append(row)
pred = pd.DataFrame(rows)
pred.to_csv(RES / "predictions_test.csv", index=False)
dis = pred[(pred[METHODS].nunique(axis=1) > 1) | pred[METHODS].ne(pred["true"], axis=0).any(axis=1)]
dis.to_csv(RES / "disagreements.csv", index=False)
print(f"\nВікон, де підходи помиляються або розходяться: {len(dis)}")
print(dis.groupby(["true"] + METHODS).size().rename("вікон").reset_index().to_string(index=False))
json.dump({"summary": ev["summary"], "metrics": ev["metrics"], "timing_protocol": ev["timing_protocol"],
           "rejected_windows": prep.rejected, "warnings": prep.warnings, "n_disagreements": int(len(dis)),
           "disagreement_groups": dis.groupby(["true"] + METHODS).size().rename("n").reset_index().to_dict("records"),
           "service_versions": reg.meta.get("service_versions")},
          open(RES / "evaluation.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nЗбережено results/evaluation.json та CSV-таблиці")

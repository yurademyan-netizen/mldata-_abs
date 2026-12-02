"""Переносить вхідні дані з ЛР3 у lab_04/data: таблицю 12 ознак, поділ і довідку про обрану модель ЛР3.
Запуск з кореня lab_04 після виконання notebook ЛР3:  python sync_from_lab3.py"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LAB3 = ROOT.parent / "lab_03"
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

shutil.copyfile(LAB3 / "results/features_12.csv", DATA / "features_12.csv")
shutil.copyfile(LAB3 / "data/split.csv", DATA / "split.csv")

summary = json.load(open(LAB3 / "results/results_summary.json", encoding="utf-8"))
meta = json.load(open(LAB3 / "artifacts/metadata.json", encoding="utf-8"))
steps = {"Logistic Regression": "LogisticRegression", "k-NN": "KNeighborsClassifier", "Random Forest": "RandomForestClassifier"}
name = meta["model"]
ref = {
    "model": f"{name} (StandardScaler + {steps.get(name, name)}, {meta['params']})",
    "source": "ЛР3, обрано за validation",
    "val_macro_f1": summary["chosen"]["val_macro_f1"],
    "test_macro_f1": summary["test"]["macro_f1"],
    "test_accuracy": summary["test"]["accuracy"],
    "note": "test уже використовувався в ЛР3 (обмеження незалежності перевірки)",
}
json.dump(ref, open(DATA / "lab3_reference.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Оновлено data/features_12.csv, data/split.csv, data/lab3_reference.json:")
print(json.dumps(ref, ensure_ascii=False, indent=1))

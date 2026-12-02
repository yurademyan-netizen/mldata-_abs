"""Копіює підготовлений датасет ЛР1 у папки даних ЛР2 і ЛР3 (кожна лаба читає власну копію data/dataset.csv).

Запуск з папки lab_01 після виконання notebooks/analysis.ipynb:  python scripts/export_dataset.py
"""
import hashlib
import shutil
from pathlib import Path

LAB1 = Path(__file__).resolve().parent.parent
SRC = LAB1 / "data_processed" / "dataset.csv"
TARGETS = [LAB1.parent / "lab_02" / "data" / "dataset.csv", LAB1.parent / "lab_03" / "data" / "dataset.csv"]

md5 = hashlib.md5(SRC.read_bytes()).hexdigest()
for t in TARGETS:
    t.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC, t)
    print(f"{SRC.relative_to(LAB1.parent)} → {t.relative_to(LAB1.parent)}  (md5 {md5})")

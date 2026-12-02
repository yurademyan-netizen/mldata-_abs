"""Розпаковує архіви Sensor Logger з data_raw/zips/ у data_raw/<запис>/ і перевіряє журнал сесій.

Запуск з папки lab_01:  python scripts/unpack_recordings.py
Наявні папки не перезаписуються. Старі записи бігу (data_raw/old_running/zips/) розпаковуються
в data_raw/old_running/<запис>/ лише для історії: notebook їх не читає.
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data_raw"
NEEDED = ["Metadata.csv", "AccelerometerUncalibrated.csv", "GyroscopeUncalibrated.csv"]


def unpack(zip_dir, out_dir):
    for z in sorted(zip_dir.glob("*.zip")):
        dest = out_dir / z.stem
        if dest.exists():
            print(f"вже є: {dest.relative_to(RAW)}/")
            continue
        with zipfile.ZipFile(z) as f:
            # експорт Sensor Logger — пласкі CSV без вкладених папок; інше не розпаковуємо
            bad = [n for n in f.namelist() if len(Path(n).parts) != 1 or n.startswith(("/", "\\"))]
            if bad:
                sys.exit(f"{z.name}: неочікувані шляхи в архіві {bad}")
            f.extractall(dest)
        print(f"розпаковано: {z.relative_to(RAW)} → {dest.relative_to(RAW)}/")


unpack(RAW / "zips", RAW)
if (RAW / "old_running" / "zips").is_dir():
    unpack(RAW / "old_running" / "zips", RAW / "old_running")

sessions = pd.read_csv(RAW / "sessions.csv")
missing = [f"{r}/{n}" for r in sessions["recording"] for n in NEEDED if not (RAW / r / n).is_file()]
if missing:
    sys.exit(f"бракує файлів для sessions.csv: {missing}")
print(f"sessions.csv: {len(sessions)} записів, усі потрібні файли на місці")

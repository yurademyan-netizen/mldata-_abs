"""Створює демонстраційні CSV у форматі сервісу з датасету ЛР1 (../lab_03/data/dataset.csv).
Формат: timestamp (мс), ax, ay, az (м/с²), gx, gy, gz (рад/с), participant_id, session_id[, label]."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
src = pd.read_csv(ROOT.parent / "lab_03/data/dataset.csv")
split = pd.read_csv(ROOT / "data/split.csv")
out = pd.DataFrame({
    "timestamp": (src["timestamp_ns"] / 1e6).round(3),
    "ax": src["acc_x"], "ay": src["acc_y"], "az": src["acc_z"],
    "gx": src["gyro_x"], "gy": src["gyro_y"], "gz": src["gyro_z"],
    "participant_id": src["participant_id"], "session_id": src["session_id"], "label": src["activity"],
})
test_ids = set(split.loc[split.split == "test", "session_id"])
D = ROOT / "data"
out[out.session_id.isin(test_ids)].to_csv(D / "test_labeled.csv", index=False)
demo = out[out.session_id == "P01_walking_03"].drop(columns="label")
demo.to_csv(D / "demo_unlabeled.csv", index=False)
# некоректні файли для перевірок
(D / "bad_empty.csv").write_text("")
demo.drop(columns="ax").head(400).to_csv(D / "bad_no_ax.csv", index=False)
bad = demo.head(400).astype({"ay": object})
bad.loc[bad.index[5], "ay"] = "abc"
bad.to_csv(D / "bad_text.csv", index=False)
demo.head(100).to_csv(D / "bad_short.csv", index=False)
mixed = out[out.session_id == "P01_walking_03"].head(300).copy()
mixed.loc[mixed.index[200:], "label"] = "jumping"
mixed.to_csv(D / "bad_unknown_label.csv", index=False)
print("Створено:", sorted(p.name for p in D.glob("*.csv")))

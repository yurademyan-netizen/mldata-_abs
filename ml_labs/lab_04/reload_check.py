"""Перевірка в новому процесі: завантажити артефакти, передати один НЕстандартизований рядок ознак,
застосувати scaler один раз і зробити прогноз. Друкує JSON з класом і logits."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from mlp_model import ActivityMLP  # noqa: E402

ART = Path(__file__).parent / "artifacts"
meta = json.load(open(ART / "metadata.json", encoding="utf-8"))
scaler = joblib.load(ART / "scaler.joblib")
model = ActivityMLP(len(meta["feature_order"]), len(meta["classes"]))
model.load_state_dict(torch.load(ART / "mlp_state.pt", map_location="cpu"))
model.eval()
row = json.load(open(ART / "control_row.json", encoding="utf-8"))
x = np.array([[row["features"][f] for f in meta["feature_order"]]], dtype=np.float32)
x = scaler.transform(x).astype(np.float32)          # стандартизуємо рівно один раз
with torch.inference_mode():
    logits = model(torch.from_numpy(x)).numpy()[0]
print(json.dumps({"class": meta["classes"][int(np.argmax(logits))], "logits": logits.tolist()}))

"""Збирає артефакти ЛР2–ЛР4 у lab_05/artifacts і записує metadata.json.
Запуск з кореня lab_05:  python scripts/prepare_artifacts.py
Очікувана структура:  ml_labs/lab_02, ml_labs/lab_03, ml_labs/lab_04, ml_labs/lab_05."""
import json
import platform
import shutil
import sys
from pathlib import Path

import sklearn

ROOT = Path(__file__).resolve().parent.parent
LABS = ROOT.parent
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)


def copy(src, dst):
    src = LABS / src
    if not src.exists():
        print(f"НЕМАЄ: {src}")
        return False
    shutil.copyfile(src, ART / dst)
    print(f"скопійовано: {src.relative_to(LABS)} -> artifacts/{dst}")
    return True


copy("lab_02/config.json", "rules_config.json")
copy("lab_03/artifacts/activity_pipeline.joblib", "ml_pipeline.joblib")
copy("lab_03/artifacts/metadata.json", "ml_metadata.json")
mlp_ok = copy("lab_04/artifacts/mlp_state.pt", "mlp_state.pt") & copy("lab_04/artifacts/scaler.joblib", "mlp_scaler.joblib") \
    & copy("lab_04/artifacts/metadata.json", "mlp_metadata.json")
if (LABS / "lab_03/data/split.csv").exists():
    shutil.copyfile(LABS / "lab_03/data/split.csv", ROOT / "data/split.csv")

rules = json.load(open(ART / "rules_config.json", encoding="utf-8"))
ml_meta = json.load(open(ART / "ml_metadata.json", encoding="utf-8"))
mlp_meta = json.load(open(ART / "mlp_metadata.json", encoding="utf-8")) if (ART / "mlp_metadata.json").exists() else {}
assert ml_meta["feature_order"] == (mlp_meta.get("feature_order") or ml_meta["feature_order"]), "різний порядок ознак ML і MLP"

versions = {"python": platform.python_version(), "sklearn": sklearn.__version__}
try:
    import torch
    versions["torch"] = torch.__version__
except ImportError:
    versions["torch"] = None
try:
    import fastapi, streamlit  # noqa: E401
    versions["fastapi"], versions["streamlit"] = fastapi.__version__, streamlit.__version__
except ImportError:
    pass

CLASSES = ["standing", "walking", "running"]          # порядок для таблиць і матриць помилок
ML_VERSION = {"Logistic Regression": "ml_lr_v1", "k-NN": "ml_knn_v1", "Random Forest": "ml_rf_v1"}
assert set(CLASSES) == set(ml_meta["classes"]), "класи ML-моделі відрізняються"
meta = {
    "classes": CLASSES,
    "feature_order": ml_meta["feature_order"],
    "channels": {"acc": ["ax", "ay", "az"], "gyro": ["gx", "gy", "gz"]},
    "units": {"timestamp": "ms (epoch)", "acc": "m/s^2, with gravity", "gyro": "rad/s"},
    "fs_hz": 50, "window_samples": 150, "step_samples": 75, "window_s": 3.0, "step_s": 1.5, "max_gap_ms": 100.0,
    "std_ddof": 0,
    "csv": {"separator": ",", "required": ["timestamp", "ax", "ay", "az", "gx", "gy", "gz", "participant_id", "session_id"],
            "label": "label (лише для /evaluate)"},
    "models": {
        "statistical": {"version": rules.get("version", "rules_v1"), "source": "ЛР2", "features": [rules["feature_acc"], rules["feature_gyro"]],
                        "thresholds": rules["thresholds"]},
        "ml": {"version": ML_VERSION.get(ml_meta["model"], "ml_v1"), "source": "ЛР3",
               "type": f"{ml_meta['model']} ({ml_meta['params']})",
               "train_versions": ml_meta["versions"]},
        "mlp": {"version": mlp_meta.get("model_version", "mlp_v1"), "source": "ЛР4", "framework": "pytorch",
                "classes": mlp_meta.get("classes", ml_meta["classes"]), "train_versions": mlp_meta.get("versions")},
    },
    "service_versions": versions,
}
json.dump(meta, open(ART / "metadata.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("записано artifacts/metadata.json")
if not mlp_ok:
    print("УВАГА: артефактів MLP немає — спершу виконайте notebook ЛР4. Сервіс запуститься, але метод mlp буде недоступний (503).")
    sys.exit(0)

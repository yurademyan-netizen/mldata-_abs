"""Три підходи з ЛР2–ЛР4 з єдиним інтерфейсом. Моделі завантажуються один раз (Registry.load)."""
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from core.preprocessing import FEATURES_12, extract_features

ART = Path(__file__).resolve().parent.parent / "artifacts"
METHODS = ["statistical", "ml", "mlp"]


class MethodUnavailable(RuntimeError):
    """Потрібна модель не завантажена (повертається як 503)."""


class Registry:
    def __init__(self, art_dir=ART):
        self.art = Path(art_dir)
        self.meta = json.load(open(self.art / "metadata.json", encoding="utf-8"))
        self.classes = self.meta["classes"]
        self.available, self.errors, self.versions = {}, {}, {}
        self.rules = self.pipeline = self.mlp = self.mlp_scaler = None

    def load(self):
        assert self.meta["feature_order"] == FEATURES_12, "порядок ознак у metadata.json не збігається з кодом"
        # 1) статистичні правила (ЛР2)
        try:
            self.rules = json.load(open(self.art / "rules_config.json", encoding="utf-8"))
            self.versions["statistical"] = self.rules.get("version", "rules_v1")
            self.available["statistical"] = True
        except Exception as e:  # noqa: BLE001
            self.available["statistical"], self.errors["statistical"] = False, str(e)
        # 2) класична ML-модель (ЛР3)
        try:
            self.pipeline = joblib.load(self.art / "ml_pipeline.joblib")
            assert set(self.pipeline.classes_) == set(self.classes), "класи Pipeline не збігаються з metadata"
            self.versions["ml"] = self.meta["models"]["ml"]["version"]
            self.available["ml"] = True
        except Exception as e:  # noqa: BLE001
            self.available["ml"], self.errors["ml"] = False, str(e)
        # 3) MLP (ЛР4), PyTorch
        try:
            import torch
            from core.mlp_model import ActivityMLP
            m = ActivityMLP(len(FEATURES_12), len(self.classes))
            m.load_state_dict(torch.load(self.art / "mlp_state.pt", map_location="cpu"))
            m.eval()                                   # режим inference, без оновлення ваг
            self.mlp, self.torch = m, torch
            self.mlp_scaler = joblib.load(self.art / "mlp_scaler.joblib")
            self.mlp_classes = self.meta["models"]["mlp"]["classes"]
            self.versions["mlp"] = self.meta["models"]["mlp"]["version"]
            self.available["mlp"] = True
        except Exception as e:  # noqa: BLE001
            self.available["mlp"], self.errors["mlp"] = False, str(e)
        return self

    # --- окремі підходи: отримують те саме вікно ---
    def statistical_predict(self, w):
        cfg, th = self.rules, self.rules["thresholds"]
        a = float(np.std(np.linalg.norm(w.acc, axis=1), ddof=0))
        g = float(np.sqrt(np.mean(np.linalg.norm(w.gyro, axis=1) ** 2)))
        if a < th["rest_acc"] and g < th["rest_gyro"]:
            label = "standing"
        elif a >= th["run_acc"] and g >= th["run_gyro"]:
            label = "running"
        elif a < th["run_acc"] and g < th["run_gyro"] and not (a < th["rest_acc"] or g < th["rest_gyro"]):
            label = "walking"
        else:
            label = "unknown"                          # ознаки суперечать одна одній
        return {"predicted_label": label, "class_scores": None,
                "diagnostics": {cfg["feature_acc"]: round(a, 4), cfg["feature_gyro"]: round(g, 4)}}

    def ml_predict(self, w):
        x = extract_features(w.acc)
        probs = self.pipeline.predict_proba(x)[0]
        label = str(self.pipeline.classes_[int(np.argmax(probs))])
        return {"predicted_label": label,
                "class_scores": {str(c): round(float(p), 6) for c, p in zip(self.pipeline.classes_, probs)}}

    def mlp_predict(self, w):
        x = self.mlp_scaler.transform(extract_features(w.acc)).astype(np.float32)   # масштабуємо один раз
        with self.torch.inference_mode():
            logits = self.mlp(self.torch.from_numpy(x))
            probs = self.torch.softmax(logits, dim=1).numpy()[0]
        label = self.mlp_classes[int(np.argmax(probs))]
        return {"predicted_label": label,
                "class_scores": {c: round(float(p), 6) for c, p in zip(self.mlp_classes, probs)}}

    def predictor(self, method):
        if method not in METHODS:
            raise ValueError(f"невідомий метод: {method}")
        if not self.available.get(method):
            raise MethodUnavailable(f"метод {method} недоступний: {self.errors.get(method, 'модель не завантажена')}")
        return {"statistical": self.statistical_predict, "ml": self.ml_predict, "mlp": self.mlp_predict}[method]

    def run(self, w, method="all"):
        """Результати для одного вікна; для all — три результати в порядку statistical, ml, mlp."""
        selected = METHODS if method == "all" else [method]
        results = []
        for m in selected:
            fn = self.predictor(m)
            t0 = perf_counter()
            res = fn(w)
            elapsed = (perf_counter() - t0) * 1000.0
            results.append({"method": m, "predicted_label": res["predicted_label"], "model_version": self.versions[m],
                            "processing_ms": round(elapsed, 4), "class_scores": res["class_scores"],
                            **({"diagnostics": res["diagnostics"]} if "diagnostics" in res else {})})
        return results

    def health(self):
        return {"status": "ok" if all(self.available.get(m) for m in METHODS) else "degraded",
                "methods": {m: {"available": bool(self.available.get(m)), "version": self.versions.get(m),
                                "error": self.errors.get(m)} for m in METHODS},
                "classes": self.classes, "window_samples": self.meta["window_samples"],
                "step_samples": self.meta["step_samples"], "fs_hz": self.meta["fs_hz"]}

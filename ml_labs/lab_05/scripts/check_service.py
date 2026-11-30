"""Перевірки інтеграції (крок 11): сценарій — очікувано — фактично.
Запуск з кореня lab_05:  python scripts/check_service.py   → results/checks.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from api.main import app  # noqa: E402
from core.evaluation import evaluate_predictions  # noqa: E402
from core.predictors import METHODS, Registry  # noqa: E402
from core.preprocessing import prepare  # noqa: E402

D = ROOT / "data"
rows = []


def check(scenario, expected, ok, actual):
    rows.append({"сценарій": scenario, "очікувано": expected, "фактично": actual, "результат": "OK" if ok else "FAIL"})
    print(("OK   " if ok else "FAIL ") + scenario + " — " + str(actual))


def post(client, path, fname, **params):
    return client.post(path, params=params, files={"file": (fname, (D / fname).read_bytes(), "text/csv")})


with TestClient(app) as client:
    h = client.get("/health").json()
    check("GET /health", "усі три методи доступні", h["status"] == "ok", h["status"])

    # 1. контрольне вікно: локальна функція == API для кожного методу
    reg = Registry().load()
    local_prep = prepare((D / "demo_unlabeled.csv").read_bytes(), reg.meta)
    w0 = local_prep.windows[0]
    for m in METHODS:
        api = post(client, "/predict", "demo_unlabeled.csv", method=m).json()["windows"][0]
        a, loc = api["results"][0], reg.run(w0, m)[0]
        same = a["predicted_label"] == loc["predicted_label"] and api["window_id"] == w0.window_id
        if loc["class_scores"]:
            same &= np.allclose([a["class_scores"][c] for c in reg.classes], [loc["class_scores"][c] for c in reg.classes], atol=1e-6)
        check(f"контрольне вікно, {m}: локально vs API", "той самий клас, оцінки ±1e-6", same, a["predicted_label"])

    # 2. режим all == окремі методи
    all_resp = post(client, "/predict", "demo_unlabeled.csv", method="all").json()
    single = {m: post(client, "/predict", "demo_unlabeled.csv", method=m).json() for m in METHODS}
    eq = all(all_resp["windows"][i]["results"][j]["predicted_label"] == single[m]["windows"][i]["results"][0]["predicted_label"]
             for j, m in enumerate(METHODS) for i in range(len(all_resp["windows"])))
    check("all vs окремі методи", "однакові прогнози для всіх вікон", eq, f"{len(all_resp['windows'])} вікон")

    # 3. CSV без label
    check("POST /predict без label", "200 і прогнози", single["ml"]["accepted_windows"] > 0, f"{single['ml']['accepted_windows']} вікон")
    r = post(client, "/evaluate", "demo_unlabeled.csv")
    check("POST /evaluate без label", "422 з поясненням", r.status_code == 422, f"{r.status_code}: {r.json().get('detail')}")

    # 4. некоректні файли
    for f, what in [("bad_empty.csv", "порожній файл"), ("bad_no_ax.csv", "немає ax"), ("bad_text.csv", "нечислове значення"),
                    ("bad_short.csv", "закоротка сесія"), ("bad_unknown_label.csv", "невідомий клас (evaluate)")]:
        path = "/evaluate" if "label" in f else "/predict"
        r = post(client, path, f)
        check(f"{what}", "4xx з поясненням", 400 <= r.status_code < 500, f"{r.status_code}: {r.json().get('detail')}")
    r = post(client, "/predict", "demo_unlabeled.csv", method="svm")
    check("невідомий method", "422", r.status_code == 422, str(r.status_code))

    # 5. розмічений test: однакові вікна для всіх методів і метрики == пряма функція
    ev = post(client, "/evaluate", "test_labeled.csv").json()
    ids = [w["window_id"] for w in ev["windows"]]
    counts = {m["method"]: m["test_windows"] for m in ev["summary"]}
    check("evaluate: однакові window_id і кількість вікон", "однакові для трьох методів",
          len(set(counts.values())) == 1 and len(ids) == len(set(ids)), str(counts))
    y_true = [w["true_label"] for w in ev["windows"]]
    ok = True
    for j, m in enumerate(METHODS):
        y_pred = [w["results"][j]["predicted_label"] for w in ev["windows"]]
        direct = evaluate_predictions(y_true, y_pred, reg.classes)
        ok &= direct["macro_f1"] == ev["metrics"][m]["macro_f1"] and direct["accuracy"] == ev["metrics"][m]["accuracy"]
    check("метрики API == пряма функція оцінювання", "збігаються", ok, "macro-F1 і accuracy")

# 6. перезапуск: нове завантаження моделей відтворює контрольний прогноз
with TestClient(app) as client2:
    again = client2.post("/predict", params={"method": "all"},
                         files={"file": ("demo_unlabeled.csv", (D / "demo_unlabeled.csv").read_bytes(), "text/csv")}).json()
    same = [r["predicted_label"] for r in again["windows"][0]["results"]] == [r["predicted_label"] for r in all_resp["windows"][0]["results"]]
    check("після перезапуску", "контрольний прогноз відтворюється", same, [r["predicted_label"] for r in again["windows"][0]["results"]])

rows.append({"сценарій": "Streamlit при вимкненому API", "очікувано": "повідомлення про недоступність",
             "фактично": "перевірити вручну: зупинити uvicorn і оновити сторінку", "результат": "вручну"})
pd.DataFrame(rows).to_csv(ROOT / "results/checks.csv", index=False)
print("\nЗбережено results/checks.csv")

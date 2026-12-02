"""Streamlit-інтерфейс для тестування сервісу (ЛР5).
Запуск з кореня проєкту:  python -m streamlit run ui/app.py
Моделі, ознаки й метрики рахує FastAPI; UI лише надсилає файл і показує відповідь."""
import io
import json
import os

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("ACTIVITY_API", "http://127.0.0.1:8000")
TIMEOUT = 60
UA = {"standing": "стояння", "walking": "ходьба", "running": "біг", "unknown": "unknown"}

st.set_page_config(page_title="Розпізнавання активності", layout="wide")
st.title("Розпізнавання фізичної активності")
st.caption("Статистичні правила (ЛР2) · ML-модель (ЛР3; версія — у бічній панелі) · MLP (ЛР4) — через FastAPI")


def api_call(path, **kwargs):
    """Повертає (json, помилка). Помилка — зрозумілий текст для користувача."""
    try:
        r = requests.request(kwargs.pop("verb", "post"), f"{API}{path}", timeout=TIMEOUT, **kwargs)
    except requests.exceptions.Timeout:
        return None, f"Сервер не відповів за {TIMEOUT} с"
    except requests.exceptions.RequestException:
        return None, f"API недоступний за адресою {API}. Запустіть: python -m uvicorn api.main:app --port 8000"
    if r.status_code != 200:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text
        return None, f"Помилка {r.status_code}: {detail}"
    return r.json(), None


with st.sidebar:
    st.subheader("Стан сервісу")
    health, err = api_call("/health", verb="get")
    if err:
        st.error(err)
    else:
        for m, info in health["methods"].items():
            st.write(("✅ " if info["available"] else "❌ ") + f"{m} — {info['version'] or info['error']}")
        st.caption(f"Вікно {health['window_samples']} вимірювань, крок {health['step_samples']}, {health['fs_hz']} Гц")

file = st.file_uploader("Сенсорний CSV (timestamp, ax, ay, az, gx, gy, gz, participant_id, session_id[, label])", type=["csv"])
if file is None:
    st.info("Завантажте CSV, наприклад data/demo_unlabeled.csv або data/test_labeled.csv")
    st.stop()

raw = file.getvalue()
try:
    df = pd.read_csv(io.BytesIO(raw))
except Exception as e:  # noqa: BLE001
    st.error(f"Файл не читається як CSV: {e}")
    df = None
if df is not None:
    st.write(f"Рядків: **{len(df)}**, стовпці: {', '.join(df.columns)}")
    st.dataframe(df.head(5))
    if {"session_id", "timestamp", "ax", "ay", "az"} <= set(df.columns):
        sid = st.selectbox("Сесія для графіка", sorted(df["session_id"].astype(str).unique()))
        d = df[df["session_id"].astype(str) == sid]
        t = (pd.to_numeric(d["timestamp"], errors="coerce") - pd.to_numeric(d["timestamp"], errors="coerce").min()) / 1000
        st.line_chart(pd.DataFrame({"ax": d["ax"].to_numpy(), "ay": d["ay"].to_numpy(), "az": d["az"].to_numpy()},
                                   index=t.round(2).to_numpy()), height=260)
        st.caption("Прискорення ax, ay, az (м/с²) за час від початку сесії (с)")

method = st.selectbox("Підхід", ["all", "statistical", "ml", "mlp"])
c1, c2 = st.columns(2)
do_predict = c1.button("Розпізнати", type="primary")
do_eval = c2.button("Оцінити розмічений набір")

if do_predict:
    with st.spinner("Обробка..."):
        res, err = api_call("/predict", params={"method": method}, files={"file": (file.name, raw, "text/csv")})
    if err:
        st.error(err)
    else:
        st.success(f"Прийнято вікон: {res['accepted_windows']}, відхилено: {res['rejected_windows']}")
        for w in res["warnings"]:
            st.warning(w)
        rows = []
        for w in res["windows"]:
            row = {"window_id": w["window_id"], "сесія": w["session_id"]}
            for r in w["results"]:
                row[f"{r['method']}: клас"] = UA.get(r["predicted_label"], r["predicted_label"])
                row[f"{r['method']}: мс"] = r["processing_ms"]
            rows.append(row)
        table = pd.DataFrame(rows)
        st.dataframe(table, height=360)
        st.info("Метрики якості недоступні: для прогнозу мітки не використовуються. "
                "Оцінка softmax — це не точність прогнозу.")
        st.download_button("Завантажити CSV", table.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")
        st.download_button("Завантажити JSON", json.dumps(res, ensure_ascii=False, indent=1).encode("utf-8"),
                           "predictions.json", "application/json")

if do_eval:
    with st.spinner("Оцінювання трьох підходів..."):
        res, err = api_call("/evaluate", files={"file": (file.name, raw, "text/csv")})
    if err:
        st.error(err)
    else:
        st.success(f"Оцінено вікон: {res['accepted_windows']}, відхилено: {res['rejected_windows']}")
        for w in res["warnings"]:
            st.warning(w)
        st.subheader("Підсумкова таблиця")
        st.dataframe(pd.DataFrame(res["summary"]))
        st.caption(f"Час: медіана {res['timing_protocol']['passes']} проходів після прогріву, мс на вікно; "
                   f"{res['timing_protocol']['measured']}; {res['timing_protocol']['cpu']}")
        cols = st.columns(3)
        for col, m in zip(cols, res["methods"]):
            mt = res["metrics"][m]
            with col:
                st.markdown(f"**{m}** — accuracy {mt['accuracy']:.3f}, macro-F1 {mt['macro_f1']:.3f}")
                labels = [UA[c] for c in mt["labels"]]
                st.dataframe(pd.DataFrame(mt["confusion_matrix"], index=labels, columns=labels))
                st.dataframe(pd.DataFrame(mt["per_class"]).T.round(3))
        rows = []
        for w in res["windows"]:
            row = {"window_id": w["window_id"], "справжній": UA[w["true_label"]]}
            for r in w["results"]:
                row[r["method"]] = UA.get(r["predicted_label"], r["predicted_label"])
            rows.append(row)
        table = pd.DataFrame(rows)
        diff = table[(table[res["methods"]].nunique(axis=1) > 1) | (table[res["methods"]].ne(table["справжній"], axis=0).any(axis=1))]
        st.subheader(f"Вікна, де підходи помиляються або розходяться ({len(diff)})")
        st.dataframe(diff, height=300)
        st.download_button("Завантажити JSON", json.dumps(res, ensure_ascii=False, indent=1).encode("utf-8"),
                           "evaluation.json", "application/json")

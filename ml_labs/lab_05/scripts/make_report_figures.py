"""Рисунки для звіту ЛР5: схема потоку даних і сигнали вікон, де підходи помиляються або розходяться.
Запуск з кореня lab_05 після scripts/run_evaluation.py:  python scripts/make_report_figures.py
Результат: figures/fig1_flow.png, figures/fig2_disagreements.png, results/selected_windows.csv"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.predictors import METHODS, Registry  # noqa: E402
from core.preprocessing import prepare  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
# назва обраної в ЛР3 моделі для схеми (модель обирається за validation і може змінюватися)
ML_MODEL = json.load(open(ROOT / "artifacts/ml_metadata.json", encoding="utf-8"))["model"]
ML_SHORT = {"Logistic Regression": "StandardScaler + LogReg", "k-NN": "StandardScaler + k-NN"}.get(ML_MODEL, ML_MODEL)
UA = {"standing": "стояння", "walking": "ходьба", "running": "біг", "unknown": "unknown"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "legend.frameon": False})

# ---------- 1. Схема потоку даних ----------
fig, ax = plt.subplots(figsize=(10.5, 5.0))
ax.set_xlim(0, 120); ax.set_ylim(0, 50); ax.axis("off")


def box(x, y, w, h, text, fc="#f3f6fb", ec="#5b7db1"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6, color="#1d1d1d", linespacing=1.3)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, lw=1.0, color="#555555"))


TOP, MID, BOT, H = 36, 19, 2, 10
box(0.5, TOP, 15, H, "Streamlit UI\nui/app.py", fc="#fff6ec", ec="#d08a3c")
box(0.5, MID, 15, H, "CSV\ntimestamp, ax…gz,\nparticipant_id,\nsession_id [, label]", fc="#ffffff", ec="#999999")
box(20, TOP, 17, H, "FastAPI\n/health\n/predict, /evaluate")
box(41, TOP, 21, H, "Перевірка CSV\nстовпці, числа,\nпорядок часу, дублікати")
box(66, TOP, 24, H, "Вікна 3 с, крок 1,5 с\n(150 / 75 вимірювань),\nне через розриви > 100 мс")
box(94, TOP, 25.5, H, "12 ознак\nmean, std, RMS\nдля ax, ay, az, |a|")
box(41, MID, 21, H, "Правила ЛР2\nstd|a| і rms|ω|\n→ клас або unknown", fc="#eef7ee", ec="#4f9a57")
box(66, MID, 24, H, f"Pipeline ЛР3\n{ML_SHORT}\n→ predict_proba", fc="#eef7ee", ec="#4f9a57")
box(94, MID, 25.5, H, "MLP ЛР4 (PyTorch)\nscaler → logits\n→ softmax", fc="#eef7ee", ec="#4f9a57")
box(41, BOT, 49, H, "Спільний формат результату для кожного вікна:\nwindow_id, межі, method, predicted_label,\n"
    "model_version, processing_ms, class_scores (null для правил)")
box(94, BOT, 25.5, H, "/evaluate: accuracy,\nmacro-F1, звіт за класами,\nматриці помилок")
arrow(15.8, TOP + 5, 19.7, TOP + 5); arrow(8, MID + H + 0.3, 8, TOP - 0.3)
arrow(37.3, TOP + 5, 40.7, TOP + 5); arrow(62.3, TOP + 5, 65.7, TOP + 5); arrow(90.3, TOP + 5, 93.7, TOP + 5)
arrow(78, TOP - 0.3, 51.5, MID + H + 0.3)                              # сигнал вікна → правила
arrow(106.7, TOP - 0.3, 78, MID + H + 0.3); arrow(106.7, TOP - 0.3, 106.7, MID + H + 0.3)   # ознаки → ML, MLP
arrow(51.5, MID - 0.3, 58, BOT + H + 0.3); arrow(78, MID - 0.3, 70, BOT + H + 0.3)
arrow(106.7, MID - 0.3, 84, BOT + H + 0.3)
arrow(90.3, BOT + 5, 93.7, BOT + 5)
ax.plot([40.7, 28.5], [BOT + 5, BOT + 5], color="#555555", lw=1.0)
arrow(28.5, BOT + 5, 28.5, TOP - 0.3)
ax.text(29.5, 20, "JSON-відповідь → UI", rotation=90, fontsize=7.2, color="#555555", va="center")
ax.text(0.5, 49, "Моделі завантажуються один раз (lifespan); у сервісі немає fit / fit_transform; scaler застосовується один раз",
        fontsize=7.6, color="#444444")
fig.savefig(FIG / "fig1_flow.png", bbox_inches="tight")
plt.close(fig)

# ---------- 2. Сигнали вікон з розходженнями ----------
reg = Registry().load()
prep = prepare((ROOT / "data/test_labeled.csv").read_bytes(), reg.meta, for_evaluation=True)
by_id = {w.window_id: w for w in prep.windows}
sess_start = {}
for w in prep.windows:
    sess_start[w.session_id] = min(sess_start.get(w.session_id, w.t_start), w.t_start)
dis = pd.read_csv(RES / "disagreements.csv")
pred = pd.read_csv(RES / "predictions_test.csv")

# по одному вікну з кожної групи (справжній клас + три прогнози), найчисленніші групи першими
groups = dis.groupby(["true"] + METHODS).size().rename("n").reset_index().sort_values("n", ascending=False)
chosen = []
for _, g in groups.iterrows():
    m = dis
    for c in ["true"] + METHODS:
        m = m[m[c] == g[c]]
    chosen.append(m.iloc[len(m) // 2])
    if len(chosen) == 3:
        break
# якщо розходжень менше трьох — доповнюємо правильними контрольними вікнами
if len(chosen) < 3:
    ok = pred[~pred.window_id.isin(dis.window_id)]
    for cls in ["walking", "running", "standing"]:
        c = ok[ok.true == cls]
        if len(c) and len(chosen) < 3:
            chosen.append(c.iloc[len(c) // 2])
sel = pd.DataFrame(chosen).reset_index(drop=True)
sel.to_csv(RES / "selected_windows.csv", index=False)

n = len(sel)
fig, axes = plt.subplots(n, 2, figsize=(9.2, 2.15 * n), gridspec_kw={"width_ratios": [3, 1]})
axes = np.atleast_2d(axes)
for i, r in sel.iterrows():
    w = by_id[r.window_id]
    t = np.arange(len(w.acc)) / 50.0
    a = axes[i, 0]
    for k, (name, col) in enumerate(zip(["ax", "ay", "az"], ["#257de0", "#f47230", "#4f9a57"])):
        a.plot(t, w.acc[:, k], lw=0.9, color=col, label=name)
    a.plot(t, np.linalg.norm(w.acc, axis=1), lw=0.9, color="#333333", ls="--", label="|a|")
    a.set_xlim(0, 3); a.set_ylabel("м/с²")
    preds = ", ".join(f"{m}: {UA[r[m]]}" for m in METHODS)
    a.set_title(f"{r.window_id} (з {(w.t_start - sess_start[w.session_id]) / 1000:.1f} с сесії)   "
                f"справжній: {UA[r.true]}\n{preds}", fontsize=8, loc="left")
    if i == 0:
        a.legend(ncol=4, fontsize=7, loc="upper right")
    if i == n - 1:
        a.set_xlabel("час у вікні, с")
    g = axes[i, 1]
    g.plot(t, np.linalg.norm(w.gyro, axis=1), lw=0.9, color="#8a5cc2")
    g.set_xlim(0, 3); g.set_title(f"|ω|, рад/с; rms = {r.gyro_mag_rms:.2f}", fontsize=8, loc="left")
    if i == n - 1:
        g.set_xlabel("час у вікні, с")
fig.tight_layout()
fig.savefig(FIG / "fig2_disagreements.png", bbox_inches="tight")
plt.close(fig)
print(sel[["window_id", "true"] + METHODS + ["amag_std", "ax_mean", "gyro_mag_rms"]].to_string(index=False))
print("Збережено figures/fig1_flow.png, figures/fig2_disagreements.png, results/selected_windows.csv")

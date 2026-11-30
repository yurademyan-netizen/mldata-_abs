"""Статистичний (пороговий) алгоритм розпізнавання активності — ЛР2.

Запуск:
    python activity_rules.py --input data/test.csv --config config.json --output results/predictions.csv
                             [--features results/features.csv]

Вхідний CSV: timestamp_ns (або timestamp), acc_x/acc_y/acc_z (або ax/ay/az, м/с², з гравітацією),
gyro_x/gyro_y/gyro_z (або gx/gy/gz, рад/с), session_id; participant_id і activity — необов'язкові.
Колонка activity використовується лише для оцінювання, але не як ознака.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

ALIASES = {"ax": "acc_x", "ay": "acc_y", "az": "acc_z", "gx": "gyro_x", "gy": "gyro_y", "gz": "gyro_z",
           "label": "activity"}
REQUIRED = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "session_id"]
CLASSES = ["standing", "walking", "running"]


def load_csv(path):
    """Читає CSV, уніфікує назви колонок і перевіряє обов'язкові поля."""
    df = pd.read_csv(path)
    df = df.rename(columns={k: v for k, v in ALIASES.items() if k in df.columns})
    if "timestamp_ns" not in df.columns:
        if "timestamp" not in df.columns:
            raise ValueError("немає колонки timestamp_ns або timestamp")
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        if ts.isna().any():
            raise ValueError("timestamp містить нерозпізнані значення")
        df["timestamp_ns"] = ts.astype("int64")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"відсутні обов'язкові колонки: {missing}")
    if "participant_id" not in df.columns:
        df["participant_id"] = "unknown"
    for c in REQUIRED[:6]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # підготовка: сортування за часом у межах сесії, вилучення технічних дублікатів міток
    df = df.sort_values(["participant_id", "session_id", "timestamp_ns"])
    df = df.drop_duplicates(["participant_id", "session_id", "timestamp_ns"])
    return df.reset_index(drop=True)


def make_windows(df, win_s, step_s, fs=50.0, max_gap_s=0.1):
    """Ділить кожну сесію на вікна; вікна не перетинають межі сесій і розриви > max_gap_s."""
    n, step = int(round(win_s * fs)), int(round(step_s * fs))
    windows, dropped = [], 0
    for (pid, sid), d in df.groupby(["participant_id", "session_id"], sort=False):
        t = d["timestamp_ns"].to_numpy() / 1e9
        # розбиття сесії на безперервні сегменти за розривами
        cuts = np.where(np.diff(t) > max_gap_s)[0] + 1
        bounds = np.split(np.arange(len(d)), cuts)
        k = 0
        for seg in bounds:
            usable = (len(seg) - n) // step + 1 if len(seg) >= n else 0
            leftover = len(seg) - ((usable - 1) * step + n) if usable else len(seg)
            dropped += 1 if leftover > 0 else 0          # неповне вікно в кінці сегмента відкидається
            for j in range(usable):
                idx = seg[j * step: j * step + n]
                windows.append({"participant_id": pid, "session_id": sid, "window": k,
                                "t_start": float(t[idx[0]]), "t_end": float(t[idx[-1]]),
                                "rows": d.iloc[idx]})
                k += 1
    return windows, dropped


def window_stats(rows):
    """Статистики вікна для модулів |a| і |ω| (ddof=0)."""
    a = np.sqrt((rows[["acc_x", "acc_y", "acc_z"]] ** 2).sum(axis=1)).to_numpy()
    g = np.sqrt((rows[["gyro_x", "gyro_y", "gyro_z"]] ** 2).sum(axis=1)).to_numpy()
    out = {}
    for name, s in [("acc_mag", a), ("gyro_mag", g)]:
        out[f"{name}_mean"] = float(np.mean(s))
        out[f"{name}_std"] = float(np.std(s, ddof=0))
        out[f"{name}_range"] = float(np.max(s) - np.min(s))
        out[f"{name}_rms"] = float(np.sqrt(np.mean(s ** 2)))
        out[f"{name}_iqr"] = float(np.percentile(s, 75) - np.percentile(s, 25))
    return out


def classify(feat, cfg):
    """Порогові правила. Повертає (predicted_activity, status).

    Порядок правил:
      1) невалідне вікно → invalid_input;
      2) обидві ознаки нижчі за пороги спокою → standing;
      3) обидві ознаки не нижчі за пороги бігу → running;
      4) обидві ознаки нижчі за пороги бігу (і не спокій) → walking;
      5) ознаки суперечать одна одній → unknown.
    Рівність порогу відносить вікно до вищого класу (умова «не нижче»).
    """
    a, g = feat.get(cfg["feature_acc"]), feat.get(cfg["feature_gyro"])
    if a is None or g is None or not np.isfinite(a) or not np.isfinite(g):
        return "", "invalid_input"
    th = cfg["thresholds"]
    rest_a, rest_g = a < th["rest_acc"], g < th["rest_gyro"]
    run_a, run_g = a >= th["run_acc"], g >= th["run_gyro"]
    if rest_a and rest_g:
        return "standing", "ok"
    if run_a and run_g:
        return "running", "ok"
    if not run_a and not run_g and not (rest_a or rest_g):
        return "walking", "ok"
    return "unknown", "unknown"


def run(df, cfg):
    """Повний прохід: вікна → ознаки → правила. Повертає (features_df, predictions_df, dropped)."""
    windows, dropped = make_windows(df, cfg["window_s"], cfg["step_s"], cfg["fs_hz"], cfg["max_gap_s"])
    feats, preds = [], []
    for w in windows:
        rows = w["rows"]
        min_rows = int(cfg["min_fill"] * cfg["window_s"] * cfg["fs_hz"])
        valid = len(rows) >= min_rows and np.isfinite(rows[REQUIRED[:6]].to_numpy()).all()
        f = window_stats(rows) if valid else {}
        label = rows["activity"].iloc[0] if "activity" in rows.columns and rows["activity"].nunique() == 1 else None
        base = {"participant_id": w["participant_id"], "session_id": w["session_id"], "window": w["window"],
                "t_start": w["t_start"], "t_end": w["t_end"]}
        feats.append({**base, **f, "activity": label})
        pred, status = classify(f, cfg) if valid else ("", "invalid_input")
        preds.append({**base, "predicted_activity": pred, "status": status, "true_activity": label})
    return pd.DataFrame(feats), pd.DataFrame(preds), dropped


def main(argv=None):
    ap = argparse.ArgumentParser(description="Пороговий класифікатор активності (ЛР2)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--features")
    args = ap.parse_args(argv)
    cfg = json.load(open(args.config, encoding="utf-8"))
    try:
        df = load_csv(args.input)
    except ValueError as e:
        print(f"invalid_input: {e}", file=sys.stderr)
        return 2
    feats, preds, dropped = run(df, cfg)
    if preds.empty:
        print(f"invalid_input: жодного повного вікна {cfg['window_s']} с (замало вимірювань)", file=sys.stderr)
        return 3
    preds.to_csv(args.output, index=False)
    if args.features:
        feats.to_csv(args.features, index=False)
    print(f"вікон: {len(preds)}, ok: {(preds.status == 'ok').sum()}, unknown: {(preds.status == 'unknown').sum()}, "
          f"invalid: {(preds.status == 'invalid_input').sum()}, відкинуто неповних вікон: {dropped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

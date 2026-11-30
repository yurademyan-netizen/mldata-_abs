"""Вікна та ознаки для ЛР3–ЛР5 (одна реалізація для навчання й inference)."""
import numpy as np
import pandas as pd

FS_HZ = 50.0
WIN = 150      # 3 с при 50 Гц
STEP = 75      # 1,5 с
ACC = ["acc_x", "acc_y", "acc_z"]
GYR = ["gyro_x", "gyro_y", "gyro_z"]
FEATURES_12 = [f"{c}_{s}" for c in ["ax", "ay", "az", "amag"] for s in ["mean", "std", "rms"]]
FEATURES_GYRO = [f"{c}_{s}" for c in ["gx", "gy", "gz", "gmag"] for s in ["mean", "std", "rms"]]


def _stats(sig):
    return [float(np.mean(sig)), float(np.std(sig, ddof=0)), float(np.sqrt(np.mean(sig ** 2)))]


def window_features(acc_xyz, gyro_xyz=None):
    """acc_xyz: масив [N, 3] у м/с²; повертає 12 ознак (або 24 з гіроскопом) у фіксованому порядку."""
    acc_xyz = np.asarray(acc_xyz, dtype=float)
    assert acc_xyz.ndim == 2 and acc_xyz.shape[1] == 3 and np.isfinite(acc_xyz).all()
    mag = np.linalg.norm(acc_xyz, axis=1)
    out = []
    for s in [acc_xyz[:, 0], acc_xyz[:, 1], acc_xyz[:, 2], mag]:
        out += _stats(s)
    if gyro_xyz is not None:
        gyro_xyz = np.asarray(gyro_xyz, dtype=float)
        gmag = np.linalg.norm(gyro_xyz, axis=1)
        for s in [gyro_xyz[:, 0], gyro_xyz[:, 1], gyro_xyz[:, 2], gmag]:
            out += _stats(s)
    return np.array(out)


def make_windows(df, win=WIN, step=STEP, max_gap_s=0.1):
    """Вікна всередині кожної пари (participant_id, session_id); не перетинають розриви > max_gap_s.
    Повертає таблицю: window_id, participant_id, session_id, t_start, t_end, label (якщо однозначна), 24 ознаки."""
    rows = []
    for (pid, sid), d in df.groupby(["participant_id", "session_id"], sort=False):
        d = d.sort_values("timestamp_ns")
        t = d["timestamp_ns"].to_numpy() / 1e9
        cuts = np.where(np.diff(t) > max_gap_s)[0] + 1
        A, G = d[ACC].to_numpy(), d[GYR].to_numpy()
        labels = d["activity"].to_numpy() if "activity" in d.columns else None
        k = 0
        for seg in np.split(np.arange(len(d)), cuts):
            for s0 in range(0, len(seg) - win + 1, step):
                idx = seg[s0:s0 + win]
                lab = None
                if labels is not None:
                    u = pd.unique(labels[idx])
                    lab = u[0] if len(u) == 1 else "mixed"
                f = window_features(A[idx], G[idx])
                rows.append({"window_id": f"{sid}_w{k:03d}", "participant_id": pid, "session_id": sid,
                             "t_start": float(t[idx[0]]), "t_end": float(t[idx[-1]]), "label": lab,
                             **dict(zip(FEATURES_12 + FEATURES_GYRO, f))})
                k += 1
    return pd.DataFrame(rows)

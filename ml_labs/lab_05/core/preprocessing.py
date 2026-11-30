"""Перевірка CSV, формування вікон і 12 ознак. Ті самі правила, що в ЛР2–ЛР4."""
import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SENSOR_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]
REQUIRED = ["timestamp"] + SENSOR_COLS + ["participant_id", "session_id"]
FEATURES_12 = [f"{c}_{s}" for c in ["ax", "ay", "az", "amag"] for s in ["mean", "std", "rms"]]


class InputError(ValueError):
    """Неправильний вхідний CSV (повертається як 4xx)."""


@dataclass
class Window:
    window_id: str
    participant_id: str
    session_id: str
    t_start: float          # мс
    t_end: float            # мс
    label: object           # str | None | "mixed"
    acc: np.ndarray         # [N, 3], м/с²
    gyro: np.ndarray        # [N, 3], рад/с


@dataclass
class Prepared:
    windows: list
    rejected: int = 0
    warnings: list = field(default_factory=list)
    has_labels: bool = False


def read_csv(data: bytes) -> pd.DataFrame:
    if not data or not data.strip():
        raise InputError("файл порожній")
    try:
        df = pd.read_csv(io.BytesIO(data), sep=",")
    except (pd.errors.ParserError, UnicodeDecodeError) as e:
        raise InputError(f"не вдалося прочитати CSV: {e}")
    if df.empty:
        raise InputError("CSV не містить рядків даних")
    return df


def validate(df: pd.DataFrame, classes, require_labels=False):
    """Перевіряє стовпці, числові скінченні значення, мітки. Повертає (df, warnings)."""
    warnings = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise InputError(f"відсутні обов'язкові стовпці: {', '.join(missing)}")
    if require_labels and "label" not in df.columns:
        raise InputError("для оцінювання потрібен стовпець label з правильними мітками")
    df = df.copy()
    for c in ["timestamp"] + SENSOR_COLS:
        vals = pd.to_numeric(df[c], errors="coerce")
        bad = int((~np.isfinite(vals)).sum())
        if bad:
            raise InputError(f"стовпець {c} містить {bad} нечислових або нескінченних значень")
        df[c] = vals.astype(float)
    df["participant_id"] = df["participant_id"].astype(str)
    df["session_id"] = df["session_id"].astype(str)
    if "label" in df.columns:
        if require_labels and df["label"].isna().any():
            raise InputError("стовпець label містить порожні значення")
        unknown = sorted(set(df["label"].dropna().astype(str)) - set(classes))
        if unknown:
            raise InputError(f"невідомі класи в label: {unknown}; очікуються {list(classes)}")
    # порядок часу і дублікати — як у попередній підготовці
    order_ok = df.groupby(["participant_id", "session_id"])["timestamp"].apply(lambda s: s.is_monotonic_increasing).all()
    if not order_ok:
        warnings.append("мітки часу не впорядковані — записи відсортовано в межах сесій")
    df = df.sort_values(["participant_id", "session_id", "timestamp"], kind="stable")
    dup = int(df.duplicated(["participant_id", "session_id", "timestamp"]).sum())
    if dup:
        warnings.append(f"вилучено {dup} дублікатів міток часу")
        df = df.drop_duplicates(["participant_id", "session_id", "timestamp"])
    return df.reset_index(drop=True), warnings


def make_windows(df, win=150, step=75, max_gap_ms=100.0, for_evaluation=False):
    """Вікна в межах пари (participant_id, session_id); не перетинають розриви > max_gap_ms."""
    out, rejected, warnings = [], 0, []
    has_labels = "label" in df.columns
    for (pid, sid), d in df.groupby(["participant_id", "session_id"], sort=False):
        if len(d) < win:
            warnings.append(f"сесія {pid}/{sid}: {len(d)} вимірювань — замало для вікна з {win}")
            continue
        t = d["timestamp"].to_numpy()
        acc, gyr = d[["ax", "ay", "az"]].to_numpy(), d[["gx", "gy", "gz"]].to_numpy()
        lab = d["label"].astype(str).to_numpy() if has_labels else None
        cuts = np.where(np.diff(t) > max_gap_ms)[0] + 1
        if len(cuts):
            warnings.append(f"сесія {pid}/{sid}: {len(cuts)} розрив(и) > {max_gap_ms:.0f} мс, вікна їх не перетинають")
        k = 0
        for seg in np.split(np.arange(len(d)), cuts):
            for s0 in range(0, len(seg) - win + 1, step):
                idx = seg[s0:s0 + win]
                label = None
                if has_labels:
                    u = np.unique(lab[idx])
                    label = u[0] if len(u) == 1 else "mixed"
                wid = f"{sid}_w{k:03d}" if sid.startswith(pid) else f"{pid}_{sid}_w{k:03d}"
                k += 1
                if for_evaluation and label == "mixed":
                    rejected += 1
                    continue
                out.append(Window(wid, pid, sid, float(t[idx[0]]), float(t[idx[-1]]), label, acc[idx], gyr[idx]))
    if rejected:
        warnings.append(f"відхилено {rejected} вікон зі змішаними мітками")
    return out, rejected, warnings


def prepare(data: bytes, meta, for_evaluation=False) -> Prepared:
    df = read_csv(data)
    df, warnings = validate(df, meta["classes"], require_labels=for_evaluation)
    windows, rejected, w2 = make_windows(df, meta["window_samples"], meta["step_samples"],
                                         meta.get("max_gap_ms", 100.0), for_evaluation)
    warnings += w2
    if not windows:
        raise InputError("немає жодного валідного вікна: " + ("; ".join(warnings) if warnings else "замало даних"))
    return Prepared(windows, rejected, warnings, "label" in df.columns)


def extract_features(acc_xyz) -> np.ndarray:
    """12 ознак: mean, std (ddof=0), RMS для ax, ay, az і модуля прискорення. Форма [1, 12]."""
    acc_xyz = np.asarray(acc_xyz, dtype=float)
    assert acc_xyz.ndim == 2 and acc_xyz.shape[1] == 3 and np.isfinite(acc_xyz).all()
    magnitude = np.linalg.norm(acc_xyz, axis=1)
    feats = []
    for s in [*acc_xyz.T, magnitude]:
        feats += [s.mean(), s.std(ddof=0), np.sqrt(np.mean(s ** 2))]
    return np.array(feats).reshape(1, 12)

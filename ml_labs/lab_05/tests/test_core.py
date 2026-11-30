"""Автоматизовані тести ядра (pytest). Запуск з кореня lab_05:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.predictors import METHODS, Registry  # noqa: E402
from core.preprocessing import InputError, extract_features, prepare  # noqa: E402

D = ROOT / "data"


@pytest.fixture(scope="module")
def reg():
    return Registry().load()


def test_features_shape_and_order():
    acc = np.random.default_rng(0).normal(size=(150, 3))
    f = extract_features(acc)
    assert f.shape == (1, 12)
    assert np.isclose(f[0, 1], acc[:, 0].std(ddof=0))
    assert np.isclose(f[0, 2], np.sqrt(np.mean(acc[:, 0] ** 2)))


def test_windows_same_for_all_methods(reg):
    prep = prepare((D / "test_labeled.csv").read_bytes(), reg.meta, for_evaluation=True)
    assert len(prep.windows) > 0 and prep.rejected == 0
    for w in prep.windows[:5]:
        res = reg.run(w, "all") if all(reg.available.values()) else [reg.run(w, m)[0] for m in METHODS if reg.available[m]]
        assert all(r["predicted_label"] in reg.classes + ["unknown"] for r in res)


@pytest.mark.parametrize("fname", ["bad_empty.csv", "bad_no_ax.csv", "bad_text.csv", "bad_short.csv"])
def test_bad_inputs(reg, fname):
    with pytest.raises(InputError):
        prepare((D / fname).read_bytes(), reg.meta)


def test_evaluate_requires_labels(reg):
    with pytest.raises(InputError):
        prepare((D / "demo_unlabeled.csv").read_bytes(), reg.meta, for_evaluation=True)


def test_unknown_label(reg):
    with pytest.raises(InputError):
        prepare((D / "bad_unknown_label.csv").read_bytes(), reg.meta, for_evaluation=True)


def test_ml_matches_saved_pipeline(reg):
    """Прогноз сервісу збігається з прямим викликом збереженого Pipeline на тих самих ознаках."""
    if not reg.available["ml"]:
        pytest.skip("ml недоступний")
    prep = prepare((D / "demo_unlabeled.csv").read_bytes(), reg.meta)
    w = prep.windows[0]
    direct = reg.pipeline.predict(extract_features(w.acc))[0]
    assert reg.ml_predict(w)["predicted_label"] == direct

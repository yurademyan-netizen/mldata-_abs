# ЛР3 — порівняння ML-алгоритмів для розпізнавання фізичної активності

Дем'ян Юрій, ІХ-41. Дані — власні записи ЛР1 (`data/dataset.csv`), поділ — `data/split.csv`
(коло 1 — train, коло 2 — validation, коло 3 — test; сценарій «нові сесії відомого користувача»).

## Запуск

```
pip install -r requirements.txt
cd notebooks
jupyter notebook lab3_ml.ipynb     # або VS Code → Run All
```

## Що є

- `features.py` — вікна 3 с / крок 1,5 с і 12 ознак (mean, std ddof=0, RMS для ax, ay, az, |a|); та сама функція потрібна в ЛР4–ЛР5;
- `results/features_12.csv` — таблиця ознак вікон (window_id, сесія, частина поділу, мітка, 12 ознак);
- `results/window_features.csv` — те саме + 12 ознак гіроскопа (для додаткового експерименту);
- `results/runs_log.csv` — журнал усіх конфігурацій (train/validation macro-F1, час прогнозу);
- `artifacts/activity_pipeline.joblib` — обраний Pipeline (StandardScaler + LogisticRegression, C=0.1), навчений на train;
- `artifacts/metadata.json` — порядок ознак, класи, параметри вікон, seed, версії бібліотек;
- `artifacts/control_windows.csv` — 5 test-вікон для перевірки прогнозу після завантаження.

Pipeline збережено scikit-learn 1.9.1; для завантаження потрібна та сама версія (вона в requirements.txt).

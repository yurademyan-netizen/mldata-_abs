# ЛР3 — порівняння ML-алгоритмів для розпізнавання фізичної активності

Дем'ян Юрій, ІХ-41. Дані — власні записи ЛР1 (`data/dataset.csv` = `lab_01/data_processed/dataset.csv`),
поділ — `data/split.csv` з ЛР2 (коло 1 — train, коло 2 — validation, коло 3 — test; сценарій «нові сесії відомого
користувача»). Класів рівно три: standing, walking, running; класу `unknown` і об'єднання ходьби з бігом у моделях немає.

## Запуск

```
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace lab3_ml.ipynb     # або VS Code → Run All
```

## Результати

| Модель (найкраща конфігурація) | validation macro-F1 | test macro-F1 (довідково для невибраних) |
|---|---|---|
| Baseline (most_frequent) | 0,181 | 0,171 |
| Logistic Regression (C=10) | 0,653 | 0,552 |
| **k-NN (k=5) — обрано** | **1,000** | **0,589** (accuracy 0,673) |
| Random Forest (max_depth=5) | 1,000 | 1,000 |

Модель обрано лише за validation: найбільший macro-F1, за рівності (≤ 0,01) — швидша, далі — простіша. k-NN і Random
Forest рівні на validation, k-NN у ≈ 5 разів швидший. На test обрана модель відносить 36 з 38 вікон ходьби до стояння:
у test-сесії ходьби телефон нахилений в інший бік (ax_mean ≈ −1,9 проти +3,0 м/с² на train), а середні по осях після
стандартизації домінують у відстані k-NN. Плутанини «ходьба → біг» на test немає. Матриці помилок:
`figures/fig4_confusion_validation.png` (validation, усі алгоритми — основні), `figures/fig2_confusion_test.png`
(обрана модель на test), `figures/fig5_confusion_test_reference.png` (test для невибраних моделей — довідково,
не використовувалось для вибору моделі).

## Що є

- `features.py` — вікна 3 с / крок 1,5 с і 12 ознак (mean, std ddof=0, RMS для ax, ay, az, |a|); та сама функція потрібна в ЛР4–ЛР5;
- `results/features_12.csv` — таблиця ознак вікон (window_id, сесія, частина поділу, мітка, 12 ознак);
- `results/window_features.csv` — те саме + 12 ознак гіроскопа (для додаткового експерименту);
- `results/runs_log.csv` — журнал усіх конфігурацій (train/validation macro-F1, час прогнозу);
- `results/results_summary.json` — числа notebook (вибір, матриці validation і test, помилки);
- `artifacts/activity_pipeline.joblib` — обраний Pipeline (StandardScaler + KNeighborsClassifier, k=5), навчений на train;
- `artifacts/metadata.json` — порядок ознак, класи, параметри вікон, seed, версії бібліотек;
- `artifacts/control_windows.csv` — 5 test-вікон для перевірки прогнозу після завантаження.

Pipeline збережено scikit-learn 1.9.1; для завантаження потрібна та сама версія (вона в requirements.txt).

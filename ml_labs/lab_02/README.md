# ЛР2 — статистичний (пороговий) алгоритм розпізнавання активності

Дем'ян Юрій, ІХ-41. Дані — власні записи з ЛР1 (`data/dataset.csv`).

## Запуск

```
pip install -r requirements.txt
python activity_rules.py --input data/test.csv --config config.json --output results/predictions.csv --features results/features_test.csv
```

Повний аналіз (EDA, вибір порогів, порівняння вікон, перевірка на test): `notebooks/lab2_analysis.ipynb`, Run All.

## Конфігурація (`config.json`)

| Параметр | Значення |
|---|---|
| Вікно / крок | 3 с / 3 с (без перекриття), 50 Гц → 150 вимірювань |
| Ознаки правил | std модуля прискорення (м/с², ddof=0), RMS модуля кутової швидкості (рад/с) |
| Пороги | rest_acc = 0,2692; rest_gyro = 0,2973; run_acc = 3,1575; run_gyro = 2,8444 |
| Непридатне вікно | < 90 % вимірювань або нечислові значення → `invalid_input` |
| Розриви | вікна не перетинають межі сесій і розриви > 0,1 с; неповні вікна відкидаються |

Правила (у такому порядку):
1. std|a| < rest_acc і RMS|ω| < rest_gyro → `standing`;
2. std|a| ≥ run_acc і RMS|ω| ≥ run_gyro → `running`;
3. обидві ознаки між порогами → `walking`;
4. ознаки суперечать одна одній → `unknown`.

Рівність порогу відносить вікно до вищого класу.

## Поділ даних (`data/split.csv`)

Коло 1 — train, коло 2 — validation (разом development), коло 3 — test. Пороги кандидати брались з train,
обиралися за macro-F1 на validation; test використано один раз для фінальної перевірки.

## Файли

- `results/features.csv` — статистики всіх вікон 3 с з мітками, сесіями й частиною поділу;
- `results/predictions.csv` — прогнози для test: межі вікна, session_id, predicted_activity, status, true_activity;
- `figures/` — рисунки звіту.

# ЛР2 — статистичний (пороговий) алгоритм розпізнавання активності

Дем'ян Юрій, ІХ-41. Дані — власні записи з ЛР1 (`data/dataset.csv` = `lab_01/data_processed/dataset.csv`,
копіюється скриптом `lab_01/scripts/export_dataset.py`).

## Запуск

```
pip install -r requirements.txt
python activity_rules.py --input data/test.csv --config config.json --output results/predictions.csv --features results/features_test.csv
```

Повний аналіз (EDA, вибір порогів, порівняння вікон, підбір вікна й порогу, схеми, перевірка на test):
`notebooks/lab2_analysis.ipynb`, Run All.

## Конфігурація (`config.json`)

| Параметр | Значення |
|---|---|
| Вікно / крок | 3 с / 3 с (без перекриття), 50 Гц → 150 вимірювань |
| Ознаки правил | std модуля прискорення (м/с², ddof=0), RMS модуля кутової швидкості (рад/с) |
| Пороги | rest_acc = 0,2692 м/с²; rest_gyro = 0,2658 рад/с; run_acc = 3,6370 м/с²; run_gyro = 2,6508 рад/с |
| Непридатне вікно | < 90 % вимірювань або нечислові значення → `invalid_input` |
| Розриви | вікна не перетинають межі сесій і розриви > 0,1 с; неповні вікна відкидаються |

Правила (у такому порядку):
1. std|a| < rest_acc і RMS|ω| < rest_gyro → `standing`;
2. std|a| ≥ run_acc і RMS|ω| ≥ run_gyro → `running`;
3. обидві ознаки між порогами → `walking`;
4. ознаки суперечать одна одній → `unknown` (захисний стан, не клас).

Рівність порогу відносить вікно до вищого класу. Схеми етапу порогових значень: `figures/fig7_threshold_pipeline.png`
(конвеєр CSV → перевірка → вікна → статистики → правила → статус ok / unknown / invalid_input) і
`figures/fig8_decision_tree.png` (дерево рішень із порогами й одиницями).

## Поділ даних і протокол (`data/split.csv`)

Коло 1 — train, коло 2 — validation (разом development), коло 3 — test. Пороги-кандидати брались з train,
обиралися за macro-F1 на validation; порівнювались вікна 1 с і 3 с; test використано один раз для фінальної перевірки.
Окремий етап (розділ 4а notebook, `figures/fig6_window_selection.png`) перебирає довжину вікна 1–5 с, перекриття
0 / 50 % і зсув порогів бігу на development-даних; він теж обрав 3 с без перекриття.

## Результати

| | Вікно 1 с | Вікно 3 с |
|---|---|---|
| validation macro-F1 | 0,988 | 1,000 |
| validation unknown | 2,3 % | 0 % |

Test (55 вікон, 3 с): accuracy 0,982, macro-F1 0,991. Стояння й біг — без помилок; одне вікно ходьби отримало
`unknown` (std |a| нижче порогу бігу, RMS |ω| вище), жодне вікно не віднесено до чужого класу. Вікон `unknown`:
train 3 з 57, validation 0 з 56, test 1 з 55.

## Файли

- `results/features.csv` — статистики всіх вікон 3 с з мітками, сесіями й частиною поділу;
- `results/predictions.csv` — прогнози для test: межі вікна, session_id, predicted_activity, status, true_activity;
- `results/results_summary.json` — числа notebook (пороги, сітка вікон, лічильники unknown, метрики test);
- `figures/` — рисунки notebook і схеми.

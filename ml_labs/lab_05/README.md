# ЛР5 — сервіс розпізнавання фізичної активності (FastAPI + Streamlit)

Дем'ян Юрій, ІХ-41. Три підходи з попередніх робіт працюють в одному сервісі на тих самих вікнах:
статистичні правила (ЛР2), Logistic Regression (ЛР3), MLP на PyTorch (ЛР4).

## Структура

```
lab_05/
  api/main.py              маршрути FastAPI, завантаження моделей через lifespan
  core/preprocessing.py    перевірка CSV, вікна 3 с / крок 1,5 с, 12 ознак
  core/predictors.py       три підходи з єдиним форматом результату
  core/evaluation.py       метрики та вимірювання часу
  core/mlp_model.py        архітектура MLP (та сама, що в ЛР4)
  ui/app.py                Streamlit
  artifacts/               правила, Pipeline, ваги MLP, scaler, metadata.json
  data/                    test_labeled.csv, demo_unlabeled.csv, bad_*.csv, split.csv
  scripts/                 prepare_artifacts.py, make_demo_data.py, run_evaluation.py, check_service.py,
                           make_report_figures.py
  tests/test_core.py       автоматизовані тести (pytest)
  results/                 прогнози, метрики, checks.csv, api_example_predict.json
  figures/                 схема потоку даних і сигнали вікон із розходженнями (для звіту)
  screenshots/             скриншоти /docs і UI (повні та обрізані report_* для звіту)
  report.docx, report.pdf  звіт
```

Перевірено: Python 3.14.3, FastAPI 0.165.0, uvicorn 0.54.0, python-multipart 0.0.34, Streamlit 1.67.0,
scikit-learn 1.9.1, PyTorch 2.15.0 (CPU).

## Запуск (з кореня `lab_05`, у віртуальному середовищі з `../requirements.txt`)

```
python scripts/prepare_artifacts.py          # зібрати артефакти ЛР2–ЛР4 (після виконання notebook ЛР4)
python -m pytest -q                          # тести ядра
python scripts/run_evaluation.py             # фінальна таблиця метрик і часу → results/
python scripts/check_service.py              # перевірки «сценарій — очікувано — фактично» → results/checks.csv
python scripts/make_report_figures.py        # рисунки для звіту → figures/

python -m uvicorn api.main:app --host 127.0.0.1 --port 8000      # термінал 1
python -m streamlit run ui/app.py                                  # термінал 2
```

API: http://127.0.0.1:8000/docs, UI: http://localhost:8501.

## Формат CSV

Роздільник `,`. Стовпці: `timestamp` (мс, epoch), `ax, ay, az` (м/с², з гравітацією), `gx, gy, gz` (рад/с),
`participant_id`, `session_id`; `label` (standing / walking / running) — лише для `/evaluate`.
Межа сесії — пара participant_id і session_id. Записи сортуються за часом у межах сесії, дублікати міток вилучаються,
вікна не перетинають розриви > 100 мс; сесія коротша за 150 вимірювань пропускається з попередженням.
Перетворення файлів ЛР1: `scripts/make_demo_data.py` (timestamp_ns / 1e6, acc_* → a*, gyro_* → g*, activity → label).

## API

| Маршрут | Вхід | Вихід |
|---|---|---|
| `GET /health` | — | стан, доступні методи та їх версії |
| `POST /predict?method=statistical\|ml\|mlp\|all` | multipart `file` | `windows[]` з `results[]`, `accepted_windows`, `rejected_windows`, `warnings` |
| `POST /evaluate` | multipart `file` з `label` | прогнози всіх трьох методів, `summary`, `metrics` (accuracy, macro-F1, звіт за класами, матриця помилок), `timing_protocol` |

Результат одного методу для вікна: `method, predicted_label, model_version, processing_ms, class_scores`
(для статистичного методу `class_scores = null` і додано `diagnostics` зі значеннями ознак).

Помилки: 422 — неправильний CSV, невідомий method, немає вікон, немає міток або невідомі класи при оцінюванні;
503 — потрібна модель не завантажена.

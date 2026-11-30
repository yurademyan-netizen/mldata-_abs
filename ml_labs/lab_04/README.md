# ЛР4 — MLP (PyTorch) для розпізнавання фізичної активності

Дем'ян Юрій, ІХ-41. Вхід — таблиця 12 ознак і поділ з ЛР3 (`data/features_12.csv`, `data/split.csv`).

## Запуск (Windows, VS Code)

1. Відкрити папку `ml_labs` у VS Code, створити віртуальне середовище (Ctrl+Shift+P → *Python: Create Environment* → Venv)
   і в терміналі виконати:
   ```
   pip install -r lab_04/requirements.txt
   ```
2. Відкрити `lab_04/notebooks/lab4_mlp.ipynb`, вибрати ядро `.venv` і натиснути **Run All**.
3. Результати: `results/lab4_results.json`, `results/history.csv`, `figures/`, артефакти в `artifacts/`.
   Звіт: `report.docx` / `report.pdf`.

Перевірено: Python 3.14.3, PyTorch 2.15.0 (CPU), scikit-learn 1.9.1; навчання детерміноване, повторний запуск
дає ті самі метрики (validation macro-F1 0,7787, test macro-F1 0,5650, test accuracy 0,6754).

## Модель

12 стандартизованих ознак → Linear 32 + ReLU → Linear 16 + ReLU → Linear 3 (logits), 995 параметрів.
Adam, lr 0,001, batch 32, до 50 епох, CrossEntropyLoss, early stopping за validation loss (patience 5,
повернення найкращих ваг), seed 42, CPU.

## Артефакти

- `artifacts/mlp_state.pt` — ваги (state_dict), архітектура — `mlp_model.py`;
- `artifacts/scaler.joblib` — StandardScaler, навчений лише на train;
- `artifacts/metadata.json` — порядок ознак, класи, параметри вікон і навчання, версії бібліотек;
- `reload_check.py` — перевірка прогнозу в новому процесі (викликається з notebook).

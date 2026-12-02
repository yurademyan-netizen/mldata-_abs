# ЛР4 — MLP (PyTorch) для розпізнавання фізичної активності

Дем'ян Юрій, ІХ-41. Вхід — таблиця 12 ознак і поділ з ЛР3 (`data/features_12.csv`, `data/split.csv`).

## Запуск (Windows, VS Code)

1. Відкрити папку `ml_labs` у VS Code, створити віртуальне середовище (Ctrl+Shift+P → *Python: Create Environment* → Venv)
   і в терміналі виконати:
   ```
   pip install -r lab_04/requirements.txt
   ```
2. Якщо ЛР3 перераховувалась — з папки `lab_04` виконати `python sync_from_lab3.py` (копіює `features_12.csv`,
   `split.csv` і записує `data/lab3_reference.json` з результатів ЛР3).
   Відкрити `lab_04/notebooks/lab4_mlp.ipynb`, вибрати ядро `.venv` і натиснути **Run All**.
3. Результати: `results/lab4_results.json`, `results/history.csv`, `figures/`, артефакти в `artifacts/`.
   Звіт: `report.docx` / `report.pdf`.

Перевірено: Python 3.14.3, PyTorch 2.15.0 (CPU), scikit-learn 1.9.1; навчання детерміноване, повторний запуск
дає ті самі метрики (validation macro-F1 0,5413, test macro-F1 0,5515, test accuracy 0,6545).

Порівняння з обраною моделлю ЛР3 (`data/lab3_reference.json`, k-NN k=5): validation 1,000, test macro-F1 0,5889,
test accuracy 0,6727. Обидві моделі розпізнають стояння й біг без помилок, але відносять ходьбу з нахилом телефона,
якого не було в train, до стояння (MLP — уже на validation); плутанини «ходьба → біг» немає.

## Модель

12 стандартизованих ознак → Linear 32 + ReLU → Linear 16 + ReLU → Linear 3 (logits), 995 параметрів.
Adam, lr 0,001, batch 32, до 50 епох, CrossEntropyLoss, early stopping за validation loss (patience 5,
повернення найкращих ваг), seed 42, CPU.

## Артефакти

- `artifacts/mlp_state.pt` — ваги (state_dict), архітектура — `mlp_model.py`;
- `artifacts/scaler.joblib` — StandardScaler, навчений лише на train;
- `artifacts/metadata.json` — порядок ознак, класи, параметри вікон і навчання, версії бібліотек;
- `reload_check.py` — перевірка прогнозу в новому процесі (викликається з notebook).

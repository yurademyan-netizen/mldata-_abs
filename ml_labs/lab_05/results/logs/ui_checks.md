# Перевірки через HTTP і UI (2026-12-02)

uvicorn: `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000` (журнал: uvicorn.log);
Streamlit: `python -m streamlit run ui/app.py` (журнал: streamlit.log); скриншоти — `scripts/make_screenshots.py`.

| Сценарій | Очікувано | Фактично | Скриншот |
|---|---|---|---|
| GET /docs | Swagger UI | 200, три маршрути: /health, /predict, /evaluate | 01_api_docs.png |
| GET /health (Swagger, Try it out → Execute) | status ok, три методи доступні | 200, statistical rules_v1, ml ml_knn_v1, mlp mlp_v1 — available: true (health.json) | 01a_api_docs_health.png |
| POST /predict?method=all, data/demo_unlabeled.csv | 200 і прогнози для всіх вікон | 200, 38 вікон, відхилено 0 (http_predict_demo_all.json) | 02_predict_demo_all.png |
| POST /evaluate, data/test_labeled.csv | 200, метрики трьох методів | 200, 110 вікон; statistical 0,9636 / 0,9815, ml 0,6727 / 0,5889, mlp 0,6545 / 0,5515 (accuracy / macro-F1; http_evaluate_test.json) | 03_evaluate_test.png |
| UI: data/bad_no_ax.csv → Розпізнати | 4xx з поясненням | «Помилка 422: відсутні обов'язкові стовпці: ax» | 04_bad_no_ax.png |
| UI при зупиненому uvicorn | повідомлення про недоступність | «API недоступний за адресою http://127.0.0.1:8000. Запустіть: …» | 05_api_down.png |

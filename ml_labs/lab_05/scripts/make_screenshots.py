"""Скриншоти сервісу через Playwright (системний Microsoft Edge, channel="msedge") → results/screenshots/.
Потрібно: pip install playwright; запущені uvicorn (порт 8000) і Streamlit (порт 8501).
Запуск з кореня lab_05:
  python scripts/make_screenshots.py main   — /docs, GET /health у Swagger, прогноз all, оцінювання, помилковий CSV
  python scripts/make_screenshots.py down   — UI при вимкненому API (спершу зупинити uvicorn)"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
MODE = sys.argv[1] if len(sys.argv) > 1 else "main"
OUT = ROOT / "results" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
D = ROOT / "data"
UI = "http://localhost:8501"
API = "http://127.0.0.1:8000"
saved = []


def ui_page(browser, height):
    page = browser.new_page(viewport={"width": 1500, "height": height}, locale="uk-UA")
    page.goto(UI)
    page.get_by_text("Розпізнавання фізичної активності").first.wait_for(timeout=60000)
    page.get_by_text("Стан сервісу").first.wait_for(timeout=30000)
    page.wait_for_timeout(1500)
    return page


def upload(page, fname):
    page.locator('input[type="file"]').set_input_files(str(D / fname))
    page.get_by_text("Рядків:").first.wait_for(timeout=60000)
    page.wait_for_timeout(2500)


def shot(page, name):
    page.wait_for_timeout(2000)
    page.screenshot(path=str(OUT / name), full_page=True)
    saved.append(name)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    if MODE == "main":
        # 1. Swagger UI і виконання GET /health
        page = browser.new_page(viewport={"width": 1400, "height": 1100})
        page.goto(f"{API}/docs")
        page.locator(".opblock-summary").first.wait_for(timeout=30000)
        shot(page, "01_api_docs.png")
        page.locator(".opblock-get .opblock-summary").filter(has_text="/health").click()
        page.get_by_role("button", name="Try it out").click()
        page.get_by_role("button", name="Execute").click()
        page.locator(".live-responses-table .response-col_status").first.wait_for(timeout=30000)
        shot(page, "01a_api_docs_health.png")
        page.close()

        # 2. прогноз усіма методами для нерозміченого файлу
        page = ui_page(browser, 2300)
        upload(page, "demo_unlabeled.csv")
        page.get_by_role("button", name="Розпізнати").click()
        page.get_by_text("Прийнято вікон").first.wait_for(timeout=60000)
        shot(page, "02_predict_demo_all.png")
        page.close()

        # 3. оцінювання розміченого test
        page = ui_page(browser, 3000)
        upload(page, "test_labeled.csv")
        page.get_by_role("button", name="Оцінити розмічений набір").click()
        page.get_by_text("Підсумкова таблиця").first.wait_for(timeout=120000)
        shot(page, "03_evaluate_test.png")
        page.close()

        # 4. помилковий CSV (немає стовпця ax)
        page = ui_page(browser, 1300)
        upload(page, "bad_no_ax.csv")
        page.get_by_role("button", name="Розпізнати").click()
        page.get_by_text("Помилка 422").first.wait_for(timeout=60000)
        shot(page, "04_bad_no_ax.png")
        page.close()
    elif MODE == "down":
        page = browser.new_page(viewport={"width": 1500, "height": 900}, locale="uk-UA")
        page.goto(UI)
        page.get_by_text("API недоступний").first.wait_for(timeout=90000)
        shot(page, "05_api_down.png")
        page.close()
    else:
        sys.exit("режим: main або down")
    browser.close()
print("Збережено в results/screenshots:", saved)

"""FastAPI-сервіс розпізнавання фізичної активності (ЛР5).

Запуск з кореня проєкту:  python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
Документація:             http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from core.evaluation import evaluate_all
from core.predictors import METHODS, MethodUnavailable, Registry
from core.preprocessing import InputError, prepare

STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["registry"] = Registry().load()          # моделі завантажуються один раз під час запуску
    yield
    STATE.clear()


app = FastAPI(title="Розпізнавання фізичної активності", version="1.0", lifespan=lifespan)


def registry() -> Registry:
    reg = STATE.get("registry")
    if reg is None:
        raise HTTPException(status_code=503, detail="моделі ще не завантажені")
    return reg


def window_record(w, results):
    return {"window_id": w.window_id, "participant_id": w.participant_id, "session_id": w.session_id,
            "t_start": w.t_start, "t_end": w.t_end, "results": results}


async def read_upload(file: UploadFile) -> bytes:
    try:
        return await file.read()
    finally:
        await file.close()


@app.get("/health")
def health():
    return registry().health()


@app.post("/predict")
async def predict(file: UploadFile = File(..., description="сенсорний CSV"),
                  method: Literal["statistical", "ml", "mlp", "all"] = Query("all")):
    reg = registry()
    data = await read_upload(file)
    try:
        prep = prepare(data, reg.meta, for_evaluation=False)
        windows = [window_record(w, reg.run(w, method)) for w in prep.windows]
    except InputError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except MethodUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    warnings = list(prep.warnings)
    if prep.has_labels:
        warnings.append("стовпець label проігноровано: для метрик використовуйте /evaluate")
    return {"method": method, "windows": windows, "accepted_windows": len(windows),
            "rejected_windows": prep.rejected, "warnings": warnings}


@app.post("/evaluate")
async def evaluate(file: UploadFile = File(..., description="розмічений сенсорний CSV зі стовпцем label")):
    reg = registry()
    data = await read_upload(file)
    try:
        prep = prepare(data, reg.meta, for_evaluation=True)
        windows = [window_record(w, reg.run(w, "all")) for w in prep.windows]
        ev = evaluate_all(reg, prep.windows)
    except InputError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except MethodUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    for rec, w in zip(windows, prep.windows):
        rec["true_label"] = w.label
    return {"methods": METHODS, "windows": windows, "accepted_windows": len(windows),
            "rejected_windows": prep.rejected, "warnings": prep.warnings, "summary": ev["summary"],
            "metrics": ev["metrics"], "timing_protocol": ev["timing_protocol"]}

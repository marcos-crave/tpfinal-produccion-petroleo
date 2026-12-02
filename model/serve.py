import os
import io
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
import psycopg2
from contextlib import closing
from google.cloud import storage
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from prometheus_client import (
    CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
)

PROJECT_ID = os.getenv("PROJECT_ID", "unlu-ia-cravero")
BUCKET_NAME = os.getenv("BUCKET_NAME", "unlu-ia-cravero-tpfinal-modelos")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v20261123_233042")
PORT = int(os.getenv("PORT", "8081"))

PREDICTIONS = Counter(
    "model_predictions_total", "Total predictions served"
)

PREDICT_LATENCY = Histogram(
    "model_predict_seconds", "Prediction latency in seconds"
)

_bundle = None


def cargar_modelos():
    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET_NAME)
    blob = bucket.blob(f"modelos/{MODEL_VERSION}/modelos.joblib")

    bundle = joblib.load(io.BytesIO(blob.download_as_bytes()))

    print("Modelos cargados:", bundle["version"], flush=True)

    return bundle


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _bundle

    try:
        _bundle = cargar_modelos()
    except Exception as exc:
        print(f"Error al cargar modelos: {exc}", flush=True)

    yield


app = FastAPI(
    title="Prediccion de produccion petrolera",
    version="1.0.0",
    lifespan=lifespan
)


class PredictRequest(BaseModel):
    idpozo: int = Field(gt=0)
    fecha_origen: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    horizonte: Literal[1, 2, 3, 6, 12]
    prod_origen: float = Field(ge=0, allow_inf_nan=False)
    promedio_6m_anterior: float = Field(ge=0, allow_inf_nan=False)
    antiguedad_meses: int = Field(ge=0)


@app.get("/")
def index():
    return {
        "servicio": "Prediccion de produccion petrolera",
        "endpoints": ["/predict", "/healthz", "/metrics", "/docs"]
    }


@app.get("/healthz")
def healthz():
    if _bundle is None:
        return JSONResponse(
            status_code=503,
            content={"status": "modelos no disponibles"}
        )

    return {"status": "ok", "version": _bundle["version"]}


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )



def registrar_prediccion(req, prediccion, modelo, version, latencia_ms):
    host = os.getenv("POSTGRES_HOST")

    if not host:
        return

    with closing(psycopg2.connect(
        host=host,
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=5
    )) as conn:
        with conn:
            with conn.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO predicciones (
                        idpozo, fecha_origen, horizonte,
                        prod_origen, promedio_6m_anterior,
                        antiguedad_meses, prediccion_m3,
                        modelo, version, latencia_ms
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """, (
                    req.idpozo, req.fecha_origen + "-01",
                    req.horizonte, req.prod_origen,
                    req.promedio_6m_anterior,
                    req.antiguedad_meses, round(prediccion, 2),
                    modelo, version, latencia_ms
                ))

@app.post("/predict")
def predict(req: PredictRequest):
    if _bundle is None:
        raise HTTPException(503, "Modelos no disponibles")

    inicio = time.perf_counter()

    horizonte = req.horizonte
    seleccionado = _bundle["seleccionados"][horizonte]
    modelo = _bundle["modelos"][horizonte][seleccionado]

    datos = pd.DataFrame([{
        "prod_origen": req.prod_origen,
        "promedio_6m_anterior": req.promedio_6m_anterior,
        "antiguedad_meses": req.antiguedad_meses
    }], columns=_bundle["variables"])

    prediccion = max(0.0, float(modelo.predict(datos)[0]))

    latencia = time.perf_counter() - inicio

    registrar_prediccion(
        req, prediccion, seleccionado,
        _bundle["version"], latencia * 1000
    )

    PREDICTIONS.inc()
    PREDICT_LATENCY.observe(latencia)

    return {
        "idpozo": req.idpozo,
        "fecha_origen": req.fecha_origen,
        "horizonte": horizonte,
        "prediccion_m3": round(prediccion, 2),
        "modelo": seleccionado,
        "version": _bundle["version"]
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)

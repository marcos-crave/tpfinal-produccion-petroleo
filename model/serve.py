import os
import io
import json
import time
from contextlib import asynccontextmanager, contextmanager
from typing import Literal

import joblib
import pandas as pd
import psycopg2
from psycopg2.pool import ThreadedConnectionPool
from threading import BoundedSemaphore
from google.cloud import storage
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from prometheus_client import (
    CONTENT_TYPE_LATEST, Counter, Histogram, Gauge, generate_latest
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

HTTP_REQUESTS = Counter(
    "model_http_requests_total",
    "Total prediction HTTP requests",
    ["status"]
)

HTTP_LATENCY = Histogram(
    "model_http_request_duration_seconds",
    "Total prediction HTTP request duration"
)

EVALUATION_MAE = Gauge(
    "model_evaluation_mae_m3",
    "Model evaluation MAE in cubic meters",
    ["version", "horizonte", "segmento", "conjunto"]
)

BASELINE_MAE = Gauge(
    "model_evaluation_baseline_mae_m3",
    "Baseline evaluation MAE in cubic meters",
    ["version", "horizonte", "segmento", "conjunto"]
)

_bundle = None
_db_pool = None
DB_POOL_SIZE = 5
_db_slots = BoundedSemaphore(DB_POOL_SIZE)


def cargar_modelos():
    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET_NAME)
    blob = bucket.blob(f"modelos/{MODEL_VERSION}/modelos.joblib")

    bundle = joblib.load(io.BytesIO(blob.download_as_bytes()))

    try:
        metadata = json.loads(
            bucket.blob(
                f"modelos/{MODEL_VERSION}/metadata.json"
            ).download_as_bytes()
        )

        comparaciones = metadata.get(
            "evaluacion_version", {}
        ).get("comparaciones", [])

        for fila in comparaciones:
            etiquetas = {
                "version": bundle["version"],
                "horizonte": str(fila["horizonte"]),
                "segmento": fila["segmento"],
                "conjunto": fila["conjunto"]
            }

            EVALUATION_MAE.labels(**etiquetas).set(
                fila["mae_nuevo"]
            )
            BASELINE_MAE.labels(**etiquetas).set(
                fila["mae_baseline"]
            )

        print("Metricas de evaluacion cargadas:",
              len(comparaciones), flush=True)

    except Exception as exc:
        print(f"Error al cargar metricas de evaluacion: {exc}",
              flush=True)

    print("Modelos cargados:", bundle["version"], flush=True)

    return bundle


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _bundle, _db_pool

    try:
        _bundle = cargar_modelos()
    except Exception as exc:
        print(f"Error al cargar modelos: {exc}", flush=True)

    host = os.getenv("POSTGRES_HOST")

    if host:
        _db_pool = ThreadedConnectionPool(
            DB_POOL_SIZE,
            DB_POOL_SIZE,
            host=host,
            port=os.getenv("POSTGRES_PORT", "5432"),
            dbname=os.environ["POSTGRES_DB"],
            user=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
            connect_timeout=5
        )

        print("Pool PostgreSQL iniciado:", DB_POOL_SIZE,
              "conexiones", flush=True)

    try:
        yield
    finally:
        if _db_pool is not None:
            _db_pool.closeall()
            _db_pool = None


app = FastAPI(
    title="Prediccion de produccion petrolera",
    version="1.0.0",
    lifespan=lifespan
)


@app.middleware("http")
async def medir_solicitudes(request: Request, call_next):
    if request.url.path != "/predict" or request.method != "POST":
        return await call_next(request)

    inicio = time.perf_counter()
    status = 500

    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        HTTP_REQUESTS.labels(status=str(status)).inc()
        HTTP_LATENCY.observe(time.perf_counter() - inicio)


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



@contextmanager
def conexion_postgres():
    if _db_pool is None:
        raise HTTPException(503, "Pool PostgreSQL no disponible")

    if not _db_slots.acquire(timeout=5):
        raise HTTPException(503, "Pool PostgreSQL ocupado")

    conn = None
    descartar = False

    try:
        conn = _db_pool.getconn()
        yield conn
    except (psycopg2.OperationalError, psycopg2.InterfaceError):
        descartar = True
        raise
    finally:
        try:
            if conn is not None:
                _db_pool.putconn(
                    conn,
                    close=descartar or bool(conn.closed)
                )
        finally:
            _db_slots.release()


def registrar_prediccion(req, prediccion, modelo, version, latencia_ms):
    host = os.getenv("POSTGRES_HOST")

    if not host:
        return

    with conexion_postgres() as conn:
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

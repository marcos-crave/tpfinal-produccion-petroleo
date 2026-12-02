
BEGIN;

CREATE TABLE IF NOT EXISTS predicciones (
    id BIGSERIAL PRIMARY KEY,
    idpozo INTEGER NOT NULL,
    fecha_origen DATE NOT NULL,
    horizonte INTEGER NOT NULL,
    prod_origen DOUBLE PRECISION NOT NULL,
    promedio_6m_anterior DOUBLE PRECISION NOT NULL,
    antiguedad_meses INTEGER NOT NULL,
    prediccion_m3 DOUBLE PRECISION NOT NULL,
    modelo VARCHAR(50) NOT NULL,
    version VARCHAR(50) NOT NULL,
    latencia_ms DOUBLE PRECISION NOT NULL,
    fecha_registro TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS entrenamientos (
    id BIGSERIAL PRIMARY KEY,
    version VARCHAR(50) UNIQUE NOT NULL,
    fecha_entrenamiento TIMESTAMPTZ NOT NULL,
    dataset TEXT NOT NULL,
    duracion_segundos DOUBLE PRECISION NOT NULL,
    metadata JSONB NOT NULL,
    estado VARCHAR(30) NOT NULL
);

COMMIT;


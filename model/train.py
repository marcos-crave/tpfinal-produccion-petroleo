import os
import pandas as pd
from google.cloud import storage

PROJECT_ID = "unlu-ia-cravero"
BUCKET_NAME = "unlu-ia-cravero-tpfinal-modelos"

DATASET_PATH = os.getenv(
    "DATASET_PATH",
    "datasets/produccin-de-pozos-de-gas-y-petrleo-no-convencional.csv"
)


def cargar_datos():
    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET_NAME)
    blob = bucket.blob(DATASET_PATH)

    blob.reload()

    with blob.open("rb") as archivo:
        df = pd.read_csv(archivo, low_memory=False)

    print("Registros originales:", len(df))

    df = df[
        (df["cuenca"] == "NEUQUINA") &
        (df["tipopozo"] == "Petrolífero")
    ].copy()

    print("Registros filtrados:", len(df))
    print("Pozos diferentes:", df["idpozo"].nunique())

    return df



def preparar_datos(df):
    df = df.copy()

    df["fecha"] = pd.to_datetime(
        dict(year=df["anio"], month=df["mes"], day=1)
    )

    df = df.sort_values(
        ["idpozo", "fecha"]
    ).reset_index(drop=True)

    inicio_pozo = df.groupby("idpozo")["fecha"].transform("min")

    df["antiguedad_meses"] = (
        (df["fecha"].dt.year - inicio_pozo.dt.year) * 12
        + (df["fecha"].dt.month - inicio_pozo.dt.month)
    )

    historico = df.set_index(["idpozo", "fecha"])["prod_pet"]

    valores_previos = []

    for meses in range(1, 7):
        fechas_previas = df["fecha"] - pd.DateOffset(months=meses)

        indice = pd.MultiIndex.from_arrays([
            df["idpozo"], fechas_previas
        ])

        valores_previos.append(
            historico.reindex(indice).to_numpy()
        )

    df["promedio_6m_anterior"] = (
        pd.DataFrame(valores_previos).T.mean(axis=1)
    )

    print("Registros preparados:", len(df))
    print(df[[
        "idpozo", "fecha", "prod_pet",
        "antiguedad_meses", "promedio_6m_anterior"
    ]].head(10).to_string(index=False))

    return df



def preparar_horizontes(df):
    horizontes = [1, 2, 3, 6, 12]

    objetivos = df[
        ["idpozo", "fecha", "prod_pet"]
    ].rename(columns={
        "fecha": "fecha_objetivo",
        "prod_pet": "prod_objetivo"
    })

    datasets_horizonte = {}

    for h in horizontes:
        datos = df[
            ["idpozo", "fecha", "prod_pet",
             "promedio_6m_anterior", "antiguedad_meses"]
        ].copy()

        datos = datos.rename(columns={
            "fecha": "fecha_origen",
            "prod_pet": "prod_origen"
        })

        datos["fecha_objetivo"] = (
            datos["fecha_origen"] + pd.DateOffset(months=h)
        )

        datos = datos.merge(
            objetivos,
            on=["idpozo", "fecha_objetivo"],
            how="inner",
            validate="one_to_one"
        )

        datasets_horizonte[h] = datos

        print(f"Horizonte {h} meses: {len(datos)} registros")

    return datasets_horizonte




def dividir_datos(datasets_horizonte):
    variables = [
        "prod_origen",
        "promedio_6m_anterior",
        "antiguedad_meses"
    ]

    ultimo_mes = min(
        datos["fecha_objetivo"].max()
        for datos in datasets_horizonte.values()
    )

    inicio_test = ultimo_mes - pd.DateOffset(months=2)

    divisiones = {}

    for h, datos in datasets_horizonte.items():
        datos = datos.dropna(
            subset=variables + ["prod_objetivo"]
        ).copy()

        fin_val = inicio_test - pd.DateOffset(months=h)
        inicio_val = fin_val - pd.DateOffset(months=3)
        fin_train = inicio_val - pd.DateOffset(months=h)

        train = datos[
            datos["fecha_objetivo"] < fin_train
        ].copy()

        val = datos[
            (datos["fecha_objetivo"] >= inicio_val) &
            (datos["fecha_objetivo"] < fin_val)
        ].copy()

        test = datos[
            (datos["fecha_objetivo"] >= inicio_test) &
            (datos["fecha_objetivo"] <= ultimo_mes)
        ].copy()

        if train.empty or val.empty or test.empty:
            raise ValueError(f"Datos insuficientes para horizonte {h}")

        divisiones[h] = {
            "train": train,
            "val": val,
            "test": test
        }

        print(f"Horizonte {h} meses:")

        for nombre, conjunto in divisiones[h].items():
            print(
                f"  {nombre}: {len(conjunto)} registros | "
                f"{conjunto['fecha_objetivo'].min():%Y-%m} a "
                f"{conjunto['fecha_objetivo'].max():%Y-%m}"
            )

    return divisiones


def entrenar_modelos(divisiones):
    import time
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    variables = [
        "prod_origen",
        "promedio_6m_anterior",
        "antiguedad_meses"
    ]

    modelos = {}
    resultados = []

    for h, conjuntos in divisiones.items():
        train = conjuntos["train"]

        candidatos = {
            "lineal": LinearRegression(),
            "rf": RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            )
        }

        modelos[h] = {}

        for nombre, modelo in candidatos.items():
            inicio = time.perf_counter()

            modelo.fit(
                train[variables],
                train["prod_objetivo"]
            )

            duracion = time.perf_counter() - inicio

            modelos[h][nombre] = modelo

            print(
                f"H{h} - {nombre}: "
                f"entrenamiento en {duracion:.2f}s"
            )

            for conjunto, datos in conjuntos.items():
                real = datos["prod_objetivo"]
                pred = np.maximum(
                    modelo.predict(datos[variables]), 0
                )

                mae = mean_absolute_error(real, pred)
                rmse = np.sqrt(mean_squared_error(real, pred))
                mae_baseline = mean_absolute_error(
                    real, datos["prod_origen"]
                )
                rmse_baseline = np.sqrt(mean_squared_error(
                    real, datos["prod_origen"]
                ))

                resultados.append({
                    "horizonte": h,
                    "modelo": nombre,
                    "conjunto": conjunto,
                    "registros": len(datos),
                    "mae": float(mae),
                    "rmse": float(rmse),
                    "mae_baseline": float(mae_baseline),
                    "rmse_baseline": float(rmse_baseline),
                    "tiempo_entrenamiento": duracion,
                    "hiperparametros": modelo.get_params()
                })

                print(
                    f"  {conjunto}: "
                    f"MAE={mae:.2f} | "
                    f"RMSE={rmse:.2f} | "
                    f"MAE Baseline={mae_baseline:.2f}"
                )

    return modelos, resultados




def comparar_version(modelos, seleccionados, divisiones):
    import io
    import joblib
    import numpy as np
    from sklearn.metrics import mean_absolute_error

    version_anterior = os.getenv("PREVIOUS_MODEL_VERSION") or None
    anterior = None

    if version_anterior:
        client = storage.Client(project=PROJECT_ID)
        bucket = client.bucket(BUCKET_NAME)

        blob = bucket.blob(
            f"modelos/{version_anterior}/modelos.joblib"
        )

        anterior = joblib.load(io.BytesIO(blob.download_as_bytes()))
    else:
        print("Primer entrenamiento: comparacion contra el baseline")

    variables = [
        "prod_origen",
        "promedio_6m_anterior",
        "antiguedad_meses"
    ]

    comparaciones = []
    aprobado = True

    for h, conjuntos in divisiones.items():
        for conjunto in ["val", "test"]:
            datos = conjuntos[conjunto]

            real = datos["prod_objetivo"].to_numpy()
            baseline = datos["prod_origen"].to_numpy()

            pred_nueva = np.maximum(
                modelos[h][seleccionados[h]].predict(
                    datos[variables]
                ), 0
            )

            pred_anterior = None

            if anterior is not None:
                pred_anterior = np.maximum(
                    anterior["modelos"][h][
                        anterior["seleccionados"][h]
                    ].predict(datos[anterior["variables"]]), 0
                )

            segmentos = {
                "todos": np.ones(len(datos), dtype=bool),
                "jovenes": datos["antiguedad_meses"].to_numpy() < 12,
                "maduros": datos["antiguedad_meses"].to_numpy() >= 12
            }

            for segmento, mascara in segmentos.items():
                if not mascara.any():
                    if conjunto == "val" and anterior is not None:
                        aprobado = False
                    continue

                mae_nuevo = float(mean_absolute_error(
                    real[mascara], pred_nueva[mascara]
                ))

                mae_anterior = None

                if pred_anterior is not None:
                    mae_anterior = float(mean_absolute_error(
                        real[mascara], pred_anterior[mascara]
                    ))

                mae_baseline = float(mean_absolute_error(
                    real[mascara], baseline[mascara]
                ))

                comparaciones.append({
                    "horizonte": h,
                    "conjunto": conjunto,
                    "segmento": segmento,
                    "registros": int(mascara.sum()),
                    "mae_nuevo": mae_nuevo,
                    "mae_anterior": mae_anterior,
                    "mae_baseline": mae_baseline
                })

                if conjunto == "val":
                    if segmento == "todos":
                        if mae_nuevo >= mae_baseline:
                            aprobado = False

                        if mae_anterior is not None:
                            if mae_nuevo >= mae_anterior:
                                aprobado = False

                    elif mae_anterior is not None:
                        if mae_nuevo > mae_anterior:
                            aprobado = False

                anterior_texto = (
                    f"{mae_anterior:.2f}"
                    if mae_anterior is not None
                    else "No disponible"
                )

                print(
                    f"H{h} | {conjunto} | {segmento} | "
                    f"Nuevo={mae_nuevo:.2f} | "
                    f"Anterior={anterior_texto} | "
                    f"Baseline={mae_baseline:.2f}"
                )

    estado = "aprobado" if aprobado else "no_aprobado"

    print("Resultado de evaluacion:", estado)

    return {
        "version_anterior": version_anterior,
        "estado": estado,
        "comparaciones": comparaciones
    }



def registrar_entrenamiento(metadata, estado):
    import psycopg2
    from psycopg2.extras import Json
    from contextlib import closing

    host = os.getenv("POSTGRES_HOST")

    if not host:
        print("PostgreSQL no configurado: registro omitido")
        return

    duracion = sum(
        r["tiempo_entrenamiento"]
        for r in metadata["resultados"]
        if r["conjunto"] == "train"
    )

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
                    INSERT INTO entrenamientos (
                        version,
                        fecha_entrenamiento,
                        dataset,
                        duracion_segundos,
                        metadata,
                        estado
                    ) VALUES (%s,%s,%s,%s,%s,%s)
                """, (
                    metadata["version"],
                    metadata["fecha_entrenamiento"],
                    metadata["dataset"],
                    duracion,
                    Json(metadata),
                    estado
                ))

    print("Entrenamiento registrado en PostgreSQL")


def guardar_modelos(modelos, resultados, divisiones):
    import json
    import joblib
    import tempfile
    from datetime import datetime, timezone

    version = datetime.now(timezone.utc).strftime(
        "v%Y%m%d_%H%M%S"
    )

    seleccionados = {}

    for h in modelos:
        candidatos = [
            r for r in resultados
            if r["horizonte"] == h
            and r["conjunto"] == "val"
        ]

        mejor = min(candidatos, key=lambda r: r["mae"])
        seleccionados[h] = mejor["modelo"]

    variables = [
        "prod_origen",
        "promedio_6m_anterior",
        "antiguedad_meses"
    ]

    evaluacion = comparar_version(
        modelos, seleccionados, divisiones
    )

    metadata = {
        "version": version,
        "fecha_entrenamiento": datetime.now(timezone.utc).isoformat(),
        "dataset": f"gs://{BUCKET_NAME}/{DATASET_PATH}",
        "unidad_produccion": "m3",
        "horizontes": list(modelos.keys()),
        "variables": variables,
        "modelos_seleccionados": seleccionados,
        "resultados": resultados,
        "evaluacion_version": evaluacion
    }

    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET_NAME)

    with tempfile.TemporaryDirectory() as directorio:
        archivo = os.path.join(directorio, "modelos.joblib")

        joblib.dump({
            "version": version,
            "variables": variables,
            "modelos": modelos,
            "seleccionados": seleccionados
        }, archivo, compress=3)

        bucket.blob(
            f"modelos/{version}/modelos.joblib"
        ).upload_from_filename(archivo, if_generation_match=0)

        bucket.blob(
            f"modelos/{version}/metadata.json"
        ).upload_from_string(
            json.dumps(metadata, indent=2),
            content_type="application/json",
            if_generation_match=0
        )

    registrar_entrenamiento(
        metadata, evaluacion["estado"]
    )

    print("Version generada:", version)
    print("Modelos seleccionados:", seleccionados)
    print(f"Archivos guardados en gs://{BUCKET_NAME}/modelos/{version}/")


def main():
    df = cargar_datos()
    df = preparar_datos(df)
    datasets_horizonte = preparar_horizontes(df)
    divisiones = dividir_datos(datasets_horizonte)
    modelos, resultados = entrenar_modelos(divisiones)
    guardar_modelos(modelos, resultados, divisiones)


if __name__ == "__main__":
    main()

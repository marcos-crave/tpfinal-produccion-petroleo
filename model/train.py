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

    divisiones = {}

    for h, datos in datasets_horizonte.items():
        datos = datos.dropna(
            subset=variables + ["prod_objetivo"]
        ).copy()

        train = datos[
            datos["fecha_objetivo"] < "2024-10-01"
        ].copy()

        val = datos[
            (datos["fecha_objetivo"] >= "2024-10-01") &
            (datos["fecha_objetivo"] < "2025-10-01")
        ].copy()

        test = datos[
            datos["fecha_objetivo"] >= "2025-10-01"
        ].copy()

        corte = val["fecha_origen"].min()
        train = train[train["fecha_objetivo"] < corte].copy()

        divisiones[h] = {
            "train": train,
            "val": val,
            "test": test
        }

        print(
            f"H{h}: Entrenamiento={len(train)}, "
            f"Validacion={len(val)}, "
            f"Prueba={len(test)}"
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



def guardar_modelos(modelos, resultados):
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

    metadata = {
        "version": version,
        "fecha_entrenamiento": datetime.now(timezone.utc).isoformat(),
        "dataset": f"gs://{BUCKET_NAME}/{DATASET_PATH}",
        "unidad_produccion": "m3",
        "horizontes": list(modelos.keys()),
        "variables": variables,
        "modelos_seleccionados": seleccionados,
        "resultados": resultados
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

    print("Version generada:", version)
    print("Modelos seleccionados:", seleccionados)
    print(f"Archivos guardados en gs://{BUCKET_NAME}/modelos/{version}/")


def main():
    df = cargar_datos()
    df = preparar_datos(df)
    datasets_horizonte = preparar_horizontes(df)
    divisiones = dividir_datos(datasets_horizonte)
    modelos, resultados = entrenar_modelos(divisiones)
    guardar_modelos(modelos, resultados)


if __name__ == "__main__":
    main()

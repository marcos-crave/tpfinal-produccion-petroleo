import os
import hashlib
import base64
import tempfile
from pathlib import Path
from urllib.request import urlopen
from datetime import datetime, timezone

import pandas as pd
from google.cloud import storage
from google.api_core.exceptions import NotFound, PreconditionFailed

PROJECT_ID = "unlu-ia-cravero"
BUCKET_NAME = "unlu-ia-cravero-tpfinal-modelos"

DATASET_ORIGINAL = (
    "datasets/produccin-de-pozos-de-gas-y-petrleo-no-convencional.csv"
)

DATASET_URL = os.getenv(
    "DATASET_URL",
    "https://datos.energia.gob.ar/dataset/"
    "c846e79c-026c-4040-897f-1ad3543b407c/resource/"
    "b5b58cdc-9e07-41f9-b392-fb9ec68b0725/download/"
    "produccin-de-pozos-de-gas-y-petrleo-no-convencional.csv"
)


def main():
    with tempfile.TemporaryDirectory() as directorio:
        archivo = Path(directorio) / "dataset.csv"

        sha256 = hashlib.sha256()
        md5 = hashlib.md5(usedforsecurity=False)

        print("Descargando dataset oficial...", flush=True)

        with urlopen(DATASET_URL, timeout=120) as respuesta:
            with archivo.open("wb") as destino:
                while bloque := respuesta.read(1024 * 1024):
                    destino.write(bloque)
                    sha256.update(bloque)
                    md5.update(bloque)

        columnas = [
            "idpozo", "anio", "mes",
            "prod_pet", "cuenca", "tipopozo"
        ]

        datos = pd.read_csv(
            archivo, usecols=columnas, low_memory=False
        )

        datos = datos[
            (datos["cuenca"] == "NEUQUINA") &
            (datos["tipopozo"] == "Petrolífero")
        ]

        if datos.empty:
            raise ValueError("El dataset no contiene registros validos")

        ultimo_mes = pd.to_datetime(
            dict(year=datos["anio"], month=datos["mes"], day=1)
        ).max()

        print("Registros filtrados:", len(datos))
        print("Ultimo mes disponible:", ultimo_mes.strftime("%Y-%m"))

        client = storage.Client(project=PROJECT_ID)
        bucket = client.bucket(BUCKET_NAME)

        original = bucket.blob(DATASET_ORIGINAL)

        try:
            original.reload()
        except NotFound:
            original = None

        hash_md5 = base64.b64encode(md5.digest()).decode()

        if original is not None and original.md5_hash == hash_md5:
            print("El dataset original no presenta cambios")
            return

        hash_dataset = sha256.hexdigest()
        ruta = f"datasets/versiones/{hash_dataset}.csv"
        blob = bucket.blob(ruta)

        blob.metadata = {
            "fuente": DATASET_URL,
            "sha256": hash_dataset,
            "ultimo_mes": ultimo_mes.strftime("%Y-%m"),
            "fecha_descarga": datetime.now(timezone.utc).isoformat()
        }

        try:
            blob.upload_from_filename(
                str(archivo),
                content_type="text/csv",
                if_generation_match=0
            )
        except PreconditionFailed:
            print("Esta version del dataset ya existe")
            return

        print("Nuevo dataset almacenado correctamente")
        print(f"DATASET_PATH={ruta}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Error de actualizacion: {error}", flush=True)
        print("Se conservan los datasets existentes", flush=True)
        raise SystemExit(1)

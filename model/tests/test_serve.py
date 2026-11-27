import pytest
from fastapi.testclient import TestClient
import serve

DATOS = {
    "idpozo": 3640,
    "fecha_origen": "2006-11",
    "horizonte": 3,
    "prod_origen": 62.857,
    "promedio_6m_anterior": 51.978833,
    "antiguedad_meses": 9,
}


class ModeloPrueba:
    def predict(self, datos):
        return [51.03]


@pytest.fixture
def client(monkeypatch):
    bundle = {
        "version": "v_test",
        "variables": [
            "prod_origen",
            "promedio_6m_anterior",
            "antiguedad_meses",
        ],
        "modelos": {3: {"rf": ModeloPrueba()}},
        "seleccionados": {3: "rf"},
    }

    monkeypatch.setattr(serve, "_bundle", None)
    monkeypatch.setattr(serve, "cargar_modelos", lambda: bundle)

    with TestClient(serve.app) as c:
        yield c


def test_healthz(client):
    assert client.get("/healthz").status_code == 200


def test_predict(client):
    r = client.post("/predict", json=DATOS)
    assert r.status_code == 200
    assert r.json()["prediccion_m3"] == 51.03


def test_invalid_horizon(client):
    r = client.post("/predict", json={**DATOS, "horizonte": 4})
    assert r.status_code == 422

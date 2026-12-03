"""Tests de la API de predicción (se ejecutan sin levantar un servidor)."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.utils import ruta  # noqa: E402

if not ruta("models/modelo.joblib").exists():
    pytest.skip("No existe el modelo: ejecutar `dvc repro entrenar`", allow_module_level=True)

from api.main import app  # noqa: E402

cliente = TestClient(app)
NEG = {"texto_resena": "El producto llegó incompleto y el proceso de devolución fue muy engorroso.",
       "problema_resuelto": "No", "reclamo_formal": "Sí", "tiempo_respuesta_horas": 60}
POS = {"texto_resena": "Excelente compra, llegó rápido y la calidad superó mis expectativas."}


def test_salud():
    r = cliente.get("/salud")
    assert r.status_code == 200 and r.json()["estado"] == "ok"


def test_prediccion_negativa_con_prioridad_alta():
    r = cliente.post("/predecir", json=NEG)
    assert r.status_code == 200
    assert r.json()["sentimiento"] == "Negativo" and r.json()["prioridad_atencion"] == "alta"


def test_prediccion_positiva_y_probabilidades():
    body = cliente.post("/predecir", json=POS).json()
    assert body["sentimiento"] == "Positivo"
    assert abs(sum(body["probabilidades"].values()) - 1) < 1e-3


def test_lote():
    r = cliente.post("/predecir/lote", json=[NEG, POS])
    assert [x["sentimiento"] for x in r.json()] == ["Negativo", "Positivo"]


def test_valida_entradas_incorrectas():
    assert cliente.post("/predecir", json={"texto_resena": "corto"}).status_code == 422
    assert cliente.post("/predecir", json={**POS, "plataforma": "Inexistente"}).status_code == 422


def test_metricas_de_monitoreo():
    m = cliente.get("/metricas").json()
    assert m["predicciones"] >= 1 and set(m["distribucion_predicha"]) == {"Negativo", "Neutral", "Positivo"}

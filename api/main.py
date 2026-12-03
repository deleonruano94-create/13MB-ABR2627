"""API de predicción de sentimiento (AP2 - Actividad 3).

Ejecutar en local (desde la raíz del repositorio):
    uvicorn api.main:app --reload
Documentación interactiva: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import preparar_entrada

RAIZ = Path(__file__).resolve().parents[1]
MODELO_PATH = Path(os.getenv("MODELO_PATH", RAIZ / "models" / "modelo.joblib"))
INFO_PATH = RAIZ / "reports" / "modelo" / "info_modelo.json"
DESVIO_ALERTA = float(os.getenv("DESVIO_CLASES_ALERTA", "0.10"))

modelo = joblib.load(MODELO_PATH)
info = json.loads(INFO_PATH.read_text(encoding="utf-8")) if INFO_PATH.exists() else {}

app = FastAPI(
    title="API - Predicción de sentimiento de reseñas",
    description="Proyecto 13MBID. Predice si una reseña es Positiva, Neutral o Negativa "
                "para priorizar la atención de clientes insatisfechos.",
    version=str(info.get("version_registrada") or "1"),
)

# --- Monitoreo básico en memoria --------------------------------------------
estado = {"inicio": datetime.now().isoformat(timespec="seconds"), "predicciones": 0,
          "clases": Counter(), "latencia_ms_total": 0.0, "confianza_total": 0.0}


class Resena(BaseModel):
    texto_resena: str = Field(..., min_length=10, examples=["El envío fue rápido y el producto llegó perfecto."])
    categoria_producto: Literal["Alimentos", "Belleza", "Calzado", "Deportes", "Electrónica",
                                "Hogar", "Indumentaria", "Libros"] = "Hogar"
    canal_compra: Literal["Online", "Offline"] = "Online"
    plataforma: Literal["Amazon", "Falabella", "Flipkart", "JioMart", "Meesho",
                        "MercadoLibre", "Nykaa", "Zepto"] = "MercadoLibre"
    tiempo_respuesta_horas: float = Field(10.8, ge=0, le=168)
    problema_resuelto: Literal["Sí", "No"] = "Sí"
    reclamo_formal: Literal["Sí", "No"] = "No"
    importe_compra: float = Field(21000.0, gt=0)
    edad: int = Field(38, ge=18, le=90)
    genero: Literal["Femenino", "Masculino", "Otro"] = "Femenino"
    ciudad: Literal["Buenos Aires", "Córdoba", "La Plata", "Mendoza", "Posadas", "Rosario", "Salta",
                    "San Miguel de Tucumán", "Santa Fe", "Mar del Plata"] = "Buenos Aires"
    antiguedad_cliente_meses: int = Field(48, ge=1, le=120)
    resenas_previas_cliente: int = Field(0, ge=0)
    fecha_resena: date = Field(default_factory=date.today)


class Prediccion(BaseModel):
    sentimiento: Literal["Negativo", "Neutral", "Positivo"]
    probabilidades: dict[str, float]
    prioridad_atencion: Literal["alta", "media", "baja"]


def _predecir(resenas: list[Resena]) -> list[Prediccion]:
    t0 = time.perf_counter()
    X = preparar_entrada([r.model_dump(mode="json") for r in resenas])
    pred = modelo.predict(X)
    proba = modelo.predict_proba(X)
    clases = list(modelo.classes_)
    salida = []
    for p, pr in zip(pred, proba):
        prioridad = "alta" if p == "Negativo" else ("media" if p == "Neutral" else "baja")
        salida.append(Prediccion(sentimiento=p, probabilidades={c: round(float(v), 4) for c, v in zip(clases, pr)},
                                 prioridad_atencion=prioridad))
        estado["clases"][p] += 1
        estado["confianza_total"] += float(max(pr))
    estado["predicciones"] += len(resenas)
    estado["latencia_ms_total"] += (time.perf_counter() - t0) * 1000
    return salida


@app.get("/")
def inicio():
    return {"servicio": "Predicción de sentimiento - 13MBID", "documentacion": "/docs",
            "endpoints": ["/salud", "/predecir", "/predecir/lote", "/metricas"]}


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo": info.get("tecnica"), "version_modelo": info.get("version_registrada"),
            "entrenado": info.get("fecha_entrenamiento")}


@app.post("/predecir", response_model=Prediccion)
def predecir(resena: Resena):
    return _predecir([resena])[0]


@app.post("/predecir/lote", response_model=list[Prediccion])
def predecir_lote(resenas: list[Resena]):
    if not resenas:
        raise HTTPException(status_code=422, detail="La lista de reseñas está vacía")
    if len(resenas) > 1000:
        raise HTTPException(status_code=413, detail="Máximo 1000 reseñas por solicitud")
    return _predecir(resenas)


@app.get("/metricas")
def metricas():
    """Monitoreo básico del modelo en producción (desde el último reinicio del servicio)."""
    n = estado["predicciones"]
    dist = {c: round(estado["clases"][c] / n, 4) if n else 0.0 for c in ("Negativo", "Neutral", "Positivo")}
    ref = info.get("distribucion_entrenamiento", {})
    desvio = max((abs(dist[c] - ref.get(c, 0)) for c in dist), default=0.0) if n else 0.0
    return {
        "desde": estado["inicio"], "predicciones": n,
        "distribucion_predicha": dist, "distribucion_entrenamiento": ref,
        "desvio_maximo_clases": round(desvio, 4),
        "alerta_deriva": bool(n >= 30 and desvio > DESVIO_ALERTA),
        "confianza_media": round(estado["confianza_total"] / n, 4) if n else None,
        "latencia_media_ms": round(estado["latencia_ms_total"] / n, 2) if n else None,
        "metricas_entrenamiento": info.get("metricas_test", {}),
    }

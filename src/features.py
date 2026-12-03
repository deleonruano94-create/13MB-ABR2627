"""Construcción de la entrada del modelo a partir de una reseña nueva.

Aplica a cada reseña los mismos atributos derivados que src/preparacion.py,
para que la API reciba datos "de negocio" y el modelo reciba lo que espera.
"""

from __future__ import annotations

from datetime import date

import pandas as pd


def preparar_entrada(registros: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(registros)
    fecha = pd.to_datetime(df.get("fecha_resena", pd.Series([date.today().isoformat()] * len(df))))
    df["longitud_resena"] = df["texto_resena"].str.len()
    df["cantidad_palabras_resena"] = df["texto_resena"].str.split().str.len()
    df["tiempo_respuesta_dias"] = df["tiempo_respuesta_horas"] / 24
    if "resenas_previas_cliente" not in df:
        df["resenas_previas_cliente"] = 0
    df["mes_resena"] = fecha.dt.month
    df["dia_semana_resena"] = fecha.dt.dayofweek
    return df.drop(columns=[c for c in ("fecha_resena",) if c in df])

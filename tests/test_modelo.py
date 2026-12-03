"""Evaluación automatizada del modelo (AP2 - Actividad 2).

Determina si el modelo generado cumple los objetivos del proyecto. Los
umbrales están en params.yaml (sección "evaluacion"). Estos mismos tests se
reutilizan en el pipeline de CI y como referencia para el monitoreo.

    pytest tests/test_modelo.py -v
"""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.evaluacion import CLASES, metricas
from src.utils import ruta


@pytest.fixture(scope="module")
def modelo(params):
    path = ruta(params["modelado"]["ruta_modelo"])
    if not path.exists():
        pytest.skip("No existe el modelo: ejecutar `dvc repro entrenar`")
    return joblib.load(path)


@pytest.fixture(scope="module")
def test_df(params):
    path = ruta(params["modelado"]["ruta_test"])
    if not path.exists():
        pytest.skip("No existe el conjunto de prueba: ejecutar `dvc repro entrenar`")
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def resultados(modelo, test_df, params):
    y = test_df[params["modelado"]["target"]]
    X = test_df.drop(columns=[params["modelado"]["target"]])
    return metricas(y, modelo.predict(X))


# --- Criterios de éxito del negocio ---------------------------------------

def test_accuracy_supera_objetivo_del_negocio(resultados, params):
    assert resultados["accuracy"] >= params["evaluacion"]["accuracy_min"], resultados["accuracy"]


def test_f1_macro_minimo(resultados, params):
    """El desbalance de clases exige mirar todas las clases, no solo la accuracy."""
    assert resultados["f1_macro"] >= params["evaluacion"]["f1_macro_min"], resultados["f1_macro"]


def test_recall_clase_negativa(resultados, params):
    """Detectar reseñas negativas es la prioridad del negocio (atención al cliente)."""
    assert resultados["recall_negativo"] >= params["evaluacion"]["recall_negativo_min"], resultados["recall_negativo"]


def test_mejora_sobre_modelo_base(resultados, test_df, params):
    clase_mayoritaria = test_df[params["modelado"]["target"]].value_counts(normalize=True).max()
    mejora = resultados["accuracy"] - clase_mayoritaria
    assert mejora >= params["evaluacion"]["mejora_sobre_baseline_min"], mejora


# --- Comportamiento del modelo ---------------------------------------------

def test_predice_solo_clases_validas(modelo, test_df, params):
    pred = modelo.predict(test_df.drop(columns=[params["modelado"]["target"]]).head(200))
    assert set(pred).issubset(CLASES)


def test_predice_las_tres_clases(modelo, test_df, params):
    pred = modelo.predict(test_df.drop(columns=[params["modelado"]["target"]]))
    assert set(pred) == set(CLASES)


def test_probabilidades_validas(modelo, test_df, params):
    proba = modelo.predict_proba(test_df.drop(columns=[params["modelado"]["target"]]).head(50))
    assert np.allclose(proba.sum(axis=1), 1.0) and (proba >= 0).all()


def test_prediccion_determinista(modelo, test_df, params):
    X = test_df.drop(columns=[params["modelado"]["target"]]).head(100)
    assert (modelo.predict(X) == modelo.predict(X)).all()


def test_texto_claramente_negativo_y_positivo(modelo, test_df, params):
    """Test de comportamiento: cambiar solo el texto debe cambiar el sentimiento."""
    base = test_df.drop(columns=[params["modelado"]["target"]]).head(20).copy()
    neg, pos = base.copy(), base.copy()
    neg["texto_resena"] = "Muy decepcionado con el producto, la calidad es inferior a la esperada."
    pos["texto_resena"] = "Excelente producto, superó mis expectativas, lo recomiendo."
    for df in (neg, pos):
        df["longitud_resena"] = df["texto_resena"].str.len()
        df["cantidad_palabras_resena"] = df["texto_resena"].str.split().str.len()
    assert (modelo.predict(neg) == "Negativo").mean() >= 0.9
    assert (modelo.predict(pos) == "Positivo").mean() >= 0.9

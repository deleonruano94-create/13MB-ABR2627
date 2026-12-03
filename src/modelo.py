"""Definición de las técnicas de modelado (replicadas de MD01_Experimentacion.ipynb).

Cada candidato es un Pipeline de scikit-learn que incluye el preprocesamiento,
de modo que el modelo guardado recibe los datos "tal cual" y puede usarse
directamente en la API.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

# Técnica, descripción e hiperparámetros (los mismos del MVP)
CANDIDATOS = {
    "dummy": {
        "descripcion": "Modelo base: predice siempre la clase más frecuente (referencia mínima).",
        "estimador": lambda s: DummyClassifier(strategy="most_frequent"),
    },
    "regresion_logistica": {
        "descripcion": "Regresión logística multinomial (lbfgs, C=1.0, L2).",
        "estimador": lambda s: LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000),
    },
    "linear_svc": {
        "descripcion": "Máquina de vectores de soporte lineal (C=1.0, squared hinge).",
        "estimador": lambda s: LinearSVC(C=1.0, max_iter=5000),
    },
    "knn": {
        "descripcion": "K vecinos más cercanos (k=5, distancia euclídea).",
        "estimador": lambda s: KNeighborsClassifier(n_neighbors=5),
    },
    "arbol_decision": {
        "descripcion": "Árbol de decisión (familia TDIDT, criterio gini).",
        "estimador": lambda s: DecisionTreeClassifier(criterion="gini", random_state=s),
    },
}


def columnas(df: pd.DataFrame, target: str, texto: str) -> tuple[list[str], list[str]]:
    """Devuelve (numéricas, categóricas) excluyendo el target y el texto."""
    X = df.drop(columns=[target])
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num and c != texto]
    return num, cat


def construir_pipeline(nombre: str, num: list[str], cat: list[str], texto: str,
                       max_features: int, semilla: int) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("text", TfidfVectorizer(max_features=max_features), texto),
    ])
    return Pipeline([("prep", prep), ("model", CANDIDATOS[nombre]["estimador"](semilla))])

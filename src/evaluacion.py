"""Cálculo de métricas de un modelo de sentimiento.

Lo usan el entrenamiento, los tests del modelo (tests/test_modelo.py) y el
monitoreo en producción (src/monitoreo.py), para que todos midan igual.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

CLASES = ["Negativo", "Neutral", "Positivo"]


def metricas(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASES, zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=CLASES, average="macro", zero_division=0)),
    }
    for i, c in enumerate(CLASES):
        k = c.lower()
        out[f"precision_{k}"] = float(p[i])
        out[f"recall_{k}"] = float(r[i])
        out[f"f1_{k}"] = float(f[i])
    return out


def matriz_confusion(y_true, y_pred) -> list[list[int]]:
    return confusion_matrix(y_true, y_pred, labels=CLASES).astype(int).tolist()


def distribucion(y) -> dict:
    y = np.asarray(y)
    return {c: float((y == c).mean()) for c in CLASES}

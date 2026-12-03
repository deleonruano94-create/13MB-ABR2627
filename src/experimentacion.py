"""Replicación de la experimentación del MVP (AP2 - Actividad 1, parte 1).

Reproduce la comparación de técnicas de MD01_Experimentacion.ipynb y registra
cada técnica como una corrida de MLflow (DagsHub), con su descripción,
hiperparámetros y resultados de validación cruzada:

    python -m src.experimentacion

Salida: reports/modelo/comparacion_cv.csv (insumo para elegir el modelo final).
"""

from __future__ import annotations

import os

import mlflow
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.entrenamiento import _md5, dividir
from src.modelo import CANDIDATOS, columnas, construir_pipeline
from src.utils import cargar_params, leer_procesado, ruta


def main() -> None:
    p = cargar_params()
    m = p["modelado"]
    df = leer_procesado(p)
    datos_md5 = _md5(ruta(p["rutas"]["dataset_procesado"]))
    X_tr, X_val, X_test, y_tr, y_val, y_test = dividir(df, m)
    num, cat = columnas(df, m["target"], m["columna_texto"])

    salida = ruta(m["ruta_reportes"])
    salida.mkdir(parents=True, exist_ok=True)
    mlflow.set_experiment(m["experimento_mlflow"])
    tags_comunes = {"proyecto": "13MBID", "fase_crisp_dm": "Modelado", "datos_md5": datos_md5}
    print(f"[experimentacion] MLflow: {mlflow.get_tracking_uri()}")
    print(f"[experimentacion] train={len(X_tr)} val={len(X_val)} test={len(X_test)}")

    # ---------------------------------------------------------------
    # 1) Replicación de la experimentación: validación cruzada por técnica
    # ---------------------------------------------------------------
    cv = StratifiedKFold(n_splits=m["cv_folds"], shuffle=True, random_state=m["semilla"])
    comparacion = []
    for nombre in m["candidatos"]:
        pipe = construir_pipeline(nombre, num, cat, m["columna_texto"], m["tfidf_max_features"], m["semilla"])
        with mlflow.start_run(run_name=f"CV - {nombre}"):
            mlflow.set_tags({**tags_comunes, "tipo_corrida": "comparacion_cv", "tecnica": nombre,
                             "mlflow.note.content": CANDIDATOS[nombre]["descripcion"]})
            mlflow.log_params({"tecnica": nombre, "cv_folds": m["cv_folds"],
                               "tfidf_max_features": m["tfidf_max_features"], "n_train": len(X_tr),
                               **{f"modelo__{k}": v for k, v in pipe.named_steps["model"].get_params().items()
                                  if isinstance(v, (int, float, str, bool)) or v is None}})
            scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="accuracy", n_jobs=-1)
            mlflow.log_metrics({"cv_accuracy_media": float(scores.mean()), "cv_accuracy_std": float(scores.std())})
        comparacion.append({"tecnica": nombre, "cv_accuracy_media": round(float(scores.mean()), 4),
                            "cv_accuracy_std": round(float(scores.std()), 4)})
        print(f"  {nombre:20s} accuracy CV = {scores.mean():.4f} ± {scores.std():.4f}")

    tabla = pd.DataFrame(comparacion).sort_values("cv_accuracy_media", ascending=False)
    tabla.to_csv(salida / "comparacion_cv.csv", index=False)

    print(f"[experimentacion] mejor técnica por CV: {tabla.iloc[0]['tecnica']}")


if __name__ == "__main__":
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    main()

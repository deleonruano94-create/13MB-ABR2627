"""Generación y registro del modelo definitivo (AP2 - Actividad 1, parte 2).

    python -m src.entrenamiento

Entrena la técnica elegida en params.yaml (modelado.modelo_final) con la misma
división del MVP (70/20/10 estratificada, semilla 42), la evalúa en validación
y prueba, y la registra en el Model Registry de MLflow ("modelo-sentimiento").
Guarda el modelo (models/modelo.joblib), el conjunto de prueba y los reportes
que usan los tests, la API y el monitoreo.

Si existen las variables MLFLOW_TRACKING_* (archivo .env o secretos de GitHub),
los registros van a DagsHub; si no, a un almacenamiento local.
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src.evaluacion import CLASES, matriz_confusion, metricas  # noqa: E402
from src.modelo import CANDIDATOS, columnas, construir_pipeline  # noqa: E402
from src.utils import cargar_params, guardar_json, leer_procesado, ruta  # noqa: E402

try:  # credenciales de DagsHub desde .env (en local); en GitHub Actions vienen como secretos
    from dotenv import find_dotenv, load_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ImportError:
    pass


def _md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dividir(df: pd.DataFrame, m: dict):
    """División idéntica a MD01: primero 10 % de prueba y luego 22 % del resto para validación."""
    y = df[m["target"]]
    X = df.drop(columns=[m["target"]])
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=m["proporcion_test"], random_state=m["semilla"], stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tmp, y_tmp, test_size=m["proporcion_validacion"], random_state=m["semilla"], stratify=y_tmp)
    return X_tr, X_val, X_test, y_tr, y_val, y_test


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
    print(f"[entrenamiento] MLflow: {mlflow.get_tracking_uri()}")
    print(f"[entrenamiento] train={len(X_tr)} val={len(X_val)} test={len(X_test)}")

    # ---------------------------------------------------------------
    # 2) Modelo definitivo: entrenamiento, evaluación y registro
    # ---------------------------------------------------------------
    final = m["modelo_final"]
    pipe = construir_pipeline(final, num, cat, m["columna_texto"], m["tfidf_max_features"], m["semilla"])
    pipe.fit(X_tr, y_tr)
    met_val = metricas(y_val, pipe.predict(X_val))
    pred_test = pipe.predict(X_test)
    met_test = metricas(y_test, pred_test)
    baseline = construir_pipeline("dummy", num, cat, m["columna_texto"], m["tfidf_max_features"], m["semilla"])
    acc_base = metricas(y_test, baseline.fit(X_tr, y_tr).predict(X_test))["accuracy"]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, pred_test, labels=CLASES, cmap="Blues", ax=ax)
    ax.set_title(f"Matriz de confusión (prueba) - {final}")
    fig.tight_layout()
    fig.savefig(salida / "matriz_confusion_test.png", dpi=110)
    plt.close(fig)

    with mlflow.start_run(run_name=f"Modelo final - {final}") as run:
        mlflow.set_tags({**tags_comunes, "tipo_corrida": "modelo_final", "tecnica": final,
                         "mlflow.note.content": "Modelo definitivo del MVP: " + CANDIDATOS[final]["descripcion"]})
        mlflow.log_params({"tecnica": final, "tfidf_max_features": m["tfidf_max_features"],
                           "semilla": m["semilla"], "n_train": len(X_tr), "n_val": len(X_val), "n_test": len(X_test)})
        mlflow.log_metrics({f"val_{k}": v for k, v in met_val.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in met_test.items()})
        mlflow.log_metric("test_accuracy_baseline", acc_base)
        mlflow.log_artifact(str(salida / "matriz_confusion_test.png"))
        if (salida / "comparacion_cv.csv").exists():
            mlflow.log_artifact(str(salida / "comparacion_cv.csv"))
        version = None
        try:
            info = mlflow.sklearn.log_model(pipe, name="modelo", input_example=X_test.head(3),
                                            registered_model_name=m["nombre_modelo_registrado"])
            version = getattr(info, "registered_model_version", None)
        except Exception as e:  # el registro no debe impedir guardar el modelo local
            print(f"  [aviso] no se pudo registrar el modelo en MLflow: {e}")
        run_id = run.info.run_id

    # ---------------------------------------------------------------
    # 3) Artefactos para el pipeline, los tests y el despliegue
    # ---------------------------------------------------------------
    ruta_modelo = ruta(m["ruta_modelo"])
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, ruta_modelo)
    pd.concat([X_test, y_test], axis=1).to_csv(ruta(m["ruta_test"]), index=False)

    guardar_json({
        "tecnica": final,
        "accuracy_test": round(met_test["accuracy"], 4),
        "f1_macro_test": round(met_test["f1_macro"], 4),
        "recall_negativo_test": round(met_test["recall_negativo"], 4),
        "accuracy_val": round(met_val["accuracy"], 4),
        "accuracy_baseline_test": round(acc_base, 4),
    }, salida / "metricas.json")
    guardar_json({
        "tecnica": final, "fecha_entrenamiento": datetime.now().isoformat(timespec="seconds"),
        "mlflow_run_id": run_id, "mlflow_tracking_uri": mlflow.get_tracking_uri(),
        "modelo_registrado": m["nombre_modelo_registrado"], "version_registrada": version,
        "datos_md5": datos_md5, "clases": CLASES,
        "columnas_entrada": X_tr.columns.tolist(),
        "distribucion_entrenamiento": y_tr.value_counts(normalize=True).round(4).to_dict(),
        "metricas_test": {k: round(v, 4) for k, v in met_test.items()},
        "matriz_confusion_test": matriz_confusion(y_test, pred_test),
    }, salida / "info_modelo.json")

    print(f"[entrenamiento] modelo final '{final}': accuracy test = {met_test['accuracy']:.4f} "
          f"| F1 macro = {met_test['f1_macro']:.4f} | versión registrada = {version}")


if __name__ == "__main__":
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    main()

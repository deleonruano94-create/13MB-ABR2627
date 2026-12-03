"""Monitoreo del modelo en producción (AP2 - Actividad 4).

Envía a la API publicada una muestra de reseñas con sentimiento conocido y
compara las predicciones con las etiquetas reales:

    API_URL=https://<tu-api>.onrender.com python -m src.monitoreo

- Rendimiento: accuracy, F1 macro y recall de la clase "Negativo".
- Deriva: diferencia entre la distribución de clases predichas y la de entrenamiento.
- Operación: latencia de la API.
Genera reports/monitoreo/ (JSON y Markdown), registra las métricas en MLflow
si hay credenciales y termina con error (código 1) si se dispara una alerta,
para que el workflow de GitHub Actions quede marcado en rojo.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

import pandas as pd
import requests

from src.evaluacion import distribucion, metricas
from src.utils import cargar_params, guardar_json, ruta


def main() -> int:
    p = cargar_params()
    mon, mod = p["monitoreo"], p["modelado"]
    api = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

    test = pd.read_csv(ruta(mod["ruta_test"]))
    muestra = test.sample(n=min(mon["tamano_muestra"], len(test)), random_state=int(time.time()) % 10_000)
    y = muestra[mod["target"]].tolist()
    # Se envían solo los datos "de negocio": la API calcula los atributos derivados
    columnas_api = ["texto_resena", "categoria_producto", "canal_compra", "plataforma", "tiempo_respuesta_horas",
                    "problema_resuelto", "reclamo_formal", "importe_compra", "edad", "genero", "ciudad",
                    "antiguedad_cliente_meses", "resenas_previas_cliente"]
    registros = muestra[columnas_api].to_dict("records")

    requests.get(f"{api}/salud", timeout=120)  # "despierta" el servicio si estaba dormido
    t0 = time.perf_counter()
    r = requests.post(f"{api}/predecir/lote", json=registros, timeout=120)
    r.raise_for_status()
    latencia = (time.perf_counter() - t0) * 1000 / len(registros)
    pred = [x["sentimiento"] for x in r.json()]

    info = json.loads(ruta(mod["ruta_reportes"]).joinpath("info_modelo.json").read_text(encoding="utf-8"))
    ref = info["distribucion_entrenamiento"]
    dist = distribucion(pred)
    desvio = max(abs(dist[c] - ref.get(c, 0)) for c in dist)
    met = metricas(y, pred)

    alertas = []
    if met["accuracy"] < mon["accuracy_alerta"]:
        alertas.append(f"accuracy {met['accuracy']:.3f} < {mon['accuracy_alerta']}")
    if desvio > mon["desvio_clases_alerta"]:
        alertas.append(f"desvío de clases {desvio:.3f} > {mon['desvio_clases_alerta']}")

    resultado = {"fecha": datetime.now().isoformat(timespec="seconds"), "api": api, "muestra": len(y),
                 **{k: round(v, 4) for k, v in met.items()}, "latencia_ms_por_resena": round(latencia, 2),
                 "distribucion_predicha": {k: round(v, 4) for k, v in dist.items()},
                 "desvio_maximo_clases": round(desvio, 4), "alertas": alertas, "estado": "ALERTA" if alertas else "OK"}

    destino = ruta(mon["ruta_reportes"])
    guardar_json(resultado, destino / "ultimo_monitoreo.json")
    historial = destino / "historial.csv"
    fila = pd.DataFrame([{k: v for k, v in resultado.items() if not isinstance(v, (dict, list))}])
    fila.to_csv(historial, mode="a", header=not historial.exists(), index=False)
    (destino / "reporte_monitoreo.md").write_text(
        f"# Monitoreo del modelo – {resultado['fecha']}\n\n"
        f"- API: {api}\n- Muestra: {len(y)} reseñas\n- **Estado: {resultado['estado']}**\n\n"
        f"| Métrica | Valor |\n|---|---|\n"
        f"| Accuracy | {met['accuracy']:.3f} |\n| F1 macro | {met['f1_macro']:.3f} |\n"
        f"| Recall Negativo | {met['recall_negativo']:.3f} |\n| Desvío de clases | {desvio:.3f} |\n"
        f"| Latencia por reseña (ms) | {latencia:.1f} |\n\n"
        + ("**Alertas:** " + "; ".join(alertas) + "\n" if alertas else "Sin alertas.\n"),
        encoding="utf-8")

    if os.getenv("MLFLOW_TRACKING_URI"):
        try:
            import mlflow
            mlflow.set_experiment("AP2 - Monitoreo en produccion")
            with mlflow.start_run(run_name=f"Monitoreo {resultado['fecha']}"):
                mlflow.set_tags({"estado": resultado["estado"], "api": api})
                mlflow.log_metrics({k: v for k, v in resultado.items() if isinstance(v, float)})
        except Exception as e:
            print(f"[aviso] no se pudo registrar en MLflow: {e}")

    print(json.dumps(resultado, ensure_ascii=False, indent=2))
    return 1 if alertas else 0


if __name__ == "__main__":
    sys.exit(main())

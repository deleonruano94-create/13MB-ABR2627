"""Interfaz de usuario para consultar la API de sentimiento (AP2 - Actividad 3).

Ejecutar en local (con la API levantada):
    streamlit run ui/app.py
La dirección de la API se toma de la variable API_URL, de los "secrets" de
Streamlit o, por defecto, http://127.0.0.1:8000.
"""

import os
from datetime import date

import pandas as pd
import requests
import streamlit as st


def _api_url() -> str:
    try:
        return st.secrets["API_URL"].rstrip("/")
    except Exception:
        return os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


API = _api_url()
TIMEOUT = 90  # el plan gratuito del servidor puede tardar en "despertar"
COLORES = {"Negativo": "🔴", "Neutral": "🟡", "Positivo": "🟢"}

st.set_page_config(page_title="Sentimiento de reseñas", page_icon="💬", layout="centered")
st.title("💬 Predicción de sentimiento de reseñas")
st.caption("Proyecto 13MBID · Prioriza la atención de clientes insatisfechos")

tab_una, tab_lote, tab_monitoreo = st.tabs(["Una reseña", "Lote (CSV)", "Monitoreo"])

with tab_una:
    with st.form("resena"):
        texto = st.text_area("Texto de la reseña", "El envío se demoró demasiado y el producto llegó con daños.")
        c1, c2 = st.columns(2)
        categoria = c1.selectbox("Categoría", ["Alimentos", "Belleza", "Calzado", "Deportes", "Electrónica",
                                               "Hogar", "Indumentaria", "Libros"], index=5)
        plataforma = c2.selectbox("Plataforma", ["Amazon", "Falabella", "Flipkart", "JioMart", "Meesho",
                                                 "MercadoLibre", "Nykaa", "Zepto"], index=5)
        canal = c1.radio("Canal de compra", ["Online", "Offline"], horizontal=True)
        tiempo = c2.number_input("Tiempo de respuesta (horas)", 0.0, 168.0, 10.8)
        resuelto = c1.radio("¿Problema resuelto?", ["Sí", "No"], horizontal=True)
        reclamo = c2.radio("¿Reclamo formal?", ["No", "Sí"], horizontal=True)
        with st.expander("Datos del cliente y de la compra (opcional)"):
            d1, d2 = st.columns(2)
            importe = d1.number_input("Importe de la compra", 1.0, 200000.0, 21000.0)
            edad = d2.number_input("Edad", 18, 90, 38)
            genero = d1.selectbox("Género", ["Femenino", "Masculino", "Otro"])
            ciudad = d2.selectbox("Ciudad", ["Buenos Aires", "Córdoba", "La Plata", "Mendoza", "Posadas", "Rosario",
                                             "Salta", "San Miguel de Tucumán", "Santa Fe", "Mar del Plata"])
            antiguedad = d1.number_input("Antigüedad del cliente (meses)", 1, 120, 48)
            previas = d2.number_input("Reseñas previas del cliente", 0, 100, 0)
            fecha = d1.date_input("Fecha de la reseña", date.today())
        enviar = st.form_submit_button("Predecir sentimiento", type="primary")

    if enviar:
        cuerpo = {"texto_resena": texto, "categoria_producto": categoria, "canal_compra": canal,
                  "plataforma": plataforma, "tiempo_respuesta_horas": tiempo, "problema_resuelto": resuelto,
                  "reclamo_formal": reclamo, "importe_compra": importe, "edad": int(edad), "genero": genero,
                  "ciudad": ciudad, "antiguedad_cliente_meses": int(antiguedad),
                  "resenas_previas_cliente": int(previas), "fecha_resena": fecha.isoformat()}
        try:
            with st.spinner("Consultando el modelo..."):
                r = requests.post(f"{API}/predecir", json=cuerpo, timeout=TIMEOUT)
            r.raise_for_status()
            res = r.json()
            st.subheader(f"{COLORES[res['sentimiento']]} Sentimiento: **{res['sentimiento']}**")
            st.write(f"Prioridad de atención: **{res['prioridad_atencion']}**")
            st.bar_chart(pd.Series(res["probabilidades"], name="probabilidad"))
        except requests.RequestException as e:
            st.error(f"No se pudo consultar la API ({API}): {e}")

with tab_lote:
    st.write("Sube un CSV con al menos la columna **texto_resena**; el resto de columnas son opcionales.")
    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is not None:
        df = pd.read_csv(archivo, sep=None, engine="python")
        if "texto_resena" not in df:
            st.error("El archivo debe tener la columna texto_resena")
        else:
            try:
                registros = df.where(df.notna(), None).to_dict("records")
                registros = [{k: v for k, v in r.items() if v is not None} for r in registros]
                with st.spinner(f"Prediciendo {len(registros)} reseñas..."):
                    r = requests.post(f"{API}/predecir/lote", json=registros[:1000], timeout=TIMEOUT)
                r.raise_for_status()
                df = df.head(1000).assign(sentimiento_predicho=[x["sentimiento"] for x in r.json()],
                                          prioridad=[x["prioridad_atencion"] for x in r.json()])
                st.dataframe(df.sort_values("prioridad"), use_container_width=True)
                st.download_button("Descargar resultados", df.to_csv(index=False), "predicciones.csv")
            except requests.RequestException as e:
                st.error(f"Error al consultar la API: {e}")

with tab_monitoreo:
    if st.button("Actualizar métricas"):
        try:
            m = requests.get(f"{API}/metricas", timeout=TIMEOUT).json()
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicciones", m["predicciones"])
            c2.metric("Confianza media", m["confianza_media"] or "-")
            c3.metric("Latencia media (ms)", m["latencia_media_ms"] or "-")
            st.write("Distribución de clases: producción vs. entrenamiento")
            st.bar_chart(pd.DataFrame({"producción": m["distribucion_predicha"],
                                       "entrenamiento": m["distribucion_entrenamiento"]}))
            (st.warning if m["alerta_deriva"] else st.success)(
                f"Desvío máximo de clases: {m['desvio_maximo_clases']:.1%}"
                + (" — posible deriva, revisar el modelo" if m["alerta_deriva"] else " — dentro de lo esperado"))
        except requests.RequestException as e:
            st.error(f"Error al consultar la API: {e}")
    st.caption(f"API: {API}")

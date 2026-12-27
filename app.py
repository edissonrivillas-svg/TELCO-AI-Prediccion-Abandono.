import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="TELCO AI",
    page_icon="📊",
    layout="wide"
)

BASE = os.path.dirname(os.path.abspath(__file__))
RUTA = os.path.join(BASE, "modelos")

@st.cache_resource
def cargar_modelos():
    pre = joblib.load(os.path.join(RUTA, "preprocessor.pkl"))
    log = joblib.load(os.path.join(RUTA, "modelo_logistico.pkl"))
    rf = joblib.load(os.path.join(RUTA, "modelo_rf.pkl"))
    mlp = load_model(os.path.join(RUTA, "modelo_mlp.keras"))
    meta = joblib.load(os.path.join(RUTA, "metadata.pkl"))
    return pre, log, rf, mlp, meta

try:
    preprocessor, modelo_log, modelo_rf, modelo_mlp, meta = cargar_modelos()
    resultados = pd.read_csv(
        os.path.join(RUTA, "resultados_modelos.csv")
    )
except Exception as e:
    st.error(f"No se pudieron cargar los archivos: {e}")
    st.stop()

st.title("📊 TELCO AI")
st.subheader("Sistema inteligente de predicción de abandono de clientes")

st.info(
    "Proyecto académico de Machine Learning y Redes Neuronales. "
    "Las predicciones son estimaciones estadísticas."
)

pagina = st.sidebar.radio(
    "Navegación",
    ["Predicción individual", "Comparación de modelos", "Acerca del proyecto"]
)

modelos = {
    "Regresión Logística": modelo_log,
    "Random Forest": modelo_rf,
    "Red Neuronal MLP": modelo_mlp
}

def calcular_probabilidad(nombre, datos):
    if nombre == "Red Neuronal MLP":
        return float(
            modelo_mlp.predict(datos, verbose=0).ravel()[0]
        )
    return float(modelos[nombre].predict_proba(datos)[0, 1])

if pagina == "Predicción individual":

    st.header("🔍 Predicción de abandono")

    st.write(
        "Introduce las características del cliente y selecciona "
        "el modelo que deseas utilizar."
    )

    modelo_seleccionado = st.selectbox(
        "Modelo predictivo",
        list(modelos.keys())
    )

    datos_cliente = {}

    with st.form("formulario_cliente"):
        col1, col2 = st.columns(2)

        for i, nombre in enumerate(meta["columnas"]):
            with (col1 if i % 2 == 0 else col2):

                if nombre in meta["categoricas"]:
                    opciones = meta["opciones"][nombre]
                    referencia = meta["valores_referencia"][nombre]

                    indice = (
                        opciones.index(referencia)
                        if referencia in opciones else 0
                    )

                    datos_cliente[nombre] = st.selectbox(
                        nombre,
                        opciones,
                        index=indice
                    )

                elif nombre == "SeniorCitizen":
                    datos_cliente[nombre] = st.selectbox(
                        "SeniorCitizen (0 = No, 1 = Sí)",
                        [0, 1]
                    )

                elif nombre == "tenure":
                    datos_cliente[nombre] = st.number_input(
                        "Antigüedad en meses",
                        min_value=0,
                        max_value=120,
                        value=12,
                        step=1
                    )

                elif nombre in ["MonthlyCharges", "TotalCharges"]:
                    datos_cliente[nombre] = st.number_input(
                        nombre,
                        min_value=0.0,
                        value=float(
                            max(0, meta["valores_referencia"][nombre])
                        ),
                        step=1.0
                    )

                else:
                    datos_cliente[nombre] = st.number_input(
                        nombre,
                        value=float(meta["valores_referencia"][nombre])
                    )

        predecir = st.form_submit_button(
            "🔍 Calcular riesgo de abandono",
            type="primary"
        )

    if predecir:
        try:
            cliente = pd.DataFrame(
                [datos_cliente],
                columns=meta["columnas"]
            )

            datos_procesados = preprocessor.transform(cliente)

            probabilidad = calcular_probabilidad(
                modelo_seleccionado,
                datos_procesados
            )

            st.subheader("Resultado de la predicción")

            col_a, col_b = st.columns(2)

            with col_a:
                st.metric(
                    "Probabilidad estimada de abandono",
                    f"{probabilidad * 100:.2f}%"
                )

            with col_b:
                st.metric(
                    "Clasificación",
                    "Abandona" if probabilidad >= 0.5 else "Permanece"
                )

            st.progress(
                min(max(probabilidad, 0.0), 1.0)
            )

            if probabilidad >= 0.5:
                st.warning(
                    "El modelo clasifica a este cliente como posible "
                    "desertor. Se recomienda evaluar acciones de retención."
                )
            else:
                st.success(
                    "El modelo clasifica a este cliente como "
                    "probable cliente que permanece."
                )

            st.caption(
                "Umbral de clasificación: 0,50. "
                "La probabilidad no garantiza el comportamiento futuro."
            )

            st.subheader("Comparación entre los tres modelos")

            comparacion = []

            for nombre in modelos:
                p = calcular_probabilidad(nombre, datos_procesados)
                comparacion.append({
                    "Modelo": nombre,
                    "Probabilidad": p
                })

            tabla = pd.DataFrame(comparacion)

            st.dataframe(
                tabla.assign(
                    Probabilidad=tabla["Probabilidad"].map(
                        lambda x: f"{x:.2%}"
                    )
                ),
                hide_index=True,
                use_container_width=True
            )

            st.bar_chart(
                tabla.set_index("Modelo")["Probabilidad"]
            )

        except Exception as e:
            st.error(f"Error al realizar la predicción: {e}")

elif pagina == "Comparación de modelos":

    st.header("📈 Evaluación comparativa")

    st.dataframe(
        resultados,
        hide_index=True,
        use_container_width=True
    )

    metricas = [
        "Accuracy", "Precision", "Recall",
        "F1-score", "ROC-AUC"
    ]

    metrica = st.selectbox(
        "Selecciona una métrica",
        metricas
    )

    st.bar_chart(
        resultados.set_index("Modelo")[[metrica]]
    )

    mejor = resultados.loc[
        resultados["F1-score"].idxmax(), "Modelo"
    ]

    st.success(
        f"Modelo con mayor F1-score: {mejor}"
    )

    st.caption(
        "Métricas calculadas sobre el conjunto de prueba "
        "con umbral de clasificación de 0,50."
    )

else:

    st.header("🎓 Acerca del proyecto")

    st.write(
        "Proyecto Integrador ACA N.º 1 - Aprendizaje Automático "
        "y Redes Neuronales."
    )

    st.write(
        "Institución: Corporación Unificada Nacional "
        "de Educación Superior (CUN)."
    )

    st.write(
        "Objetivo: comparar tres algoritmos para predecir "
        "el abandono de clientes de telecomunicaciones."
    )

    st.markdown("""
    **Modelos implementados:**
    - Regresión Logística
    - Random Forest
    - Red Neuronal Multicapa (MLP)

    **Dataset:** IBM Telco Customer Churn.

    **Herramientas:** Python, Scikit-learn,
    TensorFlow/Keras y Streamlit.
    """)

    st.warning(
        "Aplicación desarrollada con fines académicos. "
        "No sustituye la validación necesaria para su uso empresarial."
    )

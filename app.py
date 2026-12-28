import os
import joblib
import pandas as pd
import streamlit as st

# Configuración de la aplicación
st.set_page_config(
    page_title="TELCO AI",
    page_icon="📊",
    layout="wide"
)

# Rutas de archivos
BASE = os.path.dirname(os.path.abspath(__file__))
RUTA = os.path.join(BASE, "modelos")

# Cargar únicamente Regresión Logística
@st.cache_resource
def cargar_modelo():
    preprocessor = joblib.load(
        os.path.join(RUTA, "preprocessor.pkl")
    )

    modelo = joblib.load(
        os.path.join(RUTA, "modelo_logistico.pkl")
    )

    metadata = joblib.load(
        os.path.join(RUTA, "metadata.pkl")
    )

    return preprocessor, modelo, metadata

try:
    preprocessor, modelo, metadata = cargar_modelo()

except Exception as e:
    st.error(f"Error al cargar el modelo: {e}")
    st.stop()

# Encabezado
st.title("📊 TELCO AI")

st.subheader(
    "Sistema inteligente de predicción "
    "de abandono de clientes"
)

st.info(
    "Aplicación académica basada en Regresión Logística. "
    "Permite estimar la probabilidad de abandono "
    "de clientes de telecomunicaciones."
)

# Navegación
pagina = st.sidebar.radio(
    "Navegación",
    ["Predicción individual", "Acerca del proyecto"]
)

if pagina == "Predicción individual":

    st.header("🔍 Predicción de abandono")

    st.write(
        "Ingresa las características del cliente "
        "para estimar su probabilidad de abandono."
    )

    datos_cliente = {}

    with st.form("formulario_cliente"):

        col1, col2 = st.columns(2)

        for i, nombre in enumerate(metadata["columnas"]):

            with (col1 if i % 2 == 0 else col2):

                if nombre in metadata["categoricas"]:

                    opciones = metadata["opciones"][nombre]

                    referencia = metadata[
                        "valores_referencia"
                    ][nombre]

                    indice = (
                        opciones.index(referencia)
                        if referencia in opciones
                        else 0
                    )

                    datos_cliente[nombre] = st.selectbox(
                        nombre,
                        opciones,
                        index=indice
                    )

                elif nombre == "SeniorCitizen":

                    datos_cliente[nombre] = st.selectbox(
                        "Adulto mayor",
                        [0, 1],
                        format_func=lambda x:
                        "Sí" if x == 1 else "No"
                    )

                elif nombre == "tenure":

                    datos_cliente[nombre] = st.number_input(
                        "Antigüedad del cliente (meses)",
                        min_value=0,
                        max_value=120,
                        value=12
                    )

                else:

                    valor = float(
                        metadata["valores_referencia"][nombre]
                    )

                    datos_cliente[nombre] = st.number_input(
                        nombre,
                        min_value=0.0,
                        value=max(0.0, valor)
                    )

        predecir = st.form_submit_button(
            "🔍 Calcular riesgo de abandono",
            type="primary"
        )

    if predecir:

        try:
            # Crear registro del cliente
            cliente = pd.DataFrame(
                [datos_cliente],
                columns=metadata["columnas"]
            )

            # Transformar los datos
            datos_procesados = preprocessor.transform(
                cliente
            )

            # Calcular probabilidad
            probabilidad = float(
                modelo.predict_proba(
                    datos_procesados
                )[0, 1]
            )

            # Clasificación
            clasificacion = (
                "Posible abandono"
                if probabilidad >= 0.5
                else "Probable permanencia"
            )

            st.subheader("📊 Resultado de la predicción")

            col_a, col_b = st.columns(2)

            with col_a:
                st.metric(
                    "Probabilidad de abandono",
                    f"{probabilidad * 100:.2f}%"
                )

            with col_b:
                st.metric(
                    "Clasificación",
                    clasificacion
                )

            st.progress(probabilidad)

            if probabilidad >= 0.5:

                st.warning(
                    "El cliente presenta una probabilidad "
                    "de abandono igual o superior al 50 %. "
                    "Se recomienda evaluar estrategias "
                    "de retención."
                )

            else:

                st.success(
                    "El modelo estima una mayor probabilidad "
                    "de permanencia del cliente."
                )

            st.caption(
                "Predicción realizada mediante Regresión "
                "Logística. Umbral de clasificación: 0,50. "
                "Los resultados son estimaciones estadísticas."
            )

        except Exception as e:
            st.error(
                f"Error al realizar la predicción: {e}"
            )

else:

    st.header("🎓 Acerca del proyecto")

    st.write(
        "Proyecto Integrador ACA N.º 1: "
        "Aprendizaje Automático y Redes Neuronales."
    )

    st.write(
        "El proyecto compara tres algoritmos: "
        "Regresión Logística, Random Forest y MLP."
    )

    st.write(
        "La aplicación utiliza Regresión Logística "
        "por presentar el mejor desempeño inicial."
    )

    st.subheader("Resultados del modelo")

    st.metric("Accuracy", "80,38 %")
    st.metric("F1-score", "60,80 %")
    st.metric("ROC-AUC", "83,59 %")

    st.warning(
        "Aplicación desarrollada con fines académicos. "
        "Las predicciones no garantizan el comportamiento "
        "futuro de los clientes."
    )

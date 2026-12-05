from pathlib import Path

import mlflow
import pandas as pd
import streamlit as st


RUTA_MODELO = Path(__file__).resolve().parent / "modelo_incumplimiento_mlflow"


@st.cache_resource
def cargar_modelo():
    return mlflow.pyfunc.load_model(str(RUTA_MODELO))


st.title("Estimación de incumplimiento de tarjeta de crédito")
st.caption("Demo académica · Incumplimiento del próximo mes")

with st.form("formulario_credito"):
    st.subheader("Datos del cliente")
    datos = {
        "LIMIT_BAL": st.number_input("Límite de crédito", min_value=1, value=50_000),
        "AGE": st.number_input("Edad", min_value=18, value=35),
        "SEX": st.selectbox("Sexo (código del dataset)", [1, 2]),
        "EDUCATION": st.selectbox("Educación (código del dataset)", [1, 2, 3, 4], index=1),
        "MARRIAGE": st.selectbox("Estado civil (código del dataset)", [1, 2, 3]),
    }

    st.subheader("Historial de seis meses")
    estados_pago = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

    for mes, campo_estado in enumerate(estados_pago, start=1):
        estado, saldo, pago = st.columns(3)
        datos[campo_estado] = estado.number_input(
            f"Mes {mes} · Estado ({campo_estado})", value=0, step=1
        )
        datos[f"BILL_AMT{mes}"] = saldo.number_input(
            f"Mes {mes} · Saldo facturado", value=0, step=100
        )
        datos[f"PAY_AMT{mes}"] = pago.number_input(
            f"Mes {mes} · Importe pagado", min_value=0, value=0, step=100
        )

    enviado = st.form_submit_button("Predecir", key="predecir")

if enviado:
    modelo = cargar_modelo()
    esquema = modelo.metadata.get_input_schema()
    columnas = esquema.input_names()
    tipos = dict(zip(columnas, esquema.pandas_types()))

    entrada = pd.DataFrame([datos], columns=columnas).astype(tipos)
    resultado = modelo.predict(entrada).iloc[0]

    st.metric("Puntaje de incumplimiento", f"{resultado['puntaje_incumplimiento']:.6f}")
    st.metric("Clase predicha", int(resultado["prediccion_incumplimiento"]))
    st.caption("Clase 1 = alerta de posible incumplimiento · Clase 0 = sin alerta")

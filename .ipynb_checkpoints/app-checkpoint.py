import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# ---------- CONFIG ----------
st.set_page_config(page_title="Predicción de abandono Netflix", layout="wide")

st.title("Predicción de abandono de Netflix")
st.write("Predice qué clientes están en riesgo de abandonar.")

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_model():
    with open("modelN.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# ---------- FILE UPLOAD ----------
uploaded_file = st.file_uploader("Sube los datos (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("Vista previa")
    st.dataframe(df.head())

    try:
        # ---------- PREDICT ----------
        probs = model.predict_proba(df)[:, 1]
        df["probabilidad_churn"] = probs

        # ---------- CLASIFICACIÓN ----------
        df["riesgo"] = df["probabilidad_churn"].apply(
            lambda x: "Alto" if x > 0.7 else "Medio" if x > 0.4 else "Bajo"
        )

        st.subheader("Resultados")
        st.dataframe(df)

        # ---------- MÉTRICAS ----------
        col1, col2, col3 = st.columns(3)

        col1.metric("Clientes totales", len(df))
        col2.metric("Alto riesgo", (df["riesgo"] == "Alto").sum())
        col3.metric("Promedio churn", round(df["probabilidad_churn"].mean(), 2))

        # ---------- TOP RIESGO ----------
        st.subheader("🚨 Top clientes en riesgo")
        top = df.sort_values("probabilidad_churn", ascending=False).head(10)
        st.dataframe(top)

        # ---------- GRÁFICA ----------
        st.subheader("Análisis de riesgo")

        col1, col2 = st.columns(2)
        
        # ---------- GRÁFICA 1 ----------
        with col1:
            risk_counts = df["riesgo"].value_counts()
            
            fig1, ax1 = plt.subplots(figsize=(4,3))
            ax1.bar(risk_counts.index, risk_counts.values)
            ax1.set_title("Clientes por nivel de riesgo")
            ax1.set_ylabel("Cantidad")
            
            st.pyplot(fig1)
        
        # ---------- GRÁFICA 2 ----------
        with col2:
            group = df.groupby("subscription_type")["probabilidad_churn"].mean()
        
            fig2, ax2 = plt.subplots(figsize=(4,3))
            ax2.bar(group.index, group.values)
            ax2.set_title("Riesgo promedio por tipo de suscripción")
            ax2.set_ylabel("Probabilidad de churn")
            
            st.pyplot(fig2)

        col1, col2, col3 = st.columns([1,2,1])  # 👈 columna central más grande
        
        with col2:
            fig, ax = plt.subplots(figsize=(4,4))  # tamaño controlado
        
            ax.pie(
                risk_counts.values,
                labels=risk_counts.index,
                autopct="%1.1f%%",
                startangle=90,
                wedgeprops={"width": 0.35, "edgecolor": "white"}
            )
        
            ax.set_title("Distribución de riesgo")
        
            st.pyplot(fig, use_container_width=False)  
              
        # ---------- DESCARGA ----------
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Descargar resultados",
            csv,
            "predicciones.csv",
            "text/csv"
        )

    except Exception as e:
        st.error(f"Error en predicción: {e}")

# ---------- INPUT MANUAL ----------
st.subheader("Probar cliente manual")

with st.form("manual_input"):
    col1, col2, col3 = st.columns(3)

    age = col1.number_input("Edad", 18, 100, 30)
    watch_hours = col1.number_input("Horas vistas", 0.0, 100.0, 10.0)
    last_login_days = col1.number_input("Días desde último login", 0, 365, 5)

    monthly_fee = col2.number_input("Pago mensual", 0.0, 50.0, 10.0)
    profiles = col2.number_input("Perfiles", 1, 10, 1)
    avg_watch = col2.number_input("Tiempo promedio diario", 0.0, 10.0, 1.0)

    gender = col3.selectbox("Género", ["Male", "Female", "Other"])
    subscription = col3.selectbox("Suscripción", ["Basic", "Standard", "Premium"])
    device = col3.selectbox("Dispositivo", ["Mobile", "TV", "Laptop", "Tablet"])

    region = st.selectbox("Región", ["Asia", "Europe", "Africa", "Oceania", "America"])
    payment = st.selectbox("Método de pago", ["Credit Card", "Debit Card", "Crypto", "Gift Card"])
    genre = st.selectbox("Género favorito", ["Action", "Drama", "Comedy", "Horror", "Sci-Fi"])

    submit = st.form_submit_button("Predecir")

if submit:
    input_df = pd.DataFrame([{
        "age": age,
        "watch_hours": watch_hours,
        "last_login_days": last_login_days,
        "monthly_fee": monthly_fee,
        "number_of_profiles": profiles,
        "avg_watch_time_per_day": avg_watch,
        "gender": gender,
        "subscription_type": subscription,
        "device": device,
        "region": region,
        "payment_method": payment,
        "favorite_genre": genre
    }])

    try:
        pred = model.predict_proba(input_df)[0][1]
        st.success(f"Probabilidad de abandono: {pred:.2f}")
    except Exception as e:
        st.error(f"Error: {e}")
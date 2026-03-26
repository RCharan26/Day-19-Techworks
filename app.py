import streamlit as st
import numpy as np
import pickle
import pandas as pd

# =========================
# LOAD MODELS
# =========================
model_diabetes = pickle.load(open("model.pkl", "rb"))
scaler_diabetes = pickle.load(open("scaler.pkl", "rb"))

model_medical = pickle.load(open("model_medical.pkl", "rb"))
scaler_medical = pickle.load(open("scaler_medical.pkl", "rb"))

# Load dataset (for column names)
df_medical = pd.read_csv("medical_Diagnosis_dataset.csv")

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="AI Medical App", layout="centered")

st.title("🧠 AI Healthcare Prediction System")

# =========================
# SIDEBAR
# =========================
choice = st.sidebar.radio(
    "Select Prediction Model",
    ["Diabetes Prediction", "Medical Diagnosis"]
)

# =========================
# 🩺 DIABETES SECTION
# =========================
if choice == "Diabetes Prediction":

    st.header("Diabetes Prediction")

    preg = st.number_input("Pregnancies", 0, 20)
    glucose = st.number_input("Glucose", 0, 200)
    bp = st.number_input("Blood Pressure", 0, 150)
    skin = st.number_input("Skin Thickness", 0, 100)
    insulin = st.number_input("Insulin", 0, 900)
    bmi = st.number_input("BMI", 0.0, 70.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0)
    age = st.number_input("Age", 1, 120)

    if st.button("Predict Diabetes"):
        data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
        data = scaler_diabetes.transform(data)
        result = model_diabetes.predict(data)
        prob = model_diabetes.predict_proba(data)

        if result[0] == 1:
            st.error(f"⚠️ Diabetic (Confidence: {prob[0][1]*100:.2f}%)")
        else:
            st.success(f"✅ Not Diabetic (Confidence: {prob[0][0]*100:.2f}%)")


# =========================
# 🧪 MEDICAL SECTION
# =========================
elif choice == "Medical Diagnosis":

    st.header("General Medical Diagnosis")

    st.info("Fill all feature values based on dataset")

    # Get feature names (exclude target column)
    feature_names = df_medical.columns[:-1]

    inputs = []

    for col in feature_names:
        val = st.number_input(f"{col}", value=0.0)
        inputs.append(val)

    if st.button("Predict Disease"):
        data = np.array([inputs])
        data = scaler_medical.transform(data)
        result = model_medical.predict(data)

        try:
            prob = model_medical.predict_proba(data)
            st.success(f"Prediction: {result[0]} (Confidence: {np.max(prob)*100:.2f}%)")
        except:
            st.success(f"Prediction: {result[0]}")
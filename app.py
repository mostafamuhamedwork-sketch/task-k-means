import streamlit as st
import joblib
import numpy as np

model = joblib.load("model.pkl")

st.set_page_config(page_title="Customer Segmentation", layout="centered")
st.title("Customer Segmentation")
st.write("أدخل قيم الإنفاق على الحليب والبقالة لتحديد فئة العميل:")

milk = st.number_input("Milk", min_value=0, value=5000, step=100)
grocery = st.number_input("Grocery", min_value=0, value=7000, step=100)

if st.button("Predict"):
    features = np.array([[milk, grocery]])
    cluster = model.predict(features)[0]
    st.success(f"العميل ينتمي إلى: Cluster {cluster + 1}")
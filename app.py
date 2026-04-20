import streamlit as st
import pickle
import numpy as np

st.title("City Water Usage Prediction")

try:
    model = pickle.load(open("water_model.pkl", "rb"))
    le = pickle.load(open("label_encoder.pkl", "rb"))

    city = st.selectbox("City", le.classes_)
    population = st.number_input("Population", value=5000000)
    households = st.number_input("Households", value=1000000)
    industry = st.number_input("Industry Units", value=5000)
    temp = st.slider("Temperature", 20, 45)
    month = st.slider("Month", 1, 12)
    rain = st.number_input("Rainfall", value=50)

    city_encoded = le.transform([city])[0]

    if st.button("Predict"):
        input_data = np.array([[city_encoded, population, households, industry, temp, month, rain]])
        prediction = model.predict(input_data)
        st.success(f"Water Usage: {int(prediction[0])} Liters")

except Exception as e:
    st.error(f"Error: {e}")
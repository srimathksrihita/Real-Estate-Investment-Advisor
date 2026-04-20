import streamlit as st
import numpy as np
import pickle

# Load models
clf = pickle.load(open("clf.pkl", "rb"))
reg = pickle.load(open("reg.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("🏠 Real Estate Investment Advisor")

st.write("Enter Property Details:")

# Inputs
bhk = st.slider("BHK", 1, 5, 2)
size = st.number_input("Size (SqFt)", 500, 5000, 1500)
price = st.number_input("Price (Lakhs)", 10, 500, 100)
schools = st.slider("Nearby Schools", 1, 10, 5)
hospitals = st.slider("Nearby Hospitals", 1, 10, 5)

# Prepare input
input_data = np.array([[bhk, size, price, schools, hospitals]])
input_scaled = scaler.transform(input_data)

if st.button("Predict"):

    pred_class = clf.predict(input_scaled)[0]
    pred_price = reg.predict(input_scaled)[0]

    st.subheader("📊 Results")

    if pred_class == 1:
        st.success("✅ Good Investment")
    else:
        st.error("❌ Not a Good Investment")

    st.write(f"📈 Estimated Price after 5 Years: {round(pred_price,2)} Lakhs")
import streamlit as st
import pickle
import numpy as np

# -------------------------------
# Load Model and Scaler
# -------------------------------
with open("model.pickle", "rb") as file:
    model = pickle.load(file)

with open("scaler.pickle", "rb") as file:
    scaler = pickle.load(file)

# -------------------------------
# Streamlit Page
# -------------------------------
st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓")

st.title("🎓 Student Performance Prediction")
st.write("Enter the student details below.")

# -------------------------------
# User Inputs
# -------------------------------
hours_studied = st.number_input(
    "Hours Studied",
    min_value=0.0,
    max_value=24.0,
    value=5.0
)

previous_scores = st.number_input(
    "Previous Scores",
    min_value=0,
    max_value=100,
    value=75
)

extracurricular = st.selectbox(
    "Extracurricular Activities",
    ["Yes", "No"]
)

sleep_hours = st.number_input(
    "Sleep Hours",
    min_value=1,
    max_value=12,
    value=7
)

sample_papers = st.number_input(
    "Sample Question Papers Practiced",
    min_value=0,
    max_value=20,
    value=5
)

# One-Hot Encoding
if extracurricular == "Yes":
    extra_no = 0
    extra_yes = 1
else:
    extra_no = 1
    extra_yes = 0

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Performance"):

    input_data = np.array([[
        hours_studied,
        previous_scores,
        sleep_hours,
        sample_papers,
        extra_no,
        extra_yes
    ]])

    # Scale input
    input_data = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_data)

    st.success(f"Predicted Performance Index: {prediction[0]:.2f}")

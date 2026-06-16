import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder

# ─── Load Model ───────────────────────────────────────────
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv('commute_data.csv')

# ─── Fit LabelEncoder on full data ────────────────────────
le = LabelEncoder()
le.fit(df['transport_mode'])

# ─── Page Config ──────────────────────────────────────────
st.set_page_config(page_title="GreenCommute AI", page_icon="🌿")
st.title("🌿 GreenCommute AI")
st.caption("Predict your carbon footprint & make greener choices")

# ─── Sidebar Inputs ───────────────────────────────────────
st.sidebar.header("Your Commute Details")

city = st.sidebar.selectbox("🏙️ City", [
    'Mumbai', 'Delhi', 'Bangalore', 'Chennai',
    'Hyderabad', 'Pune', 'Kolkata', 'Ahmedabad'
])

age_group = st.sidebar.selectbox("👤 Age Group", [
    '18-25', '26-35', '36-45', '46-60'
])

gender = st.sidebar.selectbox("🚻 Gender", [
    'Male', 'Female', 'Other'
])

time_slot = st.sidebar.selectbox("🕐 Time Slot", [
    'Morning (7-9 AM)', 'Afternoon (12-2 PM)',
    'Evening (5-8 PM)', 'Night (8-11 PM)'
])

transport_mode = st.sidebar.selectbox("🚌 Transport Mode", sorted(df['transport_mode'].unique()))
distance_km = st.sidebar.slider("📏 Distance (km)", 1.0, 35.0, 10.0)
passengers = st.sidebar.slider("👥 Passengers", 1, 4, 1)
duration_min = st.sidebar.slider("⏱️ Duration (minutes)", 5, 120, 30)

# ─── Smart Logic ──────────────────────────────────────────
metro_cities = ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Hyderabad', 'Kolkata']
eauto_cities = ['Delhi', 'Hyderabad', 'Pune', 'Ahmedabad']
metro_available = city in metro_cities
eauto_available = city in eauto_cities
walkable_age = age_group in ['18-25', '26-35']
night_safety_concern = (gender == 'Female' and time_slot == 'Night (8-11 PM)')

# ─── Predict ──────────────────────────────────────────────
if st.sidebar.button("🔍 Predict Carbon Footprint"):

    # Encode only transport_mode
    encoded_mode = le.transform([transport_mode])[0]

    # Build input with EXACT 4 features model was trained on
    input_df = pd.DataFrame([{
        'transport_mode': encoded_mode,
        'distance_km': distance_km,
        'duration_min': duration_min,
        'passengers': passengers
    }])

    prediction = model.predict(input_df)[0]

    # ─── Results ──────────────────────────────────────────
    st.subheader("📊 Your Results")
    col1, col2 = st.columns(2)
    col1.metric("💨 Your CO₂ Emission", f"{prediction:.0f} g")
    col2.metric("📏 Distance", f"{distance_km} km")

    # ─── Safety Warning ───────────────────────────────────
    if night_safety_concern:
        st.error("⚠️ Night travel alert! Prefer Metro, Bus or Shared Cab over walking/cycling.")

    # ─── Green Alternatives ───────────────────────────────
    st.subheader("🌱 Greener Alternatives For You")

    green_modes = {
        'Metro':   {'co2': 25, 'available': metro_available},
        'Bus':     {'co2': 50, 'available': True},
        'E-Auto':  {'co2': 30, 'available': eauto_available},
        'E-Bike':  {'co2': 20, 'available': True},
        'Cycling': {'co2': 0,  'available': walkable_age and distance_km <= 10},
        'Walking': {'co2': 0,  'available': walkable_age and distance_km <= 3},
    }

    shown = False
    for mode, info in green_modes.items():
        green_emission = info['co2'] * distance_km
        saving = prediction - green_emission

        if not info['available']:
            st.warning(f"❌ {mode} → Not Recommended")
            continue

        if night_safety_concern and mode in ['Cycling', 'Walking']:
            st.warning(f"⚠️ {mode} → Not recommended at night")
            continue

        if saving > 0:
            st.success(f"✅ {mode} → {green_emission:.0f}g CO₂  |  Save **{saving:.0f}g**")
            shown = True

    if not shown:
        st.info("🌟 You're already on a green mode!")

    # ─── Green Score ──────────────────────────────────────
    st.subheader("🏆 Your Green Score")
    if prediction == 0:
        score = 100
    elif prediction < 200:
        score = 80
    elif prediction < 600:
        score = 50
    elif prediction < 1200:
        score = 30
    else:
        score = 10

    st.progress(score)
    st.write(f"**Score: {score}/100**")

    if score >= 80:
        st.balloons()
        st.success("🌟 Amazing! You're a Green Commuter!")
    elif score >= 50:
        st.info("👍 Good effort!")
    else:
        st.warning("⚠️ High emissions! Consider greener options.")
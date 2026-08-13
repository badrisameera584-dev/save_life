import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os
from datetime import datetime
from database import (
    create_database,
    insert_patient,
    insert_appointment,
    get_appointments,
    get_patient,
    create_emergency_vehicle_table,
    insert_emergency_vehicle,
    get_emergency_vehicles,
    create_default_doctor,
    get_doctor_by_id
)

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="SaveLife - Medical Management",
    page_icon="🏥",
    layout="wide"
)

# ============================================================
# BASE DIRECTORY
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# MODEL PATHS
# ============================================================

MODEL_PATH = os.path.join(BASE_DIR, "medical_risk_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "risk_label_encoder.pkl")

# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    try:
        model = joblib.load(MODEL_PATH)
        label_encoder = joblib.load(ENCODER_PATH)
        return model, label_encoder
    except Exception as e:
        st.warning(f"Model not loaded yet: {e}")
        return None, None

# ============================================================
# INITIALIZE DATABASE
# ============================================================

create_database()
create_emergency_vehicle_table()
create_default_doctor()

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🏥 SaveLife")
page = st.sidebar.radio(
    "Navigate to:",
    ["Home", "Patient Registration", "Doctor Dashboard", "Emergency Vehicles", "Analytics", "Risk Prediction"]
)

# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":
    st.title("🏥 Welcome to SaveLife Medical Management System")
    st.markdown("""
    A comprehensive healthcare management solution for:
    - 👨‍⚕️ Patient Management
    - 📅 Appointment Scheduling
    - 🚨 Emergency Vehicle Tracking
    - 🤖 AI-Powered Risk Prediction
    - 📊 Health Analytics
    """)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("System Status", "Online", "✅")
    with col2:
        st.metric("Database", "Active", "✅")
    with col3:
        st.metric("AI Model", "Ready", "✅")

# ============================================================
# PATIENT REGISTRATION
# ============================================================

elif page == "Patient Registration":
    st.title("📝 Patient Registration")
    
    with st.form("patient_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            patient_name = st.text_input("Patient Name")
            phone = st.text_input("Phone Number")
            age = st.number_input("Age", min_value=0, max_value=120)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        
        with col2:
            marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Widowed"])
            children = st.number_input("Number of Children", min_value=0, max_value=20)
            guardian_name = st.text_input("Guardian Name")
            duration = st.text_input("Duration of Problem")
        
        problem = st.text_area("Problem Description")
        previous_reports = st.text_area("Previous Medical Reports")
        previous_medicines = st.text_area("Previous Medicines")
        
        if st.form_submit_button("Register Patient"):
            try:
                insert_patient(
                    patient_name, phone, age, gender, marital_status,
                    children, guardian_name, problem, duration,
                    previous_reports, previous_medicines, "Low"
                )
                st.success("✅ Patient registered successfully!")
            except Exception as e:
                st.error(f"❌ Error: {e}")

# ============================================================
# DOCTOR DASHBOARD
# ============================================================

elif page == "Doctor Dashboard":
    st.title("👨‍⚕️ Doctor Dashboard")
    
    tab1, tab2 = st.tabs(["Appointments", "Patient Records"])
    
    with tab1:
        st.subheader("📅 Scheduled Appointments")
        appointments = get_appointments()
        if appointments:
            df = pd.DataFrame(appointments, columns=[
                "ID", "Patient Name", "Phone", "Problem", "Doctor", "Date", "Time", "Status"
            ])
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No appointments scheduled")
    
    with tab2:
        st.subheader("👤 Patient Records")
        patient_phone = st.text_input("Search by phone number")
        if patient_phone:
            patient_data = get_patient(patient_phone)
            if patient_data:
                st.write("**Patient Information:**")
                st.json({
                    "Name": patient_data[1],
                    "Phone": patient_data[2],
                    "Age": patient_data[3],
                    "Gender": patient_data[4],
                    "Problem": patient_data[8],
                    "Risk Level": patient_data[12]
                })
            else:
                st.warning("Patient not found")

# ============================================================
# EMERGENCY VEHICLES
# ============================================================

elif page == "Emergency Vehicles":
    st.title("🚨 Emergency Vehicle Management")
    
    tab1, tab2 = st.tabs(["Add Vehicle", "View Vehicles"])
    
    with tab1:
        st.subheader("Add Emergency Vehicle")
        with st.form("vehicle_form"):
            vehicle_name = st.text_input("Vehicle Name")
            driver_name = st.text_input("Driver Name")
            phone = st.text_input("Phone Number")
            location = st.text_input("Current Location")
            status = st.selectbox("Status", ["Available", "On Duty", "Maintenance"])
            
            if st.form_submit_button("Add Vehicle"):
                try:
                    insert_emergency_vehicle(vehicle_name, driver_name, phone, location, status)
                    st.success("✅ Vehicle added successfully!")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
    
    with tab2:
        st.subheader("Emergency Vehicles List")
        vehicles = get_emergency_vehicles()
        if vehicles:
            df = pd.DataFrame(vehicles, columns=[
                "ID", "Vehicle Name", "Driver", "Phone", "Location", "Status"
            ])
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No vehicles registered")

# ============================================================
# RISK PREDICTION
# ============================================================

elif page == "Risk Prediction":
    st.title("🤖 AI-Powered Risk Prediction")
    
    model, label_encoder = load_model()
    
    if model is not None:
        st.subheader("Enter Patient Health Parameters")
        
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=0, max_value=120, value=30)
            temperature = st.number_input("Temperature (°C)", min_value=36.0, max_value=42.0, value=37.0)
            severity = st.slider("Severity Level (1-10)", 1, 10, 5)
        
        with col2:
            duration_days = st.number_input("Duration (days)", min_value=0, max_value=365, value=7)
            previous_medicine = st.selectbox("Previous Medicine", [0, 1], format_func=lambda x: "Yes" if x else "No")
        
        if st.button("Predict Risk Level"):
            try:
                import numpy as np
                input_data = np.array([[age, temperature, severity, duration_days, previous_medicine]])
                prediction = model.predict(input_data)
                risk_label = label_encoder.inverse_transform(prediction)[0]
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Risk Level", risk_label)
                
                if risk_label == "High":
                    st.error("⚠️ High Risk - Immediate medical attention recommended")
                elif risk_label == "Medium":
                    st.warning("⚠️ Medium Risk - Schedule appointment soon")
                else:
                    st.success("✅ Low Risk - Regular monitoring recommended")
                
            except Exception as e:
                st.error(f"❌ Prediction error: {e}")
    else:
        st.warning("AI Model not available. Please ensure model files are present.")

# ============================================================
# ANALYTICS
# ============================================================

elif page == "Analytics":
    st.title("📊 Health Analytics")
    
    try:
        data = pd.read_csv(os.path.join(BASE_DIR, "data", "medical_dataset.csv"))
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Age Distribution")
            fig, ax = plt.subplots()
            ax.hist(data['age'], bins=20, color='skyblue', edgecolor='black')
            ax.set_xlabel('Age')
            ax.set_ylabel('Frequency')
            st.pyplot(fig)
        
        with col2:
            st.subheader("Risk Level Distribution")
            fig, ax = plt.subplots()
            risk_counts = data['risk'].value_counts()
            ax.pie(risk_counts, labels=risk_counts.index, autopct='%1.1f%%')
            st.pyplot(fig)
        
        st.subheader("Dataset Overview")
        st.dataframe(data.head(10), use_container_width=True)
        
    except Exception as e:
        st.error(f"Could not load analytics: {e}")

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown("© 2024 SaveLife Medical Management System | Powered by Streamlit")

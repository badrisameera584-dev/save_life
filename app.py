from flask import Flask, render_template, request, jsonify
import os
import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from werkzeug.utils import secure_filename
from werkzeug.security import check_password_hash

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
# FLASK APP
# ============================================================

app = Flask(__name__)


# ============================================================
# BASE DIRECTORY
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# FOLDERS
# ============================================================

GRAPH_FOLDER = os.path.join(
    BASE_DIR,
    "static",
    "graphs"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "uploads"
)

os.makedirs(GRAPH_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ============================================================
# DATASET AND MODEL
# ============================================================

DATASET_PATH = os.path.join(
    BASE_DIR,
    "data",
    "medical_dataset.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "medical_risk_model.pkl"
)

ENCODER_PATH = os.path.join(
    BASE_DIR,
    "risk_label_encoder.pkl"
)


# ============================================================
# LOAD AI MODEL
# ============================================================

try:

    model = joblib.load(MODEL_PATH)

    label_encoder = joblib.load(
        ENCODER_PATH
    )

    print("======================================")
    print("✅ AI MODEL LOADED SUCCESSFULLY")
    print("======================================")

except Exception as e:

    print("======================================")
    print("❌ AI MODEL LOADING ERROR")
    print(e)
    print("======================================")

    model = None
    label_encoder = None


# ============================================================
# DATABASE
# ============================================================

create_database()

create_emergency_vehicle_table()

create_default_doctor()


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# PATIENT PAGE - GET
# ============================================================

@app.route(
    "/patient",
    methods=["GET"]
)
def patient():

    return render_template(
        "patient.html"
    )


# ============================================================
# AI RISK CALCULATION
# ============================================================

def calculate_ai_risk(
    age,
    temperature,
    severity,
    duration_days,
    previous_medicine
):

    # --------------------------------------------------------
    # MODEL NOT AVAILABLE
    # --------------------------------------------------------

    if model is None or label_encoder is None:

        return (
            "Unknown",
            "unknown",
            "⚪",
            "AI model is not available.",
            {},
            0
        )


    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    features = [[
        age,
        temperature,
        severity,
        duration_days,
        previous_medicine
    ]]


    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    try:

        prediction = model.predict(
            features
        )

    except Exception as e:

        print(
            "❌ Prediction error:",
            e
        )

        return (
            "Unknown",
            "unknown",
            "⚪",
            "Unable to analyze the entered information.",
            {},
            0
        )


    # --------------------------------------------------------
    # ORIGINAL RISK LABEL
    # --------------------------------------------------------

    try:

        original_risk = label_encoder.inverse_transform(
            prediction
        )[0]

        original_risk = str(
            original_risk
        )

    except Exception as e:

        print(
            "❌ Label encoder error:",
            e
        )

        original_risk = str(
            prediction[0]
        )


    # --------------------------------------------------------
    # PROBABILITIES
    # --------------------------------------------------------

    risk_probabilities = {}

    try:

        probabilities = model.predict_proba(
            features
        )[0]

        model_classes = model.classes_


        for class_number, probability in zip(
            model_classes,
            probabilities
        ):

            try:

                class_name = label_encoder.inverse_transform(
                    [class_number]
                )[0]

            except Exception:

                class_name = class_number


            risk_probabilities[
                str(class_name)
            ] = round(
                float(probability) * 100,
                2
            )


    except Exception as e:

        print(
            "⚠️ Probability error:",
            e
        )


    # ========================================================
    # NORMALIZE RISK NAME
    #
    # Low      -> Safe
    # Medium   -> Medium
    # Danger   -> Danger
    # High     -> Danger
    # ========================================================

    risk_lower = original_risk.lower().strip()


    # --------------------------------------------------------
    # SAFE
    # --------------------------------------------------------

    if risk_lower in [
        "low",
        "safe"
    ]:

        risk = "SAFE"

        risk_colour = "green"

        risk_symbol = "🟢"

        risk_message = (
            "The AI model has classified this case "
            "as low risk. Continue monitoring your "
            "health and seek professional advice if "
            "your condition becomes worse."
        )


    # --------------------------------------------------------
    # MEDIUM
    # --------------------------------------------------------

    elif risk_lower in [
        "medium",
        "moderate"
    ]:

        risk = "MEDIUM"

        risk_colour = "orange"

        risk_symbol = "🟡"

        risk_message = (
            "The AI model has classified this case "
            "as medium risk. Consider consulting "
            "a qualified healthcare professional "
            "for further evaluation."
        )


    # --------------------------------------------------------
    # DANGER
    # --------------------------------------------------------

    elif risk_lower in [
        "danger",
        "high"
    ]:

        risk = "DANGER"

        risk_colour = "red"

        risk_symbol = "🔴"

        risk_message = (
            "The AI model has classified this case "
            "as high risk. Please seek help from "
            "a qualified healthcare professional "
            "promptly."
        )


    # --------------------------------------------------------
    # UNKNOWN
    # --------------------------------------------------------

    else:

        risk = "UNKNOWN"

        risk_colour = "unknown"

        risk_symbol = "⚪"

        risk_message = (
            "The AI model could not determine "
            "a clear risk category."
        )


    # ========================================================
    # CONFIDENCE
    # ========================================================

    confidence = 0


    if risk_probabilities:

        confidence = round(
            max(
                risk_probabilities.values()
            ),
            2
        )


    # ========================================================
    # RETURN
    # ========================================================

    return (
        risk,
        risk_colour,
        risk_symbol,
        risk_message,
        risk_probabilities,
        confidence
    )


# ============================================================
# AI HELP
# ============================================================

@app.route(
    "/ai-help",
    methods=["POST"]
)
def ai_help():

    data = request.get_json(
        silent=True
    ) or {}


    field = str(
        data.get(
            "field",
            ""
        )
    ).lower()


    value = str(
        data.get(
            "value",
            ""
        )
    ).strip()


    message = (
        "Please enter the information carefully. "
        "If you are unsure, ask a qualified healthcare "
        "professional."
    )


    if field == "age":

        message = (
            "🤖 Enter the patient's age in completed years. "
            "Example: 20."
        )


    elif field == "temperature":

        message = (
            "🌡️ Enter the measured body temperature in °C. "
            "Example: 37.0."
        )


    elif field == "severity":

        if value == "1":

            message = (
                "🟢 Mild: Symptoms are present but "
                "do not significantly affect normal activities."
            )

        elif value == "2":

            message = (
                "🟡 Moderate: Symptoms are noticeable "
                "and may affect normal activities."
            )

        elif value == "3":

            message = (
                "🔴 Severe: Symptoms are strong or "
                "significantly affecting normal activities."
            )


    elif field == "duration":

        message = (
            "📅 Enter how many complete days "
            "the patient has had the problem."
        )


    elif field == "problem":

        message = (
            "📝 Describe the symptoms clearly, "
            "such as fever, cough, headache or stomach pain."
        )


    elif field == "previous_medicines":

        message = (
            "💊 Enter medicines previously taken. "
            "If none were taken, enter 'No'."
        )


    elif field == "previous_reports":

        message = (
            "📋 Mention previous medical reports if available. "
            "If there are none, enter 'No'."
        )


    return jsonify({
        "success": True,
        "message": message
    })


# ============================================================
# EMERGENCY CHECK
# ============================================================

@app.route(
    "/emergency-check",
    methods=["POST"]
)
def emergency_check():

    data = request.get_json(
        silent=True
    ) or {}


    severity = str(
        data.get(
            "severity",
            ""
        )
    )


    problem = str(
        data.get(
            "problem",
            ""
        )
    ).lower()


    temperature = data.get(
        "temperature",
        ""
    )


    emergency_keywords = [

        "unconscious",

        "not breathing",

        "difficulty breathing",

        "breathing difficulty",

        "severe chest pain",

        "chest pain",

        "stroke",

        "seizure",

        "heavy bleeding",

        "severe bleeding",

        "fainting",

        "poisoning"

    ]


    emergency_detected = False


    if severity == "3":

        emergency_detected = True


    for keyword in emergency_keywords:

        if keyword in problem:

            emergency_detected = True

            break


    try:

        temperature_value = float(
            temperature
        )

        if temperature_value >= 40:

            emergency_detected = True


    except (
        ValueError,
        TypeError
    ):

        pass


    if emergency_detected:

        return jsonify({

            "emergency": True,

            "title": "🚨 Emergency Warning",

            "message": (
                "Some information entered may indicate "
                "a potentially serious situation. "
                "Please seek urgent medical attention."
            )

        })


    return jsonify({

        "emergency": False,

        "title": "✅ No Emergency Flag Detected",

        "message": (
            "No emergency warning was detected from "
            "the information entered."
        )

    })


# ============================================================
# PATIENT SUBMISSION
# ============================================================

@app.route(
    "/patient",
    methods=["POST"]
)
def patient_submit():

    patient_name = request.form.get(
        "patient_name",
        ""
    ).strip()


    phone = request.form.get(
        "phone",
        ""
    ).strip()


    gender = request.form.get(
        "gender",
        ""
    )


    marital_status = request.form.get(
        "marital_status",
        ""
    )


    children = request.form.get(
        "children",
        ""
    )


    guardian_name = request.form.get(
        "guardian_name",
        ""
    )


    problem = request.form.get(
        "problem",
        ""
    ).strip()


    previous_reports = request.form.get(
        "previous_reports",
        ""
    ).strip()


    previous_medicines = request.form.get(
        "previous_medicines",
        ""
    ).strip()


    # ========================================================
    # AGE
    # ========================================================

    try:

        age = int(
            request.form.get(
                "age",
                0
            )
        )

    except (
        ValueError,
        TypeError
    ):

        age = 0


    # ========================================================
    # TEMPERATURE
    # ========================================================

    try:

        temperature = float(
            request.form.get(
                "temperature",
                37.0
            )
        )

    except (
        ValueError,
        TypeError
    ):

        temperature = 37.0


    # ========================================================
    # SEVERITY
    # ========================================================

    try:

        severity = int(
            request.form.get(
                "severity",
                1
            )
        )

    except (
        ValueError,
        TypeError
    ):

        severity = 1


    severity = max(
        1,
        min(
            severity,
            3
        )
    )


    # ========================================================
    # DURATION
    # ========================================================

    try:

        duration_days = int(
            request.form.get(
                "duration_days",
                1
            )
        )

    except (
        ValueError,
        TypeError
    ):

        duration_days = 1


    duration_days = max(
        0,
        duration_days
    )


    # ========================================================
    # PREVIOUS MEDICINE
    # ========================================================

    previous_medicine = (
        1
        if previous_medicines
        else 0
    )


    # ========================================================
    # REPORT UPLOAD
    # ========================================================

    uploaded_file = request.files.get(
        "medical_report_file"
    )


    if (
        uploaded_file
        and uploaded_file.filename
    ):

        filename = secure_filename(
            uploaded_file.filename
        )


        if filename:

            file_path = os.path.join(
                UPLOAD_FOLDER,
                filename
            )


            uploaded_file.save(
                file_path
            )


    # ========================================================
    # AI ANALYSIS
    # ========================================================

    (
        risk,
        risk_colour,
        risk_symbol,
        risk_message,
        risk_probabilities,
        confidence
    ) = calculate_ai_risk(

        age,

        temperature,

        severity,

        duration_days,

        previous_medicine

    )


    # ========================================================
    # SAVE PATIENT
    # ========================================================

    insert_patient(

        patient_name,

        phone,

        age,

        gender,

        marital_status,

        children,

        guardian_name,

        problem,

        str(duration_days),

        previous_reports,

        previous_medicines,

        risk

    )


    print(
        "✅ Patient saved"
    )

    print(
        "🤖 Risk:",
        risk
    )


    # ========================================================
    # RESULT PAGE
    # ========================================================

    return render_template(

        "message.html",

        patient_name=patient_name,

        risk=risk,

        risk_colour=risk_colour,

        risk_symbol=risk_symbol,

        risk_message=risk_message,

        confidence=confidence,

        risk_probabilities=risk_probabilities,

        title=f"AI Risk Analysis: {risk}",

        message=(
            f"{risk_symbol} {risk}"
        )

    )


# ============================================================
# DATASET ANALYTICS
# ============================================================

def load_dataset():

    if not os.path.exists(
        DATASET_PATH
    ):

        return (
            None,
            "medical_dataset.csv was not found "
            "inside the data folder."
        )


    try:

        df = pd.read_csv(
            DATASET_PATH
        )

        return (
            df,
            None
        )


    except Exception as e:

        return (
            None,
            f"Dataset loading error: {e}"
        )


# ============================================================
# CREATE GRAPHS
# ============================================================

def create_graphs(df):

    graph_files = []


    # ========================================================
    # AGE
    # ========================================================

    if "age" in df.columns:

        plt.figure(
            figsize=(9, 5)
        )


        plt.hist(

            pd.to_numeric(
                df["age"],
                errors="coerce"
            ).dropna(),

            bins=15

        )


        plt.title(
            "Age Distribution"
        )

        plt.xlabel(
            "Age"
        )

        plt.ylabel(
            "Number of Patients"
        )


        plt.tight_layout()


        plt.savefig(
            os.path.join(
                GRAPH_FOLDER,
                "age.png"
            )
        )


        plt.close()


        graph_files.append(
            "age.png"
        )


    # ========================================================
    # TEMPERATURE
    # ========================================================

    if "temperature" in df.columns:

        plt.figure(
            figsize=(9, 5)
        )


        plt.hist(

            pd.to_numeric(
                df["temperature"],
                errors="coerce"
            ).dropna(),

            bins=15

        )


        plt.title(
            "Temperature Distribution"
        )

        plt.xlabel(
            "Temperature (°C)"
        )

        plt.ylabel(
            "Number of Patients"
        )


        plt.tight_layout()


        plt.savefig(
            os.path.join(
                GRAPH_FOLDER,
                "temperature.png"
            )
        )


        plt.close()


        graph_files.append(
            "temperature.png"
        )


    # ========================================================
    # SEVERITY
    # ========================================================

    if "severity" in df.columns:

        plt.figure(
            figsize=(9, 5)
        )


        df[
            "severity"
        ].value_counts().sort_index().plot(
            kind="bar"
        )


        plt.title(
            "Severity Distribution"
        )

        plt.xlabel(
            "Severity"
        )

        plt.ylabel(
            "Patients"
        )


        plt.tight_layout()


        plt.savefig(
            os.path.join(
                GRAPH_FOLDER,
                "severity.png"
            )
        )


        plt.close()


        graph_files.append(
            "severity.png"
        )


    # ========================================================
    # DURATION
    # ========================================================

    duration_column = None


    if "duration_days" in df.columns:

        duration_column = "duration_days"


    elif "duration" in df.columns:

        duration_column = "duration"


    if duration_column:

        plt.figure(
            figsize=(9, 5)
        )


        plt.hist(

            pd.to_numeric(
                df[duration_column],
                errors="coerce"
            ).dropna(),

            bins=15

        )


        plt.title(
            "Duration Distribution"
        )

        plt.xlabel(
            "Duration (Days)"
        )

        plt.ylabel(
            "Patients"
        )


        plt.tight_layout()


        plt.savefig(
            os.path.join(
                GRAPH_FOLDER,
                "duration.png"
            )
        )


        plt.close()


        graph_files.append(
            "duration.png"
        )


    # ========================================================
    # MEDICINE
    # ========================================================

    medicine_column = None


    if "previous_medicine" in df.columns:

        medicine_column = "previous_medicine"


    elif "previous_medicines" in df.columns:

        medicine_column = "previous_medicines"


    if medicine_column:

        plt.figure(
            figsize=(9, 5)
        )


        df[
            medicine_column
        ].value_counts().plot(
            kind="bar"
        )


        plt.title(
            "Previous Medicine"
        )

        plt.xlabel(
            "Medicine"
        )

        plt.ylabel(
            "Patients"
        )


        plt.tight_layout()


        plt.savefig(
            os.path.join(
                GRAPH_FOLDER,
                "medicine.png"
            )
        )


        plt.close()


        graph_files.append(
            "medicine.png"
        )


    # ========================================================
    # RISK
    # ========================================================

    if "risk" in df.columns:

        plt.figure(
            figsize=(9, 5)
        )


        df[
            "risk"
        ].value_counts().plot(
            kind="bar"
        )


        plt.title(
            "Risk Distribution"
        )

        plt.xlabel(
            "Risk"
        )

        plt.ylabel(
            "Patients"
        )


        plt.tight_layout()


        plt.savefig(
            os.path.join(
                GRAPH_FOLDER,
                "risk.png"
            )
        )


        plt.close()


        graph_files.append(
            "risk.png"
        )


    return graph_files


# ============================================================
# ANALYTICS PAGE
# ============================================================

@app.route(
    "/analytics"
)
def analytics():

    df, error = load_dataset()


    if df is None:

        return render_template(

            "analytics.html",

            error=error,

            total_records=0,

            average_age=0,

            average_temperature=0,

            model_accuracy="N/A",

            safe_count=0,

            medium_count=0,

            danger_count=0,

            age_result=None

        )


    create_graphs(
        df
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    total_records = len(
        df
    )


    if "age" in df.columns:

        average_age = round(

            pd.to_numeric(
                df["age"],
                errors="coerce"
            ).mean(),

            2

        )

    else:

        average_age = 0


    if "temperature" in df.columns:

        average_temperature = round(

            pd.to_numeric(
                df["temperature"],
                errors="coerce"
            ).mean(),

            2

        )

    else:

        average_temperature = 0


    # ========================================================
    # RISK COUNTS
    # ========================================================

    safe_count = 0

    medium_count = 0

    danger_count = 0


    if "risk" in df.columns:

        for risk_name, count in df[
            "risk"
        ].value_counts().items():

            name = str(
                risk_name
            ).lower()


            if name in [
                "low",
                "safe"
            ]:

                safe_count += int(
                    count
                )


            elif name in [
                "medium",
                "moderate"
            ]:

                medium_count += int(
                    count
                )


            elif name in [
                "danger",
                "high"
            ]:

                danger_count += int(
                    count
                )


    return render_template(

        "analytics.html",

        total_records=total_records,

        average_age=average_age,

        average_temperature=average_temperature,

        model_accuracy="N/A",

        safe_count=safe_count,

        medium_count=medium_count,

        danger_count=danger_count,

        age_result=None,

        error=None

    )


# ============================================================
# AGE ANALYSIS
# ============================================================

@app.route(
    "/age-analysis",
    methods=["POST"]
)
def age_analysis():

    df, error = load_dataset()


    if df is None:

        return render_template(

            "analytics.html",

            error=error,

            total_records=0,

            average_age=0,

            average_temperature=0,

            model_accuracy="N/A",

            safe_count=0,

            medium_count=0,

            danger_count=0,

            age_result=None

        )


    try:

        selected_age = int(

            request.form.get(
                "age",
                0
            )

        )

    except (
        ValueError,
        TypeError
    ):

        selected_age = 0


    if "age" not in df.columns:

        return render_template(

            "analytics.html",

            error="Age column not found in dataset.",

            total_records=len(
                df
            ),

            average_age=0,

            average_temperature=0,

            model_accuracy="N/A",

            safe_count=0,

            medium_count=0,

            danger_count=0,

            age_result=None

        )


    df["age"] = pd.to_numeric(

        df["age"],

        errors="coerce"

    )


    age_data = df[
        df["age"] == selected_age
    ]


    total = len(
        age_data
    )


    # ========================================================
    # AVERAGE TEMPERATURE
    # ========================================================

    if (
        total > 0
        and "temperature" in age_data.columns
    ):

        average_temperature = round(

            pd.to_numeric(

                age_data["temperature"],

                errors="coerce"

            ).mean(),

            2

        )

    else:

        average_temperature = 0


    # ========================================================
    # AVERAGE SEVERITY
    # ========================================================

    if (
        total > 0
        and "severity" in age_data.columns
    ):

        average_severity = round(

            pd.to_numeric(

                age_data["severity"],

                errors="coerce"

            ).mean(),

            2

        )

    else:

        average_severity = 0


    # ========================================================
    # AVERAGE DURATION
    # ========================================================

    duration_column = None


    if "duration_days" in age_data.columns:

        duration_column = "duration_days"


    elif "duration" in age_data.columns:

        duration_column = "duration"


    if (
        total > 0
        and duration_column
    ):

        average_duration = round(

            pd.to_numeric(

                age_data[
                    duration_column
                ],

                errors="coerce"

            ).mean(),

            2

        )

    else:

        average_duration = 0


    # ========================================================
    # PREVIOUS MEDICINE %
    # ========================================================

    medicine_percentage = 0

    medicine_column = None


    if "previous_medicine" in age_data.columns:

        medicine_column = "previous_medicine"


    elif "previous_medicines" in age_data.columns:

        medicine_column = "previous_medicines"


    if (
        total > 0
        and medicine_column
    ):

        values = age_data[
            medicine_column
        ]


        if pd.api.types.is_numeric_dtype(
            values
        ):

            medicine_percentage = round(

                pd.to_numeric(

                    values,

                    errors="coerce"

                ).fillna(0).mean() * 100,

                2

            )

        else:

            medicine_percentage = round(

                (

                    values.astype(str)
                    .str.strip()
                    .str.lower()
                    .isin([
                        "yes",
                        "1",
                        "true"
                    ])
                    .mean()

                ) * 100,

                2

            )


    # ========================================================
    # HIGH RISK %
    # ========================================================

    high_risk_percentage = 0


    if (
        total > 0
        and "risk" in age_data.columns
    ):

        high_risk_percentage = round(

            (

                age_data["risk"]
                .astype(str)
                .str.lower()
                .isin([
                    "danger",
                    "high"
                ])
                .mean()

            ) * 100,

            2

        )


    age_result = {

        "age": selected_age,

        "total": total,

        "average_temperature":
            average_temperature,

        "average_severity":
            average_severity,

        "average_duration":
            average_duration,

        "previous_medicine_percentage":
            medicine_percentage,

        "high_risk_percentage":
            high_risk_percentage

    }


    # ========================================================
    # RISK COUNTS
    # ========================================================

    safe_count = 0

    medium_count = 0

    danger_count = 0


    if "risk" in df.columns:

        for risk_name, count in df[
            "risk"
        ].value_counts().items():

            name = str(
                risk_name
            ).lower()


            if name in [
                "low",
                "safe"
            ]:

                safe_count += int(
                    count
                )


            elif name in [
                "medium",
                "moderate"
            ]:

                medium_count += int(
                    count
                )


            elif name in [
                "danger",
                "high"
            ]:

                danger_count += int(
                    count
                )


    return render_template(

        "analytics.html",

        total_records=len(
            df
        ),

        average_age=round(

            df["age"].mean(),

            2

        ),

        average_temperature=round(

            pd.to_numeric(

                df["temperature"],

                errors="coerce"

            ).mean(),

            2

        ) if "temperature" in df.columns else 0,

        model_accuracy="N/A",

        safe_count=safe_count,

        medium_count=medium_count,

        danger_count=danger_count,

        age_result=age_result,

        error=None

    )


# ============================================================
# APPOINTMENT PAGE
# ============================================================

@app.route(
    "/appointment",
    methods=["GET"]
)
def appointment():

    return render_template(
        "appointment.html"
    )


# ============================================================
# APPOINTMENT SUBMISSION
# ============================================================

@app.route(
    "/appointment",
    methods=["POST"]
)
def appointment_submit():

    # --------------------------------------------------------
    # GET FORM DATA
    # --------------------------------------------------------

    patient_name = request.form.get(
        "patient_name",
        ""
    ).strip()


    phone = request.form.get(
        "phone",
        ""
    ).strip()


    doctor = request.form.get(
        "doctor",
        ""
    ).strip()


    appointment_date = request.form.get(
        "appointment_date",
        ""
    ).strip()


    appointment_time = request.form.get(
        "appointment_time",
        ""
    ).strip()


    reason = request.form.get(
        "reason",
        ""
    ).strip()


    # ========================================================
    # VALIDATION
    # ========================================================

    if not patient_name:

        return render_template(

            "appointment.html",

            error="Please enter patient name."

        )


    if not phone:

        return render_template(

            "appointment.html",

            error="Please enter contact number."

        )


    if not doctor:

        return render_template(

            "appointment.html",

            error="Please select a doctor."

        )


    if not appointment_date:

        return render_template(

            "appointment.html",

            error="Please select appointment date."

        )


    if not appointment_time:

        return render_template(

            "appointment.html",

            error="Please select appointment time."

        )


    # ========================================================
    # SAVE APPOINTMENT
    # ========================================================

    try:

        insert_appointment(

            patient_name,

            phone,

            reason,

            doctor,

            appointment_date,

            appointment_time

        )


        print(
            "======================================"
        )

        print(
            "✅ APPOINTMENT BOOKED SUCCESSFULLY"
        )

        print(
            "👤 Patient:",
            patient_name
        )

        print(
            "👨‍⚕️ Doctor:",
            doctor
        )

        print(
            "📅 Date:",
            appointment_date
        )

        print(
            "⏰ Time:",
            appointment_time
        )

        print(
            "======================================"
        )


    except Exception as e:

        print(
            "❌ Appointment booking error:",
            e
        )


        return render_template(

            "appointment.html",

            error=(
                "Unable to book the appointment. "
                "Please try again."
            )

        )


    # ========================================================
    # CONFIRMATION MESSAGE
    # ========================================================

    confirmation_message = (

        f"✅ Appointment successfully booked for "
        f"{patient_name}! "

        f"Your appointment with {doctor} "
        f"has been booked successfully for "
        f"{appointment_date} at {appointment_time}."

    )


    # ========================================================
    # SHOW CONFIRMATION PAGE
    # ========================================================

    return render_template(

        "message.html",

        patient_name=patient_name,

        risk="APPOINTMENT BOOKED",

        risk_colour="green",

        risk_symbol="✅",

        risk_message=confirmation_message,

        # 0 means AI confidence will NOT be shown
        confidence=0,

        risk_probabilities={},

        title="Appointment Confirmed",

        message=(
            f"✅ Appointment Successfully Booked "
            f"for {patient_name}!"
        )

    )


# ============================================================
# EMERGENCY VEHICLE BOOKING PAGE
# ============================================================

@app.route(
    "/emergency-vehicle",
    methods=["GET"]
)
def emergency_vehicle():

    return render_template(
        "emergency_vehicle.html"
    )


# ============================================================
# EMERGENCY VEHICLE BOOKING SUBMISSION
# ============================================================

@app.route(
    "/emergency-vehicle",
    methods=["POST"]
)
def emergency_vehicle_submit():

    patient_name = request.form.get(
        "patient_name",
        ""
    ).strip()


    phone = request.form.get(
        "phone",
        ""
    ).strip()


    vehicle_type = request.form.get(
        "vehicle_type",
        ""
    ).strip()


    pickup_location = request.form.get(
        "pickup_location",
        ""
    ).strip()


    destination = request.form.get(
        "destination",
        ""
    ).strip()


    booking_date = request.form.get(
        "booking_date",
        ""
    ).strip()


    booking_time = request.form.get(
        "booking_time",
        ""
    ).strip()


    emergency_reason = request.form.get(
        "emergency_reason",
        ""
    ).strip()


    # ========================================================
    # VALIDATION
    # ========================================================

    if not patient_name:

        return render_template(

            "emergency_vehicle.html",

            error="Please enter patient name."

        )


    if not phone:

        return render_template(

            "emergency_vehicle.html",

            error="Please enter contact number."

        )


    if not vehicle_type:

        return render_template(

            "emergency_vehicle.html",

            error="Please select an emergency vehicle."

        )


    if not pickup_location:

        return render_template(

            "emergency_vehicle.html",

            error="Please enter pickup location."

        )


    if not destination:

        return render_template(

            "emergency_vehicle.html",

            error="Please enter destination hospital."

        )


    # ========================================================
    # SAVE BOOKING
    # ========================================================

    try:

        insert_emergency_vehicle(

            patient_name,

            phone,

            vehicle_type,

            pickup_location,

            destination,

            booking_date,

            booking_time,

            emergency_reason

        )


        print(
            "🚑 Emergency vehicle booking saved successfully"
        )


    except Exception as e:

        print(
            "❌ Emergency vehicle booking error:",
            e
        )


        return render_template(

            "emergency_vehicle.html",

            error=(
                "Unable to save the emergency "
                "vehicle booking. Please try again."
            )

        )


    # ========================================================
    # CONFIRMATION
    # ========================================================

    confirmation_message = (

        f"Emergency vehicle request for "
        f"{patient_name} has been submitted successfully. "

        f"{vehicle_type} has been requested from "
        f"{pickup_location} to {destination} "

        f"on {booking_date} at {booking_time}."

    )


    return render_template(

        "message.html",

        patient_name=patient_name,

        risk="EMERGENCY VEHICLE REQUESTED",

        risk_colour="red",

        risk_symbol="🚑",

        risk_message=confirmation_message,

        # Do not show AI confidence
        confidence=0,

        risk_probabilities={},

        title="🚑 Emergency Vehicle Request",

        message=(
            f"🚑 Emergency Vehicle Requested "
            f"for {patient_name}"
        )

    )


# ============================================================
# EMERGENCY VEHICLE LIST
# ============================================================

@app.route(
    "/emergency-vehicles"
)
def emergency_vehicles():

    vehicles = get_emergency_vehicles()


    return render_template(

        "emergency_vehicles.html",

        vehicles=vehicles

    )


# ============================================================
# DOCTOR LOGIN PAGE
# ============================================================

@app.route(
    "/doctor-login",
    methods=["GET"]
)
def doctor_login_page():

    return render_template(
        "doctor_loginpage.html"
    )


# ============================================================
# DOCTOR LOGIN SUBMISSION
# ============================================================

@app.route(
    "/doctor-login",
    methods=["POST"]
)
def doctor_login_submit():

    doctor_id = request.form.get(
        "doctor_id",
        ""
    ).strip()


    password = request.form.get(
        "password",
        ""
    ).strip()


    doctor = get_doctor_by_id(
        doctor_id
    )


    if doctor is not None:

        stored_password = doctor[3]


        if check_password_hash(

            stored_password,

            password

        ):

            return render_doctor_dashboard()


    return render_template(

        "doctor_loginpage.html",

        error="Invalid Doctor ID or Password"

    )


# ============================================================
# DOCTOR DASHBOARD
# ============================================================

def render_doctor_dashboard():

    appointments = get_appointments()


    booked_count = sum(

        1

        for appointment_data in appointments

        if (
            len(appointment_data) > 7
            and appointment_data[7] == "Booked"
        )

    )


    return render_template(

        "doctor_dashboard.html",

        appointments=appointments,

        booked_count=booked_count

    )


# ============================================================
# DOCTOR DASHBOARD ROUTE
# ============================================================

@app.route(
    "/doctor-dashboard"
)
def doctor_dashboard():

    return render_doctor_dashboard()


# ============================================================
# PATIENT DETAILS
# ============================================================

@app.route(
    "/patient-details/<path:patient_name>/<path:phone>"
)
def patient_details(
    patient_name,
    phone
):

    patient = get_patient(

        patient_name,

        phone

    )


    if patient is None:

        return render_template(

            "patient_details.html",

            patient=None,

            error="Patient details not found."

        )


    return render_template(

        "patient_details.html",

        patient=patient

    )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    print("")

    print(
        "======================================"
    )

    print(
        "🩺 SAVE LIFE MEDICAL SYSTEM"
    )

    print(
        "======================================"
    )

    print(
        "🌐 http://127.0.0.1:5000"
    )

    print(
        "👨‍⚕️ Doctor ID: doctor"
    )

    print(
        "🔐 Password: 1234"
    )

    print(
        "======================================"
    )


    app.run(
        debug=True
    )

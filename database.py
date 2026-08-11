import sqlite3
import os
from werkzeug.security import generate_password_hash, check_password_hash


# ============================================================
# DATABASE PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATABASE = os.path.join(
    BASE_DIR,
    "save_life_v2.db"
)


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_connection():

    conn = sqlite3.connect(
        DATABASE
    )

    return conn


# ============================================================
# CREATE DATABASE
# ============================================================

def create_database():

    conn = get_connection()

    cursor = conn.cursor()


    # ========================================================
    # PATIENTS
    # ========================================================

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS patients(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        patient_name TEXT NOT NULL,

        phone TEXT NOT NULL,

        age INTEGER,

        gender TEXT,

        marital_status TEXT,

        children INTEGER,

        guardian_name TEXT,

        problem TEXT,

        duration TEXT,

        previous_reports TEXT,

        previous_medicines TEXT,

        risk TEXT

    )
    """)


    # ========================================================
    # APPOINTMENTS
    # ========================================================

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS appointments(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        patient_name TEXT NOT NULL,

        phone TEXT NOT NULL,

        problem TEXT,

        doctor TEXT,

        appointment_date TEXT,

        appointment_time TEXT,

        status TEXT DEFAULT 'Booked'

    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS doctors(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        doctor_id TEXT UNIQUE NOT NULL,

        name TEXT,

        password TEXT NOT NULL

    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS emergency_vehicles(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        patient_name TEXT NOT NULL,

        phone TEXT NOT NULL,

        vehicle_type TEXT NOT NULL,

        pickup_location TEXT NOT NULL,

        destination TEXT NOT NULL,

        booking_date TEXT NOT NULL,

        booking_time TEXT NOT NULL,

        emergency_reason TEXT NOT NULL,

        status TEXT DEFAULT 'Requested',

        created_at TIMESTAMP
            DEFAULT CURRENT_TIMESTAMP

    )
    """)


    conn.commit()

    conn.close()


# ============================================================
# DOCTOR CREDENTIAL HELPERS
# ============================================================

def insert_doctor(
    doctor_id,
    name,
    password
):

    conn = get_connection()
    cursor = conn.cursor()

    hashed_password = generate_password_hash(password)

    cursor.execute("""
    INSERT OR IGNORE INTO doctors(

        doctor_id,
        name,
        password

    )
    VALUES (?, ?, ?)
    """,

    (
        doctor_id,
        name,
        hashed_password
    ))

    conn.commit()
    conn.close()


def get_doctor_by_id(
    doctor_id
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT

        id,
        doctor_id,
        name,
        password

    FROM doctors

    WHERE doctor_id = ?

    LIMIT 1
    """,

    (
        doctor_id,
    ))

    doctor = cursor.fetchone()
    conn.close()

    return doctor


def create_default_doctor():

    insert_doctor(
        doctor_id="doctor",
        name="Default Doctor",
        password="1234"
    )


# ============================================================
# INSERT PATIENT
# ============================================================

def insert_patient(
    patient_name,
    phone,
    age,
    gender,
    marital_status,
    children,
    guardian_name,
    problem,
    duration,
    previous_reports,
    previous_medicines,
    risk
):

    conn = get_connection()

    cursor = conn.cursor()


    try:

        children = int(children)

    except (
        ValueError,
        TypeError
    ):

        children = 0


    cursor.execute("""
    INSERT INTO patients(

        patient_name,
        phone,
        age,
        gender,
        marital_status,
        children,
        guardian_name,
        problem,
        duration,
        previous_reports,
        previous_medicines,
        risk

    )

    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,

    (
        patient_name,
        phone,
        age,
        gender,
        marital_status,
        children,
        guardian_name,
        problem,
        duration,
        previous_reports,
        previous_medicines,
        risk
    ))


    conn.commit()

    conn.close()


# ============================================================
# INSERT APPOINTMENT
# ============================================================

def insert_appointment(
    patient_name,
    phone,
    problem,
    doctor,
    appointment_date,
    appointment_time
):

    conn = get_connection()

    cursor = conn.cursor()


    cursor.execute("""
    INSERT INTO appointments(

        patient_name,
        phone,
        problem,
        doctor,
        appointment_date,
        appointment_time,
        status

    )

    VALUES (?, ?, ?, ?, ?, ?, ?)
    """,

    (
        patient_name,
        phone,
        problem,
        doctor,
        appointment_date,
        appointment_time,
        "Booked"
    ))


    conn.commit()

    conn.close()


# ============================================================
# GET APPOINTMENTS
# ============================================================

def get_appointments():

    conn = get_connection()

    cursor = conn.cursor()


    cursor.execute("""
    SELECT

        id,
        patient_name,
        phone,
        problem,
        doctor,
        appointment_date,
        appointment_time,
        status

    FROM appointments

    ORDER BY id DESC

    """)


    appointments = cursor.fetchall()

    conn.close()


    return appointments


# ============================================================
# GET PATIENT
# ============================================================

def get_patient(
    patient_name,
    phone
):

    conn = get_connection()

    cursor = conn.cursor()


    cursor.execute("""
    SELECT

        id,
        patient_name,
        phone,
        age,
        gender,
        marital_status,
        children,
        guardian_name,
        problem,
        duration,
        previous_reports,
        previous_medicines,
        risk

    FROM patients

    WHERE patient_name = ?

    AND phone = ?

    ORDER BY id DESC

    LIMIT 1

    """,

    (
        patient_name,
        phone
    ))


    patient = cursor.fetchone()

    conn.close()


    return patient


# ============================================================
# EMERGENCY VEHICLE HELPERS
# ============================================================

def create_emergency_vehicle_table():

    conn = get_connection()

    cursor = conn.cursor()


    cursor.execute("""
    CREATE TABLE IF NOT EXISTS emergency_vehicles(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        patient_name TEXT NOT NULL,

        phone TEXT NOT NULL,

        vehicle_type TEXT NOT NULL,

        pickup_location TEXT NOT NULL,

        destination TEXT NOT NULL,

        booking_date TEXT NOT NULL,

        booking_time TEXT NOT NULL,

        emergency_reason TEXT NOT NULL,

        status TEXT DEFAULT 'Requested',

        created_at TIMESTAMP
            DEFAULT CURRENT_TIMESTAMP

    )
    """)


    conn.commit()

    conn.close()


def insert_emergency_vehicle(
    patient_name,
    phone,
    vehicle_type,
    pickup_location,
    destination,
    booking_date,
    booking_time,
    emergency_reason
):

    conn = get_connection()

    cursor = conn.cursor()


    cursor.execute("""
    INSERT INTO emergency_vehicles(

        patient_name,
        phone,
        vehicle_type,
        pickup_location,
        destination,
        booking_date,
        booking_time,
        emergency_reason,
        status

    )

    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,

    (
        patient_name,
        phone,
        vehicle_type,
        pickup_location,
        destination,
        booking_date,
        booking_time,
        emergency_reason,
        "Requested"
    ))


    conn.commit()

    conn.close()


def get_emergency_vehicles():

    conn = get_connection()

    cursor = conn.cursor()


    cursor.execute("""
    SELECT

        id,
        patient_name,
        phone,
        vehicle_type,
        pickup_location,
        destination,
        booking_date,
        booking_time,
        emergency_reason,
        status,
        created_at

    FROM emergency_vehicles

    ORDER BY id DESC
    """)


    vehicles = cursor.fetchall()

    conn.close()


    return vehicles
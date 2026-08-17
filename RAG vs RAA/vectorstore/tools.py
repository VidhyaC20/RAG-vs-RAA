"""
tools.py

Hospital tools used by the RAA pipeline.
"""
import random
from datetime import datetime

from langchain_core.tools import tool
DOCTOR_SCHEDULE = {
    "dr. john smith": {
        "department": "Cardiology",
        "schedule": "Mon: 9 AM–5 PM\nTue: 9 AM–5 PM\nWed: 9 AM–1 PM\nThu: 10 AM–6 PM\nFri: 9 AM–5 PM"
    },
    "dr. emily johnson": {
        "department": "Neurology",
        "schedule": "Mon: 10 AM–6 PM\nTue: 10 AM–6 PM\nThu: 9 AM–5 PM\nFri: 9 AM–4 PM"
    },
    "dr. robert brown": {
        "department": "Orthopedics",
        "schedule": "Mon–Fri: 8 AM–2 PM\nSat: 9 AM–12 PM"
    }
}


INSURANCE = {
    "accepted": [
        "Blue Cross",
        "Health Plus",
        "Medicare",
        "Care Shield",
        "Prime Health",
    ]
}

APPOINTMENTS = {}

def check_doctor_schedule(doctor_name):

    doctor_name = doctor_name.lower()

    if doctor_name not in DOCTOR_SCHEDULE:
        return {
            "status": "FAILED",
            "message": "Doctor not found."
        }

    return {
        "status": "SUCCESS",
        "doctor": doctor_name.title(),
        "department": DOCTOR_SCHEDULE[doctor_name]["department"],
        "schedule": DOCTOR_SCHEDULE[doctor_name]["schedule"]
    }

# -----------------------------------------------------

def book_appointment(doctor_name, appointment_date):

    booking_id = f"APT-{random.randint(1000,9999)}"

    APPOINTMENTS[booking_id] = {
        "doctor": doctor_name,
        "date": appointment_date,
        "status": "Booked",
        "created_at": datetime.now().isoformat()
    }

    return {
        "status": "SUCCESS",
        "booking_id": booking_id,
        "doctor": doctor_name,
        "date": appointment_date,
        "appointment_status": "Booked"
    }

# -----------------------------------------------------

def cancel_appointment(booking_id):

    if booking_id not in APPOINTMENTS:

        return {
            "status": "FAILED",
            "message": "Booking ID not found."
        }

    APPOINTMENTS.pop(booking_id)

    return {
        "status": "SUCCESS",
        "booking_id": booking_id,
        "appointment_status": "Cancelled"
    }

# -----------------------------------------------------

def check_insurance(provider_name):

    accepted = provider_name.lower() in [
        p.lower() for p in INSURANCE
    ]

    return {
        "provider": provider_name,
        "accepted": accepted,
        "accepted_providers": INSURANCE
    }
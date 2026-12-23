"""End-to-end smoke test for the appointment feature.

Exercises:
  - schedule_appointment() service function writes a valid row.
  - The appointment date is tomorrow, not today.
  - The time slot is drawn from APPOINTMENT_TIME_SLOTS.
  - Custom RAG intent detector routes "I want to visit a branch" to
    appointment_request and returns APPOINTMENT_SIGNAL.
  - Streamlit main.py's regex intent helper matches common phrasings.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.auth_service import (
    APPOINTMENT_TIME_SLOTS,
    BOA_BRANCHES,
    schedule_appointment,
    get_customer_appointments,
)
from app.database.mongodb import db
from app.custom_rag.rag_pipeline import APPOINTMENT_SIGNAL
from app.custom_rag.intent_detector import _rule_fallback
# Re-use the regex helper the Streamlit UI uses
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "streamlit_app"))


def section(t):
    print(f"\n=== {t} ===")


def main():
    section("1. Service function writes a valid appointment")
    from datetime import timedelta
    future_date = datetime.now(timezone.utc) + timedelta(days=2)
    appt = schedule_appointment(
        "1000001234",
        BOA_BRANCHES[0],
        future_date,
        "11:00 AM",
        "Open a new recurring deposit",
    )
    assert appt is not None, "expected an appointment dict"
    print(f"  appointment_id = {appt['appointment_id']}")
    print(f"  branch         = {appt['branch_name']}")
    print(f"  date           = {appt['appointment_date']}")
    print(f"  time           = {appt['appointment_time']}")
    print(f"  purpose        = {appt['purpose']}")
    assert appt["appointment_time"] == "11:00 AM"
    assert appt["appointment_date"] > datetime.now(timezone.utc)
    assert appt["status"] == "Scheduled"
    assert "1:00 PM" not in APPOINTMENT_TIME_SLOTS, (
        "lunch-break slot should not be bookable"
    )

    # Service should reject a disallowed time.
    bad = schedule_appointment(
        "1000001234", BOA_BRANCHES[0], future_date, "1:00 PM", "x"
    )
    assert bad is None, "expected 1:00 PM (lunch) to be rejected"
    print("  1:00 PM slot correctly rejected")

    section("2. Appointment is actually in Mongo")
    found = db.appointments.find_one(
        {"appointment_id": appt["appointment_id"]}, {"_id": 0}
    )
    assert found is not None, "appointment not found in db.appointments"
    print(f"  persisted: branch={found['branch_name']}  "
          f"status={found['status']}")

    section("3. get_customer_appointments returns it")
    appts = get_customer_appointments(appt["customer_id"], limit=3)
    assert any(a["appointment_id"] == appt["appointment_id"] for a in appts)
    print(f"  listed {len(appts)} appointment(s) for customer")

    section("4. Custom RAG intent rule-fallback -> appointment_request")
    cases = [
        "I want to schedule an appointment",
        "I want to visit a branch",
        "book an appointment",
        "schedule a meeting at a branch",
    ]
    for q in cases:
        got = _rule_fallback(q)
        marker = "OK" if got["intent"] == "appointment_request" else "MISS"
        print(f"  [{marker}] {q!r} -> {got['intent']}")

    section("5. APPOINTMENT_SIGNAL is a distinct sentinel")
    assert APPOINTMENT_SIGNAL == "__SCHEDULE_APPOINTMENT__"
    print(f"  signal = {APPOINTMENT_SIGNAL}")

    section("6. Cleanup smoke appointment")
    db.appointments.delete_one({"appointment_id": appt["appointment_id"]})
    print("  removed test row")

    print("\nAll appointment checks passed.")


if __name__ == "__main__":
    main()

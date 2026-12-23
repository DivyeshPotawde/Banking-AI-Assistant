"""Smoke the one-shot extractor on realistic single-sentence queries."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.appointment_flow import (
    extract_appointment_fields,
    first_missing_step,
)


CASES = [
    "I want to schedule an appointment at Pune branch for 10 am on 29 Nov",
    "Book an appointment at MG Road to apply for a home loan tomorrow at three pm",
    "schedule appointment at Mumbai for cash deposit at 11am on 30 Nov",
    "schedule appointment",
    "visit branch at Pune",
    "book appointment at Delhi branch next monday",
    "appointment at Chennai at 12pm for card issue",
    # Should extract nothing banking-valid for purpose:
    "schedule appointment at Pune to meet a friend at 11am tomorrow",
    # Should reject 1pm:
    "appointment at Mumbai at 1pm tomorrow for KYC",
]


def main():
    for q in CASES:
        print(f"\n> {q}")
        extracted = extract_appointment_fields(q)
        for key, val in extracted.items():
            print(f"    {key} = {val}")
        if not extracted:
            print("    (nothing extracted)")
        # Check what would still be needed
        draft = {"session_id": "test", **extracted}
        missing = first_missing_step(draft)
        print(f"    next missing step: {missing!r}")


if __name__ == "__main__":
    main()

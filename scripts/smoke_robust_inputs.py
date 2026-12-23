"""Smoke the robustness of the three fast-paths + the LLM fallbacks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.appointment_flow import validate_appointment_input


TIME = [
    ("10am", True, "10:00 AM"),
    ("11:00 AM", True, "11:00 AM"),
    ("three pm", True, "3:00 PM"),
    ("ten am", True, "10:00 AM"),
    ("noon", True, "12:00 PM"),
    ("14:00", True, "2:00 PM"),
    ("@ 10 M", False, None),
    ("@", False, None),
    ("-1", False, None),
    ("1am", False, None),
    ("1pm", False, None),
    ("11:30", False, None),
    ("5pm", False, None),
    ("10 M", False, None),
]

BRANCH = [
    ("delhi", True, "Delhi – Connaught Place Branch"),
    ("Delhi", True, "Delhi – Connaught Place Branch"),
    ("DELHI", True, "Delhi – Connaught Place Branch"),
    ("mumbai", True, "Mumbai – Bandra Kurla Complex Branch"),
    ("bkc", True, "Mumbai – Bandra Kurla Complex Branch"),
    ("@@@", False, None),
    ("!!", False, None),
    ("us", False, None),
    ("Goa", False, None),
]


def section(step, cases):
    print(f"\n=== {step} ===")
    good = 0
    for q, expected_valid, expected_value in cases:
        r = validate_appointment_input(step, q)
        got_valid = bool(r.get("valid"))
        got_value = r.get("value")
        ok = (got_valid == expected_valid) and (
            not expected_value or got_value == expected_value
        )
        marker = "OK  " if ok else "FAIL"
        if ok:
            good += 1
        print(f"  [{marker}] {q!r:14s} valid={got_valid} value={got_value!r}")
    print(f"  {good}/{len(cases)}")


section("time", TIME)
section("branch", BRANCH)

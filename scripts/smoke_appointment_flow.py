"""Smoke the LLM-driven appointment validator.

Fires a handful of legitimate and malformed inputs at each step and
prints whether the validator correctly accepted or rejected them.
Requires a working GROQ_API_KEY.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.appointment_flow import validate_appointment_input


CASES = {
    "branch": [
        ("Mumbai", True),
        ("MG Road", True),
        ("Banjara Hills", True),
        ("Tokyo branch", False),
        ("Chennai - T Nagar Branch", True),
        ("random text", False),
    ],
    "date": [
        ("tomorrow", True),
        ("next monday", True),
        ("28 Nov", True),
        ("28 Nov 2026", True),
        ("2026-11-30", True),
        ("1", False),          # bare number
        ("-3", False),         # bare number
        ("-30", False),        # bare number
        ("20", False),         # bare number
        ("yesterday", False),  # past
        ("gibberish", False),
    ],
    "purpose": [
        ("apply for home loan", True),
        ("cash deposit", True),
        ("open new savings account", True),
        ("update kyc", True),
        ("just to see the branch", False),
        ("meeting a friend", False),
        ("buy groceries", False),
        ("weather today", False),
    ],
    "time": [
        ("11am", True),
        ("three pm", True),
        ("3 o clock", True),
        ("11:00 AM", True),
        ("14:00", True),
        ("noon", True),
        ("1 pm", False),     # lunch break
        ("1:00 PM", False),  # lunch break
        ("11:30", False),    # not on hour
        ("5 pm", False),     # outside hours
        ("9am", False),      # outside hours
    ],
}


def main():
    total = 0
    fails = 0
    for step, cases in CASES.items():
        print(f"\n=== {step} ===")
        for user_input, expected_valid in cases:
            total += 1
            result = validate_appointment_input(step, user_input)
            got_valid = bool(result.get("valid"))
            ok = got_valid == expected_valid
            marker = "OK " if ok else "FAIL"
            if not ok:
                fails += 1
            value = result.get("value")
            err = result.get("error")
            summary = (
                f"value={value}"
                if got_valid
                else f"error={err}"
            )
            print(f"  [{marker}] {user_input!r:30s} "
                  f"expected_valid={expected_valid} got_valid={got_valid}  "
                  f"{summary}")
    print(f"\n{total - fails}/{total} cases passed.")


if __name__ == "__main__":
    main()

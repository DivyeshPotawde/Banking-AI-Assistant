"""Smoke the tightened date rules.

Rules:
  * Minimum allowed date = tomorrow (today rejected).
  * Past dates rejected — no silent roll-forward to next year.
  * Weekends (Sat/Sun) rejected.
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.appointment_flow import validate_appointment_input


today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
tomorrow = today + timedelta(days=1)


def dow(d):
    return d.strftime("%a")


# Find a near-future weekday and weekend day for a deterministic test.
def next_weekday():
    d = tomorrow
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def next_weekend():
    d = tomorrow
    while d.weekday() < 5:
        d += timedelta(days=1)
    return d


weekday_iso = next_weekday().strftime("%Y-%m-%d")
weekend_iso = next_weekend().strftime("%Y-%m-%d")

CASES = [
    # (input, expected_valid, note)
    ("today", False, "today is not allowed"),
    ("tomorrow", tomorrow.weekday() < 5, "tomorrow — valid only if weekday"),
    ("yesterday", False, "past"),
    ("3 Nov", False, "past when assuming current year 2026"),
    ("3 Nov 2027", True, "explicit future year"),
    (weekday_iso, True, f"next weekday ({dow(next_weekday())})"),
    (weekend_iso, False, f"next weekend ({dow(next_weekend())}) rejected"),
    ("saturday", False, "weekend keyword"),
    ("sunday", False, "weekend keyword"),
    ("next monday", True, "future Monday"),
    ("28 Nov", (today.replace(month=11, day=28).weekday() < 5) and
               (today.replace(month=11, day=28) >= tomorrow), "28 Nov 2026"),
]


total = 0
fails = 0
for text, expected, note in CASES:
    total += 1
    result = validate_appointment_input("date", text)
    got = bool(result.get("valid"))
    ok = got == expected
    if not ok:
        fails += 1
    tag = "OK  " if ok else "FAIL"
    detail = result.get("value") if got else result.get("error")
    print(f"[{tag}] {text!r:18s} expected={expected}  got={got}  ({note})")
    print(f"       -> {detail}")

print(f"\n{total - fails}/{total} passed")

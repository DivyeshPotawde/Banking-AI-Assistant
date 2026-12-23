"""Smoke the new 1-month window + weekend + today rules."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.appointment_flow import (
    _max_bookable_date,
    validate_appointment_input,
)


today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
tomorrow = today + timedelta(days=1)
max_date = _max_bookable_date(today)
beyond_max = max_date + timedelta(days=1)


def next_weekday(d):
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def next_weekend(d):
    while d.weekday() < 5:
        d += timedelta(days=1)
    return d


inside_wd = next_weekday(tomorrow).strftime("%Y-%m-%d")
inside_we = next_weekend(tomorrow).strftime("%Y-%m-%d")
beyond = beyond_max.strftime("%Y-%m-%d")

print(f"Today:         {today.strftime('%Y-%m-%d (%A)')}")
print(f"Max bookable:  {max_date.strftime('%Y-%m-%d (%A)')}")
print(f"Beyond max:    {beyond}")
print()

CASES = [
    ("today",   False, "today rejected"),
    ("tomorrow", tomorrow.weekday() < 5, "tomorrow — valid only if weekday"),
    (inside_wd,  True,  "weekday inside window"),
    (inside_we,  False, "weekend inside window: rejected"),
    (beyond,     False, "one day past max: rejected"),
    ("5 Dec",    None,  "5 Dec 2026 depends on calendar"),
]

for text, expected, note in CASES:
    r = validate_appointment_input("date", text)
    got = bool(r.get("valid"))
    detail = r.get("value") if got else r.get("error")
    expect_str = "(auto)" if expected is None else str(expected)
    print(f"  {text!r:16s} expected={expect_str:6s} got={got}  ({note})")
    print(f"     -> {detail}")

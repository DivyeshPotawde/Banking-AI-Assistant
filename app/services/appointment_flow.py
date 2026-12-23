"""LLM-driven step validation for the branch appointment flow.

Each step has:
  * `user_prompt` — the message the chat shows the customer.
  * `llm_description` — strict rules the LLM uses to decide if the user's
    reply is valid and how to canonicalise it. The customer never sees this.
  * `next_step` — which step runs after a valid answer.

`validate_appointment_input(step_name, user_input)` sends the rules + input
to Groq and returns `{valid, value, error}`. A Python post-validator then
double-checks the LLM's output against the authoritative lists
(`BOA_BRANCHES`, `APPOINTMENT_TIME_SLOTS`) and the calendar — so the LLM
can't accidentally invent a branch name or an invalid date.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import re

from app.custom_rag.llm_client import chat_simple
from app.services.auth_service import (
    APPOINTMENT_TIME_SLOTS,
    BOA_BRANCHES,
)


# ----------------------------------------------------------------------
# Step configuration
# ----------------------------------------------------------------------

@dataclass
class AppointmentStep:
    name: str
    user_prompt: str       # Shown to the customer
    llm_description: str   # Hidden rules for the validator LLM
    next_step: str | None  # Name of the next step, None for terminal


_BRANCH_LIST = "; ".join(BOA_BRANCHES)
_TIME_LIST = "; ".join(APPOINTMENT_TIME_SLOTS)
_BRANCH_PROMPT_LIST = "\n".join(f"- **{b}**" for b in BOA_BRANCHES)
_TIME_PROMPT_LIST = "\n".join(f"- **{s}**" for s in APPOINTMENT_TIME_SLOTS)


APPOINTMENT_STEPS: dict[str, AppointmentStep] = {
    "branch": AppointmentStep(
        name="branch",
        user_prompt=(
            "Please choose a Bank of America branch for your appointment:"
            f"\n\n{_BRANCH_PROMPT_LIST}\n\n"
            "Reply with the branch name or just the city."
        ),
        llm_description=(
            "The user must pick exactly one branch from this list "
            f"(em-dashes are intentional): {_BRANCH_LIST}.\n"
            "Accept partial matches when unambiguous — e.g. 'Mumbai' or "
            "'BKC' resolves to the Mumbai branch, 'MG Road' resolves to "
            "Bangalore, 'Banjara Hills' resolves to Hyderabad, 'Koregaon' "
            "resolves to Pune, 'Connaught' resolves to Delhi, 'T Nagar' "
            "resolves to Chennai. REJECT any branch that is not on the "
            "list (do not invent branches in other cities). The returned "
            "`value` MUST be the full canonical string from the list, "
            "character-for-character including the em-dash."
        ),
        next_step="date",
    ),
    "date": AppointmentStep(
        name="date",
        user_prompt=(
            "What date would you like to visit? The bank works **Monday "
            "to Friday**, and appointments can be scheduled for the "
            "**next 1 month only** from today. You can reply with things "
            "like `tomorrow`, `next monday`, `28 Nov`, `28 Nov 2026`, or "
            "`2026-11-30`."
        ),
        llm_description=(
            "The user must provide a real calendar date for a FUTURE "
            "branch appointment.\n"
            "ACCEPT: natural keywords (tomorrow, day after tomorrow, "
            "weekday names like 'monday' or 'next friday'), short dates "
            "like '28 Nov' (assume CURRENT year only — do NOT roll to "
            "next year), and full dates ('28 Nov 2026', '2026-11-28', "
            "'28/11/2026', 'November 28 2026').\n"
            "REJECT: today itself — the earliest allowed date is tomorrow. "
            "REJECT any date more than 1 CALENDAR MONTH after today (the "
            "latest allowed date is MAX_DATE_PLACEHOLDER). REJECT any "
            "date in the past. REJECT any Saturday or Sunday (branches "
            "are closed on weekends). REJECT bare integers ('1', '2', "
            "'20', '-3', '-30'). REJECT anything that isn't clearly a "
            "date. If a short date like '3 Nov' would be in the past "
            "assuming the current year, REJECT — do not silently advance "
            "it to next year. The user must give a year explicitly if "
            "they mean a future year.\n"
            "Today's reference date is TODAY_PLACEHOLDER.\n"
            "Return the canonical date as ISO 8601 `YYYY-MM-DD` in `value`."
        ),
        next_step="purpose",
    ),
    "purpose": AppointmentStep(
        name="purpose",
        user_prompt=(
            "What's the purpose of your visit? For example, "
            "`open a new account`, `apply for a loan`, `cash deposit`, "
            "`card issue`, or any other banking-related reason."
        ),
        llm_description=(
            "The user must give a BANKING-RELATED purpose for visiting a "
            "Bank of America branch.\n"
            "ACCEPT any banking activity — open or close an account, "
            "general enquiry about an account or product, "
            "savings / current / salary / NRE / NRO account services, "
            "apply for a loan, loan inquiry, EMI payment, cash deposit, "
            "cash withdrawal, cheque book request, cheque deposit, "
            "pay order / demand draft, debit / credit card issue or "
            "replacement, forex, KYC update, PAN or Aadhaar linking, "
            "nominee update, locker services, demat or investment query, "
            "fixed or recurring deposit, pension-related query, dispute a "
            "transaction, update phone / email / address, tax statement, "
            "any similar banking service.\n"
            "REJECT anything NOT banking-related — shopping, dining, "
            "meeting a friend, weather, travel, medical, legal, personal "
            "chat, 'just to look around', 'nothing in particular', or any "
            "non-banking errand.\n"
            "REJECT meta-commands or navigation requests that are not "
            "appointment reasons — things like 'change branch', 'change "
            "the branch', 'change date', 'change time', 'restart', "
            "'start over', 'go back', 'cancel', 'edit', 'undo', 'skip'. "
            "These are user corrections to the flow, not purposes. "
            "Return null with a short error for these.\n"
            "Return a short, clean version of the user's banking purpose "
            "in `value` (e.g. 'Open new savings account', 'Apply for home "
            "loan', 'Cash deposit', 'General account enquiry')."
        ),
        next_step="time",
    ),
    "time": AppointmentStep(
        name="time",
        user_prompt=(
            "What time would you like to visit?\n\n"
            f"Available slots:\n{_TIME_PROMPT_LIST}\n\n"
            "Branch hours are **10 AM to 4 PM**. **1 PM to 2 PM is lunch "
            "break** and is not bookable."
        ),
        llm_description=(
            "The user must pick ONE time slot and the output must be one "
            f"of this exact list: {_TIME_LIST}.\n"
            "ACCEPT any phrasing and canonicalise to one of the slots: "
            "'10am', '10 am', '10:00', '10 o clock', 'ten AM', "
            "'ten in the morning', '11', '12 noon', 'noon', '2pm', "
            "'two PM', 'two in the afternoon', '3 pm', 'three pm', "
            "'three o clock', '3 o clock', '14:00', '14', '15', '16'. "
            "English number words ('ten', 'eleven', 'twelve', 'two', "
            "'three', 'four') are valid.\n"
            "REJECT times outside 10 AM-4 PM (e.g. '9', '5pm', '9am', "
            "'6pm'). REJECT non-hour-aligned times ('11:30', '2:15'). "
            "REJECT the 1 PM slot (lunch break).\n"
            "Return the canonical slot string exactly as shown in the "
            "list (e.g. '3:00 PM' — note the space before PM) in `value`."
        ),
        next_step=None,
    ),
}


# ----------------------------------------------------------------------
# LLM validator
# ----------------------------------------------------------------------
#ye llm ke liye instaructions hai LLM ko check karna hai ki ye banking-related purpose hai ya nahi and json format mai response deta hai kia query is related or not to appointment
_SYSTEM_TEMPLATE = (
    "You are an input validator for a Bank of America branch-appointment "
    "scheduling flow. For each user input, decide whether it meets the "
    "step's rules and, if valid, return a canonicalised value.\n\n"
    "CURRENT STEP: {step_name}\n"
    "RULES FOR THIS STEP:\n{llm_description}\n\n"
    "Return ONLY a single JSON object with this schema:\n"
    "{{\"valid\": true|false, \"value\": <canonical_string_or_null>, "
    "\"error\": <short_user_facing_error_message_or_null>}}\n\n"
    "Do not add prose. Do not wrap in code fences. "
    "If invalid, write a one-line friendly error in `error` that tells "
    "the user how to fix their input."
)


def _fast_match_branch(user_input: str) -> str | None:
    """Pure-Python branch matcher. Case-insensitive, handles city names,
    landmarks, acronyms. Returns the canonical branch string or None if
    nothing matches unambiguously."""
    text = _normalize_for_compare(user_input)
    if not text:
        return None

    # 1. Exact canonical match (dash-insensitive).
    for canonical in BOA_BRANCHES:
        if _normalize_for_compare(canonical) == text:
            return canonical

    # 2. Keyword match. Collect every branch whose keyword is contained
    #    in the user's input, and only accept if exactly one branch wins.
    hits: set[str] = set()
    for canonical, keywords in _BRANCH_KEYWORDS.items():
        for kw in keywords:
            # match whole-word to avoid e.g. "pune" matching "punek"
            if re.search(rf"\b{re.escape(kw)}\b", text):
                hits.add(canonical)
                break

    if len(hits) == 1:
        return next(iter(hits))
    return None


_WORD_HOUR = {
    "one": 1, "two": 2, "three": 3, "four": 4,
    "ten": 10, "eleven": 11, "twelve": 12,
    "noon": 12, "midday": 12,
}

_SLOT_BY_24 = {
    10: "10:00 AM", 11: "11:00 AM", 12: "12:00 PM",
    # 13 (1 PM) is lunch — intentionally missing
    14: "2:00 PM", 15: "3:00 PM", 16: "4:00 PM",
}


def _resolve_time_slot(hour: int | None, ampm: str) -> str | None:
    if hour is None:
        return None
    if ampm == "am":
        if not 1 <= hour <= 12:
            return None
        hour_24 = 0 if hour == 12 else hour
    elif ampm == "pm":
        if not 1 <= hour <= 12:
            return None
        hour_24 = 12 if hour == 12 else hour + 12
    else:
        # No am/pm — only accept within banking hours.
        if 10 <= hour <= 12:
            hour_24 = hour
        elif 1 <= hour <= 4:
            hour_24 = hour + 12
        elif 13 <= hour <= 16:
            hour_24 = hour
        else:
            return None
    return _SLOT_BY_24.get(hour_24)


def _fast_match_time(user_input: str) -> str | None:
    """Pure-Python time matcher. Handles digit AND word forms.

    Returns the canonical slot string or None. Deterministic — the
    caller should NOT fall back to an LLM, because the slot list is a
    tiny fixed set and the LLM has been observed to hallucinate from
    garbage input like "@ 10 M".
    """
    text = (user_input or "").strip().lower()
    if not text:
        return None

    # Reject garbage characters immediately. Allow only letters, digits,
    # whitespace, colon and period.
    if re.search(r"[^\w\s:.'`]", text):
        return None

    # Direct slot match.
    for slot in APPOINTMENT_TIME_SLOTS:
        if (
            text == slot.lower().strip()
            or text.replace(" ", "") == slot.lower().replace(" ", "")
        ):
            return slot

    normalised = re.sub(r"\s+", " ", text.replace(".", "").replace("'", ""))

    # Numeric compact form: '11am', '11:00AM', '14', '14:00'.
    compact = normalised.replace(" ", "")
    m = re.match(r"^(\d{1,2})(?::(\d{2}))?(am|pm)?$", compact)
    if m:
        hour = int(m.group(1))
        minutes = int(m.group(2) or 0)
        ampm = (m.group(3) or "").lower()
        if minutes != 0:
            return None
        return _resolve_time_slot(hour, ampm)

    # Word form: 'three pm', 'ten am', 'noon', 'three o clock'.
    tokens = normalised.split()
    hour: int | None = None
    ampm = ""
    for token in tokens:
        if token in ("noon", "midday"):
            hour, ampm = 12, "pm"
        elif token in _WORD_HOUR:
            hour = _WORD_HOUR[token]
        elif token in ("morning", "am"):
            ampm = "am"
        elif token in ("afternoon", "evening", "pm"):
            ampm = "pm"
        elif token in ("o", "clock", "oclock"):
            continue
        elif re.fullmatch(r"\d{1,2}", token):
            hour = int(token)
        elif re.fullmatch(r"\d{1,2}:\d{2}", token):
            h, mm = token.split(":")
            if int(mm) != 0:
                return None
            hour = int(h)
        elif re.fullmatch(r"\d{1,2}(am|pm)", token):
            match = re.fullmatch(r"(\d{1,2})(am|pm)", token)
            hour = int(match.group(1))
            ampm = match.group(2)
        else:
            return None  # unknown token → reject whole input

    return _resolve_time_slot(hour, ampm)


def _max_bookable_date(today: datetime) -> datetime:
    """Latest date the user is allowed to book — today + 1 calendar month."""
    try:
        from dateutil.relativedelta import relativedelta
        return today + relativedelta(months=1)
    except Exception:
        # Fallback: ~30 days if relativedelta isn't available.
        return today + timedelta(days=30)


def _window_rule_message() -> str:
    """One-line reminder of the two booking-window rules."""
    return (
        "Bank works only Monday to Friday, and appointments can be "
        "scheduled for the next 1 month only from the current date."
    )


def _try_parse_as_date(user_input: str):
    """Pure parser — returns a tz-aware datetime at 00:00 UTC if the text
    is clearly a date, else None. Does NOT apply any window rules."""
    text = (user_input or "").strip().lower()
    if not text:
        return None

    # Bare integers aren't dates.
    if re.match(r"^-?\d+$", text):
        return None

    now = datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )

    if text == "today":
        return now
    if text in ("tomorrow", "tmrw", "tmr"):
        return now + timedelta(days=1)
    if text in ("day after tomorrow", "day-after-tomorrow"):
        return now + timedelta(days=2)

    weekdays = [
        "monday", "tuesday", "wednesday", "thursday",
        "friday", "saturday", "sunday",
    ]
    stripped = text.replace("next ", "").replace("coming ", "").strip()
    if stripped in weekdays:
        target_idx = weekdays.index(stripped)
        days_ahead = (target_idx - now.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        return now + timedelta(days=days_ahead)

    try:
        from dateutil import parser as _dparser
        parsed = _dparser.parse(text, dayfirst=True, fuzzy=False)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.replace(hour=0, minute=0, second=0, microsecond=0)
    except Exception:
        return None


def _check_date_window(parsed: datetime, today: datetime) -> str | None:
    """Return a specific error message if `parsed` violates any window
    rule, else None (means the date is OK)."""
    tomorrow = today + timedelta(days=1)
    max_date = _max_bookable_date(today)

    if parsed < tomorrow:
        return (
            "That date is in the past or today. " + _window_rule_message()
        )
    if parsed > max_date:
        return (
            f"That date is more than one month from today "
            f"(latest allowed: **{max_date.strftime('%d %b %Y')}**). "
            + _window_rule_message()
        )
    if parsed.weekday() >= 5:
        return (
            f"{parsed.strftime('%A')} is a weekend. "
            + _window_rule_message()
        )
    return None


def _fast_parse_date(user_input: str):
    """Compose: parse the text, then enforce the window rules. Returns a
    valid datetime or None (meaning either unparseable or rule-violating)."""
    parsed = _try_parse_as_date(user_input)
    if parsed is None:
        return None
    today = datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    if _check_date_window(parsed, today) is not None:
        return None
    return parsed


def validate_appointment_input(step_name: str, user_input: str) -> dict:
    """Validate `user_input` for `step_name`.

    Fast path (deterministic Python) for branch / date / time — keeps
    common inputs instant and immune to LLM JSON hiccups. Falls back to
    the LLM validator for ambiguous phrasings (word-form times like
    'three pm', natural purposes, etc.).
    """
    step = APPOINTMENT_STEPS.get(step_name)
    if step is None:
        return {
            "valid": False,
            "value": None,
            "error": f"Unknown appointment step: {step_name}",
        }

    # ---- Fast paths ------------------------------------------------
    if step_name == "branch":
        fast = _fast_match_branch(user_input)
        if fast:
            return {"valid": True, "value": fast, "error": None}
        # Garbage input (no letters) → reject before the LLM gets a chance.
        if not re.search(r"[A-Za-z]{2,}", user_input or ""):
            return {
                "valid": False,
                "value": None,
                "error": "Please pick one of the listed branches.",
            }
    elif step_name == "time":
        # Deterministic only — LLM has been too lenient here. The slot
        # list is tiny and fully enumerable in Python.
        fast = _fast_match_time(user_input)
        if fast:
            return {"valid": True, "value": fast, "error": None}
        return {
            "valid": False,
            "value": None,
            "error": "Please pick one of the listed time slots.",
        }
    elif step_name == "date":
        # Deterministic pass first — if Python can parse the input, we
        # answer with a precise error (past / weekend / beyond one month)
        # or return the valid date. Only truly unparseable input falls
        # through to the LLM for free-form phrases.
        today_now = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        parsed_raw = _try_parse_as_date(user_input)
        if parsed_raw is not None:
            err = _check_date_window(parsed_raw, today_now)
            if err is None:
                return {"valid": True, "value": parsed_raw, "error": None}
            return {
                "valid": False, "value": None, "error": err,
            }
    # Purpose always goes through the LLM — banking-relatedness is a
    # semantic call, not a pattern match.
    # ---------------------------------------------------------------

    # Inject the live date into the description for the date step.
    description = step.llm_description
    if "TODAY_PLACEHOLDER" in description or "MAX_DATE_PLACEHOLDER" in description:
        today_utc = datetime.now(timezone.utc)
        today_str = today_utc.strftime("%Y-%m-%d (a %A)")
        max_date = _max_bookable_date(today_utc).strftime("%Y-%m-%d (a %A)")
        description = description.replace("TODAY_PLACEHOLDER", today_str)
        description = description.replace("MAX_DATE_PLACEHOLDER", max_date)

    system_prompt = _SYSTEM_TEMPLATE.format(
        step_name=step.name,
        llm_description=description,
    )
    user_prompt = f"User input: {user_input}"

    try:
        raw = chat_simple(
            system_prompt, user_prompt,
            temperature=0.0, max_tokens=200,
        )
    except Exception:
        return {
            "valid": False,
            "value": None,
            "error": (
                "Validation service is temporarily unavailable. "
                "Please try again in a moment."
            ),
        }

    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not match:
        return {
            "valid": False,
            "value": None,
            "error": "I couldn't understand that. Please try again.",
        }

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {
            "valid": False,
            "value": None,
            "error": "I couldn't understand that. Please try again.",
        }

    return _post_validate(step_name, parsed)


_DASH_CHARS = ["–", "—", "−", "―", "‐", "‑", "‒", "⁃", "─", "--"]


# Keyword → canonical branch. Used by the Python fast-path so the
# common cases (city name, landmark, acronym) never need an LLM call.
_BRANCH_KEYWORDS: dict[str, list[str]] = {
    "Mumbai – Bandra Kurla Complex Branch": [
        "mumbai", "bkc", "bandra", "bandra kurla",
        "bandra kurla complex",
    ],
    "Delhi – Connaught Place Branch": [
        "delhi", "new delhi", "connaught", "cp", "connaught place",
    ],
    "Bangalore – MG Road Branch": [
        "bangalore", "bengaluru", "mg road", "m g road", "mgroad",
    ],
    "Chennai – T Nagar Branch": [
        "chennai", "madras", "t nagar", "tnagar", "t-nagar",
    ],
    "Hyderabad – Banjara Hills Branch": [
        "hyderabad", "banjara", "banjara hills",
    ],
    "Pune – Koregaon Park Branch": [
        "pune", "koregaon", "koregaon park",
    ],
}


def _normalize_for_compare(text: str) -> str:
    """Lowercase, NFKC-normalise, collapse whitespace, map every dash-like
    character to a plain hyphen. Lets us compare 'Delhi - Connaught Place
    Branch' and 'Delhi – Connaught Place Branch' as equal."""
    import unicodedata
    s = unicodedata.normalize("NFKC", (text or "").strip().lower())
    for d in _DASH_CHARS:
        s = s.replace(d, "-")
    return re.sub(r"\s+", " ", s)


def _post_validate(step_name: str, parsed: dict) -> dict:
    """Python safety net — never trust the LLM to invent branch names or
    off-list time slots. Also enforces no-past-date and the exact slot set."""
    valid = bool(parsed.get("valid"))
    value = parsed.get("value")
    error = parsed.get("error")

    if not valid:
        return {
            "valid": False,
            "value": None,
            "error": error or "That's not valid for this step. Please try again.",
        }

    if not isinstance(value, str) or not value.strip():
        return {
            "valid": False,
            "value": None,
            "error": "I couldn't understand that. Please try again.",
        }

    if step_name == "branch":
        target = _normalize_for_compare(value)
        for canonical in BOA_BRANCHES:
            if _normalize_for_compare(canonical) == target:
                return {"valid": True, "value": canonical, "error": None}
        return {
            "valid": False,
            "value": None,
            "error": "Please pick one of the listed branches.",
        }

    if step_name == "date":
        try:
            parsed_date = datetime.strptime(value.strip(), "%Y-%m-%d")
        except ValueError:
            return {
                "valid": False,
                "value": None,
                "error": "Please share a proper date like `28 Nov` or `2026-11-30`.",
            }
        today = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0,
        )
        parsed_date = parsed_date.replace(tzinfo=timezone.utc)
        tomorrow = today + timedelta(days=1)
        max_date = _max_bookable_date(today)
        if parsed_date < tomorrow:
            return {
                "valid": False,
                "value": None,
                "error": (
                    "That date is in the past or today. "
                    + _window_rule_message()
                ),
            }
        if parsed_date > max_date:
            return {
                "valid": False,
                "value": None,
                "error": (
                    f"That date is more than one month from today "
                    f"(latest allowed: **{max_date.strftime('%d %b %Y')}**). "
                    + _window_rule_message()
                ),
            }
        # Branches closed Sat/Sun.
        if parsed_date.weekday() >= 5:
            weekday_name = parsed_date.strftime("%A")
            return {
                "valid": False,
                "value": None,
                "error": (
                    f"{weekday_name} is a weekend. "
                    + _window_rule_message()
                ),
            }
        return {"valid": True, "value": parsed_date, "error": None}

    if step_name == "time":
        normalised = value.strip()
        if normalised in APPOINTMENT_TIME_SLOTS:
            return {"valid": True, "value": normalised, "error": None}
        # Accept case / whitespace variations
        for slot in APPOINTMENT_TIME_SLOTS:
            if normalised.upper().replace(" ", "") == slot.upper().replace(" ", ""):
                return {"valid": True, "value": slot, "error": None}
        return {
            "valid": False,
            "value": None,
            "error": "Please pick one of the listed time slots.",
        }

    if step_name == "purpose":
        cleaned = value.strip()
        if len(cleaned) < 2:
            return {
                "valid": False,
                "value": None,
                "error": "Please share a brief banking-related purpose.",
            }
        return {"valid": True, "value": cleaned, "error": None}

    return {
        "valid": False,
        "value": None,
        "error": "Unknown step validation.",
    }


# ----------------------------------------------------------------------
# UI accessors
# ----------------------------------------------------------------------

def get_step_prompt(step_name: str) -> str:
    """Return the user-visible prompt for a step (empty if unknown)."""
    step = APPOINTMENT_STEPS.get(step_name)
    return step.user_prompt if step else ""


def get_next_step(step_name: str) -> str | None:
    """Return the name of the step that follows `step_name`, or None."""
    step = APPOINTMENT_STEPS.get(step_name)
    return step.next_step if step else None


# ----------------------------------------------------------------------
# One-shot extraction + "first missing step" helpers
# ----------------------------------------------------------------------

# Maps a step name to the draft dict key it writes to.
STEP_FIELDS = {
    "branch": "branch_name",
    "date": "appointment_date",
    "purpose": "purpose",
    "time": "time",
}


def first_missing_step(draft: dict) -> str | None:
    """Return the first step (in branch → date → purpose → time order)
    whose field isn't yet filled in `draft`. Returns None when all four
    are present — the caller can book immediately in that case."""
    for step_name in APPOINTMENT_STEPS:
        field = STEP_FIELDS[step_name]
        if not draft.get(field):
            return step_name
    return None


_EXTRACTION_SYSTEM = (
    "You are an extractor for a Bank of America branch-appointment "
    "scheduling flow. The user may have given some, all, or none of the "
    "fields in a single sentence. Pull out whatever is mentioned, "
    "canonicalise it, and leave missing fields null.\n\n"
    "FIELDS:\n"
    "- branch: one of exactly these (em-dashes intentional): "
    "{branches}. Accept partial matches by city or landmark. Return the "
    "full canonical branch string, or null if the user did not pick a "
    "branch.\n"
    "- date: a FUTURE calendar date for the appointment. Accept keywords "
    "(tomorrow, weekday names, 'next monday', etc.) and dates like "
    "'28 Nov', '28 Nov 2026', '2026-11-28', '28/11/2026'. Minimum is "
    "TOMORROW — reject today. Maximum is ONE CALENDAR MONTH from today "
    "(latest allowed = {max_date}) — reject anything further. Reject "
    "Saturdays and Sundays (branches closed weekends). Short dates like "
    "'3 Nov' assume the current year only — do NOT roll to next year; "
    "if the current-year interpretation is in the past, return null. "
    "Reject bare integers like '1', '2', '-3', '-30'. Today is {today}. "
    "Return as ISO YYYY-MM-DD, or null.\n"
    "- time: one of exactly: {times}. Accept word forms ('three pm', "
    "'noon', '14:00', 'ten AM'). Reject 1 PM (lunch break), half-hours, "
    "and times outside 10 AM-4 PM. Return the canonical slot or null.\n"
    "- purpose: a BANKING-RELATED reason for visiting (open account, "
    "apply for loan, cash deposit, card issue, cheque book, KYC, locker, "
    "etc.). Non-banking purposes (meeting a friend, shopping, sight-"
    "seeing, weather) are null. Phrases like 'schedule appointment' or "
    "'visit the branch' are NOT purposes — they are the intent. "
    "Navigation / meta-commands like 'change branch', 'change the "
    "branch', 'change date', 'change time', 'restart', 'start over', "
    "'go back', 'cancel', 'edit', 'undo' are NOT purposes — set purpose "
    "to null for these. Vague replies like 'general enquiry', "
    "'something', 'enquiry' are too generic — also null. "
    "Return a short cleaned version of the user's purpose, or null.\n\n"
    "Return ONLY a JSON object with this exact schema:\n"
    "{{\"branch\": <string|null>, \"date\": <YYYY-MM-DD|null>, "
    "\"time\": <string|null>, \"purpose\": <string|null>}}\n"
    "Do not invent values. Do not add prose. Do not use code fences."
)


def extract_appointment_fields(user_query: str) -> dict:
    """Pull out branch / date / time / purpose from a single user utterance.

    Returns a dict containing only the fields that were mentioned AND
    survived validation. Possible keys:
        branch_name       (str)
        appointment_date  (datetime, timezone-aware, midnight UTC)
        time              (str — one of APPOINTMENT_TIME_SLOTS)
        purpose           (str)
    Missing keys mean the field wasn't mentioned or didn't validate.
    """
    out = _run_extractor(user_query)
    # LLMs occasionally return all-null JSON even when fields are present.
    # One retry with a slightly stronger instruction salvages most of them.
    if not out:
        out = _run_extractor(user_query, retry=True)

    # Python safety net: if the LLM missed the branch or time but the
    # user clearly named a city or a numeric time, catch it here.
    if "branch_name" not in out:
        fallback_branch = _fast_match_branch(user_query)
        if fallback_branch:
            out["branch_name"] = fallback_branch
    if "time" not in out:
        # Scan every token for a time-like pattern.
        for token in re.findall(r"\d{1,2}\s*(?:am|pm|a\.m|p\.m)?", user_query, re.IGNORECASE):
            fallback_time = _fast_match_time(token)
            if fallback_time:
                out["time"] = fallback_time
                break
    return out


def _run_extractor(user_query: str, retry: bool = False) -> dict:
    today_utc = datetime.now(timezone.utc)
    today_str = today_utc.strftime("%Y-%m-%d (a %A)")
    max_date_str = _max_bookable_date(today_utc).strftime("%Y-%m-%d (a %A)")
    system_prompt = _EXTRACTION_SYSTEM.format(
        branches=_BRANCH_LIST,
        times=_TIME_LIST,
        today=today_str,
        max_date=max_date_str,
    )
    if retry:
        system_prompt += (
            "\n\nIMPORTANT: The previous attempt missed fields. Read the "
            "utterance word by word. If a city name (Mumbai, Delhi, "
            "Bangalore, Chennai, Hyderabad, Pune) or a landmark "
            "(BKC, Connaught, MG Road, T Nagar, Banjara Hills, Koregaon) "
            "appears, set `branch`. If a date keyword or formatted date "
            "appears, set `date`. If a time or 'am'/'pm' or number word "
            "appears, set `time`. If a banking activity is named, set "
            "`purpose`. Only leave a field null if truly absent."
        )
    user_prompt = f"Utterance: {user_query}"

    try:
        raw = chat_simple(
            system_prompt, user_prompt,
            temperature=0.0, max_tokens=300,
        )
    except Exception:
        return {}

    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}

    out: dict = {}
    pairs = [
        ("branch", "branch", "branch_name"),
        ("date", "date", "appointment_date"),
        ("time", "time", "time"),
        ("purpose", "purpose", "purpose"),
    ]
    for llm_key, step_name, draft_key in pairs:
        value = parsed.get(llm_key)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        result = _post_validate(
            step_name,
            {"valid": True, "value": value, "error": None},
        )
        if result["valid"]:
            out[draft_key] = result["value"]
    return out

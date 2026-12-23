import bcrypt
import hmac
import random
from app.config import DEMO_OTP
from app.database.mongodb import db
from datetime import datetime, timedelta, timezone
import uuid
import time


# --------------------------------------------------
# BRANCH APPOINTMENT CONFIGURATION
# --------------------------------------------------

BOA_BRANCHES = [
    "Mumbai – Bandra Kurla Complex Branch",
    "Delhi – Connaught Place Branch",
    "Bangalore – MG Road Branch",
    "Chennai – T Nagar Branch",
    "Hyderabad – Banjara Hills Branch",
    "Pune – Koregaon Park Branch",
]

APPOINTMENT_TIME_SLOTS = [
    "10:00 AM",
    "11:00 AM",
    "12:00 PM",
    # 1:00 PM is lunch break — intentionally omitted.
    "2:00 PM",
    "3:00 PM",
    "4:00 PM",
]

# Branches open 10 AM to 4 PM. 1 PM to 2 PM is lunch, so no 1 PM slot.
BRANCH_OPEN_HOUR = 10
BRANCH_CLOSE_HOUR = 16  # 4 PM — last slot starts here
LUNCH_BREAK_HOUR = 13   # 1 PM — this slot is disallowed

def verify_account_password(account_number: str, password: str) -> bool:
    account = db["accounts"].find_one({
        "account_number": account_number
    })

    if not account:
        return False

    stored_hash = account["password_hash"]

    return bcrypt.checkpw(
        password.encode("utf-8"),
        stored_hash.encode("utf-8")
    )

def get_account_details(account_number: str):
    account = db["accounts"].find_one(
        {"account_number": account_number},
        {"_id": 0, "password_hash": 0}
    )

    if not account:
        return None

    return account

def get_account_balance(account_number: str):
    account = db["accounts"].find_one(
        {"account_number": account_number},
        {
         "_id": 0,
        "balance": 1,
        "account_number": 1,
        "account_type": 1
        }
    )

    if not account:
        return None

    return account

def get_recent_transactions(account_number: str, limit: int = 5):
    transactions = db["transactions"].find(
        {"account_number": account_number},
        {"_id": 0}
    ).sort("transaction_date", -1).limit(limit)

    return list(transactions)

def get_account_statement(account_number: str):
    transactions = db["transactions"].find(
        {"account_number": account_number},
        {"_id": 0}
    ).sort("transaction_date", -1)

    return list(transactions)

def request_cheque_book(
    account_number: str,
    cheque_count: int = 25,
    op_id: str | None = None,
):
    """Insert a cheque-book request row.

    `op_id` is optional and additive: when the LangGraph pipeline passes
    one, it is embedded in the insert document so the partial-filter
    unique index `{op_id: 1}` on `cheque_requests` makes retries safe.
    Existing (non-LangGraph) callers do not pass `op_id` and are unaffected.
    """
    account = db["accounts"].find_one({
        "account_number": account_number
    })

    if not account:
        return None

    request = {
        "request_id": str(uuid.uuid4()),
        "account_number": account_number,
        "request_type": "Cheque Book",
        "status": "Pending",
        "request_date": datetime.now(timezone.utc),
        "cheque_count": cheque_count
    }
    if op_id:
        request["op_id"] = op_id

    db["cheque_requests"].insert_one(request)

    request.pop("_id", None)

    return request

def get_cheque_request_status(request_id: str, account_number: str):
    request = db["cheque_requests"].find_one(
        {
            "request_id": request_id,
            "account_number": account_number
        },
        {"_id": 0}
    )

    return request


def schedule_appointment(
    account_number: str,
    branch_name: str,
    appointment_date: datetime,
    appointment_time: str,
    purpose: str,
    op_id: str | None = None,
):
    """Book a branch appointment with a user-supplied date, time, and purpose.

    appointment_date: datetime for the visit day (time-of-day ignored —
        it's normalised to midnight UTC).
    appointment_time: must be one of APPOINTMENT_TIME_SLOTS.
    purpose: free-text reason supplied by the customer.
    op_id: optional. When the LangGraph pipeline passes one, it is
        embedded in the insert document so the partial-filter unique
        index `{op_id: 1}` on `appointments` makes retries safe. Existing
        (non-LangGraph) callers do not pass `op_id` and are unaffected.

    Returns the saved appointment (without the Mongo _id) or None if the
    account isn't found or the time slot isn't allowed.
    """
    if appointment_time not in APPOINTMENT_TIME_SLOTS:
        return None

    account = db["accounts"].find_one({"account_number": account_number})
    if not account:
        return None

    now = datetime.now(timezone.utc)
    normalised_date = appointment_date.replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    if normalised_date.tzinfo is None:
        normalised_date = normalised_date.replace(tzinfo=timezone.utc)

    appointment = {
        "appointment_id": str(uuid.uuid4()),
        "account_number": account_number,
        "customer_id": account.get("customer_id"),
        "account_holder": account.get("account_holder"),
        "branch_name": branch_name,
        "appointment_date": normalised_date,
        "appointment_time": appointment_time,
        "purpose": purpose,
        "status": "Scheduled",
        "created_at": now,
    }
    if op_id:
        appointment["op_id"] = op_id

    db["appointments"].insert_one(appointment)
    appointment.pop("_id", None)
    return appointment


def get_customer_appointments(customer_id: str, limit: int = 10):
    """List the latest appointments for all accounts under a customer."""
    return list(
        db["appointments"]
        .find({"customer_id": customer_id}, {"_id": 0})
        .sort("appointment_date", -1)
        .limit(limit)
    )


#sessin based authentication
# Temporary server-side authentication storage
authenticated_sessions = {}

AUTH_TIMEOUT = 300  # 5 minutes


def authenticate_session(session_id: str, account_number: str, password: str):
    if not verify_account_password(account_number, password):
        return False

    authenticated_sessions[session_id] = {
        "account_number": account_number,
        "authenticated_at": time.time()
    }

    return True


def is_session_authenticated(session_id: str, account_number: str):
    session = authenticated_sessions.get(session_id)

    if not session:
        return False

    if session["account_number"] != account_number:
        return False

    if time.time() - session["authenticated_at"] > AUTH_TIMEOUT:
        authenticated_sessions.pop(session_id, None)
        return False

    return True


def logout_session(session_id: str):
    authenticated_sessions.pop(session_id, None)
    return True


# --------------------------------------------------
# CUSTOMER-LEVEL OTP AUTHENTICATION
# --------------------------------------------------

customer_authenticated_sessions = {}

CUSTOMER_AUTH_TIMEOUT = 1800  # 30 minutes


def normalize_phone(phone: str) -> str:
    """Normalize Indian mobile numbers for comparison."""
    digits = "".join(char for char in str(phone) if char.isdigit())

    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]

    return digits


def get_customer_by_phone(phone: str):
    """Find a customer using their registered mobile number."""

    normalized_phone = normalize_phone(phone)

    if len(normalized_phone) != 10:
        return None

    matching_accounts = []

    for account in db["accounts"].find(
        {"phone": {"$exists": True}}
    ):
        if normalize_phone(account.get("phone", "")) == normalized_phone:
            matching_accounts.append(account)

    if not matching_accounts:
        return None

    customer_ids = {
        account.get("customer_id")
        for account in matching_accounts
    }

    if len(customer_ids) != 1 or None in customer_ids:
        return None

    first_account = matching_accounts[0]

    return {
        "customer_id": first_account["customer_id"],
        "account_holder": first_account.get(
            "account_holder", "Customer"
        )
    }


def get_customer_accounts(customer_id: str):
    """Return all accounts belonging to one authenticated customer."""

    accounts = list(
        db["accounts"].find(
            {"customer_id": customer_id},
            {
                "_id": 0,
                "password_hash": 0
            }
        )
    )

    account_order = {
        "Savings": 1,
        "Current": 2,
        "Salary": 3
    }

    accounts.sort(
        key=lambda account: account_order.get(
            account.get("account_type"), 99
        )
    )

    return accounts


def authenticate_customer_session(
    session_id: str,
    phone: str,
    otp: str
):
    """Authenticate a customer using registered mobile and demo OTP."""

    customer = get_customer_by_phone(phone)

    if not customer:
        return None

    if not DEMO_OTP:
        return None

    if not hmac.compare_digest(str(otp), str(DEMO_OTP)):
        return None

    customer_id = customer["customer_id"]

    accounts = get_customer_accounts(customer_id)

    if len(accounts) != 3:
        return None

    customer_authenticated_sessions[session_id] = {
        "customer_id": customer_id,
        "authenticated_at": time.time()
    }

    return {
        "customer_id": customer_id,
        "account_holder": customer["account_holder"],
        "accounts": accounts
    }


def is_customer_session_authenticated(
    session_id: str,
    customer_id: str = None
):
    """Check whether a customer session is authenticated."""

    session = customer_authenticated_sessions.get(session_id)

    if not session:
        return False

    if customer_id and session["customer_id"] != customer_id:
        return False

    if time.time() - session["authenticated_at"] > CUSTOMER_AUTH_TIMEOUT:
        customer_authenticated_sessions.pop(session_id, None)
        return False

    return True


def is_customer_account_accessible(
    session_id: str,
    account_number: str
):
    """Ensure selected account belongs to authenticated customer."""

    session = customer_authenticated_sessions.get(session_id)

    if not session:
        return False

    if not is_customer_session_authenticated(
        session_id,
        session["customer_id"]
    ):
        return False

    return db["accounts"].find_one({
        "account_number": account_number,
        "customer_id": session["customer_id"]
    }) is not None


def logout_customer_session(session_id: str):
    """Remove customer authentication from the session."""

    customer_authenticated_sessions.pop(session_id, None)
    return True

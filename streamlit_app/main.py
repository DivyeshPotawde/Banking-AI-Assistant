
import sys
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.chatbot.unified_chatbot import get_chatbot_response
from app.chatbot.chat_history import (
    create_session_id,
    get_chat_history,
    save_message
)
from app.services.auth_service import (
    authenticate_session,
    get_account_details,
    logout_session,
    is_session_authenticated,
    request_cheque_book,
    get_cheque_request_status,
    authenticate_customer_session,
    is_customer_session_authenticated,
    is_customer_account_accessible,
    logout_customer_session,
    schedule_appointment,
    BOA_BRANCHES,
    APPOINTMENT_TIME_SLOTS,
    get_customer_by_phone,
)

from app.services.appointment_flow import (
    validate_appointment_input,
    get_step_prompt,
    get_next_step,
    extract_appointment_fields,
    first_missing_step,
    STEP_FIELDS,
)
from app.rag.document_loader import load_document
from app.rag.text_splitter import split_documents
from app.rag.vector_store import replace_document_chunks
from app.database.mongodb import db

# Custom RAG pipeline (parallel to LangChain) — imports kept lazy inside
# handlers where possible to avoid loading heavy ML deps at Streamlit startup.
from app.custom_rag.rag_pipeline import (
    ingest_source as custom_ingest_source,
    get_response as custom_get_response,
    delete_source as custom_delete_source,
    CHEQUE_BOOK_SIGNAL as CUSTOM_CHEQUE_BOOK_SIGNAL,
    APPOINTMENT_SIGNAL as CUSTOM_APPOINTMENT_SIGNAL,
)

# LangGraph pipeline — third toggle option. Imports are kept lightweight;
# the heavy work (graph compile, ML model load) happens on first run_turn
# and is cached process-wide by `app.langgraph_chatbot.checkpointer`.
from app.langgraph_chatbot import runner as langgraph_runner
from app.langgraph_chatbot.config import PIPELINE_TAG as LANGGRAPH_PIPELINE


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Bank of America Chatbot",
    page_icon="🏦",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM THEME
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f4f6fa;
    color: #172b4d;
    font-family: Arial, sans-serif;
}

[data-testid="stAppViewContainer"] {
    background-color: #f4f6fa;
}

[data-testid="stHeader"] {
    background-color: rgba(244,246,250,0.95);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #09264b, #123d70);
    border-right: 3px solid #d71920;
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

section[data-testid="stSidebar"] * {
    color: white;
}

section[data-testid="stSidebar"] .stRadio label {
    background: rgba(255,255,255,0.08);
    padding: 12px 14px;
    border-radius: 9px;
    margin-bottom: 9px;
    font-size: 15px;
    font-weight: 600;
}

section[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255,255,255,0.20);
}

h1 {
    color: #09264b !important;
    font-size: 2.1rem !important;
    font-weight: 750 !important;
}

h2, h3 {
    color: #123d70 !important;
    font-weight: 650 !important;
}

.stApp p,
.stApp label,
.stApp .stMarkdown {
    color: #26364d;
}

.stApp [data-testid="stWidgetLabel"] p {
    color: #17365d !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

.stApp input,
.stApp textarea,
.stApp [data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #172b4d !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 8px !important;
}

.stApp input::placeholder,
.stApp textarea::placeholder {
    color: #64748b !important;
}

.stNumberInput button {
    background-color: #eaf0f8 !important;
    color: #123d70 !important;
    border: 1px solid #cbd5e1 !important;
}

.stButton > button {
    background-color: #d71920;
    color: white !important;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    min-height: 42px;
    font-size: 14px;
    font-weight: 650;
}

.stButton > button:hover {
    background-color: #ad1018;
    color: white !important;
    border: none;
}

[data-testid="stFileUploader"] {
    background-color: #ffffff;
    border: 1.5px dashed #9aabc2;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stFileUploader"] section {
    background-color: #f8fafc;
}

[data-testid="stFileUploader"] * {
    color: #172b4d !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #dce3ed;
    border-radius: 12px;
}

div[data-testid="stExpander"] {
    border-radius: 10px;
    border: 1px solid #dce3ed;
    background: #ffffff;
}

[data-testid="stChatMessage"] {
    background-color: #ffffff;
    border: 1px solid #e0e6ef;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stChatInput"] {
    background-color: #ffffff;
    border-radius: 12px;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

.stCaption {
    color: #64748b !important;
}

/* Improve readability of ONLY the three sidebar navigation options. */
section[data-testid="stSidebar"] div[data-testid="stRadio"] label,
section[data-testid="stSidebar"] div[data-testid="stRadio"] label p,
section[data-testid="stSidebar"] div[data-testid="stRadio"] label span {
    color: #ffffff !important;
    font-weight: 700 !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("Bank of America Chatbot")
st.caption("Your intelligent digital banking assistant")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = create_session_id()

if "show_login_page" not in st.session_state:
    st.session_state.show_login_page = False

if "messages" not in st.session_state:
    st.session_state.messages = []

if "account_number" not in st.session_state:
    st.session_state.account_number = None

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "customer_id" not in st.session_state:
    st.session_state.customer_id = None

if "customer_accounts" not in st.session_state:
    st.session_state.customer_accounts = []

if "otp_mobile" not in st.session_state:
    st.session_state.otp_mobile = None

if "auth_step" not in st.session_state:
    st.session_state.auth_step = None

if "pending_account_question" not in st.session_state:
    st.session_state.pending_account_question = None
if "selected_account_number" not in st.session_state:
    st.session_state.selected_account_number = None
    st.session_state.previous_chat_account_number = None

if "previous_chat_account_number" not in st.session_state:
    st.session_state.previous_chat_account_number = None
    
if "pending_cheque_request" not in st.session_state:
    st.session_state.pending_cheque_request = None

if "awaiting_cheque_account_selection" not in st.session_state:
    st.session_state.awaiting_cheque_account_selection = None

if "awaiting_cheque_status_id" not in st.session_state:
    st.session_state.awaiting_cheque_status_id = False

if "appointment_draft" not in st.session_state:
    # Holds the in-progress multi-step appointment flow.
    # Shape: {session_id, step: "branch"|"date"|"purpose"|"time",
    #         branch_name?, appointment_date?, purpose?}
    st.session_state.appointment_draft = None

# In-chat login flow state. Replaces the form-based auth_step state machine
# so credentials are entered in the chat itself and get persisted to the
# conversations collection like every other message.
if "awaiting_login_mobile" not in st.session_state:
    st.session_state.awaiting_login_mobile = False

if "awaiting_login_otp" not in st.session_state:
    st.session_state.awaiting_login_otp = None

if "awaiting_login_account_select" not in st.session_state:
    st.session_state.awaiting_login_account_select = False

# LangGraph-only: holds the current interrupt payload (if any) so the
# next user message can be resumed into the paused graph instead of
# starting a fresh turn.
if "langgraph_pending_interrupt" not in st.session_state:
    st.session_state.langgraph_pending_interrupt = None

if "open_chat_after_history" not in st.session_state:
    st.session_state.open_chat_after_history = False

# Set the navigation value before the radio widget is created.
if st.session_state.open_chat_after_history:
    st.session_state.navigation = "💬  Chat"
    st.session_state.open_chat_after_history = False

if "navigation" not in st.session_state:
    st.session_state.navigation = "📤  Upload Documents"

# --------------------------------------------------
# PIPELINE TOGGLES (LangChain vs Custom RAG)
# --------------------------------------------------
# These two state keys drive the two switch controls: one in the Upload
# section and one in the Chat section. Chat history is also filtered by
# `chat_pipeline` so the two conversation threads stay fully separate.

if "ingest_pipeline" not in st.session_state:
    st.session_state.ingest_pipeline = "langchain"

if "chat_pipeline" not in st.session_state:
    st.session_state.chat_pipeline = "langchain"

if "previous_chat_pipeline" not in st.session_state:
    st.session_state.previous_chat_pipeline = st.session_state.chat_pipeline


# --------------------------------------------------
# CHEQUE BOOK REQUEST HELPERS
# --------------------------------------------------

def is_cheque_request_intent(question: str) -> bool:
    text = question.lower()
    has_cheque_book = re.search(
        r"\b(cheque\s*book|check\s*book|checkbook)\b", text
    )
    has_action = re.search(
        r"\b(request|order|apply|get|need|want)\b", text
    )
    has_status = re.search(
        r"\b(status|track|tracking|reference)\b", text
    )
    return bool(has_cheque_book and has_action and not has_status)


def is_cheque_status_intent(question: str) -> bool:
    text = question.lower()
    has_cheque = re.search(r"\b(cheque|check)\b", text)
    has_status = re.search(r"\b(status|track|tracking)\b", text)
    return bool(has_cheque and has_status)


GREETING_RE = re.compile(
    r"^\s*(hi+|hello+|hey+|hola|yo|"
    r"hi\s+there|hello\s+there|hey\s+there|"
    r"good\s+(morning|afternoon|evening|day)|"
    r"greetings|namaste)"
    r"[\s!,.?]*$",
    re.IGNORECASE,
)

GREETING_RESPONSE = (
    "Hi, I am Bank of America GenAI chatbot. How can I help you?"
)


def is_greeting(question: str) -> bool:
    """True only when the whole message is a greeting (no trailing content)."""
    return bool(GREETING_RE.match(question or ""))


def is_appointment_request_intent(question: str) -> bool:
    text = question.lower()
    # Never collide with cheque-book flow (both can contain "book").
    if re.search(r"cheque\s*book|check\s*book|checkbook", text):
        return False
    has_appointment_word = re.search(r"\b(appointment|meeting)\b", text)
    wants_branch_visit = re.search(
        r"\b(visit|book|schedule)\b", text
    ) and re.search(r"\bbranch\b", text)
    return bool(has_appointment_word or wants_branch_visit)


# The appointment flow is driven by LLM-validated per-step rules living
# in app/services/appointment_flow.py. Each step there has a user-visible
# `user_prompt` and a hidden `llm_description` that tells the LLM exactly
# what to accept and how to canonicalise it.

def _format_known_fields(draft: dict) -> str:
    """Build a short acknowledgement of fields already captured in the draft."""
    parts = []
    if draft.get("branch_name"):
        parts.append(f"**Branch:** {draft['branch_name']}")
    if draft.get("appointment_date"):
        parts.append(
            f"**Date:** {draft['appointment_date'].strftime('%A, %d %b %Y')}"
        )
    if draft.get("purpose"):
        parts.append(f"**Purpose:** {draft['purpose']}")
    if draft.get("time"):
        parts.append(f"**Time:** {draft['time']}")
    if not parts:
        return ""
    return "Got it so far:\n\n" + "\n\n".join(parts) + "\n\n"


def _schedule_from_draft(draft: dict) -> str:
    """Create the appointment from a fully-populated draft and return the
    user-facing confirmation message."""
    appointment = schedule_appointment(
        st.session_state.account_number,
        draft["branch_name"],
        draft["appointment_date"],
        draft["time"],
        draft["purpose"],
    )
    if not appointment:
        return (
            "I could not schedule your appointment. "
            "Please try again in a few minutes."
        )
    date_str = draft["appointment_date"].strftime("%A, %d %b %Y")
    return (
        "Your branch appointment has been scheduled successfully.\n\n"
        f"**Branch:** {appointment['branch_name']}\n\n"
        f"**Date:** {date_str}\n\n"
        f"**Time:** {appointment['appointment_time']}\n\n"
        f"**Purpose:** {appointment['purpose']}\n\n"
        f"**Appointment ID:** `{appointment['appointment_id']}`\n\n"
        "Please arrive 10 minutes early and bring a valid "
        "government-issued ID."
    )


def _start_appointment_flow(initial_question: str) -> str:
    """Kick off the appointment flow. Attempts one-shot extraction from
    `initial_question`; schedules directly if all four fields are
    present, otherwise seeds the draft and prompts for the first missing
    field.
    """
    extracted = extract_appointment_fields(initial_question)
    draft = {
        "session_id": st.session_state.session_id,
        **extracted,
    }
    missing = first_missing_step(draft)

    if missing is None:
        # All four fields given up front — book immediately.
        st.session_state.appointment_draft = None
        return _schedule_from_draft(draft)

    draft["step"] = missing
    st.session_state.appointment_draft = draft
    ack = _format_known_fields(draft)
    return ack + get_step_prompt(missing)


def is_confirmation(question: str) -> bool:
    text = " ".join(re.sub(r"[^a-z\s]", " ", question.lower()).split())
    return text in {
        "yes", "y", "confirm", "confirmed", "proceed",
        "yes please", "i confirm", "okay", "ok", "sure",
        "go ahead", "do it", "place the request"
    }


def is_cancellation(question: str) -> bool:
    text = " ".join(re.sub(r"[^a-z\s]", " ", question.lower()).split())
    return text in {
        "no", "n", "cancel", "no cancel", "no cancel it", "cancel it",
        "no thanks", "dont proceed", "do not proceed",
        "stop", "never mind", "nevermind"
    }


def save_deterministic_exchange(
    question: str,
    answer: str,
    turn_id: str | None = None,
) -> None:
    """Save a UI-handled exchange without sending it to the LLM.

    When `turn_id` is provided, the (turn_id, role) partial-unique index
    on `conversations` makes repeated saves of the same exchange a
    no-op (DuplicateKeyError propagates — callers can catch it or just
    rely on the index to protect against duplicates).
    """
    session_id = st.session_state.session_id
    account_number = st.session_state.account_number
    pipeline = st.session_state.get("chat_pipeline", "langchain")

    save_message(
        session_id, "user", question, account_number,
        pipeline=pipeline, turn_id=turn_id,
    )
    save_message(
        session_id, "assistant", answer, account_number,
        pipeline=pipeline, turn_id=turn_id,
    )

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


def _active_account_type() -> str | None:
    """Return the account_type string for the currently-selected account."""
    acc_num = st.session_state.get("account_number")
    if not acc_num:
        return None
    for a in st.session_state.get("customer_accounts") or []:
        if a.get("account_number") == acc_num:
            return a.get("account_type")
    return None


def _handle_langgraph_turn(question: str) -> tuple[str, bool]:
    """Route one user turn through the LangGraph pipeline.

    Returns `(answer, skip_user_save)`. If the pipeline pauses for
    login, `skip_user_save=True` so the original question replays
    after the OTP flow completes without being saved twice.

    The LangGraph auth gate re-validates `is_customer_account_accessible`
    inside the graph, so this function never trusts the Streamlit
    session_state alone when the graph actually performs a protected
    action.
    """
    session_id = st.session_state.session_id
    pending = st.session_state.get("langgraph_pending_interrupt")

    # Case 1: pending interrupt is a login_required and the user has
    # just finished the OTP flow. Resume the graph with the safe
    # identity payload — the graph re-verifies ownership before acting.
    if pending and pending.get("kind") == "login_required":
        if st.session_state.authenticated and st.session_state.account_number:
            payload = {
                "customer_id": st.session_state.customer_id,
                "selected_account_number": st.session_state.account_number,
                "account_type": _active_account_type(),
                "customer_accounts": st.session_state.customer_accounts,
            }
            try:
                result = langgraph_runner.resume(session_id, auth_payload=payload)
            except Exception as exc:
                st.session_state.langgraph_pending_interrupt = None
                return (
                    f"Something went wrong while resuming the request: "
                    f"{type(exc).__name__}. Please try again.",
                    False,
                )
            ir = result.get("interrupt")
            st.session_state.langgraph_pending_interrupt = ir
            if ir:
                # The graph paused again (e.g. appointment flow started
                # after login) — render the new interrupt prompt.
                return (
                    ir.get("prompt")
                    or ir.get("message")
                    or "Please follow the next step.",
                    False,
                )
            return (result.get("final_answer") or "", False)

        # Login wasn't actually completed — leave the pending in place.
        return (
            "Please finish signing in so I can continue.",
            False,
        )

    # Case 2: pending interrupt is a cheque-book confirmation. Interpret
    # the user's reply as Yes / No.
    if pending and pending.get("kind") == "cheque_book_confirm":
        if is_cancellation(question):
            approval = False
        elif is_confirmation(question):
            approval = True
        else:
            return (
                "Please reply **Yes** to confirm the cheque-book request "
                "or **No** to cancel it.",
                False,
            )
        try:
            result = langgraph_runner.resume(session_id, approval=approval)
        except Exception as exc:
            st.session_state.langgraph_pending_interrupt = None
            return (
                f"Something went wrong: {type(exc).__name__}. "
                "Please try again.",
                False,
            )
        st.session_state.langgraph_pending_interrupt = result.get("interrupt")
        return (result.get("final_answer") or "", False)

    # Case 3: pending interrupt is an appointment step. Forward the
    # user's reply as `user_reply` into the graph, or cancel outright.
    if pending and pending.get("kind") == "appointment_step":
        if is_cancellation(question):
            try:
                langgraph_runner.clear_thread(session_id)
            except Exception as _exc:
                print(f"clear_thread warning: {_exc}")
            st.session_state.langgraph_pending_interrupt = None
            return (
                "Your appointment request has been cancelled. "
                "No appointment was created.",
                False,
            )
        try:
            result = langgraph_runner.resume(session_id, user_reply=question)
        except Exception as exc:
            st.session_state.langgraph_pending_interrupt = None
            return (
                f"Something went wrong: {type(exc).__name__}. "
                "Please try again.",
                False,
            )
        ir = result.get("interrupt")
        st.session_state.langgraph_pending_interrupt = ir
        if ir:
            return (
                ir.get("prompt") or ir.get("message") or "...",
                False,
            )
        return (result.get("final_answer") or "", False)

    # Case 4: no pending interrupt — fresh turn.
    try:
        active_account = (
            st.session_state.account_number
            if st.session_state.authenticated else None
        )
        result = langgraph_runner.run_turn(
            session_id,
            question,
            customer_id=(
                st.session_state.customer_id
                if st.session_state.authenticated else None
            ),
            selected_account_number=active_account,
            account_type=_active_account_type() if active_account else None,
            customer_accounts=(
                st.session_state.customer_accounts
                if st.session_state.authenticated else None
            ),
        )
    except Exception as exc:
        return (
            f"Something went wrong: {type(exc).__name__}: {exc}.",
            False,
        )

    ir = result.get("interrupt")
    st.session_state.langgraph_pending_interrupt = ir
    if ir:
        kind = ir.get("kind")
        if kind == "login_required":
            # Kick off the existing Streamlit OTP flow — same path the
            # other two pipelines use when auth is needed.
            st.session_state.pending_account_question = question
            st.session_state.awaiting_login_mobile = True
            return (
                ir.get("message") or (
                    "To continue I need to verify your identity. "
                    "Please enter your registered mobile number."
                ),
                True,
            )
        return (
            ir.get("prompt") or ir.get("message") or "...",
            False,
        )
    return (result.get("final_answer") or "", False)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown("""
<div style="text-align:center; padding: 10px 0 25px;">
    <div style="font-size:42px;">🏦</div>
    <div style="font-size:21px; font-weight:750; color:white;">
        BANK OF AMERICA
    </div>
    <div style="font-size:13px; color:#d7e5f5;">
        DIGITAL BANKING ASSISTANT
    </div>
</div>
<hr style="border:1px solid rgba(255,255,255,0.25);">
""", unsafe_allow_html=True)

st.sidebar.markdown(
    "<p style='font-size:15px;font-weight:700;'>MAIN MENU</p>",
    unsafe_allow_html=True
)

section = st.sidebar.radio(
    "Navigation",
    [
        "📤  Upload Documents",
        "💬  Chat",
        "🕘  Chat History"
    ],
    key="navigation",
    label_visibility="collapsed"
)


# ==================================================
# UPLOAD — CUSTOM RAG RENDERER
# ==================================================

def _render_custom_upload():
    """Custom RAG upload section — docling + crawl4ai + FAISS, no LangChain."""

    st.header("Document Management — Custom RAG")
    st.caption(
        "Ingest files via docling or web pages via crawl4ai into the "
        "custom FAISS vector store."
    )

    with st.container(border=True):

        st.subheader("📁 Upload File or URL")

        # Radio instead of tabs so only one source is ever active.
        # (With tabs, the file_uploader widget kept a stale file across tab
        # switches, which made URL ingests silently fall through to the
        # file branch and never get indexed.)
        source_mode = st.radio(
            "Source Type",
            ["Upload File", "Fetch URL"],
            horizontal=True,
            key="custom_source_mode",
        )

        uploaded_file = None
        url_input = ""

        if source_mode == "Upload File":
            uploaded_file = st.file_uploader(
                "Choose a file",
                type=["pdf", "txt", "docx", "pptx", "html", "md"],
                help="Docling handles PDF, DOCX, PPTX, HTML, MD. "
                     "TXT is read directly.",
                key="custom_file_uploader",
            )
        else:
            url_input = st.text_input(
                "Paste an http(s) URL",
                value="",
                placeholder="https://example.com/article",
                key="custom_url_input",
            )

        st.divider()

        st.subheader("⚙️ Processing Configuration")
        st.caption("Custom chunking strategies — none of them use LangChain.")

        col1, col2 = st.columns(2)
        with col1:
            custom_chunk_size = st.number_input(
                "Chunk Size (characters)",
                min_value=100,
                max_value=5000,
                value=1000,
                step=100,
                key="custom_chunk_size",
            )
        with col2:
            custom_chunk_overlap = st.number_input(
                "Chunk Overlap (characters)",
                min_value=0,
                max_value=4900,
                value=200,
                step=50,
                key="custom_chunk_overlap",
            )

        custom_strategy_options = {
            "Recursive Character": "recursive",
            "Document Structure": "structure",
            "Semantic": "semantic",
            "Length Based": "length",
        }

        col3, col4 = st.columns(2)
        with col3:
            custom_selected_strategy = st.selectbox(
                "Chunking Strategy",
                list(custom_strategy_options.keys()),
                key="custom_strategy_select",
            )
        with col4:
            st.selectbox(
                "Embedding Model",
                ["all-MiniLM-L6-v2 (sentence-transformers, direct)"],
                disabled=True,
                key="custom_embedding_display",
            )

        st.divider()

        if custom_chunk_overlap >= custom_chunk_size:
            st.error("Chunk overlap must be smaller than chunk size.")
            process_disabled = True
        else:
            process_disabled = not (uploaded_file or url_input.strip())

        if st.button(
            "🚀 Process Source",
            disabled=process_disabled,
            use_container_width=True,
            key="custom_process_button",
        ):
            try:
                source_path = None
                source_display = None
                file_hash = None
                skip_ingest = False

                if uploaded_file:
                    upload_dir = PROJECT_ROOT / "storage" / "uploads_custom"
                    upload_dir.mkdir(parents=True, exist_ok=True)
                    safe_filename = Path(uploaded_file.name).name
                    file_bytes = uploaded_file.getvalue()
                    file_hash = hashlib.sha256(file_bytes).hexdigest()
                    target = upload_dir / safe_filename
                    target.write_bytes(file_bytes)
                    source_path = str(target)
                    source_display = safe_filename

                    existing = db.documents_custom.find_one({
                        "file_hash": file_hash,
                        "chunking_strategy": custom_strategy_options[
                            custom_selected_strategy
                        ],
                        "chunk_size": int(custom_chunk_size),
                        "chunk_overlap": int(custom_chunk_overlap),
                    })
                    if existing:
                        st.info(
                            "This file was already ingested with the same "
                            "configuration. No duplicate chunks added."
                        )
                        skip_ingest = True
                elif url_input.strip():
                    source_path = url_input.strip()
                    source_display = source_path
                    file_hash = hashlib.sha256(
                        source_path.encode("utf-8")
                    ).hexdigest()
                else:
                    st.warning("Please upload a file or paste a URL.")
                    skip_ingest = True

                if skip_ingest:
                    result = None
                else:
                    with st.spinner(
                        "Ingesting with docling / crawl4ai and indexing to FAISS..."
                    ):
                        result = custom_ingest_source(
                            source_path,
                            strategy=custom_strategy_options[custom_selected_strategy],
                            chunk_size=int(custom_chunk_size),
                            chunk_overlap=int(custom_chunk_overlap),
                        )

                if result is None:
                    pass
                elif result["chunk_count"] == 0:
                    st.warning(
                        "Ingestion produced zero chunks. The source may "
                        "have been empty or unreadable."
                    )
                else:
                    db.documents_custom.update_one(
                        {"source_name": result["source_name"]},
                        {"$set": {
                            "source_name": result["source_name"],
                            "display_name": source_display,
                            "file_hash": file_hash,
                            "page_count": result["page_count"],
                            "chunking_strategy": custom_strategy_options[
                                custom_selected_strategy
                            ],
                            "chunk_size": int(custom_chunk_size),
                            "chunk_overlap": int(custom_chunk_overlap),
                            "embedding_model":
                                "sentence-transformers/all-MiniLM-L6-v2",
                            "chunk_count": result["chunk_count"],
                            "source_type":
                                "url" if source_path.startswith("http") else "file",
                        }},
                        upsert=True,
                    )

                    st.success(
                        f"Source processed successfully. "
                        f"{result['chunk_count']} chunks stored in FAISS."
                    )
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Total Chunks", result["chunk_count"])
                    s2.metric("Pages / Units", result["page_count"])
                    s3.metric("Chunk Size", int(custom_chunk_size))

            except Exception as error:
                st.error(f"Custom ingestion failed: {error}")

    # ---- custom document list ----
    st.divider()
    st.subheader("📚 Ingested Sources (Custom RAG)")
    st.caption(
        "Everything indexed via docling / crawl4ai into the custom FAISS store."
    )

    custom_docs = list(
        db.documents_custom.find(
            {},
            {"_id": 0}
        ).sort("source_name", 1)
    )

    if "custom_delete_pending" not in st.session_state:
        st.session_state.custom_delete_pending = None

    if custom_docs:
        st.caption(f"Total sources: {len(custom_docs)}")
        for doc in custom_docs:
            source_name = doc.get("source_name", "")
            label = doc.get("display_name") or source_name or "Unknown"
            icon = "🌐" if doc.get("source_type") == "url" else "📄"
            with st.expander(f"{icon} {label}"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Type", (doc.get("source_type") or "file").upper())
                c2.metric("Pages / Units", doc.get("page_count", "N/A"))
                c3.metric("Chunks", doc.get("chunk_count", 0))
                st.write("**Chunking Strategy:**",
                         doc.get("chunking_strategy", "N/A"))
                st.write("**Chunk Size:**", doc.get("chunk_size", "N/A"))
                st.write("**Chunk Overlap:**", doc.get("chunk_overlap", "N/A"))
                st.write("**Embedding Model:**",
                         doc.get("embedding_model", "N/A"))
                st.write("**Source Name (FAISS key):**",
                         f"`{source_name}`")

                st.divider()

                # Two-step delete so no accidental clicks.
                key_safe = hashlib.sha1(
                    source_name.encode("utf-8")
                ).hexdigest()[:10]
                is_pending = (
                    st.session_state.custom_delete_pending == source_name
                )

                if not is_pending:
                    if st.button(
                        "🗑️ Delete this source",
                        key=f"custom_del_init_{key_safe}",
                        help=(
                            "Removes the chunks from FAISS, the registry "
                            "row from Mongo, and the raw uploaded file."
                        ),
                    ):
                        st.session_state.custom_delete_pending = source_name
                        st.rerun()
                else:
                    st.warning(
                        f"Delete **{label}**? This removes its chunks "
                        "from FAISS, its registry row, and (if it was a "
                        "file) the uploaded copy from disk. Cannot be undone."
                    )
                    confirm_col, cancel_col = st.columns(2)
                    if confirm_col.button(
                        "Yes, delete",
                        key=f"custom_del_confirm_{key_safe}",
                        type="primary",
                    ):
                        try:
                            result = custom_delete_source(source_name)
                        except Exception as e:
                            st.error(f"Delete failed: {e}")
                        else:
                            parts = []
                            if result["chunks_removed"]:
                                parts.append(
                                    f"{result['chunks_removed']} chunk(s) removed from FAISS"
                                )
                            if result["metadata_removed"]:
                                parts.append("registry row removed")
                            if result["file_removed"]:
                                parts.append("upload file deleted")
                            if not parts:
                                parts.append("nothing to delete (already gone)")
                            st.success("Deleted — " + ", ".join(parts))
                        st.session_state.custom_delete_pending = None
                        st.rerun()
                    if cancel_col.button(
                        "Cancel",
                        key=f"custom_del_cancel_{key_safe}",
                    ):
                        st.session_state.custom_delete_pending = None
                        st.rerun()
    else:
        st.info(
            "No sources ingested yet. Upload a file or paste a URL above."
        )


# ==================================================
# SECTION 1: UPLOAD DOCUMENTS
# ==================================================

if section == "📤  Upload Documents":

    ingest_choice = st.radio(
        "Ingestion Pipeline",
        ["LangChain", "Custom RAG"],
        horizontal=True,
        key="ingest_pipeline_select",
        index=0 if st.session_state.ingest_pipeline == "langchain" else 1,
    )
    st.session_state.ingest_pipeline = (
        "langchain" if ingest_choice == "LangChain" else "custom"
    )
    st.divider()

    if st.session_state.ingest_pipeline == "custom":
        _render_custom_upload()
        st.stop()

    # Fall through: existing LangChain upload path (unchanged below).

    st.header("Document Management")

    st.caption(
        "Upload and configure your documents for AI-powered search."
    )

    with st.container(border=True):

        st.subheader("📁 Upload Document")

        uploaded_file = st.file_uploader(
            "Choose a PDF or TXT document",
            type=["pdf", "txt"],
            help="Supported formats: PDF and TXT"
        )

        st.divider()

        st.subheader("⚙️ Processing Configuration")

        st.caption(
            "Customize how your document is divided and indexed."
        )

        col1, col2 = st.columns(2)

        with col1:
            chunk_size = st.number_input(
                "Chunk Size (characters)",
                min_value=100,
                max_value=5000,
                value=1000,
                step=100,
                help="Maximum target number of characters in each chunk."
            )

        with col2:
            chunk_overlap = st.number_input(
                "Chunk Overlap (characters)",
                min_value=0,
                max_value=4900,
                value=200,
                step=50,
                help="Number of characters shared between consecutive chunks."
            )

        col3, col4 = st.columns(2)

        strategy_options = {
            "Recursive Character": "recursive",
            "Document Structure": "structure",
            "Semantic": "semantic",
            "Length Based": "length"
        }

        with col3:
            selected_strategy = st.selectbox(
                "Chunking Strategy",
                list(strategy_options.keys())
            )

        with col4:
            embedding_model = st.selectbox(
                "Embedding Model",
                ["all-MiniLM-L6-v2 (Local HuggingFace)"],
                help="Local HuggingFace embedding model."
            )

        st.divider()

        if chunk_overlap >= chunk_size:

            st.error(
                "Chunk overlap must be smaller than chunk size."
            )

        elif uploaded_file:

            if st.button(
                "🚀 Process Document",
                use_container_width=True
            ):

                upload_dir = PROJECT_ROOT / "storage" / "uploads"
                upload_dir.mkdir(parents=True, exist_ok=True)

                safe_filename = Path(uploaded_file.name).name
                file_bytes = uploaded_file.getvalue()

                file_hash = hashlib.sha256(
                    file_bytes
                ).hexdigest()

                file_path = upload_dir / safe_filename

                existing_document = db.documents.find_one({
                    "file_hash": file_hash,
                    "chunking_strategy": selected_strategy,
                    "chunk_size": int(chunk_size),
                    "chunk_overlap": int(chunk_overlap)
                })

                if existing_document:

                    st.info(
                        "This document has already been processed "
                        "with the same configuration. "
                        "No duplicate chunks added."
                    )

                else:

                    try:

                        with st.spinner(
                            "Processing and indexing your document..."
                        ):

                            file_path.write_bytes(file_bytes)

                            documents = load_document(
                                str(file_path)
                            )

                            chunks = split_documents(
                                documents,
                                strategy=strategy_options[
                                    selected_strategy
                                ],
                                chunk_size=int(chunk_size),
                                chunk_overlap=int(chunk_overlap)
                            )

                            if not chunks:

                                st.warning(
                                    "No chunks were generated."
                                )

                            else:

                                count = replace_document_chunks(
                                    chunks,
                                    safe_filename
                                )

                                db.documents.update_one(
                                    {"filename": safe_filename},
                                    {
                                        "$set": {
                                            "filename": safe_filename,
                                            "file_hash": file_hash,
                                            "page_count": len(documents),
                                            "chunking_strategy": selected_strategy,
                                            "chunk_size": int(chunk_size),
                                            "chunk_overlap": int(chunk_overlap),
                                            "embedding_model": embedding_model,
                                            "chunk_count": count
                                        }
                                    },
                                    upsert=True
                                )

                                st.success(
                                    f"Document processed successfully! "
                                    f"{count} chunks stored."
                                )

                                st.write("**Processing Summary**")

                                summary1, summary2, summary3 = st.columns(3)

                                summary1.metric(
                                    "Total Chunks",
                                    count
                                )

                                summary2.metric(
                                    "Total Pages",
                                    len(documents)
                                )

                                summary3.metric(
                                    "Chunk Size",
                                    chunk_size
                                )

                    except Exception as error:

                        st.error(
                            f"Document processing failed: {error}"
                        )

        else:

            st.button(
                "🚀 Process Document",
                disabled=True,
                use_container_width=True
            )

    # ----------------------------------------------
    # UPLOADED DOCUMENTS LIST
    # ----------------------------------------------

    st.divider()

    st.subheader("📚 Uploaded Documents")

    st.caption(
        "View all documents currently indexed for AI-powered search."
    )

    uploaded_documents = list(
        db.documents.find(
            {},
            {
                "_id": 0,
                "filename": 1,
                "chunk_count": 1,
                "page_count": 1,
                "chunking_strategy": 1,
                "chunk_size": 1,
                "chunk_overlap": 1,
                "embedding_model": 1
            }
        ).sort("filename", 1)
    )

    if uploaded_documents:

        st.caption(
            f"Total documents: {len(uploaded_documents)}"
        )

        for document in uploaded_documents:

            filename = document.get(
                "filename",
                "Unknown Document"
            )

            file_type = (
                Path(filename)
                .suffix
                .upper()
                .replace(".", "")
            )

            chunk_count = document.get(
                "chunk_count",
                0
            )

            page_count = document.get(
                "page_count",
                "Not available"
            )

            with st.expander(f"📄 {filename}"):

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "File Type",
                    file_type
                )

                col2.metric(
                    "Pages",
                    page_count
                )

                col3.metric(
                    "Total Chunks",
                    chunk_count
                )

                st.write(
                    "**Chunking Strategy:**",
                    document.get("chunking_strategy", "N/A")
                )

                st.write(
                    "**Chunk Size:**",
                    document.get("chunk_size", "N/A")
                )

                st.write(
                    "**Chunk Overlap:**",
                    document.get("chunk_overlap", "N/A")
                )

                st.write(
                    "**Embedding Model:**",
                    document.get("embedding_model", "N/A")
                )

    else:

        st.info(
            "No documents uploaded yet. "
            "Upload a PDF or TXT file to get started."
        )



# ==================================================
# SECTION 2: CHAT
# ==================================================

elif section == "💬  Chat":

    # ----------------------------------------------
    # PIPELINE TOGGLE (LangChain vs Custom RAG)
    # ----------------------------------------------

    _pipeline_label_to_tag = {
        "LangChain": "langchain",
        "Custom RAG": "custom",
        "LangGraph": "langgraph",
    }
    _pipeline_tag_to_label = {v: k for k, v in _pipeline_label_to_tag.items()}
    _current_tag = st.session_state.chat_pipeline
    _current_label = _pipeline_tag_to_label.get(_current_tag, "LangChain")
    _pipeline_options = list(_pipeline_label_to_tag.keys())
    chat_choice = st.radio(
        "Chat Pipeline",
        _pipeline_options,
        horizontal=True,
        key="chat_pipeline_select",
        index=_pipeline_options.index(_current_label),
    )
    new_chat_pipeline = _pipeline_label_to_tag[chat_choice]

    # When the user switches pipelines, clear the in-memory thread and
    # reload history from MongoDB filtered by the new pipeline.
    if new_chat_pipeline != st.session_state.previous_chat_pipeline:
        # If leaving the LangGraph pipeline, wipe its checkpoint so the
        # next time we return we start a fresh graph thread.
        if st.session_state.previous_chat_pipeline == LANGGRAPH_PIPELINE:
            try:
                langgraph_runner.clear_thread(st.session_state.session_id)
            except Exception as _lg_err:
                print(f"langgraph clear_thread warning: {_lg_err}")
        st.session_state.chat_pipeline = new_chat_pipeline
        st.session_state.previous_chat_pipeline = new_chat_pipeline
        st.session_state.messages = []
        st.session_state.pending_cheque_request = None
        st.session_state.awaiting_cheque_account_selection = None
        st.session_state.awaiting_cheque_status_id = False
        st.session_state.appointment_draft = None
        st.session_state.awaiting_login_mobile = False
        st.session_state.awaiting_login_otp = None
        st.session_state.awaiting_login_account_select = False
        st.session_state.langgraph_pending_interrupt = None

        _reload_account = (
            st.session_state.account_number
            if st.session_state.authenticated
            else None
        )
        _reloaded = get_chat_history(
            st.session_state.session_id,
            limit=50,
            account_number=_reload_account,
            pipeline=new_chat_pipeline,
        )
        st.session_state.messages = [
            {"role": m["role"], "content": m["content"]}
            for m in _reloaded
        ]
        st.rerun()

    st.session_state.chat_pipeline = new_chat_pipeline
    st.caption(
        f"Active pipeline: **{chat_choice}**. "
        "Chat history is kept separate per pipeline."
    )
    st.divider()

    # ----------------------------------------------
    # HELPER: CHECK WHETHER AUTHENTICATION IS NEEDED
    # ----------------------------------------------

    def requires_personal_account_auth(question: str) -> bool:
        text = question.lower()

        # Cheque-book and appointment operations always require authentication.
        if (
            is_cheque_request_intent(question)
            or is_cheque_status_intent(question)
            or is_appointment_request_intent(question)
        ):
            return True

        personal_indicators = re.search(
            r"\b(my|mine|myself|my account|my balance|"
            r"my transactions|my statement|my cheque)\b",
            text
        )

        account_data_request = re.search(
            r"\b(check|show|view|get|tell me|display)\b"
            r".{0,40}\b(balance|transactions?|account details|"
            r"statement|account number)\b",
            text
        )

        direct_account_request = re.search(
            r"\b(balance|transactions?|account details|"
            r"account statement)\b.{0,30}"
            r"\b(account|recent|last|my)\b",
            text
        )

        return bool(
            personal_indicators
            or account_data_request
            or direct_account_request
        )

    # ----------------------------------------------
    # HELPER: PROCESS A QUESTION
    # ----------------------------------------------

    def process_chat_question(question: str) -> None:

        answer = None
        deterministic_response = False
        # When True, the outer save path saves ONLY the assistant side.
        # Used by the auth gate so the user's original question is not
        # duplicated when it gets replayed after login.
        skip_user_save = False

        # -1a. Login step: waiting for mobile number
        if st.session_state.awaiting_login_mobile:
            deterministic_response = True
            cleaned = (question or "").strip()
            if is_cancellation(cleaned):
                st.session_state.awaiting_login_mobile = False
                st.session_state.pending_account_question = None
                answer = (
                    "Login cancelled. Let me know if you'd like to try again."
                )
            else:
                digits = re.sub(r"\D", "", cleaned)
                if len(digits) < 10:
                    answer = (
                        "That doesn't look like a valid mobile number. "
                        "Please enter your 10-digit registered mobile number."
                    )
                elif get_customer_by_phone(cleaned) is None:
                    # Reject up front instead of waiting for the OTP step.
                    answer = (
                        "That mobile number is not registered with Bank "
                        "of America. Please enter your correct registered "
                        "mobile number, or reply `cancel` to abort."
                    )
                else:
                    st.session_state.awaiting_login_mobile = False
                    st.session_state.awaiting_login_otp = {
                        "mobile": cleaned,
                        "attempts": 0,
                    }
                    answer = (
                        "Thanks. Please enter the OTP sent to your mobile "
                        f"number ending in **{digits[-4:]}**."
                    )

        # -1b. Login step: waiting for OTP
        elif st.session_state.awaiting_login_otp:
            deterministic_response = True
            otp_state = st.session_state.awaiting_login_otp
            cleaned = (question or "").strip()
            if is_cancellation(cleaned):
                st.session_state.awaiting_login_otp = None
                st.session_state.pending_account_question = None
                answer = (
                    "Login cancelled. Let me know if you'd like to try again."
                )
            else:
                mobile = otp_state.get("mobile", "")
                customer = authenticate_customer_session(
                    st.session_state.session_id, mobile, cleaned
                )
                if customer:
                    st.session_state.customer_id = customer["customer_id"]
                    st.session_state.customer_accounts = customer["accounts"]
                    st.session_state.authenticated = True
                    st.session_state.awaiting_login_otp = None
                    st.session_state.awaiting_login_account_select = True

                    account_lines = "\n".join(
                        f"- **{a['account_type']}**"
                        for a in customer["accounts"]
                    )
                    answer = (
                        "OTP verified successfully. "
                        f"Welcome, {customer['account_holder']}!\n\n"
                        "Which account would you like to use?\n\n"
                        f"{account_lines}\n\n"
                        "Reply with the account type (for example, "
                        "`Savings`)."
                    )
                else:
                    attempts = int(otp_state.get("attempts", 0)) + 1
                    if attempts >= 3:
                        st.session_state.awaiting_login_otp = None
                        st.session_state.pending_account_question = None
                        answer = (
                            "Too many failed attempts. Please ask your "
                            "question again to restart the login."
                        )
                    else:
                        otp_state["attempts"] = attempts
                        answer = (
                            "Invalid mobile number or OTP. "
                            f"Please try again ({3 - attempts} attempt"
                            f"{'s' if (3 - attempts) != 1 else ''} left)."
                        )

        # -1c. Login step: waiting for account-type selection
        elif st.session_state.awaiting_login_account_select:
            deterministic_response = True
            cleaned = (question or "").strip().lower()
            if is_cancellation(cleaned):
                st.session_state.awaiting_login_account_select = False
                st.session_state.pending_account_question = None
                answer = (
                    "Login cancelled. Let me know if you'd like to try again."
                )
            else:
                matched = next(
                    (
                        a for a in st.session_state.customer_accounts
                        if a["account_type"].lower() == cleaned
                    ),
                    None,
                )
                if matched:
                    # Set account state. selected_account_number is safe to
                    # write here because the welcome-banner selectbox is
                    # suppressed while awaiting_login_account_select is True.
                    st.session_state.account_number = matched["account_number"]
                    st.session_state.selected_account_number = matched["account_number"]
                    st.session_state.previous_chat_account_number = matched["account_number"]
                    st.session_state.awaiting_login_account_select = False

                    answer = (
                        f"You're now logged into your **{matched['account_type']}** "
                        f"account (`{matched['account_number']}`)."
                    )

                    # Save and display inline, then rerun so that:
                    #   1. the welcome banner renders with the correct
                    #      account on the next run, and
                    #   2. the pending-question replay block fires in the
                    #      same conversation turn, answering the user's
                    #      original request immediately.
                    pipeline = st.session_state.get("chat_pipeline", "langchain")
                    save_message(
                        st.session_state.session_id, "user", question,
                        matched["account_number"], pipeline=pipeline,
                    )
                    save_message(
                        st.session_state.session_id, "assistant", answer,
                        matched["account_number"], pipeline=pipeline,
                    )
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                    })
                    with st.chat_message("assistant"):
                        st.markdown(answer)

                    st.rerun()
                else:
                    account_lines = "\n".join(
                        f"- **{a['account_type']}**"
                        for a in st.session_state.customer_accounts
                    )
                    answer = (
                        "I didn't recognise that account type. Please choose:\n\n"
                        f"{account_lines}"
                    )

        # 0a. LangGraph pipeline — routes everything after the login
        # handlers through the LangGraph runner. All intents (greeting,
        # FAQ, RAG, web search, banking, loan, cheque, appointment) are
        # handled by the graph itself, so we skip the per-intent
        # deterministic chain below.
        elif st.session_state.chat_pipeline == LANGGRAPH_PIPELINE:
            deterministic_response = True
            answer, skip_user_save = _handle_langgraph_turn(question)

        # 0b. Fixed greeting — intercept before any pipeline or deterministic
        # flow. Keeps the welcome message consistent across the LangChain
        # and Custom-RAG pipelines and both auth states. Only matches pure
        # greetings; "hi, what is my balance" still flows through normally.
        elif (
            is_greeting(question)
            and not st.session_state.pending_cheque_request
            and not st.session_state.awaiting_cheque_account_selection
            and not st.session_state.awaiting_cheque_status_id
            and not st.session_state.appointment_draft
        ):
            deterministic_response = True
            answer = GREETING_RESPONSE

        # 1. Pending cheque-book confirmation
        pending_request = st.session_state.pending_cheque_request
        print("DEBUG QUESTION:", repr(question))
        print("DEBUG PENDING REQUEST:", pending_request)
        print("DEBUG IS CONFIRMATION:", is_confirmation(question))

        if answer is not None:
            # One of the earlier handlers already produced an answer.
            pass
        elif pending_request:
            deterministic_response = True

            same_session = (
                pending_request.get("session_id")
                == st.session_state.session_id
            )

            account_belongs_to_customer = any(
                account.get("account_number")
                == pending_request.get("account_number")
                for account in st.session_state.customer_accounts
            )

            if not (same_session and account_belongs_to_customer):

                st.session_state.pending_cheque_request = None

                answer = (
                    "Your pending confirmation has expired. "
                    "Please start the cheque-book request again."
                )

            elif is_confirmation(question):

                st.session_state.pending_cheque_request = None

                account_is_authorized = (
                    st.session_state.authenticated
                    and is_customer_session_authenticated(
                        st.session_state.session_id,
                        st.session_state.customer_id
                    )
                    and is_customer_account_accessible(
                        st.session_state.session_id,
                        pending_request.get("account_number")
                    )
                )
                if account_is_authorized:

                    created_request = request_cheque_book(
                        pending_request.get("account_number"),
                        pending_request.get("cheque_count", 25)
                    )

                    if created_request:

                        request_id = created_request.get(
                            "request_id",
                            "Not available"
                        )

                        answer = (
                            "Your cheque-book request has been placed "
                            "successfully.\n\n"
                            f"**Account Type:** {pending_request.get('account_type', 'Unknown')}\n\n"
                            f"**Cheque Quantity:** "
                            f"{pending_request.get('cheque_count', 25)}\n\n"
                            f"**Request ID:** `{request_id}`\n\n"
                            "You can use this ID to check the request status."
                        )

                    else:

                        answer = (
                            "I could not place your cheque-book request. "
                            "Please try again later."
                        )

                else:

                    answer = (
                        "Your login session is no longer valid. "
                        "Please verify again before placing the request."
                    )

            elif is_cancellation(question):

                st.session_state.pending_cheque_request = None

                answer = (
                    "Your cheque-book request has been cancelled. "
                    "No request was created."
                )

            else:

                answer = (
                    "Please reply **Yes** to confirm the cheque-book "
                    "request or **No** to cancel it."
                )
               
        # 2. Pending cheque-book account selection
        elif st.session_state.awaiting_cheque_account_selection:

            deterministic_response = True

            selection = (
                st.session_state.awaiting_cheque_account_selection
            )

            if (
                selection.get("session_id")
                != st.session_state.session_id
                or not st.session_state.authenticated
                or not is_customer_session_authenticated(
                    st.session_state.session_id,
                    st.session_state.customer_id
                )
            ):

                st.session_state.awaiting_cheque_account_selection = None

                answer = (
                    "Your account selection session has expired. "
                    "Please start the cheque-book request again."
                )

            elif is_cancellation(question):

                st.session_state.awaiting_cheque_account_selection = None

                answer = (
                    "Your cheque-book request has been cancelled. "
                    "No request was created."
                )

            else:

                selected_type = question.strip().lower()

                account = next(
                    (
                        item
                        for item in st.session_state.customer_accounts
                        if item.get("account_type", "").lower()
                        == selected_type
                    ),
                    None
                )

                if account:

                    st.session_state.awaiting_cheque_account_selection = None

                    st.session_state.pending_cheque_request = {
                        "session_id": st.session_state.session_id,
                        "account_number": account["account_number"],
                        "account_type": account["account_type"],
                        "cheque_count": selection.get("cheque_count", 25)
                    }

                    answer = (
                        f"You selected your **{account['account_type']} "
                        f"Account**.\n\n"
                        f"Cheque book quantity: "
                        f"**{selection.get('cheque_count', 25)} cheques**.\n\n"
                        "Do you confirm this request? Reply **Yes** "
                        "to proceed or **No** to cancel."
                    )

                else:

                    answer = (
                        "Invalid account type. Please choose "
                        "**Savings**, **Current**, or **Salary**."
                    )


        # 2. Pending cheque-book status ID
        elif st.session_state.awaiting_cheque_status_id:

            deterministic_response = True

            request_id_match = re.search(
                r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"
                r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                r"[0-9a-fA-F]{12}",
                question
            )

            if not request_id_match:

                answer = (
                    "Please enter the valid Request ID shared when "
                    "your cheque-book request was placed."
                )

            elif not (
                st.session_state.authenticated
                and is_customer_account_accessible(
                    st.session_state.session_id,
                    st.session_state.account_number
                )
            ):

                st.session_state.awaiting_cheque_status_id = False

                answer = (
                    "Please verify again to check your request status."
                )

            else:

                request_id = request_id_match.group(0)

                status = get_cheque_request_status(
                    request_id,
                    st.session_state.account_number
                )

                st.session_state.awaiting_cheque_status_id = False

                if status:
                    answer = (
                        "Here is your cheque-book request status:\n\n"
                        f"{status}"
                    )
                else:
                    answer = (
                        "I could not find a cheque-book request with that "
                        "Request ID for your account. Please check the ID."
                    )

                # 3. New cheque-book request
        elif is_cheque_request_intent(question):

            deterministic_response = True

            account_is_authorized = (
                st.session_state.authenticated
                and is_customer_session_authenticated(
                    st.session_state.session_id,
                    st.session_state.customer_id
                )
            )

            if not account_is_authorized:

                answer = (
                    "Please verify your mobile number and OTP "
                    "before requesting a cheque book."
                )

            else:

                count_match = re.search(
                    r"\b(\d{1,3})\s+cheques?\b",
                    question.lower()
                )

                cheque_count = (
                    int(count_match.group(1))
                    if (
                        count_match
                        and 1 <= int(count_match.group(1)) <= 100
                    )
                    else 25
                )

                st.session_state.awaiting_cheque_account_selection = {
                    "session_id": st.session_state.session_id,
                    "cheque_count": cheque_count
                }

                answer = (
                    "For which account would you like to request "
                    "the cheque book?\n\n"
                    "- **Savings**\n"
                    "- **Current**\n"
                    "- **Salary**\n\n"
                    "Please enter the account type."
                )

        # 3b. In-progress appointment draft (branch → date → purpose → time)
        elif st.session_state.appointment_draft:

            deterministic_response = True
            draft = st.session_state.appointment_draft

            session_valid = (
                draft.get("session_id") == st.session_state.session_id
                and st.session_state.authenticated
                and is_customer_session_authenticated(
                    st.session_state.session_id,
                    st.session_state.customer_id,
                )
                and is_customer_account_accessible(
                    st.session_state.session_id,
                    st.session_state.account_number,
                )
            )

            if not session_valid:
                st.session_state.appointment_draft = None
                answer = (
                    "Your appointment session has expired. "
                    "Please start again after verifying your login."
                )

            elif is_cancellation(question):
                st.session_state.appointment_draft = None
                answer = (
                    "Your appointment request has been cancelled. "
                    "No appointment was created."
                )

            else:
                step = draft.get("step", "branch")
                before_keys = set(draft.keys())

                # If the user's reply looks like a multi-field answer
                # (more than ~2 words), try extracting every appointment
                # field from it. That way a mid-flow message like
                # "mumbai tomorrow 10am for home loan" at the branch step
                # fills the whole draft and books immediately.
                if len((question or "").split()) > 2:
                    extracted = extract_appointment_fields(question)
                    for key, val in extracted.items():
                        if not draft.get(key):
                            draft[key] = val

                # Validate the current step's field only if it is still
                # missing (extraction may already have filled it).
                validation_error = None
                current_field = STEP_FIELDS[step]
                if not draft.get(current_field):
                    result = validate_appointment_input(step, question)
                    if not result.get("valid"):
                        validation_error = result.get("error") or (
                            "That input isn't valid for this step. "
                            "Please try again."
                        )
                    else:
                        draft[current_field] = result["value"]

                # Build an ack listing every field captured this turn.
                newly_lines = []
                if ("branch_name" in draft
                        and "branch_name" not in before_keys):
                    newly_lines.append(
                        f"**Branch:** {draft['branch_name']}"
                    )
                if ("appointment_date" in draft
                        and "appointment_date" not in before_keys):
                    newly_lines.append(
                        "**Date:** "
                        f"{draft['appointment_date'].strftime('%A, %d %b %Y')}"
                    )
                if ("purpose" in draft
                        and "purpose" not in before_keys):
                    newly_lines.append(f"**Purpose:** {draft['purpose']}")
                if ("time" in draft
                        and "time" not in before_keys):
                    newly_lines.append(f"**Time:** {draft['time']}")
                ack = (
                    "Got it so far:\n\n" + "\n\n".join(newly_lines) + "\n\n"
                ) if newly_lines else ""

                if validation_error:
                    # Re-prompt current step, but keep any other fields
                    # we captured so the user doesn't have to repeat them.
                    answer = (
                        f"{ack}{validation_error}\n\n"
                        f"{get_step_prompt(step)}"
                    )
                else:
                    next_missing = first_missing_step(draft)
                    if next_missing is None:
                        st.session_state.appointment_draft = None
                        answer = _schedule_from_draft(draft)
                    else:
                        draft["step"] = next_missing
                        answer = f"{ack}{get_step_prompt(next_missing)}"

        # 4. Cheque-book status lookup
        elif is_cheque_status_intent(question):

            deterministic_response = True

            account_is_authorized = (
                st.session_state.authenticated
                and is_customer_account_accessible(
                    st.session_state.session_id,
                    st.session_state.account_number
                )
            )

            if not account_is_authorized:

                answer = (
                    "Please verify your mobile number and OTP "
                    "before checking your request status."
                )

            else:

                st.session_state.awaiting_cheque_status_id = True

                answer = (
                    "Please enter the **Request ID** of your cheque-book "
                    "request so I can check its status."
                )

        # 4b. Branch appointment request (initial trigger)
        elif is_appointment_request_intent(question):

            deterministic_response = True

            account_is_authorized = (
                st.session_state.authenticated
                and is_customer_session_authenticated(
                    st.session_state.session_id,
                    st.session_state.customer_id,
                )
                and is_customer_account_accessible(
                    st.session_state.session_id,
                    st.session_state.account_number,
                )
            )

            if not account_is_authorized:
                # Kick off the inline login flow instead of refusing.
                st.session_state.pending_account_question = question
                st.session_state.awaiting_login_mobile = True
                skip_user_save = True
                answer = (
                    "To schedule a branch appointment I first need to "
                    "verify your identity. Please enter your registered "
                    "mobile number."
                )
            else:
                answer = _start_appointment_flow(question)

        # 4c. Any question that needs auth, when the user isn't logged in.
        # Kicks off the inline login flow in chat.
        elif (
            requires_personal_account_auth(question)
            and not st.session_state.authenticated
        ):
            deterministic_response = True
            st.session_state.pending_account_question = question
            st.session_state.awaiting_login_mobile = True
            # Don't duplicate the user question in the DB — it'll be saved
            # again when it gets replayed after login completes.
            skip_user_save = True
            answer = (
                "To access your personal account information I need to "
                "verify your identity first. Please enter your registered "
                "mobile number."
            )

        # 5. All other questions go to the unified chatbot
        if not deterministic_response:

            active_account_number = (
                st.session_state.account_number
                if st.session_state.authenticated
                else None
            )
            print("===== CHATBOT AUTH DEBUG =====")
            print("QUESTION:", question)
            print("UI AUTHENTICATED:", st.session_state.authenticated)
            print("SESSION ID:", st.session_state.session_id)
            print("ACCOUNT NUMBER:", st.session_state.account_number)
            print("ACTIVE ACCOUNT:", active_account_number)
            print(
                "BACKEND ACCESS:",
                is_customer_account_accessible(
                    st.session_state.session_id,
                    active_account_number
                ) if active_account_number else False
            )
            print("==============================")

            with st.spinner("Thinking..."):

                if st.session_state.chat_pipeline == "custom":

                    # Pull history from the CUSTOM thread only.
                    _history = get_chat_history(
                        st.session_state.session_id,
                        limit=10,
                        account_number=active_account_number,
                        pipeline="custom",
                    )

                    raw_answer = custom_get_response(
                        question,
                        st.session_state.session_id,
                        active_account_number,
                        customer_accounts=(
                            st.session_state.customer_accounts
                            if st.session_state.authenticated else None
                        ),
                        conversation_history=_history,
                    )

                    

                    # The custom pipeline can emit sentinels asking the UI
                    # to take over a deterministic flow — same flow the
                    # LangChain path uses.
                    if raw_answer == CUSTOM_CHEQUE_BOOK_SIGNAL:
                        if not st.session_state.authenticated:
                            answer = (
                                "Please verify your mobile number and OTP "
                                "before requesting a cheque book."
                            )
                        else:
                            count_match = re.search(
                                r"\b(\d{1,3})\s+cheques?\b",
                                question.lower(),
                            )
                            cheque_count = (
                                int(count_match.group(1))
                                if (
                                    count_match
                                    and 1 <= int(count_match.group(1)) <= 100
                                )
                                else 25
                            )
                            st.session_state.awaiting_cheque_account_selection = {
                                "session_id": st.session_state.session_id,
                                "cheque_count": cheque_count,
                            }
                            answer = (
                                "For which account would you like to request "
                                "the cheque book?\n\n"
                                "- **Savings**\n- **Current**\n- **Salary**\n\n"
                                "Please enter the account type."
                            )
                    elif raw_answer == CUSTOM_APPOINTMENT_SIGNAL:
                        if not st.session_state.authenticated:
                            answer = (
                                "Please verify your mobile number and OTP "
                                "before scheduling a branch appointment."
                            )
                        else:
                            answer = _start_appointment_flow(question)
                    else:
                        answer = raw_answer

                    # Save under the custom pipeline tag.
                    save_message(
                        st.session_state.session_id,
                        "user",
                        question,
                        active_account_number,
                        pipeline="custom",
                    )
                    save_message(
                        st.session_state.session_id,
                        "assistant",
                        answer,
                        active_account_number,
                        pipeline="custom",
                    )

                else:
                    # LangChain path — pass the full customer_accounts
                    # list so the agent can query any of them.
                    answer = get_chatbot_response(
                        question,
                        st.session_state.session_id,
                        active_account_number,
                        customer_accounts=(
                            st.session_state.customer_accounts
                            if st.session_state.authenticated else None
                        ),
                    )

        # Display the response
        with st.chat_message("assistant"):
            st.markdown(answer)

        # Save deterministic exchanges here.
        # The unified chatbot saves its own user and assistant messages.
        if deterministic_response:
            if skip_user_save:
                # Save only the assistant prompt — user's original question
                # will be saved again when it is replayed after login.
                save_message(
                    st.session_state.session_id,
                    "assistant",
                    answer,
                    st.session_state.account_number,
                    pipeline=st.session_state.get("chat_pipeline", "langchain"),
                )
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                })
            else:
                save_deterministic_exchange(question, answer)

        else:

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

    # ----------------------------------------------
    # CHAT HEADER
    # ----------------------------------------------

    title_col, close_col = st.columns([0.88, 0.12])

    with title_col:
        st.header("💬 Chat with Your Banking Assistant")

    with close_col:

        if st.session_state.authenticated:

            if st.button("✕", key="close_chat"):

                logout_customer_session(
                    st.session_state.session_id
                )

                # Drop the LangGraph thread before the session_id rotates,
                # so the next login starts on a fresh checkpoint.
                try:
                    langgraph_runner.clear_thread(st.session_state.session_id)
                except Exception as _lg_err:
                    print(f"logout clear_thread warning: {_lg_err}")

                st.session_state.customer_id = None
                st.session_state.customer_accounts = []
                st.session_state.account_number = None
                st.session_state.selected_account_number = None
                st.session_state.previous_chat_account_number = None
                st.session_state.selected_account_number = None
                st.session_state.previous_chat_account_number = None
                st.session_state.authenticated = False
                st.session_state.otp_mobile = None
                st.session_state.auth_step = None
                st.session_state.pending_account_question = None
                st.session_state.messages = []
                st.session_state.pending_cheque_request = None
                st.session_state.awaiting_cheque_account_selection = None
                st.session_state.awaiting_cheque_status_id = False
                st.session_state.appointment_draft = None
                st.session_state.awaiting_login_mobile = False
                st.session_state.awaiting_login_otp = None
                st.session_state.awaiting_login_account_select = False
                st.session_state.langgraph_pending_interrupt = None

                st.session_state.session_id = create_session_id()
                st.session_state.show_login_page = False

                st.rerun()

    # ----------------------------------------------
    # CHECK EXISTING CUSTOMER SESSION
    # ----------------------------------------------

    if st.session_state.authenticated:

        if not is_customer_session_authenticated(
            st.session_state.session_id,
            st.session_state.customer_id
        ):

            st.warning(
                "Your login session has expired. "
                "Please verify again to access your account."
            )

            logout_customer_session(
                st.session_state.session_id
            )
            try:
                langgraph_runner.clear_thread(st.session_state.session_id)
            except Exception as _lg_err:
                print(f"expired-session clear_thread warning: {_lg_err}")

            st.session_state.authenticated = False
            st.session_state.customer_id = None
            st.session_state.customer_accounts = []
            st.session_state.account_number = None
            st.session_state.selected_account_number = None
            st.session_state.previous_chat_account_number = None
            st.session_state.otp_mobile = None
            st.session_state.auth_step = None
            st.session_state.pending_cheque_request = None
            st.session_state.awaiting_cheque_account_selection = None
            st.session_state.awaiting_cheque_status_id = False
            st.session_state.appointment_draft = None
            st.session_state.awaiting_login_mobile = False
            st.session_state.awaiting_login_otp = None
            st.session_state.awaiting_login_account_select = False
            st.session_state.langgraph_pending_interrupt = None

            st.rerun()

    # ----------------------------------------------
    # CHAT INTERFACE
    # ----------------------------------------------

    if not st.session_state.show_login_page:

        # Show selected account only after authentication is fully done.
        # Suppress while the in-chat account-type pick is still pending —
        # otherwise the selectbox binds `selected_account_number` and the
        # handler can't write to it in the same run.
        if (
            st.session_state.authenticated
            and st.session_state.auth_step is None
            and not st.session_state.awaiting_login_account_select
        ):

            st.success(
                f"Welcome, "
                f"{st.session_state.customer_accounts[0]['account_holder']}!"
            )

            account_options = [
                account["account_number"]
                for account in st.session_state.customer_accounts
            ]

            
            selected_account = st.selectbox(
                "Select Your Account",
                options=account_options,
                format_func=lambda number: next(
                    (
                        f"{account['account_type']} | "
                        f"{number} | ₹{account['balance']:,.2f}"
                        for account in st.session_state.customer_accounts
                        if account["account_number"] == number
                    ),
                    number
                ),
                key="selected_account_number"
            )

            if (
                st.session_state.previous_chat_account_number is not None
                and st.session_state.previous_chat_account_number != selected_account
            ):
                st.session_state.messages = []
                st.session_state.pending_cheque_request = None
                st.session_state.awaiting_cheque_account_selection = None
                st.session_state.awaiting_cheque_status_id = False
                st.session_state.appointment_draft = None
                st.session_state.awaiting_login_mobile = False
                st.session_state.awaiting_login_otp = None
                st.session_state.awaiting_login_account_select = False
                # A LangGraph flow paused mid-cheque-book or
                # mid-appointment holds the OLD account in its
                # `pending_action`. If we don't clear it here, a later
                # "yes" / step reply would resume against the old
                # account. Drop both the UI-side flag and the
                # checkpointed graph state.
                st.session_state.langgraph_pending_interrupt = None
                try:
                    langgraph_runner.clear_thread(st.session_state.session_id)
                except Exception as _lg_err:
                    print(f"account-switch clear_thread warning: {_lg_err}")

            st.session_state.account_number = selected_account
            st.session_state.previous_chat_account_number = selected_account
            print("DEBUG AUTHENTICATED:", st.session_state.authenticated)
            print("DEBUG SESSION ID:", st.session_state.session_id)
            print("DEBUG SELECTED ACCOUNT:", st.session_state.account_number)
            print(
                "DEBUG BACKEND ACCESS:",
                is_customer_account_accessible(
                    st.session_state.session_id,
                    st.session_state.account_number
                )
            )

        elif not st.session_state.authenticated:

            st.caption(
                "Ask general banking questions or questions about "
                "uploaded documents. Personal account information "
                "requires verification."
            )

        # Display the same conversation for both guest and authenticated users.
        for message in st.session_state.messages:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # ------------------------------------------
        # PROCESS ORIGINAL QUESTION AFTER LOGIN
        # ------------------------------------------

        if (
            st.session_state.authenticated
            and st.session_state.auth_step is None
            and st.session_state.pending_account_question
            and not st.session_state.awaiting_login_mobile
            and not st.session_state.awaiting_login_otp
            and not st.session_state.awaiting_login_account_select
        ):

            pending_question = (
                st.session_state.pending_account_question
            )

            # Clear before processing to avoid duplicate execution on rerun.
            st.session_state.pending_account_question = None

            process_chat_question(pending_question)

        # ------------------------------------------
        # ONE CHAT INPUT ONLY
        # ------------------------------------------

        if st.session_state.auth_step is None:

            question = st.chat_input(
                "Ask your banking question..."
            )

            if question:

                st.session_state.messages.append({
                    "role": "user",
                    "content": question
                })

                with st.chat_message("user"):
                    st.markdown(question)

                # Auth gate is handled inside process_chat_question now,
                # so the login prompts appear inline in the chat.
                process_chat_question(question)



# ==================================================
# SECTION 3: CHAT HISTORY
# ==================================================

elif section == "🕘  Chat History":

    st.header("🕘 Previous Conversations")
    st.caption(
        "All saved conversations are listed below. Select one to view the "
        "complete conversation and continue it."
    )

    # Pipeline filter — history is tracked separately per pipeline.
    _history_label_to_tag = {
        "LangChain": "langchain",
        "Custom RAG": "custom",
        "LangGraph": "langgraph",
    }
    history_pipeline_choice = st.radio(
        "Pipeline",
        list(_history_label_to_tag.keys()),
        horizontal=True,
        key="history_pipeline_filter",
    )
    history_pipeline = _history_label_to_tag[history_pipeline_choice]

    # Build the pipeline-scoped query:
    # - "langchain": include messages tagged langchain plus legacy messages
    #   that predate the `pipeline` field.
    # - "custom" / "langgraph": only messages explicitly tagged that pipeline.
    base_query = {"session_id": {"$exists": True, "$ne": None}}
    if history_pipeline == "langchain":
        base_query["$or"] = [
            {"pipeline": "langchain"},
            {"pipeline": {"$exists": False}},
        ]
    else:
        base_query["pipeline"] = history_pipeline

    # Read every saved message and build one summary per session.
    # We intentionally do not use distinct(session_id), because it loses
    # the context needed to identify each conversation.
    all_messages = list(
        db.conversations.find(
            base_query,
            {"_id": 0, "session_id": 1, "role": 1, "content": 1, "timestamp": 1}
        ).sort("timestamp", 1)
    )

    conversations_by_session = {}

    for saved_message in all_messages:
        saved_session_id = saved_message.get("session_id")
        if not saved_session_id:
            continue

        conversation = conversations_by_session.setdefault(
            saved_session_id,
            {"messages": [], "first_user_message": None, "last_timestamp": None}
        )
        conversation["messages"].append(saved_message)

        if (
            conversation["first_user_message"] is None
            and saved_message.get("role") == "user"
        ):
            conversation["first_user_message"] = saved_message.get("content", "")

        timestamp = saved_message.get("timestamp")
        if timestamp is not None:
            conversation["last_timestamp"] = timestamp

    if conversations_by_session:

        # Most recently active conversations appear first.
        sorted_sessions = sorted(
            conversations_by_session.items(),
            key=lambda item: item[1].get("last_timestamp") or datetime.min.replace(tzinfo=timezone.utc),
            reverse=True
        )

        def conversation_label(session_id):
            details = conversations_by_session[session_id]
            first_message = details.get("first_user_message") or "New conversation"
            first_message = " ".join(str(first_message).split())
            if len(first_message) > 65:
                first_message = first_message[:62] + "..."

            last_timestamp = details.get("last_timestamp")
            if last_timestamp:
                if getattr(last_timestamp, "tzinfo", None) is None:
                    last_timestamp = last_timestamp.replace(tzinfo=timezone.utc)
                date_label = last_timestamp.astimezone().strftime("%d %b %Y, %I:%M %p")
            else:
                date_label = "Date unavailable"

            short_id = str(session_id)[:8]
            return f"{date_label}  |  {first_message}  |  ID: {short_id}"

        st.caption(f"Total conversations: {len(sorted_sessions)}")

        session_options = [session_id for session_id, _ in sorted_sessions]
        selected_session = st.selectbox(
            "Choose a conversation",
            options=session_options,
            format_func=conversation_label,
            key="selected_chat_history_session"
        )

        if selected_session:
            selected_conversation = conversations_by_session[selected_session]
            history = [
                {
                    "role": message.get("role", "assistant"),
                    "content": message.get("content", ""),
                    "timestamp": message.get("timestamp")
                }
                for message in selected_conversation["messages"]
            ]

            st.divider()
            st.subheader("Conversation Preview")
            st.caption(f"Session ID: {selected_session}")
            st.caption(f"Messages: {len(history)}")

            # Render every message in the selected conversation, not just the
            # latest 100 messages returned by get_chat_history().
            for message in history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            if st.button(
                "Continue This Conversation",
                key="continue_selected_conversation",
                use_container_width=True
            ):
                st.session_state.session_id = selected_session
                st.session_state.messages = [
                    {"role": message["role"], "content": message["content"]}
                    for message in history
                ]

                # Resume this conversation under the pipeline it belongs to.
                st.session_state.chat_pipeline = history_pipeline
                st.session_state.previous_chat_pipeline = history_pipeline

                # A previous authenticated session must re-authenticate before
                # any personal banking operation can be performed.
                st.session_state.account_number = None
                st.session_state.selected_account_number = None
                st.session_state.previous_chat_account_number = None
                st.session_state.authenticated = False
                st.session_state.pending_cheque_request = None
                st.session_state.awaiting_cheque_account_selection = None
                st.session_state.awaiting_cheque_status_id = False
                st.session_state.appointment_draft = None
                st.session_state.awaiting_login_mobile = False
                st.session_state.awaiting_login_otp = None
                st.session_state.awaiting_login_account_select = False
                st.session_state.langgraph_pending_interrupt = None
                # Wipe any residual LangGraph checkpoint for this
                # session_id so the resumed conversation starts the
                # pipeline with a clean state. The Streamlit messages
                # list is independently loaded from Mongo above, so
                # user-visible history is preserved.
                try:
                    langgraph_runner.clear_thread(selected_session)
                except Exception as _lg_err:
                    print(f"continue-conversation clear_thread warning: {_lg_err}")
                st.session_state.show_login_page = False
                st.session_state.open_chat_after_history = True
                st.rerun()

    else:
        st.info("No previous conversations found.")

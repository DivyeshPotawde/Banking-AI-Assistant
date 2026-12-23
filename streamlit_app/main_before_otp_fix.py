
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
    logout_customer_session
)
from app.rag.document_loader import load_document
from app.rag.text_splitter import split_documents
from app.rag.vector_store import replace_document_chunks
from app.database.mongodb import db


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

if "selected_account_number" not in st.session_state:
    st.session_state.selected_account_number = None

if "pending_cheque_request" not in st.session_state:
    st.session_state.pending_cheque_request = None

if "awaiting_cheque_status_id" not in st.session_state:
    st.session_state.awaiting_cheque_status_id = False

if "open_chat_after_history" not in st.session_state:
    st.session_state.open_chat_after_history = False

# Set the navigation value before the radio widget is created.
if st.session_state.open_chat_after_history:
    st.session_state.navigation = "💬  Chat"
    st.session_state.open_chat_after_history = False

if "navigation" not in st.session_state:
    st.session_state.navigation = "📤  Upload Documents"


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


def save_deterministic_exchange(question: str, answer: str) -> None:
    """Save a UI-handled exchange without sending it to the LLM."""
    session_id = st.session_state.session_id
    account_number = st.session_state.account_number

    save_message(session_id, "user", question, account_number)
    save_message(session_id, "assistant", answer, account_number)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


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
# SECTION 1: UPLOAD DOCUMENTS
# ==================================================

if section == "📤  Upload Documents":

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
    # FRESH LOGIN PAGE
    # ----------------------------------------------

    if st.session_state.show_login_page:

        st.markdown(
            "<div style='text-align:center; padding:35px 0 15px;'>"
            "<div style='font-size:55px;'>🏦</div>"
            "<h2>Welcome to Bank of America</h2>"
            "<p>Please login to continue to your banking assistant.</p>"
            "</div>",
            unsafe_allow_html=True
        )

    else:

        title_col, close_col = st.columns([0.88, 0.12])

        with title_col:

            st.header("💬 Chat with Your Banking Assistant")

        with close_col:

            if st.session_state.authenticated:

                if st.button("✕", key="close_chat"):

                    logout_customer_session(
                        st.session_state.session_id
                    )

                    st.session_state.customer_id = None
                    st.session_state.customer_accounts = []
                    st.session_state.account_number = None
                    st.session_state.selected_account_number = None
                    st.session_state.authenticated = False
                    st.session_state.otp_mobile = None
                    st.session_state.messages = []
                    st.session_state.pending_cheque_request = None
                    st.session_state.awaiting_cheque_status_id = False

                    st.session_state.session_id = create_session_id()
                    st.session_state.show_login_page = False

                    st.rerun()

   
    # ----------------------------------------------
    # CUSTOMER OTP LOGIN
    # ----------------------------------------------

    if not st.session_state.authenticated:

        with st.expander("🔐 Login to Your Bank Accounts"):

            if not st.session_state.otp_mobile:

                mobile_number = st.text_input(
                    "Registered Mobile Number",
                    key="otp_mobile_input",
                    max_chars=15
                )

                if st.button("Continue", key="continue_otp"):
                    if mobile_number.strip():
                        st.session_state.otp_mobile = mobile_number.strip()
                        st.rerun()
                    else:
                        st.warning("Please enter your registered mobile number.")

            else:

                st.write(
                    f"Mobile number entered: ****{st.session_state.otp_mobile[-4:]}"
                )

                otp_value = st.text_input(
                    "Enter Demo OTP",
                    type="password",
                    max_chars=6,
                    key="demo_otp_input"
                )

                if st.button("Verify OTP", key="verify_customer_otp"):

                    new_session_id = st.session_state.session_id

                    customer = authenticate_customer_session(
                        new_session_id,
                        st.session_state.otp_mobile,
                        otp_value
                    )

                    if customer:

                        st.session_state.customer_id = customer["customer_id"]
                        st.session_state.customer_accounts = customer["accounts"]
                        st.session_state.authenticated = True

                        first_account = customer["accounts"][0]
                        st.session_state.account_number = first_account["account_number"]
                        st.session_state.selected_account_number = first_account["account_number"]

                        st.session_state.otp_mobile = None
                        st.session_state.messages = []
                        st.session_state.pending_cheque_request = None
                        st.session_state.awaiting_cheque_status_id = False

                        welcome_message = (
                            f"Welcome, {customer['account_holder']}! 👋\n\n"
                            "Your mobile number has been verified successfully. "
                            "Select an account and ask me anything about your banking."
                        )

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": welcome_message
                        })

                        save_message(
                            new_session_id,
                            "assistant",
                            welcome_message,
                            first_account["account_number"]
                        )

                        st.rerun()

                    else:
                        st.error(
                            "Invalid mobile number or OTP. Please try again."
                        )

                if st.button("Change Mobile Number", key="change_otp_mobile"):
                    st.session_state.otp_mobile = None
                    st.rerun()

    # ----------------------------------------------
    # CHAT INTERFACE
    # ----------------------------------------------

    if not st.session_state.show_login_page:

        if st.session_state.authenticated:

    
            if not is_customer_session_authenticated(
                st.session_state.session_id,
                st.session_state.customer_id
            ):
                st.warning("Your login session has expired. Please verify again.")
                logout_customer_session(st.session_state.session_id)
                st.session_state.authenticated = False
                st.session_state.customer_id = None
                st.session_state.customer_accounts = []
                st.session_state.account_number = None
                st.session_state.selected_account_number = None
                st.rerun()

            st.success(
                f"Welcome, {st.session_state.customer_accounts[0]['account_holder']}!"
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

            st.session_state.account_number = selected_account

       else:   

            st.info(
                "You can ask general banking and document "
                "questions without logging in."
            )

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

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

            answer = None
            deterministic_response = False

            # --------------------------------------------------
            # 1. Handle an already-pending cheque-book confirmation
            # --------------------------------------------------
            pending_request = st.session_state.pending_cheque_request

            if pending_request:
                deterministic_response = True

                same_session = (
                    pending_request.get("session_id")
                    == st.session_state.session_id
                )
                same_account = (
                    pending_request.get("account_number")
                    == st.session_state.account_number
                )

                if not (same_session and same_account):
                    st.session_state.pending_cheque_request = None
                    answer = (
                        "Your pending confirmation has expired. "
                        "Please start the cheque-book request again."
                    )

                elif is_confirmation(question):
                    # Clear the pending state before creating the request.
                    # This prevents a duplicate if Streamlit reruns.
                    st.session_state.pending_cheque_request = None

                    if (
                        st.session_state.authenticated
                        and is_session_authenticated(
                            st.session_state.session_id,
                            st.session_state.account_number
                        )
                    ):
                        created_request = request_cheque_book(
                            st.session_state.account_number,
                            pending_request.get("cheque_count", 25)
                        )

                        if created_request:
                            request_id = created_request.get(
                                "request_id", "Not available"
                            )
                            answer = (
                                "Your cheque-book request has been placed "
                                "successfully.\n\n"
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
                            "Please log in again before placing the request."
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

            # --------------------------------------------------
            # 2. Handle cheque-book request status follow-up
            # --------------------------------------------------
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
                elif (
                    not st.session_state.authenticated
                    or not is_session_authenticated(
                        st.session_state.session_id,
                        st.session_state.account_number
                    )
                ):
                    st.session_state.awaiting_cheque_status_id = False
                    answer = "Please log in again to check your request status."
                else:
                    request_id = request_id_match.group(0)
                    status = get_cheque_request_status(
                        request_id,
                        st.session_state.account_number
                    )
                    st.session_state.awaiting_cheque_status_id = False

                    if status:
                        answer = f"Here is your cheque-book request status:\n\n{status}"
                    else:
                        answer = (
                            "I could not find a cheque-book request with that "
                            "Request ID for your account. Please check the ID."
                        )

            # --------------------------------------------------
            # 3. Start a new cheque-book request
            # --------------------------------------------------
            elif is_cheque_request_intent(question):
                deterministic_response = True

                if (
                    not st.session_state.authenticated
                    or not is_session_authenticated(
                        st.session_state.session_id,
                        st.session_state.account_number
                    )
                ):
                    answer = "Please log in to request a cheque book."
                else:
                    count_match = re.search(
                        r"\b(\d{1,3})\s+cheques?\b", question.lower()
                    )
                    cheque_count = (
                        int(count_match.group(1))
                        if count_match and 1 <= int(count_match.group(1)) <= 100
                        else 25
                    )

                    st.session_state.pending_cheque_request = {
                        "session_id": st.session_state.session_id,
                        "account_number": st.session_state.account_number,
                        "cheque_count": cheque_count
                    }
                    answer = (
                        f"You are requesting a cheque book containing "
                        f"**{cheque_count} cheques**.\n\n"
                        "Do you confirm this request? Reply **Yes** to proceed "
                        "or **No** to cancel."
                    )

            # --------------------------------------------------
            # 4. Start a cheque-book status lookup
            # --------------------------------------------------
            elif is_cheque_status_intent(question):
                deterministic_response = True

                if (
                    not st.session_state.authenticated
                    or not is_session_authenticated(
                        st.session_state.session_id,
                        st.session_state.account_number
                    )
                ):
                    answer = "Please log in to check your cheque-book request status."
                else:
                    st.session_state.awaiting_cheque_status_id = True
                    answer = (
                        "Please enter the **Request ID** of your cheque-book "
                        "request so I can check its status."
                    )

            # --------------------------------------------------
            # 5. All other questions go to the existing unified chatbot
            # --------------------------------------------------
            if not deterministic_response:
                with st.spinner("Thinking..."):
                    answer = get_chatbot_response(
                        question,
                        st.session_state.session_id,
                        st.session_state.account_number
                    )

            with st.chat_message("assistant"):
                st.markdown(answer)

            if deterministic_response:
                save_deterministic_exchange(question, answer)
            else:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })


# ==================================================
# SECTION 3: CHAT HISTORY
# ==================================================

elif section == "🕘  Chat History":

    st.header("🕘 Previous Conversations")
    st.caption(
        "All saved conversations are listed below. Select one to view the "
        "complete conversation and continue it."
    )

    # Read every saved message and build one summary per session.
    # We intentionally do not use distinct(session_id), because it loses
    # the context needed to identify each conversation.
    all_messages = list(
        db.conversations.find(
            {"session_id": {"$exists": True, "$ne": None}},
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

                # A previous authenticated session must re-authenticate before
                # any personal banking operation can be performed.
                st.session_state.account_number = None
                st.session_state.authenticated = False
                st.session_state.pending_cheque_request = None
                st.session_state.awaiting_cheque_status_id = False
                st.session_state.show_login_page = False
                st.session_state.open_chat_after_history = True
                st.rerun()

    else:
        st.info("No previous conversations found.")

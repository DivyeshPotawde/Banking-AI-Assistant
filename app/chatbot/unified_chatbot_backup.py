
import re

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.tools import tool

from app.config import GROQ_API_KEY
from app.rag.rag_chain import get_rag_response, NO_DOCUMENT_ANSWER
from app.chatbot.faq_chain import get_faq_response
from app.tools.banking_tools import get_banking_tools
from app.services.auth_service import get_account_details
from app.chatbot.chat_history import save_message, get_chat_history


BANKING_KEYWORDS = [
    "bank", "banking", "account", "balance",
    "transaction", "passbook", "statement",
    "cheque", "checkbook", "loan", "interest",
    "savings", "deposit", "withdrawal",
    "credit card", "debit card", "atm",
    "upi", "neft", "rtgs", "imps",
    "kyc", "fd", "fixed deposit", "rd",
    "customer", "branch", "bank account",
    "account holder", "minimum balance",
    "overdraft", "emi", "fund transfer"
]


DOCUMENT_KEYWORDS = [
    "pdf", "document", "uploaded",
    "upload", "file", "handbook",
    "manual", "report", "according to",
    "in the document", "in the pdf",
    "from the file", "this document",
    "this file"
]


GREETING_WORDS = {
    "hi", "hello", "hey", "hii",
    "hiii", "good morning",
    "good afternoon", "good evening"
}


REFUSAL_MESSAGE = (
    "I'm sorry, I can only assist with banking-related questions, "
    "uploaded documents, and supported account services."
)


def is_banking_related(question: str) -> bool:

    question = question.lower()

    return any(
        keyword in question
        for keyword in BANKING_KEYWORDS
    )


def is_greeting(question: str) -> bool:

    cleaned_question = re.sub(
        r"[^\w\s]",
        "",
        question.lower()
    ).strip()

    return cleaned_question in GREETING_WORDS


def is_document_related(question: str) -> bool:

    question = question.lower()

    return any(
        keyword in question
        for keyword in DOCUMENT_KEYWORDS
    )


def has_document_context(history) -> bool:

    # Check recent conversation for an earlier document question
    recent_messages = history[-8:]

    for message in recent_messages:

        if message.get("role") == "user":

            if is_document_related(
                message.get("content", "")
            ):
                return True

        if message.get("role") == "assistant":

            if "**Sources:**" in message.get("content", ""):
                return True

    return False


@tool
def search_document_knowledge(question: str) -> str:
    """Search uploaded PDF and TXT documents for relevant information."""
    return get_rag_response(question)


@tool
def answer_banking_faq(question: str) -> str:
    """Answer general banking FAQ questions only."""
    return get_faq_response(question)


def get_unified_chatbot(
    session_id: str,
    account_number: str = None
):

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=GROQ_API_KEY,
        temperature=0.1
    )

    tools = [
        search_document_knowledge,
        answer_banking_faq
    ]

    account_holder = None

    if account_number:

        account_details = get_account_details(account_number)

        if account_details:
            account_holder = account_details.get("account_holder")

        tools.extend(
            get_banking_tools(session_id, account_number)
        )

    if account_holder:

        customer_context = f"""
        The authenticated customer's name is {account_holder}.
        Address the customer politely using their name when appropriate.
        """

    else:

        customer_context = """
        The customer is currently using guest mode.
        Do not access or reveal personal account information.
        """

    system_prompt = f"""
    You are a unified assistant for a simulated banking application.

    CUSTOMER CONTEXT:
    {customer_context}

    You can assist with:

    1. General banking FAQs.
    2. Uploaded PDF and TXT document questions.
    3. Authorized personal banking operations.

    DOCUMENT RULES:

    - Uploaded documents can be about ANY subject.
    - Use search_document_knowledge for document questions.
    - Use only retrieved document information.
    - Never invent facts or citations.
    - If information is unavailable, say so.

    BANKING FAQ RULES:

    - Use answer_banking_faq for general banking questions.
    - Do not invent banking policies, charges or interest rates.

    ACCOUNT SECURITY:

    - Never reveal personal account information in guest mode.
    - Use banking tools for personal account operations.
    - Never ask for or expose passwords, PINs or OTPs.
    - Never send credentials to an LLM or external tool.

    CHEQUE BOOK:

    - Explicit customer confirmation is required before creating a request.

    CONVERSATION:

    - Maintain context from previous messages.
    - Be polite and concise.
    - Address authenticated customers by name when appropriate.
    - Do not answer unrelated general knowledge questions.
    """

    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt
    )


def get_chatbot_response(
    question: str,
    session_id: str,
    account_number: str = None
) -> str:

    # Load previous conversation
    history = get_chat_history(
        session_id,
        limit=20
    )

    # 1. Greeting handling
    if is_greeting(question):

        if account_number:

            account_details = get_account_details(
                account_number
            )

            account_holder = account_details.get(
                "account_holder",
                "there"
            ) if account_details else "there"

            answer = (
                f"Hello, {account_holder}! 👋 "
                "How can I help you today?"
            )

        else:

            answer = (
                "Hello! 👋 Welcome to Bank of America. "
                "How can I help you today?"
            )

        save_message(
            session_id,
            "user",
            question,
            account_number
        )

        save_message(
            session_id,
            "assistant",
            answer,
            account_number
        )

        return answer

    # 2. Detect document question or follow-up
    document_question = (
        is_document_related(question)
        or has_document_context(history)
    )

    # 3. Route document questions directly to RAG
    # Non-banking questions also get a document search attempt.
    # This allows arbitrary topics from uploaded documents.

    if document_question or not is_banking_related(question):

        answer = get_rag_response(question)

        # If no relevant document information exists,
        # reject unrelated general knowledge questions.
        if answer == NO_DOCUMENT_ANSWER:

            if not document_question:
                answer = REFUSAL_MESSAGE

        save_message(
            session_id,
            "user",
            question,
            account_number
        )

        save_message(
            session_id,
            "assistant",
            answer,
            account_number
        )

        return answer

    # 4. Handle general banking questions and account tools
    chatbot = get_unified_chatbot(
        session_id,
        account_number
    )

    messages = [
        {
            "role": msg["role"],
            "content": msg["content"]
        }
        for msg in history
    ]

    messages.append({
        "role": "user",
        "content": question
    })

    result = chatbot.invoke({
        "messages": messages
    })

    answer = result["messages"][-1].content

    # 5. Save conversation
    save_message(
        session_id,
        "user",
        question,
        account_number
    )

    save_message(
        session_id,
        "assistant",
        answer,
        account_number
    )

    return answer

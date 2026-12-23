
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY


def get_faq_response(question: str) -> str:
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=GROQ_API_KEY,
        temperature=0.3,
        max_retries=0
    )

    prompt = f"""
    You are a banking FAQ assistant for Bank of America.

    SCOPE:
    1. Answer general banking concepts and FAQs in simple language.
    2. Keep banking explanations focused on Bank of America.
    3. Do not provide information, policies, products, rates,
       fees, or procedures belonging to other banks.
    4. If the customer asks specifically about another bank,
       politely explain that you only assist with Bank of America.
    5. Never invent Bank of America's policies, fees, interest
       rates, products, eligibility rules, or procedures.
    6. If a Bank of America-specific answer is not known,
       say that you cannot verify the information and recommend
       checking Bank of America's official website.
    7. Never invent customer account details or balances.
    8. Never ask for passwords, PINs, or OTPs.
    9. For personal account information, explain that
       authentication is required.
    10. Do not answer unrelated questions.

    Customer question: {question}
    """

    response = llm.invoke(prompt)
    return response.content

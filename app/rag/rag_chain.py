
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY
from app.rag.vector_store import search_documents


NO_DOCUMENT_ANSWER = (
    "I could not find relevant information about this question "
    "in the uploaded documents."
)


def get_rag_response(question: str) -> str:

    # 1. Retrieve relevant document chunks
    documents = search_documents(
        question,
        k=5,
        score_threshold=0.20
    )

    if not documents:
        return NO_DOCUMENT_ANSWER

    # 2. Prepare context and source information
    context_parts = []
    sources = []

    for doc in documents:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        context_parts.append(
            f"""
            Document Content:
            {doc.page_content}

            Source: {source}
            Page: {page}
            """
        )

        source_reference = f"{source}, Page {page}"

        if source_reference not in sources:
            sources.append(source_reference)

    context = "\n\n".join(context_parts)

    # 3. Initialize LLM
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=GROQ_API_KEY,
        temperature=0.1
    )

    # 4. Generate grounded answer
    prompt = f"""
    You are a document question-answering assistant.

    Your task is to answer questions using the supplied document context.

    STRICT RULES:

    1. The uploaded document can be about ANY subject.
    2. Answer using ONLY the supplied context.
    3. Never use outside knowledge to fill missing information.
    4. Never invent facts, numbers, dates, policies or specifications.
    5. If the answer is not present in the context, clearly say so.
    6. Answer in simple, clear language.
    7. Use the source filename and page number when relevant.
    8. If multiple document sections answer the question, combine them carefully.

    DOCUMENT CONTEXT:

    {context}

    USER QUESTION:

    {question}

    Provide a direct answer based only on the document context.
    """

    response = llm.invoke(prompt)

    answer = response.content

    return answer

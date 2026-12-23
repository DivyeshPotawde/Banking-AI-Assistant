
from langchain_chroma import Chroma

from app.rag.embeddings import get_embedding_model
from app.config import CHROMA_PERSIST_DIRECTORY


def get_vector_store():

    return Chroma(
        collection_name="banking_documents_local",
        embedding_function=get_embedding_model(),
        persist_directory=CHROMA_PERSIST_DIRECTORY
    )


def add_documents(chunks):

    vector_store = get_vector_store()
    vector_store.add_documents(chunks)

    return len(chunks)


def replace_document_chunks(chunks, source):

    vector_store = get_vector_store()

    old_data = vector_store._collection.get(
        where={"source": source},
        include=[]
    )

    old_ids = old_data["ids"]

    # Add new chunks first
    vector_store.add_documents(chunks)

    # Delete old chunks after successful insertion
    if old_ids:
        vector_store._collection.delete(ids=old_ids)

    return len(chunks)


def search_documents(
    question: str,
    k: int = 5,
    score_threshold: float = 0.20
):

    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_relevance_scores(
        question,
        k=k
    )

    relevant_documents = []

    for document, score in results:

        print(
            f"RAG Match: {document.metadata.get('source')} | "
            f"Page: {document.metadata.get('page')} | "
            f"Score: {score:.3f}"
        )

        if score >= score_threshold:

            document.metadata["relevance_score"] = round(
                float(score),
                3
            )

            relevant_documents.append(document)

    return relevant_documents

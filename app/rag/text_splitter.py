
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    CharacterTextSplitter
)

from langchain_experimental.text_splitter import SemanticChunker

from app.rag.embeddings import get_embedding_model


# Common helper to limit chunk size
def apply_size_limit(documents, chunk_size, chunk_overlap):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    return splitter.split_documents(documents)


# 1. Recursive Character Splitting
def recursive_split(documents, chunk_size, chunk_overlap):
    return apply_size_limit(documents, chunk_size, chunk_overlap)


# 2. Document Structure Splitting
def structure_split(documents, chunk_size, chunk_overlap):
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3")
        ]
    )

    sections = []

    for document in documents:
        split_sections = markdown_splitter.split_text(
            document.page_content
        )

        for section in split_sections:
            section.metadata.update(document.metadata)
            sections.append(section)

    # Preserve headings, but limit oversized sections
    return apply_size_limit(sections, chunk_size, chunk_overlap)


# 3. Semantic Meaning-Based Splitting
def semantic_split(documents, chunk_size, chunk_overlap):
    semantic_splitter = SemanticChunker(
        get_embedding_model(),
        breakpoint_threshold_type="percentile"
    )

    semantic_chunks = semantic_splitter.split_documents(documents)

    # Apply maximum size after semantic boundaries are detected
    return apply_size_limit(
        semantic_chunks,
        chunk_size,
        chunk_overlap
    )


# 4. Length-Based Splitting
def length_split(documents, chunk_size, chunk_overlap):
    splitter = CharacterTextSplitter(
        separator=" ",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False
    )

    return splitter.split_documents(documents)


# Common function to select splitting strategy
def split_documents(
    documents,
    strategy="recursive",
    chunk_size=1000,
    chunk_overlap=200
):
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative and smaller than chunk size."
        )

    strategies = {
        "recursive": recursive_split,
        "structure": structure_split,
        "semantic": semantic_split,
        "length": length_split
    }

    if strategy not in strategies:
        raise ValueError(f"Invalid splitting strategy: {strategy}")

    return strategies[strategy](
        documents,
        chunk_size,
        chunk_overlap
    )

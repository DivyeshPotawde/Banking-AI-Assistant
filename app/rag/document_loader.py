
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document


def load_pdf(file_path: str):
    reader = PdfReader(file_path)
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": Path(file_path).name,
                        "page": page_number
                    }
                )
            )

    return documents


def load_txt(file_path: str):
    text = Path(file_path).read_text(encoding="utf-8")

    return [
        Document(
            page_content=text,
            metadata={
                "source": Path(file_path).name,
                "page": 1
            }
        )
    ]


def load_document(file_path: str):
    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    if extension == ".txt":
        return load_txt(file_path)

    raise ValueError(f"Unsupported file format: {extension}")

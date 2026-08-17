"""
loader.py

Load and split PDF documents.
"""

import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    DATA_DIR,
    PDF_FILES,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


def load_documents():
    """Load all hospital PDF documents."""

    documents = []

    for pdf in PDF_FILES:
        path = os.path.join(DATA_DIR, pdf)

        if os.path.exists(path):
            documents.extend(
                PyPDFLoader(path).load()
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    return splitter.split_documents(documents)
"""
embeddings.py

Create or load the FAISS vector store.
"""

import os

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from config import (
    EMBEDDING_MODEL,
    VECTOR_DB
)
from vectorstore.loader import load_documents


embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)


def load_vectorstore():
    """Load existing FAISS index or create a new one."""

    if os.path.exists(VECTOR_DB):
        return FAISS.load_local(
            VECTOR_DB,
            embeddings,
            allow_dangerous_deserialization=True
        )

    documents = load_documents()

    if not documents:
        raise RuntimeError(
            "No document chunks were created. Check that:\n"
            "1. DATA_DIR is correct\n"
            "2. PDF files exist\n"
            "3. PDFs contain extractable text"
        )
    vectorstore = FAISS.from_documents(
        documents,
        embeddings
    )

    vectorstore.save_local(VECTOR_DB)

    return vectorstore
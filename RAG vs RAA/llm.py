"""
llm.py

Initializes the OpenAI LLM used by both RAG and RAA.
"""

from langchain_openai import ChatOpenAI

from config import (
    LLM_MODEL,
    TEMPERATURE
)


def load_llm():
    """
    Returns a ChatOpenAI instance.
    """

    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=TEMPERATURE
    )
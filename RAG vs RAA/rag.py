"""
rag.py

Retrieval-Augmented Generation (RAG)
"""

import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm import load_llm
from metrics import monitor
from vectorstore.retriever import retrieve_documents


class RAGPipeline:

    def __init__(self):

        self.llm = load_llm()

        self.prompt = ChatPromptTemplate.from_template(
            """
You are a Hospital Assistant.

Answer ONLY from the provided context.

Rules:
- If the context contains a doctor's schedule, return it.
- Do not invent appointment confirmations.
- If the user asks to book an appointment, explain that you can only provide the doctor's availability from the documents.
- If the information is absent, reply exactly:
"I couldn't find that information in the hospital documents."

Context:
{context}

Question:
{question}

Answer:
"""
        )

        self.chain = (
            self.prompt
            | self.llm
            | StrOutputParser()
        )

    # --------------------------------------------------------

    @monitor(mode="RAG")
    def run(self, query: str):

        start = time.perf_counter()

        # Retrieve relevant documents
        docs = retrieve_documents(query)

        retrieval_time = round(time.perf_counter() - start, 3)

        # Build context
        context = "\n\n".join(
            doc.page_content
            for doc in docs
        )
        # Generate answer
        answer = self.chain.invoke(
            {
                "context": context,
                "question": query
            }
        )
        total_time = round(time.perf_counter() - start, 3)

        return {
            "mode": "RAG",
            "query": query,
            "context": context,
            "answer": answer,
            "metrics": {
                "retrieval_time": retrieval_time,
                "tool_calls": 0,
                "total_time": total_time
            }
        }
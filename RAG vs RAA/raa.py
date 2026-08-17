"""
raa.py

Retrieval-Augmented Agent (RAA)
"""

from datetime import date
import time
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm import load_llm
from metrics import monitor
from vectorstore.retriever import retrieve_documents
from vectorstore.tools import (
    check_doctor_schedule,
    book_appointment,
    cancel_appointment,
    check_insurance,
)

def extract_doctor(query: str):

    query = query.lower()

    if "john smith" in query:
        return "Dr. John Smith"

    if "emily johnson" in query:
        return "Dr. Emily Johnson"

    if "robert brown" in query:
        return "Dr. Robert Brown"

    return "Unknown Doctor"


def extract_date(query: str):

    query = query.lower()

    if "tomorrow" in query:
        return "Tomorrow"

    if "today" in query:
        return "Today"

    return "Next Available"

class RAAPipeline:

    def __init__(self):

        self.llm = load_llm()

        self.chain = (
            ChatPromptTemplate.from_template(
                """
You are a Hospital Assistant.

Answer using the retrieved context and tool result.

Context:
{context}

Question:
{question}

Tool Result:
{tool_result}
"""
            )
            | self.llm
            | StrOutputParser()
        )

    @monitor(mode="RAA")
    def run(self, query):

        start = time.perf_counter()

        # Retrieve relevant documents
        docs = retrieve_documents(query)

        retrieval_time = round(time.perf_counter() - start, 3)

        context = "\n\n".join(doc.page_content for doc in docs)

        # Agent decides which tool to execute
        query_lower = query.lower()

        tool_calls = 0
        tool_result = "No tool required."
        tool_start = time.perf_counter()

        if "book" in query_lower and "appointment" in query_lower:

            doctor = extract_doctor(query)
            appointment_date = extract_date(query)

            tool_result = book_appointment(
                doctor,
                appointment_date
            )
            tool_calls = 1

        elif any(phrase in query_lower for phrase in [
            "cancel my appointment",
            "cancel appointment",
            "cancel booking"
        ]):
            booking_id = "APT-1001"
            tool_result = cancel_appointment(booking_id)
            tool_calls = 1

        elif any(word in query_lower for word in [
            "verify insurance",
            "check insurance",
            "insurance eligible",
            "cashless"
        ]):
            tool_result = check_insurance(query)
            tool_calls = 1

        elif(
            ("doctor" in query_lower or "dr." in query_lower)
            and any(word in query_lower for word in [
                "available",
                "availability",
                "schedule",
                "timing"
            ])
        ):
            doctor = extract_doctor(query)

            tool_result = check_doctor_schedule(
                doctor
            )
            tool_calls = 1

        tool_time = round(time.perf_counter() - tool_start, 3)

        # Generate final response
        answer = self.chain.invoke(
            {
                "context": context,
                "question": query,
                "tool_result": tool_result,
            }
        )

        total_time = round(time.perf_counter() - start, 3)

        return {
            "mode": "RAA",
            "query": query,
            "answer": answer,
            "tool_result": tool_result,
            "metrics": {
                "retrieval_time": retrieval_time,
                "tool_time": tool_time,
                "tool_calls": tool_calls,
                "total_time": total_time,
            },
        }
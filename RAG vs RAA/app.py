"""
app.py

Hospital Assistant
Compare RAG vs RAA
"""

from rag import RAGPipeline
from raa import RAAPipeline

from metrics import (
    print_metrics,
    compare_metrics
)


rag = RAGPipeline()
raa = RAAPipeline()


def display_result(result):

    print("\n" + "=" * 80)
    print(f"{result['mode']} OUTPUT")
    print("=" * 80)

    print("\nAnswer\n")
    print(result["answer"])


def main():

    print("=" * 80)
    print("HOSPITAL ASSISTANT")
    print("=" * 80)

    print("\n1. RAG")
    print("2. RAA")
    print("3. RAG + RAA")

    choice = input("\nEnter Choice : ").strip()

    query = input("\nEnter Query : ").strip()

    # --------------------------------------------------

    if choice == "1":

        result = rag.run(query)

        display_result(result)

        print_metrics(result["metrics"])

    # --------------------------------------------------

    elif choice == "2":

        result = raa.run(query)

        display_result(result)

        print_metrics(result["metrics"])

    # --------------------------------------------------

    elif choice == "3":

        rag_result = rag.run(query)

        raa_result = raa.run(query)

        display_result(rag_result)

        display_result(raa_result)

        compare_metrics(
            rag_result["metrics"],
            raa_result["metrics"]
        )

    # --------------------------------------------------

    else:

        print("\nInvalid Choice.")


if __name__ == "__main__":

    main()
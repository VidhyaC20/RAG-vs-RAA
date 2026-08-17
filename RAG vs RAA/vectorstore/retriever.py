"""
retriever.py

Retrieve relevant documents from the FAISS vector store.
"""

from config import TOP_K
from vectorstore.embeddings import load_vectorstore

vectorstore = load_vectorstore()

def retrieve_documents(query, k=TOP_K):

    docs = vectorstore.similarity_search(query, k=k)

    #print("\n" + "=" * 80)
    #print("Retrieved Documents")
    #print("=" * 80)

    #for i, doc in enumerate(docs, 1):
        #print(f"\nDocument {i}")
        #print("-" * 40)
        #print(doc.page_content[:1000])

    #print("=" * 80)

    return docs
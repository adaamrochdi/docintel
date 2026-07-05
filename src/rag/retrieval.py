import os

from chromadb import PersistentClient
from langchain_core.retrievers import BaseRetriever
from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings

CHROMA_PATH = os.environ.get("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "documents"


def get_retriever(doc_id: str, k: int = 4) -> BaseRetriever:
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    client = PersistentClient(path=CHROMA_PATH)
    vectorstore = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k, "filter": {"doc_id": doc_id}},
    )

import os

from chromadb import PersistentClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings

CHROMA_PATH = os.environ.get("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "documents"


def _get_vectorstore() -> Chroma:
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    client = PersistentClient(path=CHROMA_PATH)
    return Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )


def ingest_document(doc_id: str, text: str) -> int:
    vectorstore = _get_vectorstore()

    existing = vectorstore.get(where={"doc_id": doc_id})
    if existing["ids"]:
        vectorstore.delete(ids=existing["ids"])

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(text)

    metadatas = [{"doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))]
    vectorstore.add_texts(texts=chunks, metadatas=metadatas)
    return len(chunks)

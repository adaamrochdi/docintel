from typing import Dict

from langchain.chains import RetrievalQA
from langchain_mistralai import ChatMistralAI

from src.rag.retrieval import get_retriever


def answer_question(question: str, doc_id: str) -> Dict:
    llm = ChatMistralAI(model="mistral-small-latest", temperature=0)
    retriever = get_retriever(doc_id=doc_id)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
    result = qa_chain.invoke({"query": question})
    return {
        "answer": result["result"],
        "source_chunks": [doc.page_content for doc in result["source_documents"]],
    }

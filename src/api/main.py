from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.classifier.predict import get_predictor
from src.rag.chain import answer_question


class ClassifyRequest(BaseModel):
    text: str


class ClassifyResponse(BaseModel):
    category: str
    confidence: float


class AskRequest(BaseModel):
    question: str
    doc_id: str


class AskResponse(BaseModel):
    answer: str
    source_chunks: List[str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        get_predictor()
    except Exception as e:
        print(f"Warning: classifier not ready at startup: {e}")
    yield


app = FastAPI(title="Document Intelligence Platform", lifespan=lifespan)


@app.post("/classify", response_model=ClassifyResponse)
def classify(request: ClassifyRequest):
    try:
        predictor = get_predictor()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    category, confidence = predictor.predict(request.text)
    return ClassifyResponse(category=category, confidence=confidence)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    result = answer_question(question=request.question, doc_id=request.doc_id)
    return AskResponse(answer=result["answer"], source_chunks=result["source_chunks"])

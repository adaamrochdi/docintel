# Document Intelligence Platform

Document classification (TF-IDF + XGBoost, tracked with MLflow) and
retrieval-augmented Q&A (LangChain + Mistral AI + ChromaDB), served over FastAPI.

## Setup

```bash
cp .env.example .env          # add your MISTRAL_API_KEY
pip install -r requirements.txt
```

## Usage

```bash
python -m src.classifier.train        # train, then put the Run ID in .env (MLFLOW_RUN_ID)
docker-compose up --build             # start the API on http://localhost:8000
pytest tests/ -v                      # run tests
```

Ingest a document before using `/ask`:

```python
from src.rag.ingest import ingest_document
ingest_document("doc-001", open("yourfile.txt").read())
```

## API

Interactive docs at `http://localhost:8000/docs`.

```bash
# POST /classify
curl -X POST http://localhost:8000/classify \
  -d '{"text": "NASA launched a new telescope into orbit."}'
# -> {"category": "sci.space", "confidence": 0.94}

# POST /ask
curl -X POST http://localhost:8000/ask \
  -d '{"question": "What does this document discuss?", "doc_id": "doc-001"}'
# -> {"answer": "...", "source_chunks": ["...", "..."]}
```

## Structure

```
src/classifier/   TF-IDF + XGBoost pipeline, training (MLflow), inference
src/rag/          chunking + ChromaDB ingestion, retrieval, Mistral QA chain
src/api/          FastAPI app: /classify and /ask
tests/            pytest suite
```

Classifier categories (20 Newsgroups): `sci.med`, `sci.space`,
`talk.politics.guns`, `comp.graphics`, `rec.autos`.

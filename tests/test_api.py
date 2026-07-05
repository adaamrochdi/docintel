from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


def test_classify_endpoint():
    mock_predictor = MagicMock()
    mock_predictor.predict.return_value = ("sci.space", 0.87)

    with patch("src.api.main.get_predictor", return_value=mock_predictor):
        with TestClient(app) as c:
            response = c.post("/classify", json={"text": "NASA launched a telescope."})
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "sci.space"
    assert 0.0 <= body["confidence"] <= 1.0


def test_ask_endpoint():
    mock_result = {
        "answer": "The document discusses space exploration.",
        "source_chunks": ["NASA launched", "to the moon"],
    }
    with patch("src.api.main.answer_question", return_value=mock_result):
        with TestClient(app) as c:
            response = c.post("/ask", json={
                "question": "What is this about?",
                "doc_id": "doc-001",
            })
    assert response.status_code == 200
    body = response.json()
    assert "answer" in body
    assert "source_chunks" in body


def test_classify_503_when_no_model():
    with patch("src.api.main.get_predictor", side_effect=RuntimeError("No runs found")):
        with TestClient(app) as c:
            response = c.post("/classify", json={"text": "some text"})
    assert response.status_code == 503

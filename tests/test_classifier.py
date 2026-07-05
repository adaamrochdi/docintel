import json
from unittest.mock import MagicMock, mock_open, patch

import pytest

from src.classifier.features import CATEGORIES, build_pipeline
from src.classifier.predict import Predictor, get_predictor


def setup_function():
    get_predictor.cache_clear()


def test_build_pipeline_structure():
    pipeline = build_pipeline()
    step_names = [name for name, _ in pipeline.steps]
    assert step_names == ["tfidf", "clf"]


def test_features_categories_count():
    assert 1 <= len(CATEGORIES) <= 5


def test_predictor_predict_format():
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = [[0.05, 0.9, 0.02, 0.02, 0.01]]
    label_map_data = {str(i): cat for i, cat in enumerate(CATEGORIES)}

    with patch("src.classifier.predict._resolve_artifacts_path", return_value="/tmp/fake_artifacts"), \
         patch("mlflow.sklearn.load_model", return_value=mock_model), \
         patch("builtins.open", mock_open(read_data=json.dumps(label_map_data))), \
         patch("json.load", return_value=label_map_data):
        p = Predictor("fake-run-id")
        category, confidence = p.predict("some medical text about blood pressure")
        assert category in CATEGORIES
        assert 0.0 <= confidence <= 1.0

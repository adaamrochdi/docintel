import json
import os
from functools import lru_cache
from typing import Tuple

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.tracking import MlflowClient

_EXPERIMENT_NAME = "document-classifier"


def _resolve_artifacts_path(run_id: str) -> str:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "mlruns")
    mlruns_path = tracking_uri.replace("file://", "")
    for exp_id in os.listdir(mlruns_path):
        candidate = os.path.join(mlruns_path, exp_id, run_id, "artifacts")
        if os.path.exists(candidate):
            return candidate
    raise RuntimeError(f"No artifacts found for run {run_id} in {mlruns_path}")


class Predictor:
    def __init__(self, run_id: str):
        artifacts = _resolve_artifacts_path(run_id)
        self._model = mlflow.sklearn.load_model(os.path.join(artifacts, "model"))
        with open(os.path.join(artifacts, "label_map.json")) as f:
            raw = json.load(f)
        self._label_map = {int(k): v for k, v in raw.items()}

    def predict(self, text: str) -> Tuple[str, float]:
        proba = self._model.predict_proba([text])[0]
        idx = int(np.argmax(proba))
        return self._label_map[idx], float(proba[idx])


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    run_id = os.environ.get("MLFLOW_RUN_ID")
    if not run_id:
        client = MlflowClient()
        experiment = client.get_experiment_by_name(_EXPERIMENT_NAME)
        if not experiment:
            raise RuntimeError("No MLflow experiment found. Run train.py first.")
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=1,
        )
        if not runs:
            raise RuntimeError("No MLflow runs found. Run train.py first.")
        run_id = runs[0].info.run_id
    return Predictor(run_id)

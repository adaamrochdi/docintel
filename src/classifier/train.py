import mlflow
import mlflow.sklearn
from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

from src.classifier.features import CATEGORIES, build_pipeline


def train(experiment_name: str = "document-classifier") -> str:
    data_train = fetch_20newsgroups(
        subset="train",
        categories=CATEGORIES,
        remove=("headers", "footers", "quotes"),
    )
    data_test = fetch_20newsgroups(
        subset="test",
        categories=CATEGORIES,
        remove=("headers", "footers", "quotes"),
    )

    le = LabelEncoder()
    y_train = le.fit_transform(data_train.target)
    y_test = le.transform(data_test.target)

    pipeline = build_pipeline()

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        mlflow.log_params({
            "categories": CATEGORIES,
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "ngram_range": "(1, 2)",
            "max_features": 50_000,
        })

        pipeline.fit(data_train.data, y_train)

        y_proba = pipeline.predict_proba(data_test.data)
        auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
        mlflow.log_metric("auc_macro_ovr", auc)
        mlflow.sklearn.log_model(pipeline, artifact_path="model")

        label_map = {int(i): name for i, name in enumerate(data_train.target_names)}
        mlflow.log_dict(label_map, "label_map.json")

        run_id = run.info.run_id
        print(f"Run ID: {run_id} | AUC: {auc:.4f}")
        return run_id


if __name__ == "__main__":
    train()

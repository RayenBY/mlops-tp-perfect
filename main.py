"""
main.py
=======
Runs the steps of model_pipeline.py from the command line, one step at a time.

Usage (inside the venv), in this order:
    python main.py prepare           # prepare_data()    -> artifacts/prepared_data.joblib
    python main.py select            # select_features() -> artifacts/selected_features.joblib
    python main.py train             # train_model()     -> artifacts/trained_model.joblib
    python main.py train --optimize  # same, with hyperparameter tuning (slow)
    python main.py save              # save_model()      -> models/modele_readmission_25.pkl
    python main.py load              # load_model(): check the saved model can be loaded
    python main.py evaluate          # load_model() + evaluate_model() on the test set
    python main.py predict           # load_model() + predict() on test patients
    python main.py all               # every step above, in order
    python main.py export            # copy the last MLflow model to mlflow_model/ (for Docker)

Options:
    --data       path to diabetic_data.csv     (default: data/diabetic_data.csv)
    --model      path of the saved model       (default: models/modele_readmission_25.pkl)
    --n-samples  number of test patients to predict (default: 10)
    --n-estimators, --max-depth, --learning-rate   XGBoost hyperparameters for 'train'

MLflow: 'train' opens a new MLflow run (hyperparameters + model), and 'evaluate'
adds the test metrics to that same run. See them with:
    mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
"""

import argparse
import os
import shutil
from datetime import datetime

import joblib
import mlflow

from model_pipeline import (
    MLFLOW_EXPERIMENT,
    REGISTERED_MODEL_NAME,
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    select_features,
    send_run_to_elasticsearch,
    send_to_elasticsearch,
    setup_mlflow,
    train_model,
)

PREPARED_PATH = "artifacts/prepared_data.joblib"
FEATURES_PATH = "artifacts/selected_features.joblib"
TRAINED_PATH = "artifacts/trained_model.joblib"  # model kept between 'train' and 'save'
PREDICTIONS_PATH = "artifacts/predictions.csv"
RUN_ID_PATH = "artifacts/mlflow_run_id.txt"  # MLflow run of the last training
EXPORT_DIR = "mlflow_model"  # MLflow model copied into the Docker image


def _load_artifact(path, step):
    """Load the output of a previous step, or explain which command to run first."""
    if not os.path.exists(path):
        raise SystemExit(f"[main] {path} not found. Run 'python main.py {step}' first.")
    print(f"[main] Loading {path}")
    return joblib.load(path)


def run_prepare(args):
    """Step 1: load, clean and split the data."""
    data = prepare_data(args.data)
    os.makedirs(os.path.dirname(PREPARED_PATH), exist_ok=True)
    joblib.dump(data, PREPARED_PATH)
    print(f"[main] Prepared data saved to {PREPARED_PATH}")


def run_select(args):
    """Step 2: select the variables common to ANOVA and Lasso."""
    data = _load_artifact(PREPARED_PATH, "prepare")
    features_sel = select_features(data["X_train"], data["y_train"], data["groups_train"])
    joblib.dump(features_sel, FEATURES_PATH)
    print(f"[main] {len(features_sel)} selected variables saved to {FEATURES_PATH}:")
    for f in features_sel:
        print(f"    - {f}")


def run_train(args):
    """Step 3: train the model (kept in artifacts/ until the 'save' step)."""
    data = _load_artifact(PREPARED_PATH, "prepare")
    features_sel = _load_artifact(FEATURES_PATH, "select")
    xgb_params = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
    }

    setup_mlflow()
    run_name = f"xgboost-{datetime.now():%Y%m%d-%H%M%S}"
    with mlflow.start_run(run_name=run_name) as run:
        pipeline, columns = train_model(
            data["X_train"],
            data["y_train"],
            features_sel,
            groups_train=data["groups_train"],
            optimize=args.optimize,
            xgb_params=xgb_params,
        )
    with open(RUN_ID_PATH, "w") as f:
        f.write(run.info.run_id)
    print(f"[main] MLflow run '{run_name}' ({run.info.run_id})")
    send_run_to_elasticsearch(run.info.run_id, "train")  # monitoring (Atelier 7)

    joblib.dump((pipeline, columns), TRAINED_PATH)
    print(f"[main] Trained model kept in {TRAINED_PATH} (run 'python main.py save' next)")


def run_save(args):
    """Step 4: save the trained model as the final .pkl file."""
    pipeline, columns = _load_artifact(TRAINED_PATH, "train")
    save_model(pipeline, columns, args.model)


def run_load(args):
    """Step 5: load the saved model and show what it contains."""
    pipeline, columns = load_model(args.model)
    print(f"[main] Pipeline steps: {[name for name, _ in pipeline.steps]}")
    print(f"[main] The model needs {len(columns)} raw columns: {columns}")


def run_evaluate(args):
    """Step 6: load the saved model and evaluate it on the test set.

    The metrics go into the MLflow run of the last training, or into a new
    'evaluate' run if there is none.
    """
    data = _load_artifact(PREPARED_PATH, "prepare")
    pipeline, columns = load_model(args.model)

    setup_mlflow()
    run_id = _last_run_id()
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else "evaluate") as run:
        evaluate_model(pipeline, columns, data["X_test"], data["y_test"])
    print(f"[main] Metrics logged to MLflow run {run.info.run_id}")
    send_run_to_elasticsearch(run.info.run_id, "evaluate")  # monitoring (Atelier 7)


def _last_run_id():
    """MLflow run of the last training, or None if there is none (or it was deleted)."""
    if not os.path.exists(RUN_ID_PATH):
        return None
    with open(RUN_ID_PATH) as f:
        run_id = f.read().strip() or None
    if run_id:
        try:
            mlflow.get_run(run_id)
        except mlflow.exceptions.MlflowException:
            return None  # run deleted or from another database
    return run_id


def run_predict(args):
    """Step 7: predict readmission for a few test patients."""
    data = _load_artifact(PREPARED_PATH, "prepare")
    pipeline, columns = load_model(args.model)
    X_new = data["X_test"].head(args.n_samples)
    result = predict(pipeline, columns, X_new)
    result["reel"] = data["y_test"].loc[result.index]
    result.to_csv(PREDICTIONS_PATH, index_label="index")
    print(result.to_string())
    print(f"[main] Predictions saved to {PREDICTIONS_PATH}")

    # monitoring (Atelier 7): what the model predicted, linked to its training run
    setup_mlflow()
    send_to_elasticsearch(
        {
            "@timestamp": datetime.now().astimezone().isoformat(),
            "step": "predict",
            "run_id": _last_run_id(),
            "experiment_name": MLFLOW_EXPERIMENT,
            "metric_n_samples": len(result),
            "metric_prediction": float(result["prediction"].mean()),  # share predicted 1
            "metric_mean_proba": float(result["proba_readmis"].mean()),
            "metric_sample_accuracy": float((result["prediction"] == result["reel"]).mean()),
        }
    )


def run_export(args):
    """Step 8: copy the latest version of the registered MLflow model to mlflow_model/,
    so the Docker image can be built with it."""
    setup_mlflow()
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    if not versions:
        raise SystemExit(
            "[main] No model in the MLflow registry. Run 'python main.py train' first."
        )
    latest = max(versions, key=lambda v: int(v.version))
    uri = f"models:/{REGISTERED_MODEL_NAME}/{latest.version}"

    shutil.rmtree(EXPORT_DIR, ignore_errors=True)
    mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=EXPORT_DIR)
    print(f"[main] {uri} (run {latest.run_id}) exported to {EXPORT_DIR}/")


STEPS = {
    "prepare": [run_prepare],
    "select": [run_select],
    "train": [run_train],
    "save": [run_save],
    "load": [run_load],
    "evaluate": [run_evaluate],
    "predict": [run_predict],
    "all": [run_prepare, run_select, run_train, run_save, run_evaluate, run_predict],
    "export": [run_export],
}


def main():
    parser = argparse.ArgumentParser(
        description="ML pipeline: hospital readmission of diabetic patients"
    )
    parser.add_argument("step", choices=list(STEPS), help="pipeline step to run")
    parser.add_argument(
        "--data", default="data/diabetic_data.csv", help="path to diabetic_data.csv"
    )
    parser.add_argument(
        "--model", default="models/modele_readmission_25.pkl", help="model file path"
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="tune hyperparameters with RandomizedSearchCV (slow)",
    )
    parser.add_argument(
        "--n-samples", type=int, default=10, help="number of test patients to predict"
    )
    parser.add_argument("--n-estimators", type=int, help="XGBoost: number of trees")
    parser.add_argument("--max-depth", type=int, help="XGBoost: depth of each tree")
    parser.add_argument("--learning-rate", type=float, help="XGBoost: learning rate")
    args = parser.parse_args()

    for step in STEPS[args.step]:
        step(args)


if __name__ == "__main__":
    main()

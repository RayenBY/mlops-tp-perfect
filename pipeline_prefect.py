"""
pipeline_prefect.py
===================
Prefect pipeline (Atelier 3): each task calls a step of main.py or a code tool,
and flows group the tasks.

Usage (inside the venv, from the project folder):
    python pipeline_prefect.py --flow all          # whole pipeline
    python pipeline_prefect.py --flow install      # install the dependencies
    python pipeline_prefect.py --flow code         # format + quality + security + tests
    python pipeline_prefect.py --flow train        # prepare data + train + save the model
    python pipeline_prefect.py --flow entrainement # same as 'train'
    python pipeline_prefect.py --flow evaluate     # load the model + evaluate it
    python pipeline_prefect.py --flow predict      # load the model + predict
    python pipeline_prefect.py --flow api          # start the FastAPI app (Ctrl+C to stop)
    python pipeline_prefect.py --flow mlflow       # start the MLflow UI (Ctrl+C to stop)
    python pipeline_prefect.py --flow train --max-depth 4 --n-estimators 500  # other params
    python pipeline_prefect.py --flow docker       # build the API image + run + test it
    python pipeline_prefect.py --flow cd --dockerhub-user <user>  # + push to Docker Hub
    python pipeline_prefect.py --flow mlflow-docker  # MLflow server image + container
    python pipeline_prefect.py --flow monitoring   # ELK up + train/evaluate/predict -> Kibana
    python pipeline_prefect.py --flow clean        # remove generated files
    python pipeline_prefect.py --flow train --optimize   # train with hyperparameter tuning
"""

import argparse
import os
import shutil
import time

# subprocess only runs fixed commands built in this file (no shell, no user input)
import subprocess  # nosec B404
import sys
from pathlib import Path

import httpx
from prefect import flow, get_run_logger, task

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable  # the interpreter running this file (the venv's python)
MAIN_PY = "main.py"
REQUIREMENTS = "requirements.txt"

# Quality and security tools only look at our own files, not the venv or the data
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
TESTS_DIR = "tests"

# FastAPI server: listen on every network interface so the API is reachable
# from Windows and from other machines, as asked in the atelier
API_HOST = os.environ.get("API_HOST", "0.0.0.0")  # nosec B104
API_PORT = os.environ.get("API_PORT", "8000")

# MLflow UI: reads the runs that main.py logs into mlflow.db (SQLite backend)
MLFLOW_BACKEND = f"sqlite:///{ROOT / 'mlflow.db'}"
MLFLOW_PORT = os.environ.get("MLFLOW_PORT", "5000")

# Docker (Atelier 6): image name = prénom_nom_classe_mlops
DOCKER_IMAGE = os.environ.get("DOCKER_IMAGE", "rayen_benyahia_classe_mlops")
DOCKER_MLFLOW_IMAGE = DOCKER_IMAGE.replace("_mlops", "_mlflow")
DOCKERHUB_USER = os.environ.get("DOCKERHUB_USER", "")
API_CONTAINER = "readmission-api"

# Monitoring (Atelier 7): where main.py sends the MLflow metrics
ES_URL = os.environ.get("ELASTICSEARCH_URL", "http://localhost:9200")
ES_INDEX = os.environ.get("ELASTICSEARCH_INDEX", "mlflow-metrics")
MLFLOW_CONTAINER = "mlflow-server"


def _run(cmd, check=True):
    """Run a command in the project folder, send its output to the Prefect logs,
    and fail the task if the command fails (unless check=False)."""
    logger = get_run_logger()
    logger.info("$ %s", " ".join(cmd))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    # cmd is a list built in this file and run without a shell
    with subprocess.Popen(  # nosec B603
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as proc:
        for line in proc.stdout:
            logger.info(line.rstrip())
        returncode = proc.wait()
    if check and returncode != 0:
        raise RuntimeError(f"Command failed (exit code {returncode}): {' '.join(cmd)}")


def _main(step, *extra):
    """Run one step of main.py."""
    _run([PYTHON, MAIN_PY, step, *extra])


# ----------------------------------------------------------------------------
# Tasks: project and environment
# ----------------------------------------------------------------------------
@task(name="fetch-project")
def fetch_project():
    """Get the latest version of the project from the remote git repository."""
    logger = get_run_logger()
    if not (ROOT / ".git").exists():
        logger.warning("Not a git repository: skipping 'git pull'.")
        return
    if "[remote " not in (ROOT / ".git" / "config").read_text(encoding="utf-8"):
        logger.warning("No git remote configured: skipping 'git pull'.")
        return
    _run(["git", "pull", "--ff-only"])


@task(name="install-dependencies", retries=2, retry_delay_seconds=10)
def install_dependencies():
    """Install the packages listed in requirements.txt."""
    _run([PYTHON, "-m", "pip", "install", "-q", "-r", REQUIREMENTS])
    get_run_logger().info("Dependencies installed.")


# ----------------------------------------------------------------------------
# Tasks: code checks
# ----------------------------------------------------------------------------
@task(name="format-code")
def format_code():
    """Format the code with black."""
    _run([PYTHON, "-m", "black", *CODE_FILES, TESTS_DIR])


@task(name="check-quality")
def check_quality():
    """Check the code style and common errors with flake8."""
    _run([PYTHON, "-m", "flake8", *CODE_FILES, TESTS_DIR])
    get_run_logger().info("flake8: no problem found.")


@task(name="check-security")
def check_security():
    """Look for security issues with bandit."""
    _run([PYTHON, "-m", "bandit", "-q", *CODE_FILES])
    get_run_logger().info("bandit: no security issue found.")


@task(name="run-tests")
def run_tests():
    """Run the unit tests with pytest."""
    _run([PYTHON, "-m", "pytest", TESTS_DIR])


# ----------------------------------------------------------------------------
# Tasks: data and model (each one calls a step of main.py)
# ----------------------------------------------------------------------------
@task(name="prepare-data")
def prepare_data():
    """Load, clean and split the data."""
    _main("prepare")
    get_run_logger().info("Data preparation complete.")


@task(name="select-features")
def select_features():
    """Select the variables kept by both ANOVA and Lasso."""
    _main("select")


@task(name="train-model")
def train_model(
    optimize: bool = False,
    n_estimators: int | None = None,
    max_depth: int | None = None,
    learning_rate: float | None = None,
):
    """Train the XGBoost model (logged as a new MLflow run)."""
    args = ["--optimize"] if optimize else []
    for flag, value in [
        ("--n-estimators", n_estimators),
        ("--max-depth", max_depth),
        ("--learning-rate", learning_rate),
    ]:
        if value is not None:
            args += [flag, str(value)]
    _main("train", *args)


@task(name="save-model")
def save_model():
    """Save the trained model to models/."""
    _main("save")


@task(name="load-model")
def load_model():
    """Check that the saved model can be loaded."""
    _main("load")


@task(name="evaluate-model")
def evaluate_model():
    """Evaluate the saved model on the test set."""
    _main("evaluate")


@task(name="predict")
def predict(n_samples: int = 10):
    """Predict readmission for a few test patients."""
    _main("predict", "--n-samples", str(n_samples))


@task(name="start-api")
def start_api():
    """Start the FastAPI app with uvicorn (runs until Ctrl+C)."""
    get_run_logger().info("API docs: http://127.0.0.1:%s/docs", API_PORT)
    _run([PYTHON, "-m", "uvicorn", "app:app", "--host", API_HOST, "--port", API_PORT])


@task(name="start-mlflow-ui")
def start_mlflow_ui():
    """Start the MLflow web interface (runs until Ctrl+C)."""
    get_run_logger().info("MLflow UI: http://127.0.0.1:%s", MLFLOW_PORT)
    _run(
        [
            PYTHON,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            MLFLOW_BACKEND,
            "--host",
            API_HOST,
            "--port",
            MLFLOW_PORT,
        ]
    )


# ----------------------------------------------------------------------------
# Tasks: Docker (Atelier 6)
# ----------------------------------------------------------------------------
@task(name="export-mlflow-model")
def export_mlflow_model():
    """Copy the latest registered MLflow model to mlflow_model/ (goes into the image)."""
    _main("export")


@task(name="docker-build")
def docker_build(image: str, dockerfile: str = "Dockerfile"):
    """Build the Docker image."""
    _run(["docker", "build", "-f", dockerfile, "-t", image, "."])
    _run(["docker", "images", image])


@task(name="docker-run")
def docker_run(image: str, container: str, port: str, inner_port: str, volume: str = ""):
    """(Re)start a container from the image, in the background."""
    _run(["docker", "rm", "-f", container], check=False)  # remove the old one, if any
    cmd = ["docker", "run", "-d", "--name", container, "-p", f"{port}:{inner_port}"]
    if volume:
        cmd += ["-v", volume]
    _run([*cmd, image])
    get_run_logger().info("Container '%s' running on http://127.0.0.1:%s", container, port)


@task(name="test-api-container", retries=1)
def test_api_container():
    """Wait for the API in the container, then send it one prediction."""
    logger = get_run_logger()
    base = f"http://127.0.0.1:{API_PORT}"
    for _ in range(30):
        try:
            status = httpx.get(f"{base}/", timeout=2).json()
            if status.get("model_loaded"):
                break
        except httpx.HTTPError:
            pass
        time.sleep(1)
    else:
        raise RuntimeError(f"The API in the container did not start: {base}")
    logger.info("GET / -> %s", status)

    from app import Patient  # the same example as in the Swagger page

    example = Patient.model_config["json_schema_extra"]["examples"][0]
    response = httpx.post(f"{base}/predict", json=example, timeout=10)
    response.raise_for_status()
    logger.info("POST /predict -> %s", response.json())


@task(name="docker-push")
def docker_push(image: str, user: str):
    """Tag the image with the Docker Hub account and push it (needs 'docker login')."""
    logger = get_run_logger()
    if not user:
        logger.warning("No Docker Hub user (--dockerhub-user or DOCKERHUB_USER): push skipped.")
        return
    remote = f"{user}/{image}:latest"
    _run(["docker", "tag", image, remote])
    _run(["docker", "push", remote])
    logger.info("Pushed: https://hub.docker.com/r/%s/%s", user, image)


# ----------------------------------------------------------------------------
# Tasks: monitoring with Elasticsearch + Kibana (Atelier 7)
# ----------------------------------------------------------------------------
@task(name="start-monitoring-stack")
def start_monitoring_stack():
    """Start Elasticsearch and Kibana (docker-compose.yml) and wait until they are healthy."""
    _run(["docker", "compose", "up", "-d", "--wait"])
    get_run_logger().info("Elasticsearch: %s   Kibana: http://127.0.0.1:5601", ES_URL)


@task(name="check-elasticsearch")
def check_elasticsearch():
    """Count the documents the pipeline sent to Elasticsearch, by step."""
    logger = get_run_logger()
    query = {"size": 0, "aggs": {"steps": {"terms": {"field": "step"}}}}
    response = httpx.post(f"{ES_URL}/{ES_INDEX}/_search", json=query, timeout=10)
    response.raise_for_status()
    body = response.json()
    logger.info("Index '%s': %s documents", ES_INDEX, body["hits"]["total"]["value"])
    for bucket in body["aggregations"]["steps"]["buckets"]:
        logger.info("  step=%s: %s", bucket["key"], bucket["doc_count"])


# ----------------------------------------------------------------------------
# Flows
# ----------------------------------------------------------------------------
@flow(name="install", log_prints=True)
def flow_install():
    install_dependencies()


@flow(name="code", log_prints=True)
def flow_code():
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="prepare", log_prints=True)
def flow_prepare():
    prepare_data()
    select_features()


@flow(name="train", log_prints=True)
def flow_train(
    optimize: bool = False,
    n_estimators: int | None = None,
    max_depth: int | None = None,
    learning_rate: float | None = None,
):
    prepare_data()
    select_features()
    train_model(optimize, n_estimators, max_depth, learning_rate)
    save_model()


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    load_model()
    evaluate_model()


@flow(name="predict", log_prints=True)
def flow_predict(n_samples: int = 10):
    predict(n_samples)


@flow(name="all", log_prints=True)
def flow_all(
    optimize: bool = False,
    n_estimators: int | None = None,
    max_depth: int | None = None,
    learning_rate: float | None = None,
):
    fetch_project()
    install_dependencies()
    # code checks, right after the dependencies and before the data
    format_code()
    check_quality()
    check_security()
    run_tests()
    # data and model
    prepare_data()
    select_features()
    train_model(optimize, n_estimators, max_depth, learning_rate)
    save_model()
    load_model()
    evaluate_model()
    predict()


@flow(name="api", log_prints=True)
def flow_api():
    load_model()  # fail early if there is no trained model
    start_api()


@flow(name="mlflow", log_prints=True)
def flow_mlflow():
    start_mlflow_ui()


@flow(name="docker", log_prints=True)
def flow_docker():
    """Build the API image with the MLflow model and run it locally."""
    export_mlflow_model()
    docker_build(DOCKER_IMAGE)
    docker_run(DOCKER_IMAGE, API_CONTAINER, API_PORT, "8000")
    test_api_container()


@flow(name="cd", log_prints=True)
def flow_cd(dockerhub_user: str = DOCKERHUB_USER):
    """Continuous deployment: build the image, test it in a container, push it to Docker Hub."""
    export_mlflow_model()
    docker_build(DOCKER_IMAGE)
    docker_run(DOCKER_IMAGE, API_CONTAINER, API_PORT, "8000")
    test_api_container()
    docker_push(DOCKER_IMAGE, dockerhub_user)


@flow(name="mlflow-docker", log_prints=True)
def flow_mlflow_docker(dockerhub_user: str = DOCKERHUB_USER):
    """Build and run the MLflow server image (metrics + models kept in a Docker volume)."""
    docker_build(DOCKER_MLFLOW_IMAGE, "Dockerfile.mlflow")
    docker_run(DOCKER_MLFLOW_IMAGE, MLFLOW_CONTAINER, MLFLOW_PORT, "5000", "mlflow-data:/mlflow")
    docker_push(DOCKER_MLFLOW_IMAGE, dockerhub_user)


@flow(name="monitoring", log_prints=True)
def flow_monitoring(
    n_estimators: int | None = None,
    max_depth: int | None = None,
    learning_rate: float | None = None,
):
    """Train, evaluate and predict; each step sends its MLflow metrics to Elasticsearch."""
    start_monitoring_stack()
    prepare_data()
    select_features()
    train_model(False, n_estimators, max_depth, learning_rate)
    save_model()
    evaluate_model()
    predict()
    check_elasticsearch()


@flow(name="clean", log_prints=True)
def flow_clean():
    """Remove generated files (the saved model in models/ is kept)."""
    for folder in ["artifacts", ".pytest_cache", "__pycache__", f"{TESTS_DIR}/__pycache__"]:
        path = ROOT / folder
        if path.exists():
            shutil.rmtree(path)
            print(f"Removed {path}")


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "prepare": flow_prepare,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "all": flow_all,
    "api": flow_api,
    "mlflow": flow_mlflow,
    "docker": flow_docker,
    "cd": flow_cd,
    "mlflow-docker": flow_mlflow_docker,
    "monitoring": flow_monitoring,
    "clean": flow_clean,
}


def main():
    parser = argparse.ArgumentParser(description="Prefect ML pipeline")
    parser.add_argument("--flow", choices=list(FLOWS), default="all", help="flow to run")
    parser.add_argument(
        "--optimize", action="store_true", help="tune hyperparameters (train and all flows)"
    )
    # XGBoost hyperparameters for the train and all flows (each one = a new MLflow run)
    parser.add_argument("--n-estimators", type=int, help="number of trees")
    parser.add_argument("--max-depth", type=int, help="depth of each tree")
    parser.add_argument("--learning-rate", type=float, help="learning rate")
    parser.add_argument(
        "--dockerhub-user", default=DOCKERHUB_USER, help="Docker Hub account (cd flow)"
    )
    args = parser.parse_args()

    if args.flow in ("cd", "mlflow-docker"):
        FLOWS[args.flow](dockerhub_user=args.dockerhub_user)
    elif args.flow == "monitoring":
        FLOWS[args.flow](
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
        )
    elif args.flow in ("train", "entrainement", "all"):
        FLOWS[args.flow](
            optimize=args.optimize,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
        )
    else:
        FLOWS[args.flow]()


if __name__ == "__main__":
    main()

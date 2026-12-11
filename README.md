# MLOps – Atelier 3: ML pipeline with Prefect

Predicts whether a diabetic patient will be **readmitted to hospital**, using the
*Diabetes 130-US Hospitals (1999–2008)* dataset. The model code is modular
(`model_pipeline.py` + `main.py`), and every step is orchestrated with **Prefect**:
code checks, data preparation, training, evaluation, prediction, and daily scheduled runs.

## Project structure

```
.
├── data/diabetic_data.csv     # dataset
├── model_pipeline.py          # ML functions: prepare, select, train, evaluate, save, load, predict
├── main.py                    # runs one step of model_pipeline.py from the command line
├── pipeline_prefect.py        # Prefect tasks and flows
├── deploiement_prefect.py     # Prefect deployments + daily schedules
├── app.py                     # FastAPI REST API exposing predict()
├── tests/                     # unit tests (pytest)
├── screenshots/               # Prefect server, worker and UI screenshots
├── requirements.txt
├── pyproject.toml             # black + pytest settings
└── .flake8                    # flake8 settings
```

Generated files (`artifacts/`, `models/`) are not tracked: the pipeline rebuilds them.

## Setup

Tested on Ubuntu 24.04 (WSL) with Python 3.12.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## The model pipeline (`main.py`)

Each step saves its output so the next one can pick it up:

```bash
python main.py prepare    # clean + split the data      -> artifacts/prepared_data.joblib
python main.py select     # ANOVA ∩ Lasso features      -> artifacts/selected_features.joblib
python main.py train      # train XGBoost (--optimize to tune hyperparameters)
python main.py save       # save the model              -> models/modele_readmission_25.pkl
python main.py load       # check the saved model loads
python main.py evaluate   # metrics on the test set
python main.py predict    # predictions for test patients -> artifacts/predictions.csv
python main.py all        # every step in order
```

The train/test split is grouped by patient, so a patient never appears in both sets.

## Prefect pipeline (`pipeline_prefect.py`)

```bash
python pipeline_prefect.py --flow <name>
```

| Flow | What it runs |
|------|--------------|
| `install` | `pip install -r requirements.txt` |
| `code` | format (black) → quality (flake8) → security (bandit) → unit tests (pytest) |
| `prepare` | data preparation + feature selection |
| `train` (or `entrainement`) | prepare → select → train → save |
| `evaluate` | load the model → evaluate it |
| `predict` | predictions on test patients |
| `all` | git pull → install → code checks → prepare → select → train → save → load → evaluate → predict |
| `api` | load the model → start the FastAPI app (see below) |
| `clean` | delete generated files (keeps the saved model) |

Add `--optimize` to `train` or `all` to tune the hyperparameters (slow).

The quality and security checks only scan `model_pipeline.py`, `main.py` and
`pipeline_prefect.py`, so they stay fast and skip the venv and the data.

## Scheduled runs (`deploiement_prefect.py`)

| Deployment | Schedule (Africa/Tunis) |
|------------|-------------------------|
| `all/ml-pipeline-all` | every day at 02:00 |
| `code/ml-pipeline-code` | every day at 01:00 |
| `install`, `train`, `evaluate`, `predict`, `clean` | on demand |

Use 3 terminals, each with the venv activated and in the project folder:

```bash
# Terminal 1 – server + UI (http://localhost:4200)
prefect server start

# Terminal 2 – worker: registers the deployments and runs them
prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
python deploiement_prefect.py

# Terminal 3 – trigger runs by hand
prefect deployment ls
prefect deployment run 'all/ml-pipeline-all'
prefect deployment run 'train/ml-pipeline-train'
```

## REST API (`app.py`) – Atelier 4

`app.py` exposes the `predict()` function with **FastAPI**. The trained model is loaded
from disk when the API starts (path in `MODEL_PATH`, default `models/modele_readmission_25.pkl`).

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
# or through Prefect:
python pipeline_prefect.py --flow api
```

Interactive documentation (Swagger): http://127.0.0.1:8000/docs

| Route | Method | What it does |
|-------|--------|--------------|
| `/` | GET | checks the API is up and the model is loaded |
| `/predict` | POST | predicts readmission for one patient |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "race": "Caucasian", "admission_type_id": 1, "discharge_disposition_id": 2,
  "admission_source_id": 7, "time_in_hospital": 1, "payer_code": "Unknown",
  "medical_specialty": "Cardiology", "num_lab_procedures": 28, "num_procedures": 0,
  "num_medications": 15, "number_emergency": 0, "number_inpatient": 0,
  "diag_3": "Diabetes", "number_diagnoses": 4, "insulin": "Down", "change": "Ch",
  "diabetesMed": "Yes", "age_num": 75, "total_visites": 0, "nb_changements_med": 1
}'
```

Response:

```json
{"prediction": 1, "label": "Readmis", "proba_readmis": 0.5855}
```

Errors: `422` if a field is missing or invalid, `503` if no model is loaded,
`500` if the prediction fails.

## Experiment tracking with MLflow – Atelier 5

Every `python main.py train` opens a new **MLflow run** in the experiment
`readmission-diabete` (SQLite backend: `mlflow.db`):

- **parameters** (`mlflow.log_param`): n_estimators, max_depth, learning_rate, subsample, ...
- **metrics** (`mlflow.log_metric`): train time, then `test_accuracy`, `test_precision`,
  `test_recall`, `test_f1`, `test_roc_auc` added by `python main.py evaluate`
- **model** (`mlflow.sklearn.log_model`): registered as `readmission-xgboost` (a new version per run)
- **artifacts** (`mlflow.log_artifact`): confusion matrix, classification report, selected features

```bash
# launch the MLflow UI (http://127.0.0.1:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 &
# or the automated command, through Prefect:
python pipeline_prefect.py --flow mlflow

# compare runs: train again with other hyperparameters
python pipeline_prefect.py --flow train --max-depth 4 --n-estimators 500
python pipeline_prefect.py --flow evaluate
```

## Docker – Atelier 6

The API image contains only what it needs to serve predictions (`requirements-docker.txt`,
`.dockerignore`): the code, and the **latest model registered in MLflow**, exported to
`mlflow_model/` by `python main.py export`. In the container the API loads it with
`mlflow.sklearn.load_model` (`MODEL_URI=/app/mlflow_model`).

```bash
python main.py export                                   # MLflow model -> mlflow_model/
docker build -t rayen_benyahia_<classe>_mlops .
docker images
docker run -d -p 8000:8000 --name readmission-api rayen_benyahia_<classe>_mlops
# http://127.0.0.1:8000/docs (Swagger)  -  http://127.0.0.1:8000/ui (web form)

docker login
docker tag rayen_benyahia_<classe>_mlops <dockerhub_user>/rayen_benyahia_<classe>_mlops:latest
docker push <dockerhub_user>/rayen_benyahia_<classe>_mlops:latest
```

Automated with Prefect:

| Flow | Tasks |
|------|-------|
| `docker` | export-mlflow-model → docker-build → docker-run → test-api-container |
| `cd` | same as `docker` + docker-push (Docker Hub) |
| `mlflow-docker` | builds `Dockerfile.mlflow` (MLflow server) and runs it with a volume |

```bash
export DOCKER_IMAGE=rayen_benyahia_<classe>_mlops
python pipeline_prefect.py --flow cd --dockerhub-user <dockerhub_user>
```

MLflow server in Docker (metrics and models stored in the `mlflow-data` volume):

```bash
python pipeline_prefect.py --flow mlflow-docker
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python main.py train   # logs into the container
```

## Monitoring with Elasticsearch & Kibana – Atelier 7

`docker-compose.yml` starts **Elasticsearch** (http://localhost:9200) and **Kibana**
(http://localhost:5601). After each MLflow step, `main.py` sends a document to the
Elasticsearch index `mlflow-metrics` (mapping in `elasticsearch_mapping.json`):

| Step | What is sent |
|------|--------------|
| `train` | run id/name, status, duration, hyperparameters (`param_*`), train time |
| `evaluate` | the same run with the test metrics (`metric_test_roc_auc`, `metric_test_f1`, ...) |
| `predict` | share of patients predicted readmitted, mean probability, accuracy on the samples |

If Elasticsearch is not running, the pipeline only prints a warning and goes on.

```bash
docker compose up -d                       # Elasticsearch + Kibana
python pipeline_prefect.py --flow mlflow   # MLflow UI (another terminal)
python pipeline_prefect.py --flow monitoring --max-depth 4 --n-estimators 500
```

In Kibana: Dev Tools (index `mlflow-metrics`), Stack Management > Data Views
(`mlflow-metrics`, time field `@timestamp`), then Discover.

## Tests

```bash
python -m pytest
```

The tests cover diagnosis grouping, data preparation (on a sample of the dataset),
saving and loading the model, prediction, and the API routes.

## Results

XGBoost on 25 selected variables, test set (19,870 encounters):

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|----------|-----------|--------|----|---------|
| 0.636 | 0.639 | 0.524 | 0.576 | 0.686 |

## Screenshots

**Terminal 1 – `prefect server start`**

![Prefect server](screenshots/1_terminal_prefect_server.jpg)

**Terminal 2 – `python deploiement_prefect.py`**

![Deployments served](screenshots/2_terminal_deploiement_prefect.jpg)

**Prefect UI – Deployments**

![Prefect UI](screenshots/3_prefect_ui_deployments.png)

**API – `uvicorn app:app --reload --host 0.0.0.0 --port 8000`**

![Uvicorn](screenshots/8_terminal_uvicorn.png)

**API – `POST /predict` in Swagger (200)**

![Prediction](screenshots/4_api_predict_200.png)

**API – missing field (422)**

![Validation error](screenshots/5_api_predict_422_missing_field.png)

**`python pipeline_prefect.py --flow api`**

![Prefect api flow](screenshots/6_terminal_prefect_flow_api.png)

**Prefect UI – `api` flow runs**

![Prefect api runs](screenshots/7_prefect_ui_api_runs.png)

### Atelier 6 – Docker

Full report: [Atelier6_Docker_Rayen_BenYahia.pdf](Atelier6_Docker_Rayen_BenYahia.pdf) ·
Image: [rayennby/rayen_benyahia_4das10_mlops](https://hub.docker.com/r/rayennby/rayen_benyahia_4das10_mlops)

**`docker build` and `docker images`**

![docker build](screenshots/13_docker_build.png)

![docker images](screenshots/14_docker_images.png)

**Container running, model loaded from MLflow**

![docker logs](screenshots/16_docker_logs_model_loaded.png)

**`POST /predict` on the container (Swagger) and the web form `/ui`**

![Swagger](screenshots/17_container_swagger_predict.png)

![Web UI](screenshots/18_container_web_ui.png)

**`docker push` and the image on Docker Hub**

![docker push](screenshots/21_docker_push.png)

![Docker Hub](screenshots/22_dockerhub_repository.png)

**Prefect `cd` flow: export, build, run, test, push**

![Prefect cd tasks](screenshots/25_prefect_ui_cd_tasks.png)

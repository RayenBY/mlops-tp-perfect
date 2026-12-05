# Image of the readmission prediction API (FastAPI) with the model exported from MLflow.
#
# Before building, export the latest registered model from MLflow:
#     python main.py export          -> mlflow_model/
# Build and run:
#     docker build -t rayen_benyahia_<classe>_mlops .
#     docker run -d -p 8000:8000 --name readmission-api rayen_benyahia_<classe>_mlops
# Then open http://127.0.0.1:8000/docs (Swagger) or http://127.0.0.1:8000/ui (web form)

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1) dependencies first: this layer stays cached while only the code changes
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# 2) the code and the MLflow model (everything else is excluded by .dockerignore)
COPY model_pipeline.py app.py ui.html ./
COPY mlflow_model/ ./mlflow_model/

# the API loads the model from the MLflow model folder
ENV MODEL_URI=/app/mlflow_model

# run as a normal user, not root
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

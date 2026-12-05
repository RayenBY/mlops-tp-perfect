"""
app.py
======
REST API (FastAPI) exposing the predict() function of model_pipeline.py.

Start it (inside the venv, from the project folder):
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
or through Prefect:
    python pipeline_prefect.py --flow api

Interactive documentation (Swagger): http://127.0.0.1:8000/docs
Web form to test a prediction:       http://127.0.0.1:8000/ui

Where the model comes from:
    MODEL_URI  set   -> an MLflow model (folder exported by 'python main.py export',
                        or a URI like models:/readmission-xgboost/latest). Used in Docker.
    MODEL_URI  unset -> the .pkl file in MODEL_PATH (default models/modele_readmission_25.pkl)
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

MODEL_PATH = os.environ.get("MODEL_PATH", "models/modele_readmission_25.pkl")
MODEL_URI = os.environ.get("MODEL_URI")
UI_PAGE = Path(__file__).resolve().parent / "ui.html"

# Filled at startup by lifespan(): {"pipeline": ..., "columns": [...], "source": ...}
model = {}


def load_mlflow_model(uri):
    """Load a model folder saved by mlflow.sklearn and the raw columns it needs
    (read from the signature in its MLmodel file)."""
    import mlflow.sklearn
    from mlflow.models import Model

    pipeline = mlflow.sklearn.load_model(uri)
    columns = Model.load(uri).get_input_schema().input_names()
    return pipeline, columns


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained model once, when the API starts."""
    source = MODEL_URI or MODEL_PATH
    try:
        if MODEL_URI:
            model["pipeline"], model["columns"] = load_mlflow_model(MODEL_URI)
        else:
            model["pipeline"], model["columns"] = load_model(MODEL_PATH)
        model["source"] = source
        print(f"Model loaded from {source}")
    except Exception as e:
        # The API still starts; /predict answers 503 until a model exists
        print(f"WARNING: no model loaded from {source}: {e}")
    yield
    model.clear()


app = FastAPI(
    title="Readmission prediction API",
    description="Predicts whether a diabetic patient will be readmitted to hospital.",
    version="1.0.0",
    lifespan=lifespan,
)


class Patient(BaseModel):
    """The 20 columns the model needs, as produced by prepare_data()."""

    race: Literal["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Unknown"]
    admission_type_id: int = Field(ge=1, description="Admission type code (1 = Emergency, ...)")
    discharge_disposition_id: int = Field(ge=1, description="Discharge code (1 = Home, ...)")
    admission_source_id: int = Field(ge=1, description="Admission source code (7 = ER, ...)")
    time_in_hospital: int = Field(ge=0, description="Days in hospital")
    payer_code: str = Field(description="Insurance code (MC, BC, ...) or 'Unknown'")
    medical_specialty: str = Field(description="Admitting doctor's specialty, or 'Other'")
    num_lab_procedures: int = Field(ge=0)
    num_procedures: int = Field(ge=0)
    num_medications: int = Field(ge=0)
    number_emergency: int = Field(ge=0, description="Emergency visits in the past year")
    number_inpatient: int = Field(ge=0, description="Inpatient visits in the past year")
    diag_3: Literal[
        "Circulatory",
        "Respiratory",
        "Digestive",
        "Diabetes",
        "Injury",
        "Musculoskeletal",
        "Genitourinary",
        "Neoplasms",
        "Other",
        "Unknown",
    ] = Field(description="Disease family of the 3rd diagnosis")
    number_diagnoses: int = Field(ge=0)
    insulin: Literal["No", "Steady", "Up", "Down"]
    change: Literal["Ch", "No"] = Field(description="Diabetes medication changed (Ch) or not")
    diabetesMed: Literal["Yes", "No"]
    age_num: int = Field(ge=0, le=100, description="Age (middle of the 10-year bracket)")
    total_visites: int = Field(ge=0, description="Outpatient + emergency + inpatient visits")
    nb_changements_med: int = Field(ge=0, description="Number of medications changed")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "race": "Caucasian",
                    "admission_type_id": 1,
                    "discharge_disposition_id": 2,
                    "admission_source_id": 7,
                    "time_in_hospital": 1,
                    "payer_code": "Unknown",
                    "medical_specialty": "Cardiology",
                    "num_lab_procedures": 28,
                    "num_procedures": 0,
                    "num_medications": 15,
                    "number_emergency": 0,
                    "number_inpatient": 0,
                    "diag_3": "Diabetes",
                    "number_diagnoses": 4,
                    "insulin": "Down",
                    "change": "Ch",
                    "diabetesMed": "Yes",
                    "age_num": 75,
                    "total_visites": 0,
                    "nb_changements_med": 1,
                }
            ]
        }
    }


class Prediction(BaseModel):
    prediction: int = Field(description="1 = readmitted, 0 = not readmitted")
    label: str
    proba_readmis: float = Field(description="Probability of readmission")


@app.get("/")
def home():
    """Check that the API is running and the model is loaded."""
    return {
        "message": "Readmission prediction API - see /docs",
        "model_loaded": "pipeline" in model,
        "model_source": MODEL_URI or MODEL_PATH,
    }


@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
def ui():
    """Web form to fill in a patient and get the prediction."""
    return UI_PAGE.read_text(encoding="utf-8")


@app.post("/predict", response_model=Prediction)
def predict_readmission(patient: Patient):
    """
    Predict whether the patient will be readmitted.

    Args:
        patient: the patient's characteristics (JSON body)

    Returns:
        the prediction (0/1), its label and the probability of readmission

    Raises:
        HTTPException 503 if no model is loaded, 500 if the prediction fails
    """
    if "pipeline" not in model:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded from {MODEL_URI or MODEL_PATH}. Train and save it first.",
        )
    try:
        X = pd.DataFrame([patient.model_dump()])
        # the model was trained with these codes as text
        for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
            X[col] = X[col].astype(str)
        result = predict(model["pipeline"], model["columns"], X).iloc[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    prediction = int(result["prediction"])
    return Prediction(
        prediction=prediction,
        label="Readmis" if prediction == 1 else "Non readmis",
        proba_readmis=round(float(result["proba_readmis"]), 4),
    )

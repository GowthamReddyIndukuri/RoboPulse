
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.database import (
    SessionLocal,
    PredictionHistory,
    create_tables,
)


# ==========================================
# 1. PROJECT PATHS AND MODEL LOADING
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT_DIR
    / "ml"
    / "saved_model"
    / "best_model.joblib"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

saved_artifact = joblib.load(MODEL_PATH)

model = saved_artifact["model"]
THRESHOLD = saved_artifact["threshold"]


# ==========================================
# 2. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="RoboPulse API",
    description=(
        "AI-powered predictive maintenance "
        "and machine monitoring API"
    ),
    version="1.0.0",
)

# Initialize SQLite database tables
create_tables()


# ==========================================
# 3. MACHINE SENSOR INPUT SCHEMA
# ==========================================

class MachineData(BaseModel):

    machine_type: str = Field(
        default="M",
        pattern="^[LMH]$"
    )

    air_temperature: float = Field(
        default=298.0,
        ge=250,
        le=350
    )

    process_temperature: float = Field(
        default=308.0,
        ge=250,
        le=400
    )

    rotational_speed: float = Field(
        default=1500.0,
        gt=0,
        le=10000
    )

    torque: float = Field(
        default=40.0,
        ge=0,
        le=200
    )

    tool_wear: float = Field(
        default=100.0,
        ge=0,
        le=500
    )


# ==========================================
# 4. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Welcome to RoboPulse API",
        "status": "online",
        "model": "Random Forest",
        "threshold": THRESHOLD,
    }


# ==========================================
# 5. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "database": "connected",
    }


# ==========================================
# 6. MACHINE FAILURE PREDICTION
# ==========================================

@app.post("/predict")
def predict(data: MachineData):

    db = SessionLocal()

    try:

        # Prepare sensor readings for ML model
        input_data = pd.DataFrame([
            {
                "Type": data.machine_type,
                "Air temperature [K]": data.air_temperature,
                "Process temperature [K]": data.process_temperature,
                "Rotational speed [rpm]": data.rotational_speed,
                "Torque [Nm]": data.torque,
                "Tool wear [min]": data.tool_wear,
            }
        ])

        # Generate failure probability
        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        # Apply optimized decision threshold
        prediction = int(probability >= THRESHOLD)

        status = (
            "Potential Failure"
            if prediction == 1
            else "Normal"
        )

        # Create database record
        history = PredictionHistory(
            machine_type=data.machine_type,
            air_temperature=data.air_temperature,
            process_temperature=data.process_temperature,
            rotational_speed=data.rotational_speed,
            torque=data.torque,
            tool_wear=data.tool_wear,
            prediction=prediction,
            failure_probability=probability,
            status=status,
        )

        # Save prediction to SQLite
        db.add(history)
        db.commit()
        db.refresh(history)

        # Return prediction response
        return {
            "prediction": prediction,
            "status": status,
            "failure_probability": round(probability, 4),
            "threshold": THRESHOLD,
            "model": "Random Forest",
            "history_id": history.id,
            "message": "Prediction saved successfully",
        }

    except Exception as error:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )

    finally:

        db.close()

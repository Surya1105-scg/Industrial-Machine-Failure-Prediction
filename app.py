
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
import joblib
import pandas as pd

app = FastAPI(
    title="Industrial Machine Failure Prediction API",
    description="Predicts next-shift machine failure risk",
    version="1.0"
)

model = joblib.load("models/production_model.pkl")

class MachineInput(BaseModel):

    operating_hours: float = Field(ge=0, le=24)
    temperature: float = Field(ge=0, le=200)
    vibration: float = Field(ge=0, le=50)
    workload: float = Field(ge=0, le=100)
    pressure: float = Field(ge=0, le=200)
    maintenance_days: int = Field(ge=0, le=1000)
    machine_age: int = Field(ge=0, le=100)

    @field_validator("temperature", "vibration", "pressure",
                     "operating_hours", "workload")
    @classmethod
    def valid_sensor_values(cls, value):
        if not pd.notna(value):
            raise ValueError("Sensor value must be valid")
        return value


def generate_features(data):

    temperature_stress = (
        data.temperature - 40
    ) / 50

    vibration_stress = (
        data.vibration * data.workload / 100
    )

    maintenance_risk = (
        data.maintenance_days / 30
    ) * (1 + data.machine_age / 15)

    return pd.DataFrame([{
        "operating_hours": data.operating_hours,
        "temperature": data.temperature,
        "vibration": data.vibration,
        "workload": data.workload,
        "pressure": data.pressure,
        "maintenance_days": data.maintenance_days,
        "machine_age": data.machine_age,
        "temperature_stress": temperature_stress,
        "vibration_stress": vibration_stress,
        "maintenance_risk": maintenance_risk
    }])


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "MachineFailurePrediction"
    }


@app.post("/predict")
def predict(data: MachineInput):

    features = generate_features(data)

    prediction = int(model.predict(features)[0])

    risk_class = "High" if prediction == 1 else "Normal"

    return {
        "machine_failure_risk": risk_class,
        "prediction": prediction
    }

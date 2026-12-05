# Industrial Machine Failure Prediction

## Problem Statement
Predict whether an industrial machine is likely to fail during its next operating shift using sensor readings, workload and maintenance history.

## Dataset
- V1: 300 normal workload records.
- V2: 150 increased workload records.
- Target: failure (0 = Normal, 1 = High).

## Feature Engineering
1. Temperature Stress
2. Vibration Stress
3. Maintenance Risk

## Algorithms
Random Forest Classifier.

## MLOps Tools
- Python
- Pandas and NumPy
- Scikit-learn
- MLflow
- Prefect
- FastAPI
- GitHub Actions

## API Endpoints
- GET /health
- POST /predict

## Model Evaluation
Precision, Recall, F1-score and Confusion Matrix.

The positive-class F1-score and confusion matrix are documented from the actual experiment results.

## Execution
Run the FastAPI application:

uvicorn app:app --host 0.0.0.0 --port 8000

Run tests:

pytest -v test_app.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load model on startup
model = joblib.load("model.pkl")

# Define FastAPI app
app = FastAPI(title="Iris Classification API", description="Predict Iris species")

# Define input schema
class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Define output schema
class PredictionOutput(BaseModel):
    prediction: str
    confidence: float = None

# Health check
@app.get("/")
def health_check():
    return {"status": "healthy", "message": "Iris Model API is running"}

# Prediction endpoint
@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        features = np.array([[input_data.sepal_length,
                              input_data.sepal_width,
                              input_data.petal_length,
                              input_data.petal_width]])
        pred_class = model.predict(features)[0]
        pred_proba = model.predict_proba(features).max()

        iris_classes = ["setosa", "versicolor", "virginica"]
        prediction = iris_classes[pred_class]

        return PredictionOutput(prediction=prediction, confidence=float(pred_proba))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Model info endpoint
@app.get("/model-info")
def model_info():
    return {
        "model_type": "LogisticRegression",
        "problem_type": "classification",
        "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    }

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

# Define expected input schema
class InputData(BaseModel):
    age: int
    gender: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int

# Load trained model
model = joblib.load("model/model.pkl")

@app.post("/predict")
def predict(inp: InputData):
    # Convert incoming data to numpy array for prediction
    X = np.array([[
        inp.age, inp.gender, inp.cp, inp.trestbps, inp.chol,
        inp.fbs, inp.restecg, inp.thalach, inp.exang,
        inp.oldpeak, inp.slope
    ]])

    # Predict probability
    prob = model.predict_proba(X)[0][1]

    # Assign prediction label based on probability
    if prob > 0.75:
        pred = "Requires Further Testing"
    elif prob > 0.5:
        pred = "High Risk"
    else:
        pred = "Low Risk"

    return {
        "prediction": pred,
        "probability": round(float(prob), 4)
    }

@app.get("/")
def root():
    return {"message": "Heart Disease ML API is running!"}

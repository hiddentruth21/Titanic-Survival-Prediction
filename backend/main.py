import os
import sys
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import json

# Add model directory to sys.path so we can import predict
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'model'))
from predict import predict_single

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="API for predicting survival probability of Titanic passengers and obtaining SHAP feature explanations",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PassengerInput(BaseModel):
    Pclass: int = Field(..., ge=1, le=3, description="Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd)")
    Name: str = Field(..., description="Full Name (e.g., Braund, Mr. Owen Harris)")
    Sex: str = Field(..., pattern="^(male|female)$", description="Sex of passenger ('male' or 'female')")
    Age: Optional[float] = Field(None, ge=0, le=120, description="Age in years")
    SibSp: int = Field(0, ge=0, description="Number of siblings/spouses aboard the Titanic")
    Parch: int = Field(0, ge=0, description="Number of parents/children aboard the Titanic")
    Fare: Optional[float] = Field(None, ge=0, description="Passenger fare")
    Embarked: str = Field("S", pattern="^(C|Q|S)$", description="Port of Embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)")
    Cabin: Optional[str] = Field(None, description="Cabin number (e.g. C85)")

class PredictionExplanation(BaseModel):
    feature: str
    value: float
    shap_value: float

class PredictionResponse(BaseModel):
    survived: int
    probability: float
    base_value: float
    explanation: List[PredictionExplanation]

@app.get("/")
def read_root():
    return {"message": "Titanic Survival Prediction API is running!"}

@app.post("/predict", response_model=PredictionResponse)
def predict(passenger: PassengerInput):
    try:
        data = passenger.dict()
        res = predict_single(data)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
def get_metrics():
    try:
        metrics_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'metrics.json')
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        return metrics
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Metrics not found: {str(e)}")

@app.get("/feature-importance")
def get_feature_importance():
    try:
        importance_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'feature_importances.json')
        with open(importance_path, 'r') as f:
            importance = json.load(f)
        return importance
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feature importances not found: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

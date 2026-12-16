import os
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/classifier.joblib")

app = FastAPI(title="Auto-Updating Text Classifier API", version="0.1.0")
model = None

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, example="The server throws a timeout error when calling the endpoint")

class PredictResponse(BaseModel):
    category: str
    confidence: float

@app.on_event("startup")
def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found at {MODEL_PATH}. Run src/train.py first.")
    model = joblib.load(MODEL_PATH)

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    pred_label = model.predict([request.text])[0]
    probabilities = model.predict_proba([request.text])[0]
    confidence = round(float(max(probabilities)), 4)
    
    return PredictResponse(category=pred_label, confidence=confidence)

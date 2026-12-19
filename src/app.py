import os
import httpx
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.llm import generate_answer
from src.rag import OLLAMA_EMBED_MODEL, retrieve

MODEL_PATH = os.getenv("MODEL_PATH", "models/classifier.joblib")

app = FastAPI(title="LLMOps RAG Router API", version="0.2.0")
model = None


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        examples=["The server throws a timeout error when calling the endpoint"],
    )


class PredictResponse(BaseModel):
    category: str
    confidence: float


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        examples=["I was charged twice for my monthly subscription. What should I do?"],
    )
    top_k: int = Field(default=2, ge=1, le=5)


class SourceChunk(BaseModel):
    text: str
    metadata: dict
    distance: float


class AskResponse(BaseModel):
    question: str
    category: str
    confidence: float
    answer: str
    sources: list[SourceChunk]
    model: str
    embed_model: str
    prompt_version: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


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


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    pred_label = model.predict([request.question])[0]
    probabilities = model.predict_proba([request.question])[0]
    confidence = round(float(max(probabilities)), 4)

    try:
        contexts = retrieve(
            query=request.question,
            category=pred_label,
            top_k=request.top_k,
        )
        llm_result = generate_answer(
            question=request.question,
            category=pred_label,
            contexts=contexts,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Ollama request failed: {exc}") from exc

    return AskResponse(
        question=request.question,
        category=pred_label,
        confidence=confidence,
        answer=llm_result["answer"],
        sources=[SourceChunk(**c) for c in contexts],
        model=llm_result["model"],
        embed_model=OLLAMA_EMBED_MODEL,
        prompt_version=llm_result["prompt_version"],
        latency_ms=llm_result["latency_ms"],
        prompt_tokens=llm_result["prompt_tokens"],
        completion_tokens=llm_result["completion_tokens"],
    )

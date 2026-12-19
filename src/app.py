import os
from contextlib import asynccontextmanager
import httpx
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.llm import generate_answer
from src.observability import (
    observe_operation,
    shutdown_langfuse,
    trace_attributes,
    update_generation,
    update_span,
)
from src.rag import OLLAMA_EMBED_MODEL, retrieve

MODEL_PATH = os.getenv("MODEL_PATH", "models/classifier.joblib")
APP_ENV = os.getenv("APP_ENV", "local")

model = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found at {MODEL_PATH}. Run src/train.py first.")
    model = joblib.load(MODEL_PATH)
    yield
    shutdown_langfuse()


app = FastAPI(title="LLMOps RAG Router API", version="0.3.0", lifespan=lifespan)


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

    with observe_operation(
        "rag-ask",
        as_type="span",
        input_data={"question": request.question, "top_k": request.top_k},
    ):
        with trace_attributes(
            trace_name="rag-ask",
            tags=["llmops-rag-router"],
            environment=APP_ENV,
        ):
            with observe_operation(
                "intent-router",
                as_type="span",
                input_data={"text": request.question},
            ):
                pred_label = model.predict([request.question])[0]
                probabilities = model.predict_proba([request.question])[0]
                confidence = round(float(max(probabilities)), 4)
                update_span(
                    output={"category": pred_label, "confidence": confidence},
                    metadata={"router": "tfidf-logreg"},
                )

            try:
                with observe_operation(
                    "rag-retrieval",
                    as_type="span",
                    input_data={"query": request.question, "category": pred_label, "top_k": request.top_k},
                ):
                    contexts = retrieve(
                        query=request.question,
                        category=pred_label,
                        top_k=request.top_k,
                    )
                    update_span(
                        output={"sources": contexts},
                        metadata={
                            "category": pred_label,
                            "embed_model": OLLAMA_EMBED_MODEL,
                            "num_sources": len(contexts),
                        },
                    )

                with observe_operation(
                    "ollama-llm",
                    as_type="generation",
                    input_data={"question": request.question, "category": pred_label},
                ):
                    llm_result = generate_answer(
                        question=request.question,
                        category=pred_label,
                        contexts=contexts,
                    )
                    update_generation(
                        input_data=[
                            {"role": "system", "content": llm_result["system_prompt"]},
                            {"role": "user", "content": llm_result["user_prompt"]},
                        ],
                        output=llm_result["answer"],
                        model=llm_result["model"],
                        version=llm_result["prompt_version"],
                        usage_details={
                            "input": llm_result["prompt_tokens"],
                            "output": llm_result["completion_tokens"],
                            "total": llm_result["prompt_tokens"] + llm_result["completion_tokens"],
                        },
                        metadata={"latency_ms": llm_result["latency_ms"]},
                    )
            except httpx.HTTPError as exc:
                update_span(level="ERROR", status_message=str(exc))
                raise HTTPException(
                    status_code=502,
                    detail=f"Ollama request failed: {exc}",
                ) from exc

        update_span(
            output={"answer": llm_result["answer"], "category": pred_label},
            metadata={
                "category": pred_label,
                "confidence": confidence,
                "model": llm_result["model"],
                "embed_model": OLLAMA_EMBED_MODEL,
                "latency_ms": llm_result["latency_ms"],
            },
            version=llm_result["prompt_version"],
        )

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

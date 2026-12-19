import os
import time
from pathlib import Path
import httpx
import yaml

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
PROMPT_PATH = Path(os.getenv("PROMPT_PATH", "prompts/v1_support.yaml"))


def load_prompt(path: Path = PROMPT_PATH) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_answer(question: str, category: str, contexts: list[dict]) -> dict:
    prompt_cfg = load_prompt()
    context_text = "\n".join(f"- {c['text']}" for c in contexts)

    user_prompt = prompt_cfg["user_template"].format(
        category=category,
        context=context_text if context_text else "No relevant documents found.",
        question=question,
    )

    payload = {
        "model": OLLAMA_MODEL,
        "system": prompt_cfg["system_prompt"],
        "prompt": user_prompt,
        "stream": False,
    }

    start = time.perf_counter()
    with httpx.Client(timeout=120.0) as client:
        response = client.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload)
        response.raise_for_status()
        data = response.json()
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    return {
        "answer": data.get("response", "").strip(),
        "model": OLLAMA_MODEL,
        "prompt_version": str(prompt_cfg.get("version", "unknown")),
        "latency_ms": latency_ms,
        "prompt_tokens": int(data.get("prompt_eval_count") or 0),
        "completion_tokens": int(data.get("eval_count") or 0),
        "system_prompt": prompt_cfg["system_prompt"],
        "user_prompt": user_prompt,
    }

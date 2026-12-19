# LLMOps RAG Router

Scikit-Learn 기반 경량 의도 분류기(Router)와 RAG(ChromaDB), 로컬 LLM 서빙(Ollama)을 Docker Compose로 통합한 엔드투엔드 **LLMOps 파이프라인**입니다.

모든 문의를 느리고 비싼 LLM에 바로 전달하지 않고, **가벼운 CPU 분류기로 문의 카테고리를 먼저 분기한 뒤 해당 문서만 검색·주입**하여 응답 지연시간(Latency)과 환각(Hallucination)을 줄이는 구조로 설계했습니다.

## 1. Architecture

```text
[Client Request: POST /ask]
        │
        ▼
[1. Intent Router — FastAPI + Scikit-Learn (CPU)]
  TfidfVectorizer(1,2) + LogisticRegression → billing / technical / general
        │
        ▼ (metadata filter: where={"category": category})
[2. RAG Retrieval — ChromaDB + Ollama /api/embed (nomic-embed-text)]
  Cosine similarity search over data/docs/*.md chunks
        │
        ▼
[3. Prompt Engine & Local LLM — prompts/v1_support.yaml + Ollama (llama3.2:3b)]
  Context-grounded generation via /api/generate (GPU accelerated)
        │
        ▼
[4. Response + LLMOps Metadata]
  answer, sources(distance), model, embed_model, prompt_version,
  latency_ms, prompt_tokens, completion_tokens
```

## 2. Project Structure

```text
llmops-rag-router/
├── src/
│   ├── train.py          # 라우터 분류 모델 학습 및 artifact 저장
│   ├── app.py            # FastAPI 서버 (/health, /predict, /ask)
│   ├── rag.py            # 문서 청킹, Ollama 임베딩 연동, ChromaDB 검색
│   └── llm.py            # YAML 프롬프트 로더, Ollama 생성 호출 및 메트릭 수집
├── data/
│   └── docs/             # 카테고리별 매뉴얼 (billing.md, technical.md, general.md)
├── prompts/
│   └── v1_support.yaml   # 코드와 분리된 버전 관리 프롬프트 템플릿
├── models/               # 학습된 classifier.joblib (.gitignore 처리)
├── Dockerfile
├── docker-compose.yml    # FastAPI + Ollama 멀티 컨테이너 (NVIDIA GPU 연동)
└── requirements.txt
```

## 3. Quick Start

> 로컬에서 `docker compose up` 전에 라우터 모델 파일(`models/classifier.joblib`)을 한 번 생성해야 합니다.

```bash
# 1. 저장소 클론 및 가상환경 설정
git clone [https://github.com/geonwoong-creator/llmops-rag-router.git](https://github.com/geonwoong-creator/llmops-rag-router.git)
cd llmops-rag-router
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. 라우터 모델 학습 (models/classifier.joblib 생성)
python src/train.py

# 3. 멀티 컨테이너 실행 (NVIDIA GPU 미사용 환경은 docker-compose.yml의 deploy 블록 제거)
docker compose up -d --build

# 4. Ollama 임베딩·LLM 모델 다운로드 (최초 1회)
docker exec -it llmops-ollama ollama pull nomic-embed-text
docker exec -it llmops-ollama ollama pull llama3.2:3b
```

실행 후 브라우저에서 `http://localhost:8000/docs`에 접속해 Swagger UI로 직접 테스트할 수 있습니다.

## 4. API Example (`POST /ask`)

**Request**
```bash
curl -X POST "http://localhost:8000/ask" \
     -H "Content-Type: application/json" \
     -d '{"question": "I was charged twice for my monthly subscription. What should I do?"}'
```

**Verified Response**
```json
{
  "question": "I was charged twice for my monthly subscription. What should I do?",
  "category": "billing",
  "confidence": 0.4962,
  "answer": "According to our Double Charge policy, if you were charged twice for your monthly subscription, our system will automatically refund the duplicate charge within 3-5 business days.",
  "sources": [
    {
      "text": "**Double Charge:** If you were charged twice for your monthly subscription, our system automatically refunds the duplicate charge within 3-5 business days.",
      "metadata": { "source": "billing.md", "category": "billing" },
      "distance": 0.1938
    },
    {
      "text": "**Refund Policy:** Annual plans can be refunded within 14 days of purchase. Monthly plans are non-refundable after the billing cycle starts.",
      "metadata": { "source": "billing.md", "category": "billing" },
      "distance": 0.4588
    }
  ],
  "model": "llama3.2:3b",
  "embed_model": "nomic-embed-text",
  "prompt_version": "v1",
  "latency_ms": 271.6,
  "prompt_tokens": 155,
  "completion_tokens": 34
}
```

## 5. Key Troubleshooting

* **ChromaDB 기본 ONNX 임베딩 충돌 해결 (Python 3.14 환경):**
  * **현상:** `chromadb 1.5.9` 기본 내장 `ONNXMiniLM_L6_V2` 호출 시 `tokenizers 1.0.0` API 변경으로 `AttributeError: 'tokenizers.Tokenizer' object has no attribute 'enable_truncation'` 발생
  * **해결:** ChromaDB 기본 토크나이저 의존성을 우회하고, Ollama `/api/embed`(`nomic-embed-text`)로 벡터를 직접 생성해 `embeddings` / `query_embeddings`로 주입하도록 아키텍처 개선. 임베딩과 생성 서빙을 Ollama 하나로 단일화하고 API 컨테이너를 경량화함.

## 6. Roadmap

- [x] **Week 1:** Baseline 텍스트 분류 파이프라인, FastAPI 서빙, Docker 패키징
- [x] **Week 2:** Intent Router + RAG(ChromaDB + Ollama 임베딩) + Local LLM(`llama3.2:3b`) + Docker Compose 통합 및 프롬프트 YAML 분리
- [ ] **Week 3:** 라우터 실데이터셋 확장·평가 분리, `pytest` 기반 RAG 검색/응답 평가 및 LLMOps 트레이싱 연동
- [ ] **Week 4:** GitHub Actions CI/CD 및 문서 변경 시 자동 재색인 파이프라인 구축

# LLMOps RAG Router

Scikit-Learn 기반 경량 의도 분류기(Router), RAG(ChromaDB), 로컬 LLM 서빙(Ollama), `pytest` 자동 평가 게이트, Langfuse Cloud 관측성(Tracing)을 통합한 엔드투엔드 **LLMOps 파이프라인**입니다.

모든 문의를 LLM에 바로 보내지 않고 **CPU 기반 경량 분류기로 의도를 먼저 분기한 뒤 해당 카테고리 문서만 검색·주입**하여 응답 지연시간(Latency)과 환각(Hallucination)을 줄이고, 모든 단계의 입출력·토큰·지연시간을 Langfuse로 추적하도록 설계했습니다.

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
[4. Observability — Langfuse Cloud (langfuse==5.3.0, OpenTelemetry)]
  Trace: rag-ask
    ├─ Span: intent-router      (category, confidence)
    ├─ Span: rag-retrieval      (sources, cosine distances, num_sources)
    └─ Generation: ollama-llm   (prompts, answer, token usage, latency_ms)
  * Fail-open: LANGFUSE_* 키가 없는 CI/로컬 환경에서는 트레이싱만 건너뛰고 정상 동작
```

## 2. Project Structure

```text
llmops-rag-router/
├── src/
│   ├── train.py            # 라우터 분류 모델 학습(80/20 stratified 검증) 및 artifact 저장
│   ├── app.py              # FastAPI 서버 (/health, /predict, /ask) + lifespan 관리
│   ├── rag.py              # 문서 청킹, Ollama 임베딩 연동, ChromaDB 검색
│   ├── llm.py              # YAML 프롬프트 로더, Ollama 생성 호출 및 메트릭 수집
│   └── observability.py    # Langfuse 5.3.0 OpenTelemetry 트레이싱 래퍼 (fail-open)
├── data/
│   ├── docs/               # 카테고리별 매뉴얼 (billing.md, technical.md, general.md)
│   └── router_train.csv    # 라우터 학습 데이터 (카테고리당 20건, 총 60건)
├── prompts/
│   └── v1_support.yaml     # 코드와 분리된 버전 관리 프롬프트 템플릿
├── tests/
│   ├── eval_dataset.json   # 골든 평가셋 16문항 (정상 12 + 범위 외 환각 유도 4)
│   ├── test_api.py         # Ollama/키 없이 실행 가능한 경량 API 단위 테스트
│   ├── eval_rag.py         # 실제 /ask 호출 기반 자동 평가 및 리포트 생성
│   └── test_eval.py        # pytest 품질 게이트 (최소 기준 0.75 강제)
├── eval_results/           # v1/v2 평가 리포트 및 라우터 검증 지표(router_metrics.json)
├── docs/assets/            # Langfuse 트레이싱 스크린샷 등 포트폴리오 시각 자료
├── models/                 # 학습된 classifier.joblib (.gitignore 처리)
├── .env.example            # 환경 변수 템플릿 (.env는 .gitignore/.dockerignore 처리)
├── Dockerfile
├── docker-compose.yml      # FastAPI + Ollama 멀티 컨테이너 (NVIDIA GPU 연동)
├── pytest.ini
└── requirements.txt
```

## 3. Evaluation Results (16-Case Controlled Golden Set)

프롬프트(`prompts/v1_support.yaml`)는 고정한 채 **1단계 라우터 데이터(12샘플 → 60샘플)와 문서 라벨 정합성만 개선**하여 `pytest -m live` 통제 실험을 수행했습니다.

| Metric | `v1` Baseline | `v2` Router Updated | Change |
| :--- | :---: | :---: | :---: |
| `router_accuracy` (12) | `0.5833` (7/12) | **`1.0`** (12/12) | `+0.4167` (`+41.7%p`) |
| `retrieval_hit_at_2` (12) | `0.5833` (7/12) | **`1.0`** (12/12) | `+0.4167` (`+41.7%p`) |
| `answer_correctness` (12) | `0.5833` (7/12) | **`1.0`** (12/12) | `+0.4167` (`+41.7%p`) |
| `abstention_rate` (4 out-of-scope) | `1.0` (4/4) | **`1.0`** (4/4) | 유지 |
| `avg_latency_ms` (전체 16건) | `399.0ms` | **`312.9ms`** | `-86.1ms` |
| Warm avg latency (`B1` 제외 15건) | `216.4ms` | **`160.6ms`** | `-55.8ms` |
| `p95_latency_ms` (`B1` 콜드 스타트) | `3137.0ms` | `2598.3ms` | `-538.7ms` |
| `avg_prompt_tokens` | `143.0` | `141.1` | `-1.9` |
| `avg_completion_tokens` | `28.2` | **`20.3`** | `-7.9` |

* **해석:** `v1`에서 실패한 5건(`B4`, `T3`, `T4`, `G3`, `G4`)이 모두 1단계 라우터 오분류에서 시작해 뒷단 검색·답변까지 연쇄 실패한 것을 확인했습니다. `password`/`subscription` 관련 라벨을 `data/docs/*.md` 기준과 맞추자 12건 모두 정답 근거를 검색했습니다.
* **한계 및 향후 보완:** 현재 평가는 소규모 통제 골든셋(16문항) 기준이며, 이후 다중 의도·애매한 질문 확장 및 낮은 `confidence` 시 전체 문서 검색 폴백(fallback) 로직을 추가할 예정입니다.

## 4. Observability (Langfuse Cloud)

![Langfuse RAG Trace](docs/assets/langfuse-trace.png)

* **SDK:** `langfuse==5.3.0` (US region: `https://us.cloud.langfuse.com`)
* **트레이스 계층:** `/ask` 요청 1건당 `rag-ask` 루트 아래 `intent-router` (`0.00s`) → `rag-retrieval` (`0.02s`) → `ollama-llm` (`0.23s`, `157 tokens`) 순으로 기록해 병목 구간(대부분 LLM 생성 단계)과 검색 문서 거리, 입출력 토큰을 추적합니다.
* **트레이스로 발견한 사각지대:** 자동 평가(`O4`: *"Can I pay my subscription using Bitcoin or cryptocurrency?"*)는 거절 답변 덕분에 통과했지만, 트레이스를 열어보니 결제 수단 문의가 `category: general`로 라우팅된 것을 확인했습니다. 범위 외 문항에도 라우터 점검이 필요하며, `confidence` 임계치 기반 전체 검색 폴백을 다음 개선 과제로 도출했습니다.
* **보안·CI 분리:** `.env`는 `.gitignore`와 `.dockerignore`로 제외하고 `docker-compose.yml`의 `env_file`(`required: false`)로 런타임에만 주입합니다.

## 5. Quick Start

```bash
# 1. 저장소 클론 및 가상환경 설정
git clone [https://github.com/geonwoong-creator/llmops-rag-router.git](https://github.com/geonwoong-creator/llmops-rag-router.git)
cd llmops-rag-router
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. (선택) Langfuse 연동 시 .env 생성
cp .env.example .env
# .env에 LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL 입력

# 3. 라우터 모델 학습 (models/classifier.joblib 생성)
python src/train.py

# 4. 멀티 컨테이너 실행 (NVIDIA GPU 미사용 환경은 docker-compose.yml의 deploy 블록 제거)
docker compose up -d --build

# 5. Ollama 임베딩·LLM 모델 다운로드 (최초 1회)
docker exec -it llmops-ollama ollama pull nomic-embed-text
docker exec -it llmops-ollama ollama pull llama3.2:3b

# 6. 테스트 실행
pytest -m "not live" -v   # 경량 API 단위 테스트 (CI 호환)
pytest -m live -s -v      # 실제 컨테이너 대상 16문항 RAG 평가 + Langfuse 전송
```

## 6. Key Troubleshooting

* **ChromaDB 기본 ONNX 임베딩 충돌 해결 (Python 3.14 환경):**
  * **현상:** `chromadb` 기본 내장 `ONNXMiniLM_L6_V2` 호출 시 `tokenizers` API 변경으로 `AttributeError: 'tokenizers.Tokenizer' object has no attribute 'enable_truncation'` 발생
  * **해결:** 기본 토크나이저 의존성을 우회하고 Ollama `/api/embed`(`nomic-embed-text`) 벡터를 직접 `embeddings` / `query_embeddings`로 주입하도록 변경해 서빙 스택을 Ollama로 단일화함.
* **Langfuse SDK `5.3.0` OpenTelemetry 기반 계측 전환:**
  * **현상:** 구버전 `trace()` API가 제거되고 `start_as_current_observation` / `propagate_attributes` 중심으로 변경됨.
  * **해결:** 실제 설치된 `5.3.0` 시그니처를 검증해 `src/observability.py` 래퍼로 분리하고, 자격 증명이 없는 테스트·CI 환경에서도 중단되지 않도록 fail-open으로 설계함.
* **평가 파이프라인으로 라우터 라벨 불일치 탐지:**
  * **현상:** `v1` 평가에서 환각 방지율(`abstention_rate`)은 `1.0`이었으나 `router_accuracy`가 `0.5833`으로 품질 게이트(`0.75`) 실패.
  * **해결:** 프롬프트를 건드리지 않고 오분류 원인(문서-학습 데이터 카테고리 불일치)만 수정해 `1.0`으로 개선함.

## 7. Roadmap

- [x] **Week 1:** Baseline 텍스트 분류 파이프라인, FastAPI 서빙, Docker 패키징
- [x] **Week 2:** Intent Router + RAG(ChromaDB + Ollama 임베딩) + Local LLM(`llama3.2:3b`) + Docker Compose 통합 및 프롬프트 YAML 분리
- [x] **Week 3:** `pytest` RAG 자동 평가 게이트(16문항), 라우터 데이터 분리·개선(`0.5833` → `1.0`), Langfuse Cloud(`5.3.0`) 트레이싱 연동
- [ ] **Week 4:** GitHub Actions CI/CD (자동 테스트, Docker 빌드 검증) 및 운영 안정화(`confidence` 기반 폴백, 문서 변경 시 자동 재색인)

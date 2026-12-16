# Auto-Updating Text Classifier API

고객 문의 및 기술 지원 티켓 텍스트를 카테고리(`billing`, `technical`, `general`)별로 자동 분류하는 엔드투엔드(End-to-End) 머신러닝 추론 서비스입니다.

단순 모델 실험에 그치지 않고, **전처리·학습 파이프라인 직렬화 → REST API 서빙 → Docker 컨테이너 패키징**까지 재현 가능한 MLOps 기본 아키텍처를 구축하는 것을 목표로 합니다.

---

## 1. System Architecture

학습 단계(`src/train.py`)와 추론 서빙 단계(`src/app.py`)를 분리하여, 모델 아티팩트(`classifier.joblib`) 교체만으로 서버 코드 수정 없이 모델을 업데이트할 수 있는 구조입니다.

```text
[Training Pipeline: src/train.py]
  Raw Text + Labels
        │
        ▼
  Scikit-Learn Pipeline
   ├─ 1. TfidfVectorizer (ngram_range=(1, 2))
   └─ 2. LogisticRegression
        │
        ▼ (joblib.dump)
  models/classifier.joblib  ◀── Model Artifact
        │
        ▼ (Startup Load)
[Inference Server: src/app.py (FastAPI + Uvicorn)]
        │
        ├── GET  /health   ──▶ 서버 상태 및 모델 로드 여부 확인
        └── POST /predict  ──▶ 입력 텍스트 분류 결과 및 신뢰도(Confidence) 반환
        │
        ▼
[Container Packaging: Docker (python:3.11-slim)]

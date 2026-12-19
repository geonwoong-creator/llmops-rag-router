import csv
import json
from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/router_train.csv")
MODEL_PATH = Path("models/classifier.joblib")
METRICS_PATH = Path("eval_results/router_metrics.json")


def load_dataset(path: Path = DATA_PATH) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"].strip())
            labels.append(row["label"].strip())
    return texts, labels


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def train():
    texts, labels = load_dataset()
    X_train, X_val, y_train, y_val = train_test_split(
        texts,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    val_pipeline = build_pipeline()
    val_pipeline.fit(X_train, y_train)
    val_preds = val_pipeline.predict(X_val)

    val_acc = round(float(accuracy_score(y_val, val_preds)), 4)
    val_f1 = round(float(f1_score(y_val, val_preds, average="macro")), 4)

    # 검증 수치 확인 후 전체 학습 데이터로 최종 배포 모델 학습
    final_pipeline = build_pipeline()
    final_pipeline.fit(texts, labels)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "total_samples": len(texts),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"Model saved to {MODEL_PATH} | samples={len(texts)} | "
        f"val_accuracy={val_acc:.4f} | val_macro_f1={val_f1:.4f}"
    )


if __name__ == "__main__":
    train()

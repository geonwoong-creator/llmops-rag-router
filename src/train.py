import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

def train():
    texts = [
        "My invoice amount is wrong this month",
        "How do I update my credit card payment method?",
        "I was charged twice for my subscription",
        "Requesting a refund for duplicate billing",
        "The API returns a 500 internal server error",
        "Docker container crashes with out of memory",
        "Database connection timeout during peak traffic",
        "Authentication token expired unexpectedly",
        "What are your customer support operating hours?",
        "Where can I download the product brochure?",
        "How do I change my account password?",
        "Can I schedule a product demo next week?"
    ]
    labels = [
        "billing", "billing", "billing", "billing",
        "technical", "technical", "technical", "technical",
        "general", "general", "general", "general"
    ]

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])

    pipeline.fit(texts, labels)
    preds = pipeline.predict(texts)
    acc = accuracy_score(labels, preds)

    os.makedirs("models", exist_ok=True)
    model_path = "models/classifier.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path} | Train Accuracy: {acc:.4f}")

if __name__ == "__main__":
    train()

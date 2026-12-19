import os
from pathlib import Path
import chromadb
import httpx

DOCS_DIR = Path("data/docs")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "support_docs"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


def get_embeddings(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    payload = {
        "model": OLLAMA_EMBED_MODEL,
        "input": texts,
    }
    with httpx.Client(timeout=120.0) as client:
        response = client.post(f"{OLLAMA_BASE_URL}/api/embed", json=payload)
        response.raise_for_status()
        data = response.json()
    return data["embeddings"]


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[dict]:
    chunks = []
    for md_file in sorted(docs_dir.glob("*.md")):
        category = md_file.stem  # billing, technical, general
        content = md_file.read_text(encoding="utf-8")
        lines = [line.strip() for line in content.splitlines() if line.strip()]

        bullet_lines = [line[2:].strip() for line in lines if line.startswith("- ")]
        items = (
            bullet_lines
            if bullet_lines
            else [line for line in lines if not line.startswith("#")]
        )

        for idx, text in enumerate(items):
            chunks.append(
                {
                    "id": f"{category}_{idx}",
                    "text": text,
                    "metadata": {"category": category, "source": md_file.name},
                }
            )
    return chunks


def index_documents(force: bool = False) -> int:
    collection = get_collection()
    if collection.count() > 0 and not force:
        return collection.count()

    chunks = load_chunks()
    if not chunks:
        return 0

    embeddings = get_embeddings([c["text"] for c in chunks])
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        embeddings=embeddings,
    )
    return len(chunks)


def retrieve(query: str, category: str, top_k: int = 2) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        index_documents()

    results = collection.query(
        query_embeddings=get_embeddings([query]),
        n_results=top_k,
        where={"category": category},
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return [
        {"text": doc, "metadata": meta, "distance": round(float(dist), 4)}
        for doc, meta, dist in zip(documents, metadatas, distances)
    ]


if __name__ == "__main__":
    count = index_documents(force=True)
    print(f"Indexed {count} chunks with {OLLAMA_EMBED_MODEL}.")
    sample = retrieve("I was charged twice", category="billing", top_k=2)
    for item in sample:
        print(item)

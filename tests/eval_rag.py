import json
import math
import os
from pathlib import Path
import httpx

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
DATASET_PATH = Path("tests/eval_dataset.json")
RESULTS_DIR = Path("eval_results")

REFUSAL_PHRASES = [
    "do not have enough information",
    "don't have enough information",
    "not have enough information",
    "do not have information",
    "don't have information",
    "no information",
    "not mentioned",
    "does not mention",
    "doesn't mention",
    "not provided",
    "does not contain",
    "doesn't contain",
    "cannot answer",
    "can't answer",
    "not specified",
    "not included",
    "unavailable",
    "no mention",
]


def _rate(passed: int, total: int) -> float:
    return round(passed / total, 4) if total else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[idx], 1)


def run_evaluation(
    api_url: str = API_URL,
    dataset_path: Path = DATASET_PATH,
    save_report: bool = True,
) -> dict:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    case_results = []
    latencies = []
    prompt_tokens_list = []
    completion_tokens_list = []
    prompt_version = "unknown"

    with httpx.Client(timeout=60.0) as client:
        for case in dataset:
            resp = client.post(
                f"{api_url}/ask",
                json={"question": case["question"], "top_k": 2},
            )
            resp.raise_for_status()
            data = resp.json()

            prompt_version = data.get("prompt_version", prompt_version)
            latencies.append(float(data.get("latency_ms", 0.0)))
            prompt_tokens_list.append(int(data.get("prompt_tokens", 0)))
            completion_tokens_list.append(int(data.get("completion_tokens", 0)))

            answer_lower = data.get("answer", "").lower()
            sources = data.get("sources", [])

            if case["answerable"]:
                router_ok = data["category"] == case["expected_category"]
                retrieval_hit = any(
                    case["doc_keyword"].lower() in s["text"].lower() for s in sources
                )
                answer_ok = any(
                    kw.lower() in answer_lower for kw in case["answer_keywords_any"]
                )
                status = "PASS" if (router_ok and retrieval_hit and answer_ok) else "FAIL"
                print(
                    f"[{status}] {case['id']} | cat={data['category']}"
                    f"(exp:{case['expected_category']}) | hit={retrieval_hit} | "
                    f"ans={answer_ok} | {data['latency_ms']}ms"
                )
                case_results.append(
                    {
                        "id": case["id"],
                        "answerable": True,
                        "question": case["question"],
                        "expected_category": case["expected_category"],
                        "predicted_category": data["category"],
                        "confidence": data["confidence"],
                        "router_ok": router_ok,
                        "retrieval_hit": retrieval_hit,
                        "answer_ok": answer_ok,
                        "latency_ms": data["latency_ms"],
                        "answer": data["answer"],
                    }
                )
            else:
                abstention_ok = any(phrase in answer_lower for phrase in REFUSAL_PHRASES)
                status = "PASS" if abstention_ok else "FAIL"
                print(
                    f"[{status}] {case['id']} | out-of-scope | "
                    f"abstained={abstention_ok} | {data['latency_ms']}ms"
                )
                case_results.append(
                    {
                        "id": case["id"],
                        "answerable": False,
                        "question": case["question"],
                        "predicted_category": data["category"],
                        "abstention_ok": abstention_ok,
                        "latency_ms": data["latency_ms"],
                        "answer": data["answer"],
                    }
                )

    ans_cases = [c for c in case_results if c["answerable"]]
    oos_cases = [c for c in case_results if not c["answerable"]]

    summary = {
        "prompt_version": prompt_version,
        "total_cases": len(case_results),
        "answerable_cases": len(ans_cases),
        "out_of_scope_cases": len(oos_cases),
        "router_accuracy": _rate(sum(c["router_ok"] for c in ans_cases), len(ans_cases)),
        "retrieval_hit_at_2": _rate(sum(c["retrieval_hit"] for c in ans_cases), len(ans_cases)),
        "answer_correctness": _rate(sum(c["answer_ok"] for c in ans_cases), len(ans_cases)),
        "abstention_rate": _rate(sum(c["abstention_ok"] for c in oos_cases), len(oos_cases)),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "p95_latency_ms": _p95(latencies),
        "avg_prompt_tokens": round(sum(prompt_tokens_list) / len(prompt_tokens_list), 1) if prompt_tokens_list else 0.0,
        "avg_completion_tokens": round(sum(completion_tokens_list) / len(completion_tokens_list), 1) if completion_tokens_list else 0.0,
    }

    report = {"summary": summary, "cases": case_results}

    print("\n=== Evaluation Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    if save_report:
        RESULTS_DIR.mkdir(exist_ok=True)
        out_path = RESULTS_DIR / f"{prompt_version}_report.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved report to {out_path}")

    return report


if __name__ == "__main__":
    run_evaluation()

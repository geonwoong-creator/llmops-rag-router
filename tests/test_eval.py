import pytest
from tests.eval_rag import run_evaluation

MIN_ROUTER_ACCURACY = 0.75
MIN_RETRIEVAL_HIT_AT_2 = 0.75
MIN_ANSWER_CORRECTNESS = 0.75
MIN_ABSTENTION_RATE = 0.75


@pytest.mark.live
def test_rag_pipeline_quality_gates():
    report = run_evaluation(save_report=True)
    summary = report["summary"]

    assert summary["router_accuracy"] >= MIN_ROUTER_ACCURACY, (
        f"Router accuracy {summary['router_accuracy']} < {MIN_ROUTER_ACCURACY}"
    )
    assert summary["retrieval_hit_at_2"] >= MIN_RETRIEVAL_HIT_AT_2, (
        f"Retrieval Hit@2 {summary['retrieval_hit_at_2']} < {MIN_RETRIEVAL_HIT_AT_2}"
    )
    assert summary["answer_correctness"] >= MIN_ANSWER_CORRECTNESS, (
        f"Answer correctness {summary['answer_correctness']} < {MIN_ANSWER_CORRECTNESS}"
    )
    assert summary["abstention_rate"] >= MIN_ABSTENTION_RATE, (
        f"Abstention rate {summary['abstention_rate']} < {MIN_ABSTENTION_RATE}"
    )

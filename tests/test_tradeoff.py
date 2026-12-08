from rag_benchmark_lab.tradeoff import TradeOff


def row(name, faithfulness, relevance, p95):
    return {
        "run_name": name,
        "avg_faithfulness": faithfulness,
        "avg_relevance": relevance,
        "latency_p95": p95,
    }


def test_marks_the_frontier_and_the_best_run():
    rows = [
        row("fast", 0.7, 0.7, 0.9),
        row("good", 0.9, 0.9, 1.4),
        row("slow-and-worse", 0.8, 0.8, 1.8),
    ]
    assert TradeOff.mark(rows) == "good"
    assert [r["pareto"] for r in rows] == [True, True, False]
    assert rows[0]["quality"] == 0.7


def test_a_quality_tie_goes_to_the_faster_run():
    rows = [row("a", 0.8, 0.8, 2.0), row("b", 0.8, 0.8, 1.0)]
    assert TradeOff.mark(rows) == "b"
    assert [r["pareto"] for r in rows] == [False, True]


def test_no_rows_no_best_run():
    assert TradeOff.mark([]) is None

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from rag_benchmark_lab.api import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "service": "rag-benchmark-lab"}


def test_extract_document_success():
    response = client.post(
        "/extract-document",
        files={"file": ("notes.txt", b"Hello world.", "text/plain")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "notes.txt"
    assert data["text"] == "Hello world."
    assert data["characters"] == len("Hello world.")


def test_extract_document_unsupported_type_returns_422():
    response = client.post(
        "/extract-document",
        files={"file": ("image.png", b"\x89PNG\r\n", "image/png")},
    )

    assert response.status_code == 422
    assert "Unsupported file type" in response.json()["detail"]


@patch("rag_benchmark_lab.api.RAGBenchmarkRunner")
def test_benchmark_success(mock_runner_cls):
    mock_runner = MagicMock()
    mock_runner.run_grid_benchmark.return_value = [
        {
            "run_name": "chunk_200_overlap_20_phi3",
            "chunk_size": 200,
            "avg_faithfulness": 1.0,
            "avg_relevance": 0.8,
            "latency_p95": 1.2,
        }
    ]
    mock_runner_cls.return_value = mock_runner

    response = client.post(
        "/benchmark",
        json={
            "experiment_name": "test_exp",
            "raw_text": "some context",
            "test_queries": ["What is MLOps?"],
            "chunk_sizes": [200],
            "chunk_overlaps": [20],
            "models": ["phi3:latest"],
            "judge_model": "judge:1b",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["results"][0]["avg_faithfulness"] == 1.0
    assert data["results"][0]["pareto"] is True
    assert data["best_run"] == "chunk_200_overlap_20_phi3"
    mock_runner_cls.assert_called_once_with(
        experiment_name="test_exp", judge_model="judge:1b"
    )


def test_extract_document_refuses_a_file_over_the_limit(monkeypatch):
    monkeypatch.setattr("rag_benchmark_lab.api.MAX_UPLOAD_BYTES", 10)
    response = client.post(
        "/extract-document",
        files={"file": ("kb.txt", b"x" * 11, "text/plain")},
    )
    assert response.status_code == 413


@patch("rag_benchmark_lab.api.RAGBenchmarkRunner")
def test_benchmark_pipeline_failure_returns_500(mock_runner_cls):
    mock_runner = MagicMock()
    mock_runner.run_grid_benchmark.side_effect = RuntimeError(
        "ollama connection refused"
    )
    mock_runner_cls.return_value = mock_runner

    response = client.post(
        "/benchmark",
        json={
            "raw_text": "ctx",
            "test_queries": ["q"],
            "chunk_sizes": [200],
            "chunk_overlaps": [20],
            "models": ["phi3:latest"],
        },
    )

    assert response.status_code == 500
    assert "ollama connection refused" in response.json()["detail"]


@patch("rag_benchmark_lab.api.RAGPipeline")
def test_batch_evaluate_computes_pass_rate(mock_pipeline_cls):
    mock_pipeline = MagicMock()
    mock_pipeline.answer_query.side_effect = [
        {"answer": "The request is APPROVED under the policy."},
        {"answer": "I am not sure, it depends."},
    ]
    mock_pipeline_cls.for_corpus.return_value = mock_pipeline

    response = client.post(
        "/batch-evaluate",
        json={
            "raw_text": "some knowledge base",
            "dataset": [
                {"query": "q1", "expected_output": "APPROVED"},
                {"query": "q2", "expected_output": "REJECTED"},
            ],
            "models": ["phi3:latest"],
        },
    )

    assert response.status_code == 200
    data = response.json()
    model_result = data["results_by_model"]["phi3:latest"]
    assert model_result["metrics"]["total_tested"] == 2
    assert model_result["metrics"]["format_violations"] == 1
    assert model_result["metrics"]["strict_accuracy_percentage"] == 50.0
    # A single model has no pair to compare against.
    assert data["comparisons"] == []


@patch("rag_benchmark_lab.api.RAGPipeline")
def test_batch_evaluate_multi_model_reports_pairwise_comparison(mock_pipeline_cls):
    mock_pipeline = MagicMock()
    # phi3 gets both items right; qwen gets only the first right -- one
    # discordant pair between the two models.
    mock_pipeline.answer_query.side_effect = [
        {"answer": "The request is APPROVED under the policy."},  # phi3, q1
        {"answer": "The request is REJECTED under the policy."},  # phi3, q2
        {"answer": "The request is APPROVED under the policy."},  # qwen, q1
        {"answer": "I am not sure, it depends."},  # qwen, q2
    ]
    mock_pipeline_cls.for_corpus.return_value = mock_pipeline

    response = client.post(
        "/batch-evaluate",
        json={
            "raw_text": "some knowledge base",
            "dataset": [
                {"query": "q1", "expected_output": "APPROVED"},
                {"query": "q2", "expected_output": "REJECTED"},
            ],
            "models": ["phi3:latest", "qwen2.5:3b"],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert set(data["results_by_model"].keys()) == {"phi3:latest", "qwen2.5:3b"}
    assert (
        data["results_by_model"]["phi3:latest"]["metrics"]["strict_accuracy_percentage"]
        == 100.0
    )
    assert (
        data["results_by_model"]["qwen2.5:3b"]["metrics"]["strict_accuracy_percentage"]
        == 50.0
    )

    assert len(data["comparisons"]) == 1
    comparison = data["comparisons"][0]
    assert comparison["model_a"] == "phi3:latest"
    assert comparison["model_b"] == "qwen2.5:3b"
    assert comparison["method"] == "exact"
    assert 0.0 <= comparison["p_value"] <= 1.0


def test_batch_evaluate_requires_at_least_one_model():
    response = client.post(
        "/batch-evaluate",
        json={
            "raw_text": "some knowledge base",
            "dataset": [{"query": "q1", "expected_output": "APPROVED"}],
            "models": [],
        },
    )

    assert response.status_code == 422


def test_metrics_endpoint_exposes_prometheus_data():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert b"http_requests_total" in response.content


@patch("rag_benchmark_lab.api.RAGPipeline")
def test_batch_evaluate_uses_configured_scorer_and_reports_ci(mock_pipeline_cls):
    mock_pipeline = MagicMock()
    mock_pipeline.answer_query.side_effect = [
        {"answer": '{"intent": "refund", "confidence": 0.9}'},
        {"answer": '{"intent": "order_status"}'},
    ]
    mock_pipeline_cls.for_corpus.return_value = mock_pipeline

    response = client.post(
        "/batch-evaluate",
        json={
            "raw_text": "some knowledge base",
            "dataset": [
                {"query": "q1", "expected_output": "refund"},
                {"query": "q2", "expected_output": "refund"},
            ],
            "models": ["phi3:latest"],
            "scorer": {"name": "json_field", "field": "intent"},
        },
    )

    assert response.status_code == 200
    metrics = response.json()["results_by_model"]["phi3:latest"]["metrics"]
    assert metrics["scorer"] == "json_field"
    assert metrics["format_violations"] == 1
    ci = metrics["pass_rate_ci95"]
    assert 0.0 <= ci["lower"] < 0.5 < ci["upper"] <= 1.0


def test_batch_evaluate_rejects_label_set_without_labels():
    response = client.post(
        "/batch-evaluate",
        json={
            "raw_text": "kb",
            "dataset": [{"query": "q1", "expected_output": "APPROVED"}],
            "models": ["phi3:latest"],
            "scorer": {"name": "label_set"},
        },
    )

    assert response.status_code == 422

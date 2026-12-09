import subprocess
from typing import Any

import mlflow
from llmops_common.client.ollama_client import OllamaClient
from llmops_common.eval.evaluator import LLMEvaluator
from llmops_common.eval.models import JudgeUsage
from llmops_common.logging.mlflow_logger import MLflowLogger
from llmops_common.utils.timer import timing_context

from rag_benchmark_lab.pipeline import RAGPipeline


def percentile(values: list[float], q: float) -> float:
    """Return the q-th percentile (0-100) with linear interpolation.

    Latency is reported as percentiles, not as a mean: one slow query moves
    a mean a lot, while p50 and p95 show what users actually see.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


class RAGBenchmarkRunner:
    """
    Automates the evaluation of various RAG configurations.
    Computes latency percentiles (p50/p95/p99), average faithfulness, and relevance, then logs them to MLflow.
    """

    def __init__(
        self,
        experiment_name: str = "RAG_Optimization_Lab",
        judge_model: str | None = None,
    ):
        self.logger = MLflowLogger(experiment_name=experiment_name)
        self.ollama_client = OllamaClient()
        # judge_model None: the default model of the settings.
        self.evaluator = LLMEvaluator(
            client=self.ollama_client, judge_model=judge_model
        )

    @staticmethod
    def judge_summary(usage: JudgeUsage) -> dict[str, Any]:
        """Calls, time and tokens of the judge model of one configuration."""
        latencies = usage.latencies_s
        return {
            "judge_model": usage.model,
            "judge_calls": usage.calls,
            "judge_latency_p50": percentile(latencies, 50) if latencies else None,
            "judge_latency_p95": percentile(latencies, 95) if latencies else None,
            "judge_prompt_tokens": usage.prompt_tokens,
            "judge_completion_tokens": usage.completion_tokens,
        }

    def get_vram_usage_mb(self) -> float:
        """It turns instant VRAM usage on NVIDIA GPU to MB."""
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,nounits,noheader",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            return float(result.stdout.strip().split("\n")[0])
        # No GPU / nvidia-smi not installed -- VRAM tracking is best-effort,
        # not required for the benchmark to run.
        except Exception:  # noqa: BLE001
            return 0.0

    def run_grid_benchmark(
        self,
        raw_text: str,
        test_queries: list[str],
        chunk_sizes: list[int],
        chunk_overlaps: list[int],
        models: list[str],
    ) -> list[dict[str, Any]]:
        results_summary = []

        for model_name in models:
            try:
                for chunk_size in chunk_sizes:
                    for chunk_overlap in chunk_overlaps:
                        # 1. ETL & Data Prep
                        pipeline = RAGPipeline.for_corpus(
                            raw_text, chunk_size, chunk_overlap
                        )

                        pipeline.ingest_documents(
                            raw_text=raw_text,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                        )

                        latencies: list[float] = []
                        total_faithfulness = 0.0
                        total_relevance = 0.0
                        total_tps = 0.0
                        total_ttft = 0.0
                        query_count = len(test_queries)

                        # 2. Inference & Evaluation
                        self.evaluator.reset_usage()
                        run_name = f"chunk_{chunk_size}_overlap_{chunk_overlap}_{model_name.split(':')[0]}"
                        self.logger.start_trace(run_name=run_name)

                        for query in test_queries:
                            with timing_context() as timer:
                                # Ensure pipeline returns Ollama metadata alongside answer
                                output = pipeline.answer_query(
                                    query=query, model_name=model_name
                                )

                            latencies.append(timer["elapsed"])

                            # Safely extract hardware telemetry if provided by Ollama/Pipeline
                            meta = output.get("meta", {})
                            eval_count = meta.get("eval_count", 0)
                            eval_duration_ns = meta.get("eval_duration", 0)
                            prompt_eval_ns = meta.get("prompt_eval_duration", 0)

                            # Calculate TPS (Tokens per second) and TTFT (ms)
                            tps = (
                                (eval_count / (eval_duration_ns / 1e9))
                                if eval_duration_ns > 0
                                else 0.0
                            )
                            ttft_ms = prompt_eval_ns / 1e6

                            total_tps += tps
                            total_ttft += ttft_ms

                            faithfulness = self.evaluator.evaluate_faithfulness(
                                context=output["context"], response=output["answer"]
                            )
                            relevance = self.evaluator.evaluate_relevance(
                                query=output["query"], response=output["answer"]
                            )

                            total_faithfulness += faithfulness
                            total_relevance += relevance

                        latency_p50 = percentile(latencies, 50)
                        latency_p95 = percentile(latencies, 95)
                        latency_p99 = percentile(latencies, 99)
                        avg_faithfulness = total_faithfulness / query_count
                        avg_relevance = total_relevance / query_count
                        avg_tps = total_tps / query_count
                        avg_ttft = total_ttft / query_count
                        judge = self.judge_summary(self.evaluator.reset_usage())

                        vram_used = self.get_vram_usage_mb()

                        # --- MLFLOW LOGGING BLOCK ---
                        mlflow.log_metric("latency_p50_seconds", latency_p50)
                        mlflow.log_metric("latency_p95_seconds", latency_p95)
                        mlflow.log_metric("latency_p99_seconds", latency_p99)
                        mlflow.log_metric("latency_n", len(latencies))
                        mlflow.log_metric("avg_faithfulness_score", avg_faithfulness)
                        mlflow.log_metric("avg_relevance_score", avg_relevance)
                        mlflow.log_metric("avg_tps", avg_tps)
                        mlflow.log_metric("avg_ttft_ms", avg_ttft)
                        mlflow.log_metric("vram_used_mb", vram_used)

                        self.logger.end_trace()

                        results_summary.append(
                            {
                                "run_name": run_name,
                                "chunk_size": chunk_size,
                                "chunk_overlap": chunk_overlap,
                                "model": model_name,
                                "latency_p50": latency_p50,
                                "latency_p95": latency_p95,
                                "latency_p99": latency_p99,
                                "latency_n": len(latencies),
                                "avg_faithfulness": avg_faithfulness,
                                "avg_relevance": avg_relevance,
                                "vram_mb": vram_used,
                                # The judge is a cost of the evaluation, apart
                                # from the model under test.
                                **judge,
                                # NOTE: previously omitted -> every downstream consumer
                                # (e.g. FaithfulnessRelevanceScorerNode in llmops-studio) always
                                # received empty context/response strings. We surface the last
                                # query's context/answer from this run so the DAG output contract
                                # (context/response) is actually satisfied.
                                "context": output.get("context", ""),
                                "response": output.get("answer", ""),
                            }
                        )

            # OOM yediğinde veya model çöktüğünde kodu durdurma, kaydet ve diğer modele geç
            except Exception as e:  # noqa: BLE001
                print(
                    f"❌ [Hardware Limit Reached] Pipeline failed for {model_name}: {e}"
                )

            finally:
                # KRİTİK NOKTA: İşlem başarılı olsa da, çökse de bu modelin VRAM'ini ZORLA BOŞALT
                print(
                    f"[HARDWARE OPTIMIZER] Releasing VRAM layers for model: {model_name}"
                )
                self.ollama_client.unload_model(model_name=model_name)

        return results_summary

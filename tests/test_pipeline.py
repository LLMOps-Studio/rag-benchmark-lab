"""Collections of the knowledge base: named by content, reused."""

from unittest.mock import MagicMock, patch

import pytest

from rag_benchmark_lab.pipeline import RAGPipeline


@pytest.fixture
def chroma():
    with (
        patch("rag_benchmark_lab.pipeline.ChromaClient") as client_cls,
        patch("rag_benchmark_lab.pipeline.OllamaClient"),
    ):
        client = client_cls.return_value
        client.get_or_create_collection.return_value = MagicMock()
        yield client


class TestCollectionName:
    def test_same_text_and_settings_same_name(self):
        assert RAGPipeline.collection_for("kb", 300, 30) == RAGPipeline.collection_for(
            "kb", 300, 30
        )

    def test_other_text_or_settings_other_name(self):
        names = {
            RAGPipeline.collection_for("kb", 300, 30),
            RAGPipeline.collection_for("kb2", 300, 30),
            RAGPipeline.collection_for("kb", 500, 30),
            RAGPipeline.collection_for("kb", 300, 0),
        }
        assert len(names) == 4


class TestReuse:
    def test_for_corpus_does_not_delete_the_collection(self, chroma):
        RAGPipeline.for_corpus("kb", 300, 30)

        chroma.client.delete_collection.assert_not_called()

    def test_loaded_collection_is_not_loaded_again(self, chroma):
        chroma.get_or_create_collection.return_value.count.return_value = 7

        pipeline = RAGPipeline.for_corpus("some text " * 50, 100, 10)

        assert pipeline.ingest_documents("some text " * 50, 100, 10) == 7
        chroma.add_documents.assert_not_called()

    def test_empty_collection_is_loaded(self, chroma):
        chroma.get_or_create_collection.return_value.count.return_value = 0

        pipeline = RAGPipeline.for_corpus("some text " * 50, 100, 10)

        assert pipeline.ingest_documents("some text " * 50, 100, 10) > 0
        chroma.add_documents.assert_called_once()

    def test_plain_pipeline_starts_clean(self, chroma):
        RAGPipeline("scratch")

        chroma.client.delete_collection.assert_called_once_with(name="scratch")

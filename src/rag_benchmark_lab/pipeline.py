import hashlib
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from llmops_common.client.ollama_client import OllamaClient
from llmops_common.vectorstore.chroma_client import ChromaClient


class RAGPipeline:
    """
    Configurable RAG Pipeline to test different chunking strategies locally.
    Uses shared llmops-common SDK components.

    for_corpus() names the collection after the sha256 of the text and the
    chunk settings. The same text with the same settings then uses the
    chunks of an earlier run and does not embed them again.
    """

    def __init__(self, collection_name: str = "rag_benchmark", reuse: bool = False):
        self.chroma = ChromaClient()
        self.ollama = OllamaClient()
        self.collection_name = collection_name
        self.reuse = reuse

        if not reuse:
            # A clean slate -- fails harmlessly if the collection does not
            # exist yet.
            try:
                self.chroma.client.delete_collection(name=collection_name)
            except Exception:  # noqa: BLE001, S110
                pass
        self.collection = self.chroma.get_or_create_collection(collection_name)

    @classmethod
    def for_corpus(
        cls, raw_text: str, chunk_size: int, chunk_overlap: int
    ) -> "RAGPipeline":
        """A pipeline on the collection of this text and these chunk settings."""
        return cls(cls.collection_for(raw_text, chunk_size, chunk_overlap), reuse=True)

    @staticmethod
    def collection_for(raw_text: str, chunk_size: int, chunk_overlap: int) -> str:
        sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        return f"kb_{sha[:16]}_{chunk_size}_{chunk_overlap}"

    def ingest_documents(self, raw_text: str, chunk_size: int, chunk_overlap: int):
        """Splits text based on parameters and loads them into ChromaDB.

        A reused collection that has chunks already is not loaded again.
        """
        if self.reuse:
            count = self.collection.count()
            if count > 0:
                return count
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_text(raw_text)

        # Add documents using the common vector store client
        self.chroma.add_documents(
            collection_name=self.collection_name, documents=chunks
        )
        return len(chunks)

    def retrieve(self, query: str, n_results: int = 2) -> list[str]:
        """The chunks of the collection nearest to ``query``, best first."""
        found = self.chroma.query_documents(
            collection_name=self.collection_name,
            query_texts=[query],
            n_results=n_results,
        )
        return list(found.get("documents", [[]])[0])

    def answer_query(
        self, query: str, model_name: str, n_results: int = 2
    ) -> dict[str, Any]:
        """Retrieves context from ChromaDB and synthesizes an answer via Ollama."""
        # 1. Retrieve relevant chunks
        context = " ".join(self.retrieve(query, n_results))

        # 2. Construct the prompt
        system_prompt = f"Context: {context}\n\nQuery: {query}\n\nAnswer the query strictly using the context:"

        # 3. Generate response from local LLM
        response = self.ollama.generate(prompt=system_prompt, model=model_name)

        return {"query": query, "context": context, "answer": response}

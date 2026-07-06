from collections.abc import Iterable

from google import genai
from google.genai import types
from langchain_core.embeddings import Embeddings

from rag_config import (
    DEFAULT_EMBEDDING_PROVIDER,
    GEMINI_EMBED_BATCH_SIZE,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_OUTPUT_DIMENSIONALITY,
    GEMINI_QUERY_TASK,
    HUGGINGFACE_EMBEDDING_MODEL,
    OPENAI_EMBEDDING_MODEL,
    normalize_embedding_provider,
    require_google_api_key,
    require_openai_api_key,
)


class GeminiEmbedding2Embeddings(Embeddings):
    """LangChain Embeddings wrapper for Gemini Embedding 2."""

    def __init__(
        self,
        model: str = GEMINI_EMBEDDING_MODEL,
        output_dimensionality: int = GEMINI_OUTPUT_DIMENSIONALITY,
        query_task: str = GEMINI_QUERY_TASK,
        batch_size: int = GEMINI_EMBED_BATCH_SIZE,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.output_dimensionality = output_dimensionality
        self.query_task = query_task
        self.batch_size = batch_size
        self.client = genai.Client(api_key=api_key or require_google_api_key())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        formatted_texts = [self._format_document(text) for text in texts]
        embeddings: list[list[float]] = []

        for batch in self._batched(formatted_texts, self.batch_size):
            embeddings.extend(self._embed_document_batch(batch))

        return embeddings

    def embed_query(self, text: str) -> list[float]:
        result = self.client.models.embed_content(
            model=self.model,
            contents=self._format_query(text),
            config=self._embed_config(),
        )
        return list(result.embeddings[0].values)

    def _embed_document_batch(self, texts: list[str]) -> list[list[float]]:
        result = self.client.models.embed_content(
            model=self.model,
            contents=[{"parts": [{"text": text}]} for text in texts],
            config=self._embed_config(),
        )
        embeddings = [list(embedding.values) for embedding in result.embeddings]

        if len(embeddings) != len(texts):
            raise RuntimeError(
                "Gemini Embedding 2 returned an unexpected number of embeddings. "
                "Documents must be sent as separate Content objects."
            )

        return embeddings

    def _embed_config(self) -> types.EmbedContentConfig:
        return types.EmbedContentConfig(
            output_dimensionality=self.output_dimensionality
        )

    def _format_query(self, text: str) -> str:
        return f"task: {self.query_task} | query: {text}"

    @staticmethod
    def _format_document(text: str, title: str | None = None) -> str:
        title_text = title or "none"
        return f"title: {title_text} | text: {text}"

    @staticmethod
    def _batched(items: list[str], batch_size: int) -> Iterable[list[str]]:
        for start in range(0, len(items), batch_size):
            yield items[start : start + batch_size]


def get_embedding_model(provider: str = DEFAULT_EMBEDDING_PROVIDER) -> Embeddings:
    normalized_provider = normalize_embedding_provider(provider)

    if normalized_provider == "gemini":
        return GeminiEmbedding2Embeddings()

    if normalized_provider == "openai":
        require_openai_api_key()
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)

    if normalized_provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=HUGGINGFACE_EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )

    raise ValueError(f"Unsupported embedding provider: {provider}")

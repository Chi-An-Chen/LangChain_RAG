import json
import os
from pathlib import Path

API_KEYS_PATH = "api_keys.json"

DEFAULT_EMBEDDING_PROVIDER = "gemini"
DEFAULT_LLM_PROVIDER = "gemini"

EMBEDDING_PROVIDERS = ("gemini", "openai", "huggingface")
LLM_PROVIDERS = ("openai", "gemini", "huggingface")

GEMINI_EMBEDDING_MODEL = "gemini-embedding-2"
GEMINI_OUTPUT_DIMENSIONALITY = 768
GEMINI_QUERY_TASK = "question answering"
GEMINI_EMBED_BATCH_SIZE = 100

OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
HUGGINGFACE_EMBEDDING_MODEL = "BAAI/bge-m3"

OPENAI_CHAT_MODEL = "gpt-5.4-nano"
GEMINI_CHAT_MODEL = "gemini-3.1-flash-lite"
HUGGINGFACE_CHAT_MODEL = "Qwen/Qwen3.5-0.8B"
HUGGINGFACE_MAX_NEW_TOKENS = 192

EMBEDDING_MODEL_BY_PROVIDER = {
    "gemini": GEMINI_EMBEDDING_MODEL,
    "openai": OPENAI_EMBEDDING_MODEL,
    "huggingface": HUGGINGFACE_EMBEDDING_MODEL,
}

LLM_MODEL_BY_PROVIDER = {
    "openai": OPENAI_CHAT_MODEL,
    "gemini": GEMINI_CHAT_MODEL,
    "huggingface": HUGGINGFACE_CHAT_MODEL,
}

PROVIDER_STORAGE_SLUG = {
    "gemini": "gemini_embedding2",
    "openai": "openai_text_embedding_3_small",
    "huggingface": "huggingface_bge_m3",
}

DATA_FOLDER = "docs"
CHROMA_COLLECTION_NAME = "RAG_ESG"
LANCE_COLLECTION_NAME = "RAG_ESG"


def load_api_keys(json_path: str = API_KEYS_PATH) -> None:
    path = Path(json_path)
    if not path.exists():
        return

    with path.open("r", encoding="utf-8") as f:
        keys = json.load(f)

    for key, value in keys.items():
        if value and not os.getenv(key):
            os.environ[key] = value


def normalize_provider(provider: str, allowed: tuple[str, ...], provider_type: str) -> str:
    normalized = provider.strip().lower()
    if normalized not in allowed:
        choices = ", ".join(allowed)
        raise ValueError(f"Unsupported {provider_type} provider: {provider}. Choose one of: {choices}.")
    return normalized


def normalize_embedding_provider(provider: str) -> str:
    return normalize_provider(provider, EMBEDDING_PROVIDERS, "embedding")


def normalize_llm_provider(provider: str) -> str:
    return normalize_provider(provider, LLM_PROVIDERS, "LLM")


def prompt_for_provider(label: str, choices: tuple[str, ...], default: str) -> str:
    choices_text = "/".join(choices)
    while True:
        try:
            value = input(f"{label} provider ({choices_text}) [default: {default}]: ").strip()
        except EOFError:
            print()
            return default
        if not value:
            return default
        try:
            return normalize_provider(value, choices, label)
        except ValueError as e:
            print(f"[WARN] {e}")


def get_vector_storage_paths(embedding_provider: str) -> dict[str, str]:
    provider = normalize_embedding_provider(embedding_provider)
    slug = PROVIDER_STORAGE_SLUG[provider]
    return {
        "chroma": f"01_RAG_chroma_{slug}",
        "lance": f"01_RAG_lancedb_{slug}",
        "semantic_chroma": f"02_RAG_chroma_semantic_{slug}",
        "semantic_lance": f"02_RAG_lancedb_semantic_{slug}",
    }


def get_embedding_model_name(provider: str) -> str:
    return EMBEDDING_MODEL_BY_PROVIDER[normalize_embedding_provider(provider)]


def get_llm_model_name(provider: str) -> str:
    return LLM_MODEL_BY_PROVIDER[normalize_llm_provider(provider)]


def require_google_api_key(json_path: str = API_KEYS_PATH) -> str:
    load_api_keys(json_path)
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY could not be found. Set GOOGLE_API_KEY or "
            "GEMINI_API_KEY in the environment, or set GOOGLE_API_KEY in "
            "api_keys.json."
        )
    os.environ.setdefault("GOOGLE_API_KEY", api_key)
    return api_key


def require_openai_api_key(json_path: str = API_KEYS_PATH) -> str:
    load_api_keys(json_path)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY could not be found. Set OPENAI_API_KEY in the "
            "environment or in api_keys.json."
        )
    return api_key


def require_api_key_for_llm_provider(provider: str) -> None:
    normalized = normalize_llm_provider(provider)
    if normalized == "gemini":
        require_google_api_key()
    elif normalized == "openai":
        require_openai_api_key()


GEMINI_PATHS = get_vector_storage_paths("gemini")
CHROMA_STORAGE_PATH = GEMINI_PATHS["chroma"]
LANCE_STORAGE_PATH = GEMINI_PATHS["lance"]
SEMANTIC_CHROMA_STORAGE_PATH = GEMINI_PATHS["semantic_chroma"]
SEMANTIC_LANCE_STORAGE_PATH = GEMINI_PATHS["semantic_lance"]

from rag_config import (
    CHROMA_COLLECTION_NAME,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_LLM_PROVIDER,
    EMBEDDING_PROVIDERS,
    LLM_PROVIDERS,
    get_embedding_model_name,
    get_llm_model_name,
    get_vector_storage_paths,
    prompt_for_provider,
)
from rag_core import (
    build_rag_graph,
    create_rag_prompt,
    load_vector_store_chromadb,
    setup_llm_model,
)
from rag_embeddings import get_embedding_model


def ask_question(graph, question: str) -> dict:
    print(f"\n{'=' * 50}")
    print(f"Question: {question}")
    print(f"{'=' * 50}")

    result = graph.invoke({"question": question})

    print("\nRetrieved context:")
    print("-" * 30)
    for i, doc in enumerate(result["context"], 1):
        print(f"Document {i}: {doc.page_content[:200]}...")

    print("\nAnswer:")
    print("-" * 30)
    print(result["answer"])

    return result


def initialize_rag_graph(embedding_provider: str, llm_provider: str):
    embedding_model_name = get_embedding_model_name(embedding_provider)
    llm_model_name = get_llm_model_name(llm_provider)
    storage_paths = get_vector_storage_paths(embedding_provider)

    print(f"\n[INFO] Initialize embedding provider: {embedding_provider}")
    embed_model = get_embedding_model(embedding_provider)
    print(f"[INFO] Embedding model initialized: {embedding_model_name}")

    print("[INFO] Load vector database...")
    vector_store = load_vector_store_chromadb(
        storage_paths["semantic_chroma"],
        CHROMA_COLLECTION_NAME,
        embed_model,
    )
    if vector_store is None:
        raise RuntimeError(
            "Failed to load vector database. Run 001_createDatabase.py first "
            f"with embedding provider '{embedding_provider}'."
        )

    print("[INFO] Set up language model and prompt template...")
    print(f"[INFO] LLM provider: {llm_provider}; model: {llm_model_name}")
    llm = setup_llm_model(llm_provider)
    rag_prompt = create_rag_prompt()

    print("[INFO] Build RAG graph...")
    return build_rag_graph(vector_store, llm, rag_prompt, top_k=10)


def main():
    print("Activate RAG system...")

    try:
        embedding_provider = prompt_for_provider(
            "Embedding",
            EMBEDDING_PROVIDERS,
            DEFAULT_EMBEDDING_PROVIDER,
        )
        llm_provider = prompt_for_provider(
            "LLM",
            LLM_PROVIDERS,
            DEFAULT_LLM_PROVIDER,
        )

        rag_graph = initialize_rag_graph(embedding_provider, llm_provider)
        print("[INFO] Graph built successfully.")

        print("\nEntering interactive mode (type 'quit' to exit):")
        while True:
            user_question = input("\nPlease enter your question: ").strip()
            if user_question.lower() in ["quit", "exit", "退出"]:
                break
            if user_question:
                ask_question(rag_graph, user_question)

        print("\nRAG system has ended, thank you for using!")

    except Exception as e:
        print(f"RAG system encountered an error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()

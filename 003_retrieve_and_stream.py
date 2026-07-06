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


def ask_question_stream(graph, question: str) -> dict:
    print(f"\n{'=' * 50}")
    print(f"Question: {question}")
    print(f"{'=' * 50}")

    final_result = {"question": question, "context": [], "answer": ""}
    context_printed = False

    try:
        for chunk in graph.stream({"question": question}):
            if "retrieve" in chunk and not context_printed:
                retrieve_output = chunk["retrieve"]
                if "context" in retrieve_output:
                    final_result["context"] = retrieve_output["context"]
                    print("\nRetrieved context:")
                    print("-" * 30)
                    for i, doc in enumerate(retrieve_output["context"], 1):
                        print(f"Document {i}: {doc.page_content[:200]}...")
                    context_printed = True

            if "generate" in chunk:
                generate_output = chunk["generate"]
                if "answer" in generate_output:
                    final_result["answer"] = generate_output["answer"]

        return final_result

    except Exception as e:
        print(f"[ERROR] Streaming failed: {e}")
        print("[INFO] Falling back to regular invoke...")
        return ask_question_fallback(graph, question)


def ask_question_fallback(graph, question: str) -> dict:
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

    print("[INFO] Build streaming RAG graph...")
    return build_rag_graph(
        vector_store,
        llm,
        rag_prompt,
        top_k=10,
        stream_to_stdout=True,
    )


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
        print("[INFO] Streaming graph built successfully.")

        print("[INFO] Entering interactive mode (Streaming mode)")
        while True:
            user_question = input("\nPlease enter your question (Type 'quit' to exit): ").strip()
            if user_question.lower() in ["quit", "exit", "退出"]:
                break
            if user_question:
                ask_question_stream(rag_graph, user_question)

        print("\n[INFO] RAG system has ended!")

    except Exception as e:
        print(f"[ERROR] RAG system encountered an error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()

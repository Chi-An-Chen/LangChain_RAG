import gradio as gr

from rag_config import (
    CHROMA_COLLECTION_NAME,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_LLM_PROVIDER,
    EMBEDDING_PROVIDERS,
    LLM_PROVIDERS,
    get_embedding_model_name,
    get_llm_model_name,
    get_vector_storage_paths,
)
from rag_core import (
    build_rag_graph,
    create_rag_prompt,
    load_vector_store_chromadb,
    setup_llm_model,
)
from rag_embeddings import get_embedding_model


CUSTOM_CSS = """
.gradio-container, .contain, .chatbot, .panel-wrap, .app {
    max-width: 1200px !important;
    margin: 0 auto !important;
}

.chat {
    max-width: 100% !important;
    width: 100% !important;
}
"""


class RAGChatbot:
    def __init__(self):
        self.graph_cache = {}

    def initialize_rag(self, embedding_provider: str, llm_provider: str):
        cache_key = (embedding_provider, llm_provider)
        if cache_key in self.graph_cache:
            return self.graph_cache[cache_key]

        print("正在初始化 RAG 系統...")
        embedding_model_name = get_embedding_model_name(embedding_provider)
        llm_model_name = get_llm_model_name(llm_provider)
        storage_paths = get_vector_storage_paths(embedding_provider)

        print(f"Embedding provider: {embedding_provider}")
        print(f"Embedding model: {embedding_model_name}")
        embed_model = get_embedding_model(embedding_provider)

        vector_store = load_vector_store_chromadb(
            storage_paths["semantic_chroma"],
            CHROMA_COLLECTION_NAME,
            embed_model,
        )
        if vector_store is None:
            raise RuntimeError(
                "無法載入向量資料庫，請先使用相同 embedding provider "
                "執行 001_createDatabase.py。"
            )

        print(f"LLM provider: {llm_provider}")
        print(f"LLM model: {llm_model_name}")
        llm = setup_llm_model(llm_provider)
        rag_prompt = create_rag_prompt()
        rag_graph = build_rag_graph(vector_store, llm, rag_prompt, top_k=10)
        self.graph_cache[cache_key] = rag_graph
        print("RAG 系統初始化完成！")
        return rag_graph

    def get_rag_response(self, message, history, embedding_provider, llm_provider):
        try:
            rag_graph = self.initialize_rag(embedding_provider, llm_provider)
            print(f"處理問題: {message}")
            result = rag_graph.invoke({"question": message})
            answer = result["answer"]
            context_info = f"\n\n---\n檢索到 {len(result['context'])} 個相關文檔片段"
            return answer + context_info

        except Exception as e:
            error_message = f"處理問題時發生錯誤: {str(e)}"
            print(error_message)
            return error_message


def create_gradio_interface():
    chatbot = RAGChatbot()

    with gr.Blocks(title="ESG RAG 智能QA系統") as demo:
        embedding_provider = gr.Dropdown(
            choices=list(EMBEDDING_PROVIDERS),
            value=DEFAULT_EMBEDDING_PROVIDER,
            label="Embedding Provider",
        )
        llm_provider = gr.Dropdown(
            choices=list(LLM_PROVIDERS),
            value=DEFAULT_LLM_PROVIDER,
            label="LLM Provider",
        )
        gr.ChatInterface(
            fn=chatbot.get_rag_response,
            title="ESG RAG 智能QA系統",
            additional_inputs=[embedding_provider, llm_provider],
            cache_examples=False,
            fill_width=True,
            api_name="chat",
        )

    return demo


def main():
    print("正在啟動 ESG RAG 智能問答系統...")

    try:
        demo = create_gradio_interface()
        print("Gradio 介面已準備就緒！")
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            debug=True,
            show_error=True,
            theme=gr.themes.Soft(),
            css=CUSTOM_CSS,
        )

    except Exception as e:
        print(f"啟動 Gradio 應用時發生錯誤: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()

import re
from typing import Optional, TypedDict

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langgraph.graph import START, StateGraph

from rag_config import CHROMA_COLLECTION_NAME, DEFAULT_LLM_PROVIDER
from rag_llms import get_llm_model


class State(TypedDict):
    question: str
    context: list[Document]
    answer: str


def load_vector_store_chromadb(
    chroma_storage_path: str,
    chroma_collection_name: str = CHROMA_COLLECTION_NAME,
    embed_model=None,
) -> Optional[Chroma]:
    try:
        print(f"\n[INFO] Loading vector database from ChromaDB: {chroma_storage_path} ...")
        vector_store = Chroma(
            collection_name=chroma_collection_name,
            embedding_function=embed_model,
            persist_directory=chroma_storage_path,
        )
        print(f"[INFO] Successfully loaded ChromaDB collection: {chroma_collection_name}\n")
        return vector_store
    except Exception as e:
        print(f"[ERROR] Failed to load vector data from ChromaDB: {e}\n")
        return None


def create_rag_prompt() -> PromptTemplate:
    template = """你是一個嚴格根據資料回答的繁體中文問答系統。

規則：
1. 只使用「資訊」中的內容回答，不要使用外部常識。
2. 直接回答「問題」，不要輸出思考過程、不要反問、不要回答其他問題。
3. 如果「資訊」中只有問題列表，請忽略問題列表，優先使用包含完整敘述的資料。
4. 若找不到答案，請回答「根據提供資料無法確認」。
5. 回答請簡潔，最多三句。

資訊:
{context}

問題:
{question}

回答:"""

    return PromptTemplate.from_template(template)


def setup_llm_model(provider: str = DEFAULT_LLM_PROVIDER, temperature: float | None = None):
    return get_llm_model(provider=provider, temperature=temperature)


def get_response_text(response) -> str:
    if hasattr(response, "content"):
        content = response.content
        if isinstance(content, list):
            text = "".join(
                item.get("text", str(item)) if isinstance(item, dict) else str(item)
                for item in content
            )
            return clean_response_text(text)
        return clean_response_text(str(content))
    return clean_response_text(str(response))


def clean_response_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    if "<think>" in text:
        text = text.split("<think>")[0]
    lines = [line.strip() for line in text.strip().splitlines()]
    cleaned_lines = []
    for line in lines:
        if line and (not cleaned_lines or line != cleaned_lines[-1]):
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def create_retrieval_function(vector_store, top_k: int = 10):
    def retrieve(state: State) -> dict:
        print(f"[INFO] Retrieving question: {state['question']}")
        retrieved_docs = vector_store.similarity_search(state["question"], k=top_k)
        print(f"[INFO] Retrieved {len(retrieved_docs)} relevant documents")
        return {"context": retrieved_docs}

    return retrieve


def create_generation_function(llm, rag_prompt, stream_to_stdout: bool = False):
    def generate(state: State) -> dict:
        docs_content = "\n\n".join(doc.page_content for doc in state["context"])
        messages = rag_prompt.invoke(
            {
                "question": state["question"],
                "context": docs_content,
            }
        )

        if stream_to_stdout:
            print("[INFO] LLM generating answer with real-time streaming...")
            print("\nAnswer:")
            print("-" * 30)
            answer_chunks = []
            for chunk in llm.stream(messages):
                chunk_content = get_response_text(chunk)
                if chunk_content:
                    print(chunk_content, end="", flush=True)
                    answer_chunks.append(chunk_content)
            print()
            return {"answer": "".join(answer_chunks)}

        print("[INFO] LLM generating answer...")
        response = llm.invoke(messages)
        print("[INFO] LLM generation completed")
        return {"answer": get_response_text(response)}

    return generate


def build_rag_graph(
    vector_store,
    llm,
    rag_prompt,
    top_k: int = 10,
    stream_to_stdout: bool = False,
):
    graph_builder = StateGraph(State)
    graph_builder.add_node("retrieve", create_retrieval_function(vector_store, top_k=top_k))
    graph_builder.add_node(
        "generate",
        create_generation_function(llm, rag_prompt, stream_to_stdout=stream_to_stdout),
    )
    graph_builder.add_edge(START, "retrieve")
    graph_builder.add_edge("retrieve", "generate")
    return graph_builder.compile()

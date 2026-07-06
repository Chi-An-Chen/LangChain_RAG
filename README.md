# LangChain RAG Provider Demo

這個專案建立一個以 ESG 文件為知識來源的 RAG 系統。Embedding 可選 `gemini`、`openai`、`huggingface`；LLM 可選 `openai`、`gemini`、`huggingface`。預設 provider 為 `gemini`，其中 Gemini embedding 固定使用 `gemini-embedding-2`。

## 專案架構

- `001_createDatabase.py`: 讀取 `docs/` 內 `.txt` 或 `.pdf`，依選擇的 embedding provider 建立 ChromaDB 與 LanceDB。
- `002_retrieve_and_answer.py`: CLI 問答，一次輸出完整回答。
- `003_retrieve_and_stream.py`: CLI 問答，串流輸出 LLM 回答。
- `004_inference.py`: Gradio Web UI，提供 embedding/LLM provider 下拉選單。
- `rag_config.py`: 共用 provider、模型、路徑、collection、API key 設定。
- `rag_embeddings.py`: Embedding provider factory，支援 Gemini、OpenAI、HuggingFace。
- `rag_llms.py`: LLM provider factory，支援 OpenAI、Gemini、HuggingFace local pipeline。
- `rag_core.py`: 共用 Chroma 載入、Prompt、LangGraph RAG graph。
- `requirements.txt`: Python 套件版本。

## Provider 與模型

Embedding provider:

- `gemini`: `gemini-embedding-2`
- `openai`: `text-embedding-3-small`
- `huggingface`: `BAAI/bge-m3`

LLM provider:

- `gemini`: `gemini-3.1-flash-lite`
- `openai`: `gpt-5.4-nano`
- `huggingface`: `Qwen/Qwen3.5-0.8B`

## 環境安裝

```bash
conda activate rag
python -m pip install -r requirements.txt
```

## API Key

Gemini provider 需要 `GOOGLE_API_KEY` 或 `GEMINI_API_KEY`。OpenAI provider 需要 `OPENAI_API_KEY`。HuggingFace local provider 預設不需要 token。

可使用環境變數：

```bash
export GOOGLE_API_KEY="your-google-api-key"
export OPENAI_API_KEY="your-openai-api-key"
```

或在 `api_keys.json` 放入：

```json
{
  "GOOGLE_API_KEY": "your-google-api-key",
  "OPENAI_API_KEY": "your-openai-api-key"
}
```

## 建立向量資料庫

將 `.txt` 或 `.pdf` 檔放入 `docs/` 目錄後執行：

```bash
python 001_createDatabase.py
```

程式會要求選擇 embedding provider。不同 provider 的 embedding space 不相容，因此會寫入不同資料庫路徑：

- Gemini: `01_RAG_chroma_gemini_embedding2`、`02_RAG_chroma_semantic_gemini_embedding2`
- OpenAI: `01_RAG_chroma_openai_text_embedding_3_small`、`02_RAG_chroma_semantic_openai_text_embedding_3_small`
- HuggingFace: `01_RAG_chroma_huggingface_bge_m3`、`02_RAG_chroma_semantic_huggingface_bge_m3`

LanceDB 也會使用相同 provider slug 建立對應的 `01_RAG_lancedb_*` 與 `02_RAG_lancedb_semantic_*` 路徑。

## 問答

完整回答：

```bash
python 002_retrieve_and_answer.py
```

串流回答：

```bash
python 003_retrieve_and_stream.py
```

兩個 CLI 都會先要求選擇 embedding provider 與 LLM provider。查詢時必須選擇已經用 `001_createDatabase.py` 建立過的 embedding provider。

Gradio UI：

```bash
python 004_inference.py
```

開啟後連到：

```text
http://localhost:7860
```

UI 會依 dropdown 選擇的 embedding/LLM provider 組合 lazy-load 並快取 RAG graph。

## 重要注意

- `gemini-embedding-2` 與 `gemini-embedding-001`、`text-embedding-004` 等舊 embedding space 不相容，升級或切換 provider 後都必須重新建庫。
- `gemini-embedding-2` 不使用舊的 `task_type` 參數；本專案使用文字前綴格式：
  - query: `task: question answering | query: ...`
  - document: `title: none | text: ...`
- HuggingFace LLM 使用本機 Transformers pipeline；第一次載入 `Qwen/Qwen3.5-0.8B` 會下載權重並占用較多記憶體。
- 如果選擇 OpenAI 或 Gemini provider 但沒有設定 API key，程式會直接提示缺少對應 key。

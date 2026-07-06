import json
import math
import re
import shutil
from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import lancedb
from langchain_chroma import Chroma

from rag_config import (
    CHROMA_COLLECTION_NAME,
    DATA_FOLDER,
    DEFAULT_EMBEDDING_PROVIDER,
    EMBEDDING_PROVIDERS,
    LANCE_COLLECTION_NAME,
    get_embedding_model_name,
    get_vector_storage_paths,
    prompt_for_provider,
)
from rag_embeddings import get_embedding_model


SUPPORTED_DOCUMENT_EXTENSIONS = (".pdf", ".txt")
TEXT_ENCODINGS = ("utf-8", "utf-8-sig", "big5", "cp950")
SEMANTIC_SEGMENT_SIZE = 800
SEMANTIC_MAX_CHUNK_SIZE = 2000
SEMANTIC_BREAKPOINT_PERCENTILE = 90


def load_documents_from_folder(folder_path: str) -> list[Document]:
    """
    Load PDF and TXT files from a specified folder and return a list of documents.
    """
    folder = Path(folder_path)
    file_paths = sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_DOCUMENT_EXTENSIONS
    )
    documents = []

    print("=" * 50)
    print(
        f"[INFO] Found {len(file_paths)} supported files "
        f"({', '.join(SUPPORTED_DOCUMENT_EXTENSIONS)}) in {folder_path}."
    )

    for path in file_paths:
        if path.suffix.lower() == ".pdf":
            documents.extend(load_pdf_file(path))
        elif path.suffix.lower() == ".txt":
            documents.extend(load_txt_file(path))

    print(f"[INFO] Loaded {len(documents)} documents from {len(file_paths)} files.")
    return documents


def load_pdf_file(path: Path) -> list[Document]:
    docs = []
    with pymupdf.open(path) as pdf:
        for page_index, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if not text:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "file_name": path.name,
                        "file_type": "pdf",
                        "source": str(path),
                        "page": page_index,
                    },
                )
            )
    return docs


def load_txt_file(path: Path) -> list[Document]:
    text = read_text_file(path)
    if not text.strip():
        print(f"[WARN] Skipping empty TXT file: {path}")
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "file_name": path.name,
                "file_type": "txt",
                "source": str(path),
            },
        )
    ]


def read_text_file(path: Path) -> str:
    for encoding in TEXT_ENCODINGS:
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Unable to decode {path} with supported encodings: {TEXT_ENCODINGS}")


def split_files(documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 50) -> list[Document]:
    """
    Split the input documents into smaller chunks using RecursiveCharacterTextSplitter.

    Parameters:
        documents (list[Document]): The list of LangChain Documents to split.
        chunk_size (int): Maximum number of characters per chunk.
        chunk_overlap (int): Number of characters to overlap between chunks.

    Returns:
        list[Document]: A list of split Documents.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    print(
        f"\n[INFO] Splitting {len(documents)} documents into chunks "
        f"of size {chunk_size} with overlap {chunk_overlap} ..."
    )
    split_docs = text_splitter.split_documents(documents)
    print(f"[INFO] Split into {len(split_docs)} chunks.")
    return split_docs


def semantic_split_documents(
    documents: list[Document],
    embed_model,
    embedding_model_name: str,
) -> list[Document]:
    """
    Split the input documents into smaller semantic chunks using adjacent embedding distance.

    Parameters:
        documents (list[Document]): The list of LangChain Documents to split.
    Returns:
        list[Document]: A list of split Documents.
    """
    print(
        f"\n[INFO] Splitting {len(documents)} documents into semantic chunks "
        f"using {embedding_model_name} ..."
    )
    split_docs = []
    for doc in documents:
        split_docs.extend(semantic_split_document(doc, embed_model))

    print(f"[INFO] Split into {len(split_docs)} chunks.")
    return split_docs


def semantic_split_document(doc: Document, embed_model) -> list[Document]:
    segments = split_text_for_semantic(doc.page_content)
    if not segments:
        return []
    if len(segments) == 1:
        metadata = dict(doc.metadata)
        metadata["semantic_chunk"] = 0
        return [Document(page_content=segments[0], metadata=metadata)]

    vectors = embed_model.embed_documents(segments)
    distances = [
        1.0 - cosine_similarity(vectors[index], vectors[index + 1])
        for index in range(len(vectors) - 1)
    ]
    threshold = percentile(distances, SEMANTIC_BREAKPOINT_PERCENTILE)

    chunks = []
    current_segments = []
    chunk_index = 0
    for index, segment in enumerate(segments):
        current_segments.append(segment)
        current_text = "\n\n".join(current_segments)
        has_next_distance = index < len(distances)
        semantic_break = has_next_distance and distances[index] >= threshold
        size_break = len(current_text) >= SEMANTIC_MAX_CHUNK_SIZE
        if semantic_break or size_break:
            chunks.append(make_semantic_document(doc, current_text, chunk_index))
            chunk_index += 1
            current_segments = []

    if current_segments:
        chunks.append(make_semantic_document(doc, "\n\n".join(current_segments), chunk_index))

    return chunks


def split_text_for_semantic(text: str) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=SEMANTIC_SEGMENT_SIZE,
        chunk_overlap=0,
        length_function=len,
        is_separator_regex=False,
    )
    segments = []
    for paragraph in paragraphs:
        if len(paragraph) <= SEMANTIC_SEGMENT_SIZE:
            segments.append(paragraph)
        else:
            segments.extend(splitter.split_text(paragraph))
    return segments


def make_semantic_document(source_doc: Document, text: str, chunk_index: int) -> Document:
    metadata = dict(source_doc.metadata)
    metadata["semantic_chunk"] = chunk_index
    return Document(page_content=text, metadata=metadata)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot_product / (left_norm * right_norm)


def percentile(values: list[float], percentile_value: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((percentile_value / 100) * (len(ordered) - 1))
    return ordered[index]


def reset_storage_path(storage_path: str) -> None:
    shutil.rmtree(storage_path, ignore_errors=True)


def store_vector_data_chromadb(chroma_storage_path, chroma_collection_name, docs, embed_model):
    """
    Store the vector data in ChromaDB.

    Parameters:
        docs : Documents after splitting.
        embedding_model: The embedding model to turn documents into vectors.

    Returns:
        Bool: Success status.
    """
    try:
        reset_storage_path(chroma_storage_path)
        print(f"\n[INFO] Creating vector database using ChromaDB ...")
        vector_store = Chroma.from_documents(documents=docs, embedding=embed_model,
                                             collection_name=chroma_collection_name, persist_directory=chroma_storage_path)
        print(f"[INFO] Storing vector data in ChromaDB at : {chroma_storage_path}", end="\t")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to store vector data in ChromaDB: {e}", end="\n\n")
        return False



def store_vector_data_lancedb(lance_storage_path, lance_collection_name, docs, embed_model):
    """
    Store the vector data in LanceDB.

    Parameters:
        lance_storage_path (str): Local folder path to store LanceDB.
        lance_collection_name (str): The table name (collection name).
        docs (list[Document]): Documents after splitting.
        embed_model: The embedding model (e.g. OpenAIEmbeddings).
    
    Returns:
        bool: Success status.
    """
    try:
        reset_storage_path(lance_storage_path)
        print(f"\n[INFO] Creating vector database using LanceDB ...")
        print(f"\n[INFO] Connecting to local LanceDB at: {lance_storage_path}")
        db = lancedb.connect(lance_storage_path)

        print(f"[INFO] Creating table: {lance_collection_name}")
        texts = [doc.page_content for doc in docs]
        vectors = embed_model.embed_documents(texts)
        rows = [
            {
                "vector": vector,
                "text": doc.page_content,
                "metadata": json.dumps(doc.metadata, ensure_ascii=False),
            }
            for doc, vector in zip(docs, vectors)
        ]
        db.create_table(lance_collection_name, data=rows, mode="overwrite")

        print(f"[INFO] Stored vector data in LanceDB at: {lance_storage_path}", end="\t")
        return True

    except Exception as e:
        print(f"[ERROR] Failed to store vector data in LanceDB: {e}")
        return False


if __name__ == "__main__":
    embedding_provider = prompt_for_provider(
        "Embedding",
        EMBEDDING_PROVIDERS,
        DEFAULT_EMBEDDING_PROVIDER,
    )
    embedding_model_name = get_embedding_model_name(embedding_provider)
    storage_paths = get_vector_storage_paths(embedding_provider)

    print(f"\n[INFO] Selected embedding provider: {embedding_provider}")
    print(f"[INFO] Embedding model: {embedding_model_name}")
    embed_model = get_embedding_model(embedding_provider)

    # Load PDF and TXT files from the specified folder.
    source_docs = load_documents_from_folder(DATA_FOLDER)
    
    chunks = split_files(source_docs, chunk_size=1000, chunk_overlap=50)    
    
    status = store_vector_data_chromadb(
        storage_paths["chroma"],
        CHROMA_COLLECTION_NAME,
        chunks,
        embed_model,
    )
    
    if status:
        print(f"DONE !!!!")
    else:
        print("Failed to store vector data.")

    status = store_vector_data_lancedb(
        storage_paths["lance"],
        LANCE_COLLECTION_NAME,
        chunks,
        embed_model,
    )
    if status:
        print(f"DONE !!!!")
    else:
        print("Failed to store vector data.")


    semantic_chunks = semantic_split_documents(
        source_docs,
        embed_model,
        embedding_model_name,
    )

    status = store_vector_data_chromadb(
        storage_paths["semantic_chroma"],
        CHROMA_COLLECTION_NAME,
        semantic_chunks,
        embed_model,
    )
    if status:
        print(f"DONE !!!!")
    else:
        print("Failed to store vector data.")
    
    # Store the vector data in LanceDB
    status = store_vector_data_lancedb(
        storage_paths["semantic_lance"],
        LANCE_COLLECTION_NAME,
        semantic_chunks,
        embed_model,
    )
    if status:
        print(f"DONE !!!!")
    else:
        print("Failed to store vector data.")

    print("=" * 50)

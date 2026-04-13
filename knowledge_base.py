from config import CHUNK_SIZE, DOCS_DIR, RETRIEVAL_MODE
from embeddings import get_text_embedding
from utils import list_text_files, read_text


def split_text(text, chunk_size):
    chunks = []
    cleaned_text = text.strip()

    for start in range(0, len(cleaned_text), chunk_size):
        chunk_text = cleaned_text[start : start + chunk_size].strip()

        if chunk_text:
            chunks.append(chunk_text)

    if len(chunks) >= 2 and len(chunks[-1]) < chunk_size * 0.3:
        chunks[-2] = f"{chunks[-2]} {chunks[-1]}".strip()
        chunks.pop()

    return chunks


def build_chunks():
    text_files = list_text_files(DOCS_DIR)

    if not text_files:
        raise ValueError("文档目录里没有找到 .txt 文件，请先放入文档。")

    all_chunks = []

    for file_path in text_files:
        text = read_text(file_path)
        chunks = split_text(text, CHUNK_SIZE)

        for index, chunk_text in enumerate(chunks, start=1):
            chunk_data = {
                "source_file": file_path.name,
                "chunk_id": f"{file_path.stem}_chunk_{index}",
                "chunk_text": chunk_text,
            }

            if RETRIEVAL_MODE == "embedding":
                chunk_data["embedding"] = get_text_embedding(chunk_text)

            all_chunks.append(chunk_data)

    return all_chunks

from config import RETRIEVAL_MODE
from embeddings import cosine_similarity, get_text_embedding


def tokenize(text):
    return text.lower().split()


def score_chunk(question, chunk_text):
    question_words = set(tokenize(question))
    chunk_words = set(tokenize(chunk_text))
    return len(question_words & chunk_words)


def retrieve_by_keyword(question, chunks, top_k=2):
    scored_chunks = []

    for chunk in chunks:
        score = score_chunk(question, chunk["chunk_text"])
        scored_chunks.append(
            {
                "score": score,
                "chunk": chunk,
            }
        )

    ranked_chunks = sorted(
        scored_chunks,
        key=lambda item: item["score"],
        reverse=True,
    )

    top_chunks = []

    for item in ranked_chunks[:top_k]:
        top_chunks.append(item["chunk"])

    return top_chunks


def retrieve_by_embedding(question, chunks, top_k=2):
    question_embedding = get_text_embedding(question)
    scored_chunks = []

    for chunk in chunks:
        chunk_embedding = chunk.get("embedding")

        if chunk_embedding is None:
            raise ValueError(
                f"chunk {chunk['chunk_id']} 缺少 embedding，无法进行 embedding 检索。"
            )

        score = cosine_similarity(question_embedding, chunk_embedding)
        scored_chunks.append(
            {
                "score": score,
                "chunk": chunk,
            }
        )

    ranked_chunks = sorted(
        scored_chunks,
        key=lambda item: item["score"],
        reverse=True,
    )

    top_chunks = []

    for item in ranked_chunks[:top_k]:
        top_chunks.append(item["chunk"])

    return top_chunks


def retrieve_chunks(question, chunks, top_k=2):
    if RETRIEVAL_MODE == "embedding":
        return retrieve_by_embedding(question, chunks, top_k=top_k)

    return retrieve_by_keyword(question, chunks, top_k=top_k)

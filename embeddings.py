import math
import os

from openai import OpenAI
from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_API_KEY_ENV,
    EMBEDDING_BASE_URL,
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
)

_local_embedding_model = None


def get_local_embedding_model():
    global _local_embedding_model

    if _local_embedding_model is None:
        _local_embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    return _local_embedding_model


def get_openai_embedding(text):
    if not EMBEDDING_MODEL:
        raise ValueError(
            "当前已切换到 embedding 检索，但还没有设置 EMBEDDING_MODEL。"
        )

    api_key = os.environ.get(EMBEDDING_API_KEY_ENV)

    if not api_key:
        raise ValueError(
            f"未检测到 {EMBEDDING_API_KEY_ENV}。请先设置 embedding API key。"
        )

    client = OpenAI(
        api_key=api_key,
        base_url=EMBEDDING_BASE_URL,
    )
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
    )

    return response.data[0].embedding


def get_local_embedding(text):
    model = get_local_embedding_model()
    embedding = model.encode(text, normalize_embeddings=True)
    return embedding.tolist()


def get_text_embedding(text):
    if EMBEDDING_PROVIDER == "openai":
        return get_openai_embedding(text)

    if EMBEDDING_PROVIDER == "local":
        return get_local_embedding(text)

    raise ValueError(
        "不支持的 EMBEDDING_PROVIDER。当前仅支持 local 或 openai。"
    )


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(value * value for value in vector_a))
    norm_b = math.sqrt(sum(value * value for value in vector_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)

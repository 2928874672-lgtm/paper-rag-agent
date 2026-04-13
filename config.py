import os


DOCS_DIR = "data/docs"
CHUNKS_PATH = "data/chunks.json"
CHUNK_SIZE = 220
ANSWER_PATH = "data/last_answer.json"
RUN_LOG_PATH = "data/last_run.json"
TOP_K = 2

MODEL_NAME = "kimi-k2.5"
BASE_URL = "https://api.moonshot.cn/v1"

RETRIEVAL_MODE = os.environ.get("RETRIEVAL_MODE", "keyword")
EMBEDDING_PROVIDER = os.environ.get("EMBEDDING_PROVIDER", "local")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_BASE_URL = os.environ.get("EMBEDDING_BASE_URL", BASE_URL)
EMBEDDING_API_KEY_ENV = os.environ.get("EMBEDDING_API_KEY_ENV", "MOONSHOT_API_KEY")

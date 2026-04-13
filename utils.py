import json
from pathlib import Path


def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def save_json(data, path):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def list_text_files(directory):
    docs_dir = Path(directory)

    if not docs_dir.exists():
        raise FileNotFoundError(f"文档目录不存在，请检查路径是否正确: {directory}")

    return sorted(docs_dir.glob("*.txt"))

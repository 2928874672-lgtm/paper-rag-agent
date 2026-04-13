import json
import os

from openai import OpenAI

from config import (
    ANSWER_PATH,
    BASE_URL,
    CHUNKS_PATH,
    MODEL_NAME,
    RETRIEVAL_MODE,
    RUN_LOG_PATH,
    TOP_K,
)
from knowledge_base import build_chunks
from prompts import build_qa_prompt, build_query_rewrite_prompt
from retriever import retrieve_chunks
from utils import save_json


def clean_json_text(raw_output):
    cleaned = raw_output.strip()

    if cleaned.startswith("```json"):
        cleaned = cleaned.removeprefix("```json").strip()
    elif cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```").strip()

    if cleaned.endswith("```"):
        cleaned = cleaned.removesuffix("```").strip()

    return cleaned


def call_llm(prompt):
    api_key = os.environ.get("MOONSHOT_API_KEY")

    if not api_key:
        raise ValueError(
            "未检测到 MOONSHOT_API_KEY。请先在终端设置 API key，再运行程序。"
        )

    client = OpenAI(api_key=api_key, base_url=BASE_URL)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=1,
    )

    raw_output = response.choices[0].message.content
    cleaned_output = clean_json_text(raw_output)
    return json.loads(cleaned_output)


def rewrite_query(question):
    prompt = build_query_rewrite_prompt(question)
    rewrite_result = call_llm(prompt)

    if "search_query" not in rewrite_result:
        raise ValueError("问题改写结果缺少 search_query 字段。")

    return rewrite_result["search_query"]


def build_run_log(question, search_query, top_chunks, answer_result):
    return {
        "retrieval_mode": RETRIEVAL_MODE,
        "question": question,
        "search_query": search_query,
        "retrieved_chunks": top_chunks,
        "answer_result": answer_result,
    }


def main():
    chunks = build_chunks()
    save_json(chunks, CHUNKS_PATH)

    print(f"当前检索模式：{RETRIEVAL_MODE}")
    print(f"知识库切分完成，共生成 {len(chunks)} 个 chunks。")
    print(f"结果已保存到 {CHUNKS_PATH}")

    question = input("\n请输入你的问题：").strip()
    search_query = rewrite_query(question)
    print(f"\n改写后的检索问题：{search_query}")

    top_chunks = retrieve_chunks(search_query, chunks, top_k=TOP_K)

    print("\n检索结果如下：")
    for chunk in top_chunks:
        print(f"\n来源文件: {chunk['source_file']}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"内容: {chunk['chunk_text']}")

    prompt = build_qa_prompt(
        question,
        json.dumps(top_chunks, ensure_ascii=False, indent=2),
    )
    answer_result = call_llm(prompt)
    save_json(answer_result, ANSWER_PATH)

    run_log = build_run_log(question, search_query, top_chunks, answer_result)
    save_json(run_log, RUN_LOG_PATH)

    print("\n最终回答如下：")
    print(answer_result["answer"])
    print(f"\n结果已保存到 {ANSWER_PATH}")
    print(f"本次调试记录已保存到 {RUN_LOG_PATH}")


if __name__ == "__main__":
    main()

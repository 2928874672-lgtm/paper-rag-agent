# paper-rag-agent

这是一个面向初学者的本地论文知识库问答项目。

当前版本已经完成一个最小 RAG 闭环：

1. 读取 `data/docs/` 中的文档
2. 按固定长度切分文本
3. 保存切分结果到 `data/chunks.json`
4. 根据用户问题检索最相关 chunks
5. 基于检索结果调用模型生成答案
6. 保存最终结果到 `data/last_answer.json`
7. 保存本次运行记录到 `data/last_run.json`

## 当前文件结构

- `main.py`：主流程入口
- `knowledge_base.py`：文档切分与知识库构建
- `retriever.py`：最小检索器
- `prompts.py`：问答 prompt
- `embeddings.py`：embedding 获取与相似度计算
- `utils.py`：读文件、保存 JSON、列出文档
- `config.py`：配置项
- `data/docs/`：原始文档
- `data/chunks.json`：切分结果
- `data/last_answer.json`：问答结果

## 运行方式

在项目目录执行：

```bash
python3 main.py
```

## 检索模式

当前项目支持两种检索模式：

- `keyword`：默认模式，按关键词重合检索
- `embedding`：语义检索模式，会为 chunk 生成 embedding，再按向量相似度检索

如果你要切换到 embedding 模式，需要先设置环境变量。

### 本地 BGE-M3 模式

当前默认的 embedding 提供方是本地模型，默认模型名为 `BAAI/bge-m3`。

```bash
export RETRIEVAL_MODE=embedding
export EMBEDDING_PROVIDER=local
./.venv/bin/python main.py
```

第一次运行会自动下载 `BAAI/bge-m3` 模型文件，因此会比平时更慢。

### OpenAI 兼容 embedding 模式

如果你后面想接其他兼容 `embeddings` 接口的服务，再设置这些环境变量，例如：

```bash
export RETRIEVAL_MODE=embedding
export EMBEDDING_PROVIDER=openai
export EMBEDDING_MODEL=你的_embedding_模型名
```

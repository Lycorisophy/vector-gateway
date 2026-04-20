# Vector Gateway

面向企业 RAG、智能客服、推荐等场景的**向量中间服务**：对上层业务暴露统一的索引与语义检索 API，屏蔽 **Milvus** 与 **Elasticsearch** 的差异；嵌入模型建议**独立部署**（如 Ollama、TEI），Gateway 通过 HTTP 调用，便于 GPU 隔离与版本管理。

详细架构、选型依据与路线图见仓库内 [企业级向量检索平台技术方案v1.0.md](企业级向量检索平台技术方案v1.0.md)。

## 架构概览

```text
业务服务 → API 网关 → Vector Gateway (FastAPI)
                           ├── 文本切分 (RecursiveCharacterTextSplitter)
                           ├── 嵌入 HTTP 客户端 → Ollama / OpenAI 兼容服务
                           ├── Milvus 适配器 → 海量向量 ANN
                           └── Elasticsearch 适配器 → 全文 + 向量 + 过滤
```

## 技术栈

- Python 3.11+
- FastAPI、Uvicorn
- Pydantic Settings
- 内置文本切分（滑动窗口 + 重叠，优先在换行处断开；可按需替换为 LangChain `RecursiveCharacterTextSplitter`）
- `pymilvus`、`elasticsearch[async]`（异步 ES 客户端）
- HTTP 嵌入：`httpx` + `tenacity`（重试）

本地可选：使用 `sentence-transformers` 在进程内编码（开发调试）；生产环境推荐仅使用外置嵌入服务。

## 仓库结构（目标）

```text
vector-gateway/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── api/
│   ├── core/          # chunker、embedder、models
│   ├── db/            # VectorDBClient、Milvus、ES
│   └── utils/
├── requirements.txt
├── Dockerfile
├── docker-compose.yml # 本地 Milvus / ES / Ollama（可选）
├── .env.example
└── 企业级向量检索平台技术方案v1.0.md
```

## 环境要求

- Python 3.11+
- 运行依赖服务（本地联调）：Docker（推荐），用于启动 `docker-compose.yml` 中的 Milvus、Elasticsearch、Ollama

## 配置

复制环境变量模板并按需修改：

```bash
copy .env.example .env
```

主要变量：`MILVUS_HOST`、`ELASTICSEARCH_URL`、`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL`、`EMBEDDING_DIM`、`EMBEDDING_API_STYLE`（`openai` 或 `ollama`）等。

## 本地运行

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

先启动依赖（例如 `docker compose up -d`），再启动 Gateway。

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| POST | `/v1/index` | 文档写入（切分、向量化、写入 Milvus/ES）；可带 `title`、`doc_id`、`category`、`created_at` 便于过滤与 ES BM25（`title`/`text` 为 text 字段） |
| POST | `/v1/search` | 语义检索；`milvus_expr` 传 Milvus 标量过滤表达式；`filters` 为 ES `knn` 的 `filter` DSL |

交互式文档：`http://127.0.0.1:8000/docs`（Swagger UI）。

## Docker 构建与运行

```bash
docker build -t vector-gateway .
docker run --env-file .env -p 8000:8000 vector-gateway
```

## 相关文档

- [企业级向量检索平台技术方案v1.0.md](企业级向量检索平台技术方案v1.0.md)

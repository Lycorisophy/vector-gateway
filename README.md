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

- Python 3.12+（与 `pyproject.toml` 一致）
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
├── deploy/kubernetes/   # K8s 示例（Deployment / Service / HPA / ServiceMonitor）
├── .env.example
└── 企业级向量检索平台技术方案v1.0.md
```

## 环境要求

- Python 3.12+（与 `pyproject.toml` 一致）
- 运行依赖服务（本地联调）：Docker（推荐），用于启动 `docker-compose.yml` 中的 Milvus、Elasticsearch、Ollama

## 配置

复制环境变量模板并按需修改：

```bash
copy .env.example .env
```

主要变量：`MILVUS_HOST`、`ELASTICSEARCH_URL`、`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL`、`EMBEDDING_DIM`、`EMBEDDING_API_STYLE`（`openai` 或 `ollama`）等。可选 **`API_KEYS`**（逗号分隔，非空则 `/v1/*` 需 `X-API-Key` 或 `Authorization: Bearer`）、**`ELASTICSEARCH_INDEX_TEMPLATE`** / **`MILVUS_COLLECTION_TEMPLATE`**（含 `{tenant}` 时配合请求头 **`TENANT_ID_HEADER`** 解析多租户索引与集合；租户侧索引/集合须已存在）。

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
| GET | `/health` | 进程存活检查；**`?details=1`** 时附带与 `/health/ready` 相同的依赖检查结果摘要（仍返回 200，便于统一探针脚本） |
| GET | `/health/ready` | 依赖就绪：Milvus、Elasticsearch、嵌入服务；任一项失败返回 **503**（适合 K8s readiness） |
| GET | `/metrics` | Prometheus 指标（HTTP 延迟/计数、**`vg_backend_errors_total`** 按 `milvus`/`elasticsearch`/`embedding`） |
| POST | `/v1/index` | 文档写入（切分、向量化、写入 Milvus/ES）；可带 `title`、`doc_id`、`category`、`created_at` |
| POST | `/v1/index/batch` | 批量文档索引（一次嵌入批处理 + Milvus 批量插入 + ES bulk） |
| POST | `/v1/index/async` | 异步索引，返回 `job_id` |
| GET | `/v1/jobs/{job_id}` | 查询异步任务状态 |
| POST | `/v1/delete` | 按 `doc_id` 或 `chunk_ids` 删除 Milvus/ES（`target`：`milvus` / `es` / `both`） |
| POST | `/v1/search` | 语义检索；可选 `category_exact`、`category_in`、`created_at_gte`/`lte` 与 `milvus_expr` 组合；`filters` 为 ES `knn` 的 `filter` DSL |
| POST | `/v1/search/hybrid` | ES 侧检索：`mode` 为 **`vector`**（仅 knn）、**`bm25`**（仅全文）、**`rrf`**（双路 + 客户端 RRF）、**`combined`**（单次请求 `knn`+`query`，依赖 ES 8.x；语义与版本相关，生产请压测）；未传 `mode` 时沿用 **`use_rrf`**（`true`→rrf，`false`→vector） |
| POST | `/v1/query` | RAG：返回 **`context`**、完整 **`hits`**、截断 **`snippets`**；**`rerank`** 为预留开关（当前恒为未应用并带说明） |

请求可携带 **`X-Request-ID`**；未携带时网关生成并在响应头 `X-Request-ID` 回传，访问日志中会打印 `rid=`。

交互式文档：`http://127.0.0.1:8000/docs`（Swagger UI）。

## 检索与索引调参

### Milvus（IVF_FLAT + COSINE）

- **`MILVUS_NLIST`（`nlist`）**：建索引时 IVF 的聚类中心数，一般随数据量增大而增大（常见 1024～4096）。过大增加建索引成本，过小则桶内向量多、召回变差。
- **`MILVUS_NPROBE`（`nprobe`）**：查询时探测的聚类数，**必须 ≤ `nlist`**。增大通常提升召回与延迟；生产上常用 `nlist` 的约 1%～10% 做起点再压测。
- 二者通过环境变量 **`MILVUS_NLIST`**、**`MILVUS_NPROBE`** 配置（见 `app/config.py`）。

### Elasticsearch（knn）

- **`num_candidates`**：`min(ELASTICSEARCH_KNN_NUM_CANDIDATES_MAX, max(top_k * ELASTICSEARCH_KNN_NUM_CANDIDATES_MULTIPLIER, top_k))`，默认上限 **400**、倍数 **20**（见 `app/config.py` 与 `.env.example`）。调大倍数通常提高召回与延迟。
- **`dense_vector` 磁盘索引**：当前 mapping 中 `embedding.index: true` 使用 ES 默认索引策略；超大规模时可查阅 Elasticsearch 文档启用 **磁盘向量索引**（`index_options` 等）以降低内存占用，变更 mapping 通常需**新建索引并重灌数据**。

### 联调建议

- 数据量上来后：先调 **`nprobe`**，再考虑重建 **`nlist`**；ES 侧同步观察 **`num_candidates`** 与 `top_k` 的权衡；混合检索 **`combined`** 与 **`rrf`** 请在目标 ES 版本上对比效果。

## Kubernetes 示例

目录 [deploy/kubernetes](deploy/kubernetes) 提供最小可改的 **`Deployment`**、**`Service`**、**`HorizontalPodAutoscaler`**（CPU）及 **Prometheus Operator `ServiceMonitor`** 示例：readiness 使用 **`/health/ready`**，liveness 使用 **`/health`**。部署前请将镜像名、Secret 中的环境变量与集群内 Prometheus 安装方式对齐。

## Docker 构建与运行

```bash
docker build -t vector-gateway .
docker run --env-file .env -p 8000:8000 vector-gateway
```

## 相关文档

- [企业级向量检索平台技术方案v1.0.md](企业级向量检索平台技术方案v1.0.md)

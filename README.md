# RAG 问答系统

基于 LangGraph 的高级 RAG（检索增强生成）问答系统，提供完整的文档处理、混合检索、智能问答和会话管理功能。

## 项目简介

本项目是一个企业级的 RAG 问答系统，采用先进的三层分块策略、混合检索（Dense + Sparse）、Auto-merging 文档合并、多策略查询重写等技术，实现高质量的文档问答服务。系统基于 FastAPI 构建 RESTful API，支持流式和非流式输出。

## 核心特性

### 文档处理

- **三层分块策略**：L1（大块）→ L2（中块）→ L3（小块），维护完整的父子层级关系
- **多格式支持**：支持 TXT、PDF、DOCX、Markdown 等文档格式
- **智能分块**：使用不同的分隔符优先级，在语义完整处切分

### 检索系统

- **混合检索**：Dense 向量（语义相似度）+ Sparse 向量（BM25 关键词匹配）
- **RRF 融合**：Reciprocal Rank Fusion 算法融合多路检索结果
- **DashScope Rerank**：使用 qwen3-rerank 模型进行精排
- **Auto-merging**：智能合并相关子块，提供更完整的上下文

### 查询优化

- **意图分类**：自动区分闲聊和专业问题
- **多策略查询重写**：
  - Step-back：生成更抽象的上位问题
  - HyDE：生成假设文档增强检索
  - Complex：复杂问题分解重写
- **文档相关性打分**：LLM 判断检索文档与问题的相关性

### 对话管理

- **会话管理**：支持多会话、会话历史查询和删除
- **对话记忆**：混合记忆策略（最近消息完整保留 + 早期消息摘要）
- **流式输出**：支持 SSE 流式响应

### 技术架构

- **LangGraph 工作流**：基于状态机的可视化工作流编排
- **Milvus 向量数据库**：高性能向量检索
- **PostgreSQL 关系型数据库**：存储文档层次结构和聊天历史
- **FastAPI 服务**：异步高性能 API 服务

### 可观测性

- **请求级追踪**：每个 HTTP 请求自动生成或继承 `X-Request-ID`，响应头和日志中保持一致
- **节点耗时统计**：自动记录 LangGraph 各节点耗时，包括意图分类、初次检索、文档打分、查询重写、二次检索和答案生成
- **检索链路拆分**：分别记录 Embedding、Milvus Hybrid Search、DashScope Rerank 的耗时、输入规模和返回结果数
- **Trace 回传与落库**：`/api/chat` 和 `/api/chat/stream` 返回 trace 摘要，并写入助手消息 metadata，便于复盘慢请求和异常请求

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                        FastAPI 服务层                        │
│  /api/chat  /api/chat/stream  /api/sessions  /api/ingest    │
└──────────────────────────────┬──────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────┐
│                    LangGraph 工作流层                        │
│  classify_intent → retrieve_initial → grade_documents       │
│       → rewrite_question → retrieve_expanded → generate      │
└──────────────────────────────┬──────────────────────────────┘
                               │
┌──────────────┬───────────────┼───────────────┬──────────────┐
│  文档处理层   │   检索层      │   嵌入服务层   │  存储层      │
│ DocumentProc │  Retriever    │ EmbeddingSvc  │ Milvus      │
│ AutoMerger   │  (Hybrid+RRF) │ VocabManager  │ PostgreSQL  │
└──────────────┴───────────────┴───────────────┴──────────────┘
```

## 工作流图

```
classify_intent
    ├── chitchat → END
    └── retrieve_initial → grade_documents
                              ├── generate_answer → END
                              └── rewrite_question → retrieve_expanded → generate_answer → END
```

## 技术栈

| 类别               | 技术                                     |
| ---------------- | -------------------------------------- |
| **Web 框架**       | FastAPI, Uvicorn                       |
| **工作流编排**        | LangGraph, LangChain                   |
| **向量数据库**        | Milvus                                 |
| **关系型数据库**       | PostgreSQL, SQLAlchemy                 |
| **Embedding 服务** | DashScope (text-embedding-v2)          |
| **Rerank 服务**    | DashScope (qwen3-rerank)               |
| **LLM**          | OpenAI                                 |
| **文档处理**         | LangChain Text Splitters, Unstructured |

## 项目结构

```
rag/
├── src/
│   ├── api.py              # FastAPI 服务入口，提供 RESTful API
│   ├── run.py              # 服务启动脚本
│   ├── config.py           # 全局配置管理
│   ├── models.py           # Pydantic 数据模型
│   ├── workflow.py         # LangGraph RAG 工作流
│   ├── document_processor.py  # 文档加载和三层分块
│   ├── ingest.py           # 文档入库（Milvus + PostgreSQL）
│   ├── retriever.py        # 混合检索器（Dense + Sparse + RRF + Rerank）
│   ├── auto_merge.py       # Auto-merging 文档合并
│   ├── embedding_service.py   # Embedding 向量和 BM25 稀疏向量
│   ├── vocab.py            # BM25 词表管理
│   ├── chat_store.py       # 聊天会话存储和管理
│   ├── prompts.py          # LLM Prompt 模板
│   ├── logger.py           # 日志配置
│   └── test_workflow.py    # 工作流测试
├── .env.example            # 环境变量配置示例
├── .gitignore
├── requirements.txt        # Python 依赖
└── LICENSE
```

## 快速开始

### 环境要求

- Python 3.10+（本地开发）
- Docker & Docker Compose（推荐，一键部署）
- OpenAI API Key
- DashScope API Key

### 方式一：Docker 部署（推荐）

1. **克隆项目**

```bash
git clone https://github.com/xzOOOOO/rag.git
cd rag
```

2. **配置环境变量**

```bash
cp .env.example .env
```

编辑 `.env` 文件，至少填入以下必需配置：

```env
# OpenAI LLM 配置
OPENAI_API_KEY=your_openai_api_key

# DashScope Rerank 重排序配置
DASHSCOPE_API_KEY=your_dashscope_api_key
```

3. **启动服务**

```bash
docker-compose up -d
```

该命令会自动启动以下服务：
- **ragflow**：RAG 应用服务（端口 8000）
- **postgres**：PostgreSQL 数据库（端口 5432）
- **milvus**：Milvus 向量数据库（端口 19530）

4. **查看日志**

```bash
docker-compose logs -f app
```

5. **停止服务**

```bash
docker-compose down
```

如需同时删除数据卷：

```bash
docker-compose down -v
```

### 方式二：本地开发

1. **克隆项目**

```bash
git clone https://github.com/xzOOOOO/rag.git
cd rag
```

2. **安装依赖**

```bash
pip install -r requirements.txt
```

3. **配置环境变量**

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入你的 API Key 和数据库配置：

```env
# OpenAI LLM 配置
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o
OPENAI_BASE_URL=https://api.openai.com/v1

# Embedding 向量服务配置
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v2
EMBEDDING_DIMENSION=1536

# DashScope Rerank 重排序配置
DASHSCOPE_API_KEY=your_dashscope_api_key
DASHSCOPE_RERANK_MODEL=qwen3-rerank

# Milvus 向量数据库配置
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION=rag_documents

# 用户隔离配置
DEFAULT_USER_ID=default

# PostgreSQL 关系型数据库配置
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_DB=rag_db
```

4. **启动依赖服务**

确保 Milvus 和 PostgreSQL 已启动。

5. **启动服务**

```bash
python src/run.py
```

服务将在 `http://localhost:8000` 启动。

## API 文档

启动服务后，访问以下地址查看交互式 API 文档：

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### API 接口

除 `/health` 外，业务接口都需要请求头 `X-User-ID`。该值用于隔离会话、上传文档、Milvus 检索、BM25 词表和结构化记忆；生产环境应由可信网关或认证系统写入。

#### 1. 健康检查

```http
GET /health
```

**响应示例：**

```json
{
  "status": "ok",
  "version": "1.0.0"
}
```

#### 2. 文档入库（单文件）

```http
POST /api/ingest/file
X-User-ID: alice
Content-Type: multipart/form-data

file: <your-document.pdf>
```

**响应示例：**

```json
{
  "status": "success",
  "message": "文档 your-document.pdf 入库成功",
  "stats": {
    "l1_count": 5,
    "l2_count": 10,
    "l3_count": 20
  }
}
```

#### 3. 文档入库（批量）

```http
POST /api/ingest/files
X-User-ID: alice
Content-Type: multipart/form-data

files: <file1.pdf>, <file2.docx>, ...
```

#### 4. 问答接口（非流式）

```http
POST /api/chat
X-User-ID: alice
Content-Type: application/json

{
  "question": "什么是 RAG？",
  "session_id": "optional-session-id",
  "stream": false
}
```

**响应示例：**

```json
{
  "answer": "RAG（检索增强生成）是一种结合信息检索和文本生成的技术...",
  "session_id": "session-uuid",
  "is_chitchat": false,
  "request_id": "f5a1b6c9e2d44b4fa1f5b2b5c4f1e3a7",
  "trace": {
    "request_id": "f5a1b6c9e2d44b4fa1f5b2b5c4f1e3a7",
    "operation": "POST /api/chat",
    "total_duration_ms": 1832.4,
    "spans": [
      {"name": "workflow.classify_intent", "duration_ms": 210.7, "node": "classify_intent"},
      {"name": "embedding.query", "duration_ms": 126.5},
      {"name": "retriever.hybrid_search", "duration_ms": 48.3, "results_count": 50},
      {"name": "retriever.rerank", "duration_ms": 421.9, "results_count": 10},
      {"name": "workflow.generate_answer", "duration_ms": 780.2, "node": "generate_answer"}
    ],
    "metadata": {
      "http_method": "POST",
      "path": "/api/chat",
      "status_code": 200
    }
  }
}
```

#### 5. 问答接口（流式）

```http
POST /api/chat/stream
X-User-ID: alice
Content-Type: application/json

{
  "question": "什么是 RAG？",
  "session_id": "optional-session-id"
}
```

**响应格式：** Server-Sent Events (SSE)

```text
data: {"answer": "RAG（检索增强生成）是...", "session_id": "uuid", "is_chitchat": false, "request_id": "f5a1...", "trace": {"spans": [...]}, "done": true}

data: [DONE]
```

#### 6. 会话管理

```http
# 获取会话列表
GET /api/sessions?limit=20
X-User-ID: alice

# 获取单个会话
GET /api/sessions/{session_id}
X-User-ID: alice

# 删除会话
DELETE /api/sessions/{session_id}
X-User-ID: alice
```

> 旧 Milvus 集合如果缺少 `user_id` 字段，无法安全过滤用户数据。开发环境可运行 `python scripts/reset_storage.py --yes` 删除 PostgreSQL 业务表、Milvus 集合和 BM25 词表；如果希望删完立刻重建 PostgreSQL 表，加 `--recreate`。

## 配置说明

### 文档分块配置

| 参数                 | 说明          | 默认值  |
| ------------------ | ----------- | ---- |
| `L1_CHUNK_SIZE`    | L1 块大小（字符数） | 2000 |
| `L1_CHUNK_OVERLAP` | L1 块重叠大小    | 200  |
| `L2_CHUNK_SIZE`    | L2 块大小（字符数） | 1000 |
| `L2_CHUNK_OVERLAP` | L2 块重叠大小    | 100  |
| `L3_CHUNK_SIZE`    | L3 块大小（字符数） | 500  |
| `L3_CHUNK_OVERLAP` | L3 块重叠大小    | 50   |

### 检索配置

| 参数                   | 说明           | 默认值 |
| -------------------- | ------------ | --- |
| `INITIAL_TOP_K`      | 初次检索返回数量     | 50  |
| `RRF_TOP_K`          | RRF 融合后保留数量  | 30  |
| `RERANK_TOP_N`       | Rerank 后保留数量 | 10  |
| `EXPANDED_TOP_K`     | 二次检索返回数量     | 30  |
| `FINAL_CONTEXT_DOCS` | 最终上下文文档数量    | 5   |

### Auto-merging 配置

| 参数                   | 说明     | 默认值 |
| -------------------- | ------ | --- |
| `MERGE_THRESHOLD`    | 合并触发阈值 | 3   |
| `MERGE_TARGET_LEVEL` | 合并目标层级 | l1  |

### 查询重写配置

| 参数                         | 说明     | 默认值  |
| -------------------------- | ------ | ---- |
| `DEFAULT_REWRITE_STRATEGY` | 默认重写策略 | hyde |

可选策略：`step_back`、`hyde`、`complex`

### 对话记忆配置

| 参数                         | 说明       | 默认值  |
| -------------------------- | -------- | ---- |
| `MEMORY_ENABLED`           | 是否启用对话记忆 | true |
| `MEMORY_RECENT_MESSAGES`   | 保留最近消息数量 | 6    |
| `MEMORY_USE_SUMMARY`       | 是否使用摘要   | true |
| `MEMORY_SUMMARY_THRESHOLD` | 摘要生成阈值   | 10   |
| `MEMORY_MAX_HISTORY`       | 最大历史消息数  | 20   |

## 使用示例

### Python 客户端示例

```python
import requests

# 1. 文档入库
with open("document.pdf", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/ingest/file",
        files={"file": f}
    )
print(response.json())

# 2. 提问（非流式）
response = requests.post(
    "http://localhost:8000/api/chat",
    json={"question": "文档中提到了什么？"}
)
print(response.json()["answer"])

# 3. 提问（流式）
import httpx

async def stream_chat():
    async with httpx.AsyncClient() as client:
        async with client.stream(
            "POST",
            "http://localhost:8000/api/chat/stream",
            json={"question": "文档中提到了什么？"}
        ) as response:
            async for line in response.aiter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    import json
                    data = json.loads(line[6:])
                    print(data["answer"], end="", flush=True)
```

### cURL 示例

```bash
# 健康检查
curl http://localhost:8000/health

# 文档入库
curl -X POST http://localhost:8000/api/ingest/file \
  -H "X-User-ID: alice" \
  -F "file=@document.pdf"

# 提问
curl -X POST http://localhost:8000/api/chat \
  -H "X-User-ID: alice" \
  -H "Content-Type: application/json" \
  -d '{"question": "什么是 RAG？"}'

# 获取会话列表
curl -H "X-User-ID: alice" http://localhost:8000/api/sessions
```

## 核心模块说明

### DocumentProcessor - 文档处理器

负责文档加载和三层分块处理：

- 支持 TXT、PDF、DOCX、Markdown 格式
- L1 → L2 → L3 递归分块
- 维护完整的父子层级关系

### Retriever - 检索器

实现完整的检索流程：

1. Milvus 混合检索（Dense + Sparse）
2. RRF 结果融合
3. DashScope Rerank 精排

### RAGWorkflow - 工作流

基于 LangGraph 的状态机工作流：

- 意图分类（闲聊 vs 专业问题）
- 初次检索 + Auto-merging
- 文档相关性打分
- 查询重写（可选）
- 二次检索
- 答案生成

### DocumentIngestor - 文档入库器

负责将分块数据存储到多个数据库：

- L1/L2 父块 → PostgreSQL
- L3 叶子块 → Milvus（含向量）
- 更新 BM25 词表

## 开发指南

### 添加新的 Prompt 模板

在 `src/prompts.py` 中添加新的 Prompt 模板类：

```python
from langchain_core.prompts import ChatPromptTemplate

NEW_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是一个..."),
    ("human", "{question}"),
])
```

### 添加新的查询重写策略

1. 在 `src/prompts.py` 中定义 Prompt
2. 在 `src/workflow.py` 的 `rewrite_question` 方法中添加策略逻辑

### 自定义分块策略

在 `.env` 文件中调整分块参数：

```env
L1_CHUNK_SIZE=3000
L1_CHUNK_OVERLAP=300
L2_CHUNK_SIZE=1500
L2_CHUNK_OVERLAP=150
L3_CHUNK_SIZE=800
L3_CHUNK_OVERLAP=80
```

## 常见问题

### Q: 如何使用 Docker 部署？

确保已安装 Docker 和 Docker Compose，然后：

```bash
# 配置环境变量
cp .env.example .env
# 编辑 .env 填入 API Key

# 启动所有服务
docker-compose up -d

# 查看日志
docker-compose logs -f app
```

### Q: Milvus 连接失败？

**Docker 部署**：Milvus 会自动启动，等待健康检查通过即可。

**本地开发**：确保 Milvus 服务已启动：

```bash
docker run -d --name milvus-standalone \
  -p 19530:19530 \
  milvusdb/milvus:v2.3.0 \
  milvus run standalone
```

### Q: PostgreSQL 连接失败？

**Docker 部署**：PostgreSQL 会自动启动，等待健康检查通过即可。

**本地开发**：确保 PostgreSQL 服务已启动，并检查 `.env` 中的连接配置。

### Q: 如何重置所有数据？

**Docker 部署**：

```bash
docker-compose down -v
docker-compose up -d
```

**本地开发**：

```python
ingestor = DocumentIngestor()
await ingestor.clear_collection()
```

### Q: 如何切换 Embedding 模型？

修改 `.env` 文件：

```env
EMBEDDING_MODEL=your-new-model
EMBEDDING_DIMENSION=new-dimension
```

注意：切换模型后需要重新入库所有文档。

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题或建议，请提交 Issue&#x20;

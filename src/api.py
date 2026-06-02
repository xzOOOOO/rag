"""
RAG 系统 FastAPI 服务

提供完整的 RAG 问答 API 服务，包括：
- 问答接口（流式和非流式）
- 会话管理
- 文档入库
- 健康检查
"""
import os
import asyncio
import json
import re
import uuid
from pathlib import Path
from typing import Optional, List, AsyncGenerator, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request, Depends, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.config import settings
from src.workflow import RAGWorkflow
from src.document_processor import DocumentProcessor
from src.ingest import DocumentIngestor
from src.chat_store import ChatStore
from src.history_manager import build_structured_memory_context, process_conversation_to_memory
from src.logger import setup_logger
from src.observability import (
    add_trace_metadata,
    create_trace,
    elapsed_ms,
    get_request_id,
    get_trace,
    new_request_id,
    record_span,
    reset_request_id,
    reset_trace,
    set_request_id,
    set_trace,
    start_timer,
    summarize_trace,
)

logger = setup_logger("rag.api")
USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


async def get_current_user_id(x_user_id: Optional[str] = Header(None, alias="X-User-ID")) -> str:
    """
    用户隔离：从请求头提取并校验 X-User-ID

    所有业务接口都依赖此函数获取当前操作用户，实现用户级数据隔离：
    - 缺失 X-User-ID 返回 401（未认证）
    - 格式非法返回 400（只能包含字母、数字、下划线、点和横线，长度 1-128）
    """
    if not x_user_id:
        raise HTTPException(status_code=401, detail="缺少 X-User-ID 请求头")

    user_id = x_user_id.strip()
    if not USER_ID_PATTERN.fullmatch(user_id):
        raise HTTPException(status_code=400, detail="X-User-ID 只能包含字母、数字、下划线、点和横线，长度 1-128")

    return user_id


class ChatRequest(BaseModel):
    question: str = Field(..., description="用户问题")
    session_id: Optional[str] = Field(None, description="会话 ID（可选，不传则创建新会话）")
    stream: bool = Field(False, description="是否使用流式输出")


class ChatResponse(BaseModel):
    answer: str = Field(..., description="回答内容")
    session_id: str = Field(..., description="会话 ID")
    is_chitchat: bool = Field(False, description="是否为闲聊")
    request_id: Optional[str] = Field(None, description="请求追踪 ID")
    trace: Optional[Dict[str, Any]] = Field(None, description="本次 RAG 调用的链路追踪摘要")


class SessionCreateRequest(BaseModel):
    title: str = Field("新对话", description="会话标题")


class SessionResponse(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str


class MessageResponse(BaseModel):
    message_id: str
    session_id: str
    role: str
    content: str
    timestamp: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    l1_count: int
    l2_count: int
    created_at: str
    updated_at: str


class IngestResponse(BaseModel):
    status: str = Field(..., description="状态：success/error")
    message: str = Field(..., description="消息")
    stats: Optional[dict] = Field(None, description="入库统计")


class HealthResponse(BaseModel):
    status: str = Field(..., description="服务状态")
    version: str = Field(..., description="服务版本")


workflow: Optional[RAGWorkflow] = None
document_processor: Optional[DocumentProcessor] = None
document_ingestor: Optional[DocumentIngestor] = None
chat_store: Optional[ChatStore] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global workflow, document_processor, document_ingestor, chat_store
    
    logger.info("正在初始化 RAG 系统...")
    
    workflow = RAGWorkflow()
    document_processor = DocumentProcessor()
    document_ingestor = DocumentIngestor()
    chat_store = ChatStore()
    chat_store.init_engine()
    await chat_store.create_tables()
    
    logger.info("RAG 系统初始化完成")
    
    yield
    
    logger.info("正在关闭 RAG 系统...")
    if chat_store:
        await chat_store.close()
    logger.info("RAG 系统已关闭")


app = FastAPI(
    title="RAG 问答系统",
    description="基于 LangGraph 的 RAG（检索增强生成）问答系统 API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    """
    可观测性中间件：为每个 HTTP 请求创建追踪上下文

    流程：
    1. 从请求头获取或生成 request_id
    2. 创建 trace 档案并绑定到当前上下文
    3. 记录请求处理耗时
    4. 请求结束后自动清理上下文

    注意：
    - 该中间件会拦截所有请求
    - 无论成功还是异常，都会记录 span
    - 最后必须用 finally 清理上下文，避免内存泄漏
    """
    # 优先从请求头获取 request_id（方便客户端追踪），没有则生成新的
    request_id = request.headers.get("X-Request-ID") or new_request_id()
    # 设置 request_id 到上下文，保存 token 用于后续恢复
    request_token = set_request_id(request_id)
    # 创建 trace 档案，记录操作类型为 "METHOD /path"
    trace_token = set_trace(create_trace(request_id, operation=f"{request.method} {request.url.path}"))
    # 启动计时器
    started_at = start_timer()

    try:
        # 执行后续的请求处理
        response = await call_next(request)
        # 把 request_id 写入响应头，方便客户端关联
        response.headers["X-Request-ID"] = request_id
        # 计算耗时
        duration_ms = elapsed_ms(started_at)
        # 记录 HTTP 相关的元数据
        add_trace_metadata(
            http_method=request.method,
            path=request.url.path,
            status_code=response.status_code,
        )
        # 记录一个 span，标记 HTTP 请求处理完成
        record_span(
            "http_request",
            duration_ms,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
        )
        # 输出结构化日志，包含完整的 trace 摘要
        logger.info("request_trace=%s", json.dumps(summarize_trace(get_trace()), ensure_ascii=False))
        return response
    except Exception as e:
        # 异常时也要记录耗时和错误信息
        duration_ms = elapsed_ms(started_at)
        add_trace_metadata(http_method=request.method, path=request.url.path, status_code=500)
        record_span(
            "http_request",
            duration_ms,
            status="error",  # 标记为错误状态
            method=request.method,
            path=request.url.path,
            error=str(e),
        )
        # 异常日志带上 trace，方便排查问题
        logger.exception("request_failed trace=%s", json.dumps(summarize_trace(get_trace()), ensure_ascii=False))
        raise
    finally:
        # 无论成功失败，都要清理上下文！
        # 否则 request_id 和 trace 会泄漏到下一个请求
        reset_trace(trace_token)
        reset_request_id(request_token)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="ok", version="1.0.0")


async def _build_memory_context(user_id: str, session_id: str, question: str) -> Optional[Dict[str, str]]:
    """用户隔离：构建记忆上下文时传入 user_id，确保只检索当前用户的记忆。"""
    if not settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
        return None
    return await build_structured_memory_context(workflow.memory_manager, user_id, session_id, question)


async def _process_memory_after_response(user_id: str, session_id: str):
    """用户隔离：对话结束后处理记忆时传入 user_id，确保记忆写入当前用户。"""
    if not settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
        return
    messages = await chat_store.get_session_messages(user_id, session_id, limit=4)
    msg_ids = [m.message_id for m in messages]
    await process_conversation_to_memory(workflow.memory_manager, user_id, session_id, messages, msg_ids)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, user_id: str = Depends(get_current_user_id)):
    """
    用户隔离：问答接口强制要求 X-User-ID，所有数据操作按 user_id 过滤。

    流程：
    1. 校验 user_id（由 get_current_user_id 完成）
    2. 校验/创建会话时传入 user_id，确保会话归属当前用户
    3. 添加消息、调用工作流、保存记忆均传入 user_id
    """
    session_id = request.session_id

    if session_id:
        # 用户隔离：查询会话时传入 user_id，防止访问其他用户的会话
        session = await chat_store.get_session(user_id, session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
    else:
        # 用户隔离：创建会话时绑定 user_id
        session_id = await chat_store.create_session(user_id, title=request.question[:50])

    # 用户隔离：添加消息时传入 user_id，确保消息归属当前用户
    await chat_store.add_message(user_id, session_id, "user", request.question)
    # 把会话 ID 和问题预览写入 trace 元数据，方便后续排查时关联
    add_trace_metadata(user_id=user_id, session_id=session_id, question_preview=request.question[:80])
    
    try:
        structured_memories = await _build_memory_context(user_id, session_id, request.question)
        # 调用工作流，传入 request_id 保持追踪链路上下文
        result = await workflow.app.ainvoke({
            "question": request.question,
            "user_id": user_id,
            "session_id": session_id,
            "structured_memories": structured_memories,
            "request_id": get_request_id(),  # 从上下文中获取当前请求的 ID
        })
        
        if result.get("is_chitchat"):
            answer = result.get("chitchat_answer", "")
        else:
            answer = result.get("answer", "")
        
        # 汇总当前 trace，包含所有工作流节点的耗时信息
        trace_summary = summarize_trace(get_trace())

        # 把 trace 摘要存入聊天记录的元数据中，方便后续查看历史时了解处理详情
        await chat_store.add_message(
            user_id,
            session_id,
            "assistant",
            answer,
            metadata={
                "request_id": get_request_id(),
                "trace": trace_summary,
                "initial_results": len(result.get("initial_results", []) or []),
                "expanded_results": len(result.get("expanded_results", []) or []),
                "rewrite_strategy": result.get("rewrite_strategy"),
                "is_chitchat": result.get("is_chitchat", False),
                "has_structured_memories": structured_memories is not None,
            },
        )
        asyncio.create_task(_process_memory_after_response(user_id, session_id))
        
        # 在响应中返回 request_id 和 trace，方便前端展示或排查问题
        return ChatResponse(
            answer=answer,
            session_id=session_id,
            is_chitchat=result.get("is_chitchat", False),
            request_id=get_request_id(),
            trace=trace_summary,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("问答处理异常: %s", str(e))
        raise HTTPException(status_code=500, detail=f"处理请求失败: {str(e)}")


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest, user_id: str = Depends(get_current_user_id)):
    """
    用户隔离：流式问答接口强制要求 X-User-ID，所有数据操作按 user_id 过滤。

    与非流式接口一致，会话校验/创建、消息读写、记忆处理均传入 user_id。
    """
    session_id = request.session_id
    request_id = get_request_id()
    trace = get_trace()

    if session_id:
        # 用户隔离：查询会话时传入 user_id，防止访问其他用户的会话
        session = await chat_store.get_session(user_id, session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
    else:
        # 用户隔离：创建会话时绑定 user_id
        session_id = await chat_store.create_session(user_id, title=request.question[:50])

    # 用户隔离：添加消息时传入 user_id，确保消息归属当前用户
    await chat_store.add_message(user_id, session_id, "user", request.question)
    add_trace_metadata(user_id=user_id, session_id=session_id, question_preview=request.question[:80])
    
    async def generate_stream() -> AsyncGenerator[str, None]:
        """
        流式生成内部函数

        注意：
        - 内部函数需要重新设置 request_id 和 trace
        - 因为 FastAPI 的 StreamingResponse 会在新协程中执行
        - 如果不重新设置，上下文会丢失
        """
        # 重新设置 request_id 和 trace 到当前协程的上下文
        request_token = set_request_id(request_id)
        trace_token = set_trace(trace or create_trace(request_id, operation="POST /api/chat/stream"))
        try:
            structured_memories = await _build_memory_context(user_id, session_id, request.question)
            result = await workflow.app.ainvoke({
                "question": request.question,
                "user_id": user_id,
                "session_id": session_id,
                "structured_memories": structured_memories,
                "request_id": request_id,
            })
            
            if result.get("is_chitchat"):
                answer = result.get("chitchat_answer", "")
            else:
                answer = result.get("answer", "")
            
            # 汇总当前 trace，包含所有工作流节点的耗时信息
            trace_summary = summarize_trace(get_trace())

            # 把 trace 摘要存入聊天记录的元数据中
            await chat_store.add_message(
                user_id,
                session_id,
                "assistant",
                answer,
                metadata={
                    "request_id": get_request_id(),
                    "trace": trace_summary,
                    "initial_results": len(result.get("initial_results", []) or []),
                    "expanded_results": len(result.get("expanded_results", []) or []),
                    "rewrite_strategy": result.get("rewrite_strategy"),
                    "is_chitchat": result.get("is_chitchat", False),
                    "has_structured_memories": structured_memories is not None,
                },
            )
            asyncio.create_task(_process_memory_after_response(user_id, session_id))
            
            # 在流式响应的最后返回 trace，方便前端展示或排查问题
            response_data = {
                "answer": answer,
                "session_id": session_id,
                "is_chitchat": result.get("is_chitchat", False),
                "request_id": request_id,
                "trace": trace_summary,
                "done": True,
            }
            yield f"data: {json.dumps(response_data, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            
        except Exception as e:
            logger.error("流式输出异常: %s", str(e))
            error_data = {
                "error": str(e),
                "done": True,
            }
            yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"
        finally:
            # 清理上下文，避免泄漏
            reset_trace(trace_token)
            reset_request_id(request_token)
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
    )


@app.get("/api/sessions", response_model=List[SessionResponse])
async def list_sessions(limit: int = 20, user_id: str = Depends(get_current_user_id)):
    """用户隔离：只返回当前用户的会话列表。"""
    try:
        sessions = await chat_store.list_sessions(user_id, limit=limit)
        return [
            SessionResponse(
                session_id=s.session_id,
                title=s.title,
                created_at=s.created_at,
                updated_at=s.updated_at,
            )
            for s in sessions
        ]
    except Exception as e:
        logger.error("获取会话列表失败: %s", str(e))
        raise HTTPException(status_code=500, detail=f"获取会话列表失败: {str(e)}")


@app.get("/api/sessions/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str, user_id: str = Depends(get_current_user_id)):
    """用户隔离：只查询当前用户拥有的会话，防止越权访问。"""
    try:
        session = await chat_store.get_session(user_id, session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
        return SessionResponse(
            session_id=session.session_id,
            title=session.title,
            created_at=session.created_at,
            updated_at=session.updated_at,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("获取会话失败: %s", str(e))
        raise HTTPException(status_code=500, detail=f"获取会话失败: {str(e)}")


@app.get("/api/sessions/{session_id}/messages", response_model=List[MessageResponse])
async def list_session_messages(
    session_id: str,
    limit: int = 100,
    user_id: str = Depends(get_current_user_id),
):
    try:
        session = await chat_store.get_session(user_id, session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")

        messages = await chat_store.get_session_messages(user_id, session_id, limit=limit)
        return [
            MessageResponse(
                message_id=message.message_id,
                session_id=message.session_id,
                role=message.role,
                content=message.content,
                timestamp=message.timestamp,
                metadata=message.metadata,
            )
            for message in messages
        ]
    except HTTPException:
        raise
    except Exception as e:
        logger.error("获取会话消息失败: %s", str(e))
        raise HTTPException(status_code=500, detail=f"获取会话消息失败: {str(e)}")


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, user_id: str = Depends(get_current_user_id)):
    """用户隔离：只删除当前用户拥有的会话，防止越权删除。"""
    try:
        deleted = await chat_store.delete_session(user_id, session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return {"status": "success", "message": "会话已删除"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error("删除会话失败: %s", str(e))
        raise HTTPException(status_code=500, detail=f"删除会话失败: {str(e)}")


@app.get("/api/documents", response_model=List[DocumentResponse])
async def list_documents(limit: int = 50, user_id: str = Depends(get_current_user_id)):
    try:
        documents = await chat_store.list_documents(user_id, limit=limit)
        return [DocumentResponse(**document) for document in documents]
    except Exception as e:
        logger.error("获取文档列表失败: %s", str(e))
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {str(e)}")


@app.post("/api/ingest/file", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...), user_id: str = Depends(get_current_user_id)):
    """
    用户隔离：文档入库接口强制要求 X-User-ID，文档绑定到当前用户。

    流程：
    1. 生成随机 document_id，避免同名文件 chunk_id 冲突
    2. 处理文档时传入 user_id 到 metadata
    3. 入库时传入 user_id，文档块和词表均按用户隔离
    """
    file_path = None
    try:
        temp_dir = Path("temp")
        temp_dir.mkdir(exist_ok=True)

        filename = Path(file.filename or "upload").name
        # 用户隔离：每次上传生成随机 document_id，避免同名文件 chunk_id 冲突
        document_id = str(uuid.uuid4())
        file_path = temp_dir / f"{document_id}_{filename}"
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        chunks = document_processor.process_document(
            file_path,
            metadata={
                "filename": filename,
                "user_id": user_id,  # 用户隔离：metadata 中记录 user_id
                "document_id": document_id,
            },
        )

        # 用户隔离：入库时传入 user_id，确保文档块归属当前用户
        stats = await document_ingestor.ingest_chunks(chunks, user_id)

        file_path.unlink()
        file_path = None

        return IngestResponse(
            status="success",
            message=f"文档 {filename} 入库成功",
            stats=stats,
        )
    except Exception as e:
        logger.error("文档入库失败: %s", str(e))
        raise HTTPException(status_code=500, detail=f"文档入库失败: {str(e)}")
    finally:
        if file_path and file_path.exists():
            file_path.unlink()


@app.post("/api/ingest/files", response_model=IngestResponse)
async def ingest_files(files: List[UploadFile] = File(...), user_id: str = Depends(get_current_user_id)):
    """
    用户隔离：批量文档入库接口强制要求 X-User-ID，所有文档绑定到当前用户。

    与单文件入库一致，每个文件生成随机 document_id，最终统一按 user_id 入库。
    """
    try:
        temp_dir = Path("temp")
        temp_dir.mkdir(exist_ok=True)

        all_chunks = {"l1_chunks": [], "l2_chunks": [], "l3_chunks": []}

        for file in files:
            file_path = None
            try:
                filename = Path(file.filename or "upload").name
                # 用户隔离：每次上传生成随机 document_id，避免同名文件 chunk_id 冲突
                document_id = str(uuid.uuid4())
                file_path = temp_dir / f"{document_id}_{filename}"
                with open(file_path, "wb") as f:
                    content = await file.read()
                    f.write(content)

                chunks = document_processor.process_document(
                    file_path,
                    metadata={
                        "filename": filename,
                        "user_id": user_id,  # 用户隔离：metadata 中记录 user_id
                        "document_id": document_id,
                    },
                )
                all_chunks["l1_chunks"].extend(chunks["l1_chunks"])
                all_chunks["l2_chunks"].extend(chunks["l2_chunks"])
                all_chunks["l3_chunks"].extend(chunks["l3_chunks"])
            finally:
                if file_path and file_path.exists():
                    file_path.unlink()

        # 用户隔离：批量入库时传入 user_id，确保所有文档块归属当前用户
        stats = await document_ingestor.ingest_multiple_chunks(all_chunks, user_id)

        return IngestResponse(
            status="success",
            message=f"{len(files)} 个文档入库成功",
            stats=stats,
        )
    except Exception as e:
        logger.error("批量文档入库失败: %s", str(e))
        raise HTTPException(status_code=500, detail=f"批量文档入库失败: {str(e)}")

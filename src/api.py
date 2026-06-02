"""
RAG 系统 FastAPI 服务

提供完整的 RAG 问答 API 服务，包括：
- 问答接口（流式和非流式）
- 会话管理
- 文档入库
- 健康检查
"""
import os
import json
import uuid
from pathlib import Path
from typing import Optional, List, AsyncGenerator, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.workflow import RAGWorkflow
from src.document_processor import DocumentProcessor
from src.ingest import DocumentIngestor
from src.chat_store import ChatStore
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


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    session_id = request.session_id
    
    if session_id:
        session = await chat_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
    else:
        session_id = await chat_store.create_session(title=request.question[:50])
    
    await chat_store.add_message(session_id, "user", request.question)
    # 把会话 ID 和问题预览写入 trace 元数据，方便后续排查时关联
    add_trace_metadata(session_id=session_id, question_preview=request.question[:80])
    
    try:
        # 调用工作流，传入 request_id 保持追踪链路上下文
        result = await workflow.app.ainvoke({
            "question": request.question,
            "session_id": session_id,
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
            },
        )
        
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
async def chat_stream(request: ChatRequest):
    session_id = request.session_id
    request_id = get_request_id()
    trace = get_trace()
    
    if session_id:
        session = await chat_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
    else:
        session_id = await chat_store.create_session(title=request.question[:50])
    
    await chat_store.add_message(session_id, "user", request.question)
    add_trace_metadata(session_id=session_id, question_preview=request.question[:80])
    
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
            result = await workflow.app.ainvoke({
                "question": request.question,
                "session_id": session_id,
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
                },
            )
            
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
async def list_sessions(limit: int = 20):
    try:
        sessions = await chat_store.list_sessions(limit=limit)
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
async def get_session(session_id: str):
    try:
        session = await chat_store.get_session(session_id)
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


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    try:
        await chat_store.delete_session(session_id)
        return {"status": "success", "message": "会话已删除"}
    except Exception as e:
        logger.error("删除会话失败: %s", str(e))
        raise HTTPException(status_code=500, detail=f"删除会话失败: {str(e)}")


@app.post("/api/ingest/file", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    try:
        temp_dir = Path("temp")
        temp_dir.mkdir(exist_ok=True)
        
        file_path = temp_dir / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        chunks = document_processor.process_document(file_path)
        
        stats = await document_ingestor.ingest_chunks(chunks)
        
        file_path.unlink()
        
        return IngestResponse(
            status="success",
            message=f"文档 {file.filename} 入库成功",
            stats=stats,
        )
    except Exception as e:
        logger.error("文档入库失败: %s", str(e))
        raise HTTPException(status_code=500, detail=f"文档入库失败: {str(e)}")


@app.post("/api/ingest/files", response_model=IngestResponse)
async def ingest_files(files: List[UploadFile] = File(...)):
    try:
        temp_dir = Path("temp")
        temp_dir.mkdir(exist_ok=True)
        
        all_chunks = {"l1_chunks": [], "l2_chunks": [], "l3_chunks": []}
        
        for file in files:
            file_path = temp_dir / file.filename
            with open(file_path, "wb") as f:
                content = await file.read()
                f.write(content)
            
            chunks = document_processor.process_document(file_path)
            all_chunks["l1_chunks"].extend(chunks["l1_chunks"])
            all_chunks["l2_chunks"].extend(chunks["l2_chunks"])
            all_chunks["l3_chunks"].extend(chunks["l3_chunks"])
            
            file_path.unlink()
        
        stats = await document_ingestor.ingest_multiple_chunks(all_chunks)
        
        return IngestResponse(
            status="success",
            message=f"{len(files)} 个文档入库成功",
            stats=stats,
        )
    except Exception as e:
        logger.error("批量文档入库失败: %s", str(e))
        raise HTTPException(status_code=500, detail=f"批量文档入库失败: {str(e)}")

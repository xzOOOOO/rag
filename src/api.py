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
from typing import Optional, List, AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.workflow import RAGWorkflow
from src.document_processor import DocumentProcessor
from src.ingest import DocumentIngestor
from src.chat_store import ChatStore
from src.logger import setup_logger

logger = setup_logger("rag.api")


class ChatRequest(BaseModel):
    question: str = Field(..., description="用户问题")
    session_id: Optional[str] = Field(None, description="会话 ID（可选，不传则创建新会话）")
    stream: bool = Field(False, description="是否使用流式输出")


class ChatResponse(BaseModel):
    answer: str = Field(..., description="回答内容")
    session_id: str = Field(..., description="会话 ID")
    is_chitchat: bool = Field(False, description="是否为闲聊")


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
    
    try:
        result = await workflow.app.ainvoke({
            "question": request.question,
            "session_id": session_id,
        })
        
        if result.get("is_chitchat"):
            answer = result.get("chitchat_answer", "")
        else:
            answer = result.get("answer", "")
        
        await chat_store.add_message(session_id, "assistant", answer)
        
        return ChatResponse(
            answer=answer,
            session_id=session_id,
            is_chitchat=result.get("is_chitchat", False),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("问答处理异常: %s", str(e))
        raise HTTPException(status_code=500, detail=f"处理请求失败: {str(e)}")


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    session_id = request.session_id
    
    if session_id:
        session = await chat_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
    else:
        session_id = await chat_store.create_session(title=request.question[:50])
    
    await chat_store.add_message(session_id, "user", request.question)
    
    async def generate_stream() -> AsyncGenerator[str, None]:
        try:
            result = await workflow.app.ainvoke({
                "question": request.question,
                "session_id": session_id,
            })
            
            if result.get("is_chitchat"):
                answer = result.get("chitchat_answer", "")
            else:
                answer = result.get("answer", "")
            
            await chat_store.add_message(session_id, "assistant", answer)
            
            response_data = {
                "answer": answer,
                "session_id": session_id,
                "is_chitchat": result.get("is_chitchat", False),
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

from enum import Enum
from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field


class ChunkLevel(str, Enum):
    """文档分块层级"""
    L1 = "l1"  # 大块（父块，存 PostgreSQL）
    L2 = "l2"  # 中块（父块，存 PostgreSQL）
    L3 = "l3"  # 小块（叶子块，存 Milvus）


class DocumentChunk(BaseModel):
    """文档块模型"""
    chunk_id: str = Field(..., description="块唯一ID")
    content: str = Field(..., description="块内容")
    chunk_level: ChunkLevel = Field(..., description="块层级")
    parent_id: Optional[str] = Field(None, description="父块ID（L3的父块是L2，L2的父块是L1）")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据（文件名、页码等）")
    dense_vector: Optional[List[float]] = Field(None, description="Dense embedding")
    sparse_vector: Optional[Dict[str, float]] = Field(None, description="Sparse vector (BM25)")


class HierarchicalChunk(BaseModel):
    """分层块模型（存 PostgreSQL）"""
    chunk_id: str = Field(..., description="块ID")
    content: str = Field(..., description="块内容")
    chunk_level: ChunkLevel = Field(..., description="块层级")
    parent_id: Optional[str] = Field(None, description="父块ID")
    child_ids: List[str] = Field(default_factory=list, description="子块ID列表")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据")


class RetrievalResult(BaseModel):
    """检索结果"""
    chunk_id: str = Field(..., description="块ID")
    content: str = Field(..., description="块内容")
    score: float = Field(..., description="相关性分数")
    chunk_level: ChunkLevel = Field(..., description="块层级")
    parent_id: Optional[str] = Field(None, description="父块ID")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据")


class GradeResponse(BaseModel):
    """相关性打分的结构化输出"""
    relevance: Literal["yes", "no"] = Field(..., description="是否相关")
    confidence: float = Field(..., ge=0.0, le=1.0, description="置信度")
    reason: str = Field(default="", description="打分理由")


class RewriteStrategy(str, Enum):
    """查询重写策略"""
    STEP_BACK = "step_back"
    HYDE = "hyde"
    COMPLEX = "complex"


class RewriteResult(BaseModel):
    """查询重写结果"""
    strategy: RewriteStrategy = Field(..., description="使用的策略")
    rewrite_query: Optional[str] = Field(None, description="重写后的查询")
    step_back_question: Optional[str] = Field(None, description="Step-back 问题")
    hypothetical_doc: Optional[str] = Field(None, description="HyDE 假设文档")


class ChatMessage(BaseModel):
    """聊天消息"""
    message_id: str = Field(..., description="消息ID")
    session_id: str = Field(..., description="会话ID")
    role: Literal["user", "assistant"] = Field(..., description="角色")
    content: str = Field(..., description="消息内容")
    timestamp: str = Field(..., description="时间戳")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据（检索结果等）")


class ChatSession(BaseModel):
    """聊天会话"""
    session_id: str = Field(..., description="会话ID")
    title: str = Field(..., description="会话标题")
    created_at: str = Field(..., description="创建时间")
    updated_at: str = Field(..., description="更新时间")
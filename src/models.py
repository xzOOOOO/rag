"""
RAG 系统数据模型模块

本模块定义了 RAG 系统使用的所有数据模型，包括：
- 文档分块模型（ChunkLevel, DocumentChunk, HierarchicalChunk）
- 检索结果模型（RetrievalResult）
- 相关性打分模型（GradeResponse）
- 查询重写模型（RewriteStrategy, RewriteResult）
- 聊天会话模型（ChatMessage, ChatSession）

所有模型都使用 Pydantic 进行数据验证和序列化
"""
from enum import Enum
from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field


class ChunkLevel(str, Enum):
    """
    文档分块层级枚举
    
    定义三层分块结构：
    - L1: 大块（父块），存储在 PostgreSQL 中，用于提供完整上下文
    - L2: 中块（父块），存储在 PostgreSQL 中，用于 auto-merging 逻辑
    - L3: 小块（叶子块），存储在 Milvus 中，用于向量检索
    
    注意：继承 str 和 Enum 以支持字符串比较和序列化
    """
    L1 = "l1"  # 大块（父块，存 PostgreSQL）
    L2 = "l2"  # 中块（父块，存 PostgreSQL）
    L3 = "l3"  # 小块（叶子块，存 Milvus）


class DocumentChunk(BaseModel):
    """
    文档块模型（用于 Milvus 存储）
    
    表示文档的最小分块单元（L3 叶子块），包含向量表示和元数据。
    主要存储在 Milvus 向量数据库中，用于相似性检索。
    
    属性说明：
    - chunk_id: 唯一标识符，用于检索和去重
    - content: 文本内容，实际的分块文本
    - chunk_level: 层级标识，通常为 L3
    - parent_id: 父块 ID，指向 L2 块，用于 auto-merging
    - metadata: 扩展元数据，如文件名、页码、文档 ID 等
    - dense_vector: 密集向量（Embedding），用于语义相似度计算
    - sparse_vector: 稀疏向量（BM25），用于关键词匹配
    """
    chunk_id: str = Field(..., description="块唯一ID")
    content: str = Field(..., description="块内容")
    chunk_level: ChunkLevel = Field(..., description="块层级")
    parent_id: Optional[str] = Field(None, description="父块ID（L3的父块是L2，L2的父块是L1）")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据（文件名、页码等）")
    dense_vector: Optional[List[float]] = Field(None, description="Dense embedding")
    sparse_vector: Optional[Dict[str, float]] = Field(None, description="Sparse vector (BM25)")


class HierarchicalChunk(BaseModel):
    """
    分层块模型（用于 PostgreSQL 存储）
    
    表示文档的分块结构，支持层级关系（L1/L2 父块）。
    存储在 PostgreSQL 中，用于维护文档的层次结构和父子关系。
    
    与 DocumentChunk 的区别：
    - HierarchicalChunk 包含 child_ids，用于追踪子块
    - 主要用于 L1 和 L2 层级，不存储向量
    - 用于 auto-merging 时获取完整的父块上下文
    
    属性说明：
    - chunk_id: 唯一标识符
    - content: 文本内容
    - chunk_level: 层级标识（L1 或 L2）
    - parent_id: 父块 ID（L2 的父块是 L1，L1 无父块）
    - child_ids: 子块 ID 列表，用于快速查找所有子块
    - metadata: 扩展元数据
    """
    chunk_id: str = Field(..., description="块ID")
    content: str = Field(..., description="块内容")
    chunk_level: ChunkLevel = Field(..., description="块层级")
    parent_id: Optional[str] = Field(None, description="父块ID")
    child_ids: List[str] = Field(default_factory=list, description="子块ID列表")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据")


class RetrievalResult(BaseModel):
    """
    检索结果模型
    
    表示从向量数据库检索到的文档块，包含相关性分数。
    用于在工作流中传递检索结果。
    
    属性说明：
    - chunk_id: 块唯一标识符
    - content: 块文本内容
    - score: 相关性分数，来自 Rerank 模型
    - chunk_level: 块层级，通常为 L3
    - parent_id: 父块 ID，用于 auto-merging
    - metadata: 扩展元数据
    """
    chunk_id: str = Field(..., description="块ID")
    content: str = Field(..., description="块内容")
    score: float = Field(..., description="相关性分数")
    chunk_level: ChunkLevel = Field(..., description="块层级")
    parent_id: Optional[str] = Field(None, description="父块ID")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据")


class GradeResponse(BaseModel):
    """
    相关性打分的结构化输出模型
    
    用于 LLM 对文档相关性进行结构化评估。
    通过 Pydantic 的 structured output 功能确保 LLM 返回符合格式的 JSON。
    
    属性说明：
    - relevance: 是否相关，"yes" 或 "no"
    - confidence: 置信度，范围 0.0 到 1.0
    - reason: 打分理由，简短说明为什么相关或不相关
    """
    relevance: Literal["yes", "no"] = Field(..., description="是否相关")
    confidence: float = Field(..., ge=0.0, le=1.0, description="置信度")
    reason: str = Field(default="", description="打分理由")


class RewriteStrategy(str, Enum):
    """
    查询重写策略枚举
    
    定义三种查询重写策略：
    - STEP_BACK: 将具体问题抽象化为更宽泛的上位问题，检索更全面的背景信息
    - HYDE: 生成假设性答案文档，用假设文档的向量进行检索
    - COMPLEX: 将复杂问题分解为多个独立的子问题，分别检索后合并
    
    注意：继承 str 和 Enum 以支持字符串比较和序列化
    """
    STEP_BACK = "step_back"
    HYDE = "hyde"
    COMPLEX = "complex"


class RewriteResult(BaseModel):
    """
    查询重写结果模型
    
    记录查询重写的策略和结果。
    不同策略会填充不同的字段。
    
    属性说明：
    - strategy: 使用的重写策略
    - rewrite_query: 重写后的查询（complex 策略使用）
    - step_back_question: Step-back 问题（step_back 策略使用）
    - hypothetical_doc: HyDE 假设文档（hyde 策略使用）
    """
    strategy: RewriteStrategy = Field(..., description="使用的策略")
    rewrite_query: Optional[str] = Field(None, description="重写后的查询")
    step_back_question: Optional[str] = Field(None, description="Step-back 问题")
    hypothetical_doc: Optional[str] = Field(None, description="HyDE 假设文档")


class ChatMessage(BaseModel):
    """
    聊天消息模型
    
    表示聊天会话中的单条消息，支持用户和助手两种角色。
    存储在 PostgreSQL 中，用于维护聊天历史。
    
    属性说明：
    - message_id: 消息唯一标识符
    - session_id: 所属会话 ID
    - role: 消息角色，"user"（用户）或 "assistant"（助手）
    - content: 消息内容
    - timestamp: 消息发送时间戳
    - metadata: 扩展元数据，可存储检索结果、工作流状态等
    """
    message_id: str = Field(..., description="消息ID")
    session_id: str = Field(..., description="会话ID")
    role: Literal["user", "assistant"] = Field(..., description="角色")
    content: str = Field(..., description="消息内容")
    timestamp: str = Field(..., description="时间戳")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据（检索结果等）")


class ChatSession(BaseModel):
    """
    聊天会话模型
    
    表示一个完整的聊天会话，包含多条消息。
    存储在 PostgreSQL 中，用于管理和组织聊天历史。
    
    属性说明：
    - session_id: 会话唯一标识符
    - title: 会话标题，通常取自第一条用户消息
    - created_at: 会话创建时间
    - updated_at: 会话最后更新时间
    """
    session_id: str = Field(..., description="会话ID")
    title: str = Field(..., description="会话标题")
    created_at: str = Field(..., description="创建时间")
    updated_at: str = Field(..., description="更新时间")


class MemoryType(str, Enum):
    SEMANTIC = "semantic" #语义记忆：用户偏好、长期知识
    EPISODIC = "episodic" #情景记忆：最近事件、上下文
    WORKING = "working" #工作记忆：当前任务、上下文


class ExtractedFact(BaseModel):
    content: str = Field(..., description="提取的事实内容")
    memory_type: MemoryType = Field(..., description="记忆类型")
    entity: Optional[str] = Field(None, description="相关实体")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="置信度")


class FactExtractionResult(BaseModel):
    facts: List[ExtractedFact] = Field(default_factory=list, description="提取的事实列表")


class Memory(BaseModel):
    memory_id: str = Field(..., description="记忆唯一ID")
    session_id: str = Field(..., description="会话ID")
    content: str = Field(..., description="记忆内容")
    memory_type: MemoryType = Field(..., description="记忆类型")
    entity: Optional[str] = Field(None, description="相关实体")
    dense_vector: Optional[List[float]] = Field(None, description="Dense向量")
    source_message_ids: List[str] = Field(default_factory=list, description="来源消息ID")
    merged_count: int = Field(default=1, description="合并次数")
    created_at: str = Field(..., description="创建时间")
    updated_at: str = Field(..., description="更新时间")


class MemoryMergeDecision(str, Enum):
    ADD = "add"
    UPDATE = "update"
    SKIP = "skip"


class IntentClassifyResponse(BaseModel):
    is_chitchat: bool = Field(..., description="是否为闲聊")
    reason: str = Field(default="", description="分类理由")


class StrategySelectResponse(BaseModel):
    strategy: Literal["simple", "step_back", "hyde", "complex_decompose"] = Field(
        ..., description="选择的查询策略"
    )


class MemoryMergeLLMResponse(BaseModel):
    decision: MemoryMergeDecision = Field(..., description="合并决策")
    updated_content: Optional[str] = Field(None, description="更新后的内容（仅update时需要）")


class MemoryMergeResult(BaseModel):
    decision: MemoryMergeDecision = Field(..., description="合并决策")
    existing_memory_id: Optional[str] = Field(None, description="被更新的已有记忆ID")
    updated_content: Optional[str] = Field(None, description="更新后的内容")


class CoreferenceResolutionResult(BaseModel):
    needs_resolution: bool = Field(..., description="是否需要指代消解")
    resolved_query: str = Field(..., description="消解后的问题（无需消解时等于原问题）")
    resolved_entities: List[str] = Field(default_factory=list, description="消解出的实体列表")
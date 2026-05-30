"""
PostgreSQL 聊天历史和文档块存储模块

本模块使用 SQLAlchemy ORM 管理 PostgreSQL 数据库，包括：
- 聊天会话管理（创建、查询、删除）
- 聊天消息管理（添加、查询）
- 文档块存储（L1/L2 父块）

使用异步 SQLAlchemy 引擎支持高并发访问
"""
import uuid
from datetime import datetime
from typing import List, Optional, Dict, Any
from sqlalchemy import Column, String, Text, DateTime, JSON, ForeignKey, create_engine
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, relationship
from sqlalchemy.future import select
from src.config import settings
from src.models import ChatMessage, ChatSession


class Base(DeclarativeBase):
    """SQLAlchemy ORM 基类"""
    pass


class ChatSessionModel(Base):
    """
    聊天会话 ORM 模型
    
    映射到 PostgreSQL 的 chat_sessions 表。
    用于存储聊天会话的基本信息。
    
    属性说明：
    - session_id: 主键，会话唯一标识
    - title: 会话标题
    - created_at: 创建时间
    - updated_at: 最后更新时间
    - messages: 关联的消息列表（一对多关系）
    """
    __tablename__ = "chat_sessions"
    
    session_id = Column(String(255), primary_key=True)
    title = Column(String(255), nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.now)
    updated_at = Column(DateTime, nullable=False, default=datetime.now, onupdate=datetime.now)
    
    messages = relationship("ChatMessageModel", back_populates="session", cascade="all, delete-orphan")


class ChatMessageModel(Base):
    """
    聊天消息 ORM 模型
    
    映射到 PostgreSQL 的 chat_messages 表。
    用于存储聊天会话中的每条消息。
    
    属性说明：
    - message_id: 主键，消息唯一标识
    - session_id: 外键，关联到 chat_sessions 表
    - role: 消息角色（user/assistant）
    - content: 消息内容
    - timestamp: 消息时间戳
    - extra_data: JSON 格式的扩展元数据
    - session: 关联的会话对象（多对一关系）
    """
    __tablename__ = "chat_messages"
    
    message_id = Column(String(255), primary_key=True)
    session_id = Column(String(255), ForeignKey("chat_sessions.session_id"), nullable=False)
    role = Column(String(50), nullable=False)
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime, nullable=False, default=datetime.now)
    extra_data = Column("metadata", JSON, nullable=True)
    
    session = relationship("ChatSessionModel", back_populates="messages")


class DocumentChunkModel(Base):
    """
    文档块 ORM 模型（存储 L1/L2 父块）
    
    映射到 PostgreSQL 的 document_chunks 表。
    用于存储文档的父块，维护层次结构。
    
    属性说明：
    - chunk_id: 主键，块唯一标识
    - content: 块内容
    - chunk_level: 块层级（l1/l2）
    - parent_id: 父块 ID（l2 的父块是 l1）
    - child_ids: JSON 格式的子块 ID 列表
    - extra_data: JSON 格式的扩展元数据
    - created_at: 创建时间
    """
    __tablename__ = "document_chunks"
    
    chunk_id = Column(String(255), primary_key=True)
    content = Column(Text, nullable=False)
    chunk_level = Column(String(10), nullable=False)
    parent_id = Column(String(255), nullable=True)
    child_ids = Column(JSON, nullable=True, default=list)
    extra_data = Column("metadata", JSON, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.now)


class MemoryModel(Base):
    __tablename__ = "memories"

    memory_id = Column(String(255), primary_key=True)
    session_id = Column(String(255), ForeignKey("chat_sessions.session_id"), nullable=False)
    content = Column(Text, nullable=False)
    memory_type = Column(String(50), nullable=False)
    entity = Column(String(255), nullable=True)
    source_message_ids = Column(JSON, nullable=True, default=list)
    merged_count = Column(String(10), nullable=False, default="1")
    created_at = Column(DateTime, nullable=False, default=datetime.now)
    updated_at = Column(DateTime, nullable=False, default=datetime.now, onupdate=datetime.now)

    session = relationship("ChatSessionModel", back_populates="memories")


ChatSessionModel.memories = relationship("MemoryModel", back_populates="session", cascade="all, delete-orphan")


class ChatStore:
    """
    PostgreSQL 聊天历史和文档块管理类（ORM）
    
    提供以下功能：
    - 聊天会话管理（创建、查询、删除、列表）
    - 聊天消息管理（添加、查询）
    - 文档块管理（保存、查询、删除）
    
    使用异步 SQLAlchemy 引擎，支持高并发访问。
    所有数据库操作都在异步上下文中执行。
    """
    
    def __init__(self):
        """
        初始化 ChatStore
        
        初始时引擎和会话工厂为 None，需要调用 init_engine() 初始化。
        """
        self.engine = None
        self.async_session = None
    
    def init_engine(self):
        """
        初始化异步数据库引擎
        
        创建异步引擎和会话工厂。
        将 postgresql:// 替换为 postgresql+asyncpg:// 以支持异步访问。
        
        注意：
        - 该方法必须在任何数据库操作之前调用
        - echo=False 表示不打印 SQL 语句
        """
        self.engine = create_async_engine(
            settings.POSTGRES_URI.replace("postgresql://", "postgresql+asyncpg://"),
            echo=False,
        )
        self.async_session = async_sessionmaker(
            self.engine, class_=AsyncSession, expire_on_commit=False
        )
    
    async def create_tables(self):
        """
        创建所有数据库表
        
        根据 ORM 模型定义创建表结构。
        如果表已存在，不会重复创建。
        """
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    
    async def create_session(self, title: str = "新对话") -> str:
        """
        创建新的聊天会话
        
        Args:
            title: 会话标题，默认为"新对话"
        
        Returns:
            新创建的会话 ID
        
        注意：
        - 会话 ID 使用 UUID4 生成
        - 创建时间和更新时间设置为当前时间
        """
        session_id = str(uuid.uuid4())
        now = datetime.now()
        
        async with self.async_session() as session:
            chat_session = ChatSessionModel(
                session_id=session_id,
                title=title,
                created_at=now,
                updated_at=now,
            )
            session.add(chat_session)
            await session.commit()
        
        return session_id
    
    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        添加聊天消息到会话
        
        在指定会话中添加一条消息，并更新会话的更新时间。
        
        Args:
            session_id: 会话 ID
            role: 消息角色（user/assistant）
            content: 消息内容
            metadata: 扩展元数据（可选）
        
        Returns:
            新创建的消息 ID
        
        注意：
        - 消息 ID 使用 UUID4 生成
        - 会自动更新会话的 updated_at 字段
        """
        message_id = str(uuid.uuid4())
        now = datetime.now()
        
        async with self.async_session() as session:
            chat_message = ChatMessageModel(
                message_id=message_id,
                session_id=session_id,
                role=role,
                content=content,
                timestamp=now,
                extra_data=metadata,
            )
            session.add(chat_message)
            
            # 更新会话的更新时间
            chat_session = await session.get(ChatSessionModel, session_id)
            if chat_session:
                chat_session.updated_at = now
            
            await session.commit()
        
        return message_id
    
    async def get_session_messages(self, session_id: str, limit: int = 50) -> List[ChatMessage]:
        """
        获取会话的消息列表
        
        按时间顺序获取指定会话的消息。
        
        Args:
            session_id: 会话 ID
            limit: 返回的最大消息数量，默认 50
        
        Returns:
            消息列表，按时间升序排列
        
        注意：
        - 数据库查询按时间降序，然后反转为升序
        - 时间戳转换为 ISO 格式字符串
        """
        async with self.async_session() as session:
            result = await session.execute(
                select(ChatMessageModel)
                .where(ChatMessageModel.session_id == session_id)
                .order_by(ChatMessageModel.timestamp.desc())
                .limit(limit)
            )
            rows = result.scalars().all()
        
        messages = []
        for row in rows:
            messages.append(ChatMessage(
                message_id=row.message_id,
                session_id=row.session_id,
                role=row.role,
                content=row.content,
                timestamp=row.timestamp.isoformat(),
                metadata=row.extra_data or {},
            ))
        
        return list(reversed(messages))
    
    async def get_session(self, session_id: str) -> Optional[ChatSession]:
        """
        获取会话信息
        
        Args:
            session_id: 会话 ID
        
        Returns:
            会话信息对象，如果不存在则返回 None
        """
        async with self.async_session() as session:
            chat_session = await session.get(ChatSessionModel, session_id)
        
        if not chat_session:
            return None
        
        return ChatSession(
            session_id=chat_session.session_id,
            title=chat_session.title,
            created_at=chat_session.created_at.isoformat(),
            updated_at=chat_session.updated_at.isoformat(),
        )
    
    async def list_sessions(self, limit: int = 20) -> List[ChatSession]:
        """
        列出所有会话
        
        按更新时间降序返回会话列表。
        
        Args:
            limit: 返回的最大会话数量，默认 20
        
        Returns:
            会话列表
        """
        async with self.async_session() as session:
            result = await session.execute(
                select(ChatSessionModel)
                .order_by(ChatSessionModel.updated_at.desc())
                .limit(limit)
            )
            rows = result.scalars().all()
        
        sessions = []
        for row in rows:
            sessions.append(ChatSession(
                session_id=row.session_id,
                title=row.title,
                created_at=row.created_at.isoformat(),
                updated_at=row.updated_at.isoformat(),
            ))
        
        return sessions
    
    async def delete_session(self, session_id: str):
        """
        删除会话及其所有消息
        
        由于设置了 cascade="all, delete-orphan"，删除会话会自动删除其所有消息。
        
        Args:
            session_id: 要删除的会话 ID
        """
        async with self.async_session() as session:
            chat_session = await session.get(ChatSessionModel, session_id)
            if chat_session:
                await session.delete(chat_session)
                await session.commit()
    
    async def save_document_chunks(self, chunks: List[DocumentChunkModel]):
        """
        批量保存文档块（L1/L2 父块）
        
        Args:
            chunks: 文档块 ORM 模型列表
        """
        async with self.async_session() as session:
            session.add_all(chunks)
            await session.commit()
    
    async def get_document_chunk(self, chunk_id: str) -> Optional[DocumentChunkModel]:
        """
        获取单个文档块
        
        Args:
            chunk_id: 块 ID
        
        Returns:
            文档块 ORM 模型，如果不存在则返回 None
        """
        async with self.async_session() as session:
            return await session.get(DocumentChunkModel, chunk_id)
    
    async def get_parent_chunks(self, chunk_ids: List[str]) -> Dict[str, DocumentChunkModel]:
        """
        批量获取父块
        
        根据块 ID 列表获取对应的文档块。
        
        Args:
            chunk_ids: 块 ID 列表
        
        Returns:
            块 ID 到文档块的映射字典
        """
        async with self.async_session() as session:
            result = await session.execute(
                select(DocumentChunkModel).where(DocumentChunkModel.chunk_id.in_(chunk_ids))
            )
            rows = result.scalars().all()
        
        return {row.chunk_id: row for row in rows}
    
    async def delete_document_chunks(self, chunk_ids: List[str]):
        """
        批量删除文档块
        
        Args:
            chunk_ids: 要删除的块 ID 列表
        """
        async with self.async_session() as session:
            result = await session.execute(
                select(DocumentChunkModel).where(DocumentChunkModel.chunk_id.in_(chunk_ids))
            )
            rows = result.scalars().all()
            
            for row in rows:
                await session.delete(row)
            
            await session.commit()
    
    async def close(self):
        """
        关闭数据库引擎
        
        释放数据库连接资源。
        在应用关闭时调用。
        """
        if self.engine:
            await self.engine.dispose()

    async def add_memory(
        self,
        session_id: str,
        content: str,
        memory_type: str,
        entity: Optional[str] = None,
        source_message_ids: Optional[List[str]] = None,
    ) -> str:
        memory_id = str(uuid.uuid4())
        now = datetime.now()

        async with self.async_session() as session:
            memory = MemoryModel(
                memory_id=memory_id,
                session_id=session_id,
                content=content,
                memory_type=memory_type,
                entity=entity,
                source_message_ids=source_message_ids or [],
                merged_count="1",
                created_at=now,
                updated_at=now,
            )
            session.add(memory)
            await session.commit()

        return memory_id

    async def get_session_memories(
        self,
        session_id: str,
        memory_type: Optional[str] = None,
        limit: int = 100,
    ) -> List:
        async with self.async_session() as session:
            stmt = (
                select(MemoryModel)
                .where(MemoryModel.session_id == session_id)
                .order_by(MemoryModel.updated_at.desc())
                .limit(limit)
            )
            if memory_type:
                stmt = stmt.where(MemoryModel.memory_type == memory_type)
            result = await session.execute(stmt)
            return result.scalars().all()

    async def update_memory(self, memory_id: str, content: str, merged_count: int):
        async with self.async_session() as session:
            memory = await session.get(MemoryModel, memory_id)
            if memory:
                memory.content = content
                memory.merged_count = str(merged_count)
                memory.updated_at = datetime.now()
                await session.commit()

    async def delete_memory(self, memory_id: str):
        async with self.async_session() as session:
            memory = await session.get(MemoryModel, memory_id)
            if memory:
                await session.delete(memory)
                await session.commit()

    async def delete_session_memories(self, session_id: str):
        async with self.async_session() as session:
            result = await session.execute(
                select(MemoryModel).where(MemoryModel.session_id == session_id)
            )
            for row in result.scalars().all():
                await session.delete(row)
            await session.commit()
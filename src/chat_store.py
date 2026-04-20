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
    pass


class ChatSessionModel(Base):
    """聊天会话 ORM 模型"""
    __tablename__ = "chat_sessions"
    
    session_id = Column(String(255), primary_key=True)
    title = Column(String(255), nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.now)
    updated_at = Column(DateTime, nullable=False, default=datetime.now, onupdate=datetime.now)
    
    messages = relationship("ChatMessageModel", back_populates="session", cascade="all, delete-orphan")


class ChatMessageModel(Base):
    """聊天消息 ORM 模型"""
    __tablename__ = "chat_messages"
    
    message_id = Column(String(255), primary_key=True)
    session_id = Column(String(255), ForeignKey("chat_sessions.session_id"), nullable=False)
    role = Column(String(50), nullable=False)
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime, nullable=False, default=datetime.now)
    extra_data = Column("metadata", JSON, nullable=True)
    
    session = relationship("ChatSessionModel", back_populates="messages")


class DocumentChunkModel(Base):
    """文档块 ORM 模型（存 L1/L2 父块）"""
    __tablename__ = "document_chunks"
    
    chunk_id = Column(String(255), primary_key=True)
    content = Column(Text, nullable=False)
    chunk_level = Column(String(10), nullable=False)
    parent_id = Column(String(255), nullable=True)
    child_ids = Column(JSON, nullable=True, default=list)
    extra_data = Column("metadata", JSON, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.now)


class ChatStore:
    """PostgreSQL 聊天历史管理（ORM）"""
    
    def __init__(self):
        self.engine = None
        self.async_session = None
    
    def init_engine(self):
        """初始化引擎"""
        self.engine = create_async_engine(
            settings.POSTGRES_URI.replace("postgresql://", "postgresql+asyncpg://"),
            echo=False,
        )
        self.async_session = async_sessionmaker(
            self.engine, class_=AsyncSession, expire_on_commit=False
        )
    
    async def create_tables(self):
        """创建表"""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    
    async def create_session(self, title: str = "新对话") -> str:
        """创建新会话"""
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
        """添加消息"""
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
            
            chat_session = await session.get(ChatSessionModel, session_id)
            if chat_session:
                chat_session.updated_at = now
            
            await session.commit()
        
        return message_id
    
    async def get_session_messages(self, session_id: str, limit: int = 50) -> List[ChatMessage]:
        """获取会话消息"""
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
        """获取会话信息"""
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
        """列出所有会话"""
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
        """删除会话及其消息"""
        async with self.async_session() as session:
            chat_session = await session.get(ChatSessionModel, session_id)
            if chat_session:
                await session.delete(chat_session)
                await session.commit()
    
    async def save_document_chunks(self, chunks: List[DocumentChunkModel]):
        """保存文档块（L1/L2）"""
        async with self.async_session() as session:
            session.add_all(chunks)
            await session.commit()
    
    async def get_document_chunk(self, chunk_id: str) -> Optional[DocumentChunkModel]:
        """获取文档块"""
        async with self.async_session() as session:
            return await session.get(DocumentChunkModel, chunk_id)
    
    async def get_parent_chunks(self, chunk_ids: List[str]) -> Dict[str, DocumentChunkModel]:
        """批量获取父块"""
        async with self.async_session() as session:
            result = await session.execute(
                select(DocumentChunkModel).where(DocumentChunkModel.chunk_id.in_(chunk_ids))
            )
            rows = result.scalars().all()
        
        return {row.chunk_id: row for row in rows}
    
    async def delete_document_chunks(self, chunk_ids: List[str]):
        """删除文档块"""
        async with self.async_session() as session:
            result = await session.execute(
                select(DocumentChunkModel).where(DocumentChunkModel.chunk_id.in_(chunk_ids))
            )
            rows = result.scalars().all()
            
            for row in rows:
                await session.delete(row)
            
            await session.commit()
    
    async def close(self):
        """关闭引擎"""
        if self.engine:
            await self.engine.dispose()
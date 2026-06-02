"""
文档入库模块

本模块负责将分块后的文档存储到数据库中：
- L1/L2 父块存储到 PostgreSQL（维护层次结构）
- L3 叶子块存储到 Milvus（向量检索）
- 更新 BM25 词表（关键词检索）

支持单文档和批量入库，以及文档删除和清空操作
"""
from typing import List, Dict, AsyncGenerator
from datetime import datetime
from pymilvus import utility
from src.config import settings
from src.models import DocumentChunk, HierarchicalChunk
from src.retriever import Retriever
from src.embedding_service import EmbeddingService
from src.chat_store import ChatStore, DocumentChunkModel


class DocumentIngestor:
    """
    文档入库器
    
    负责将分块后的文档存储到多个数据库中：
    - L1/L2 父块存储到 PostgreSQL（维护层次结构和父子关系）
    - L3 叶子块存储到 Milvus（向量检索，包含 Dense 和 Sparse 向量）
    - 更新 BM25 词表（用于关键词检索）
    
    提供以下功能：
    - 单文档入库
    - 批量文档入库
    - 文档删除（从所有存储中移除）
    - 集合清空（用于测试和重置）
    """
    
    def __init__(self):
        """
        初始化 DocumentIngestor
        
        创建所需的依赖服务实例：
        - Retriever: 用于访问 Milvus 集合
        - EmbeddingService: 用于生成向量
        - ChatStore: 用于访问 PostgreSQL 数据库
        
        注意：
        - ChatStore 在初始化时就会初始化引擎
        - 确保所有依赖服务都已正确配置
        """
        self.retriever = Retriever()
        self.embedding_service = EmbeddingService()
        self.chat_store = ChatStore()
        self.chat_store.init_engine()

    @staticmethod
    def _escape_expr_value(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"').replace("'", "\\'")

    @staticmethod
    def _metadata_with_user(metadata: Dict, user_id: str) -> Dict:
        """用户隔离：将 user_id 注入 metadata，确保文档块元数据中记录归属用户。"""
        return {**(metadata or {}), "user_id": user_id}
    
    async def ingest_chunks(
        self,
        chunks: Dict[str, List],
        user_id: str,
    ) -> Dict[str, int]:
        """
        入库单个文档的分块结果

        将分块后的文档存储到多个数据库：
        1. L1/L2 父块存储到 PostgreSQL（绑定 user_id）
        2. L3 叶子块生成向量后存储到 Milvus（绑定 user_id）
        3. 更新对应用户的 BM25 词表

        Args:
            chunks: 分块结果字典，格式为：
                   {
                       "l1_chunks": [HierarchicalChunk, ...],
                       "l2_chunks": [HierarchicalChunk, ...],
                       "l3_chunks": [DocumentChunk, ...]
                   }
            user_id: 用户隔离字段，所有文档块归属该用户

        Returns:
            入库统计：
            {
                "l1_count": L1 块数量,
                "l2_count": L2 块数量,
                "l3_count": L3 块数量
            }

        注意：
        - 该方法会先创建数据库表（如果不存在）
        - L3 块会逐个生成向量，可能较慢
        - 词表按用户隔离，入库后保存到对应用户的词表文件
        """
        await self.chat_store.create_tables()

        db_chunks = []

        # 将 L1 块转换为 ORM 模型（绑定 user_id）
        for chunk in chunks["l1_chunks"]:
            db_chunk = DocumentChunkModel(
                chunk_id=chunk.chunk_id,
                user_id=user_id,  # 用户隔离：文档块绑定 user_id
                content=chunk.content,
                chunk_level=chunk.chunk_level.value,
                parent_id=None,
                child_ids=chunk.child_ids,
                extra_data=self._metadata_with_user(chunk.metadata, user_id),
                created_at=datetime.now(),
            )
            db_chunks.append(db_chunk)

        # 将 L2 块转换为 ORM 模型（绑定 user_id）
        for chunk in chunks["l2_chunks"]:
            db_chunk = DocumentChunkModel(
                chunk_id=chunk.chunk_id,
                user_id=user_id,  # 用户隔离：文档块绑定 user_id
                content=chunk.content,
                chunk_level=chunk.chunk_level.value,
                parent_id=chunk.parent_id,
                child_ids=chunk.child_ids,
                extra_data=self._metadata_with_user(chunk.metadata, user_id),
                created_at=datetime.now(),
            )
            db_chunks.append(db_chunk)

        # 批量保存 L1/L2 块到 PostgreSQL
        await self.chat_store.save_document_chunks(db_chunks)

        # 处理 L3 块：先更新词表，再生成向量并存储到 Milvus
        l3_vectors = []
        l3_contents = []

        # 先收集所有 L3 内容
        for chunk in chunks["l3_chunks"]:
            l3_contents.append(chunk.content)

        # 用户隔离：先更新对应用户的 BM25 词表（确保生成向量时词表已包含这些词）
        for content in l3_contents:
            self.embedding_service.add_document_to_vocab(content, user_id=user_id)

        # 再生成 Dense 和 Sparse 向量（使用对应用户的词表）
        for chunk in chunks["l3_chunks"]:
            vectors = self.embedding_service.get_document_vectors(chunk.content, user_id=user_id)

            l3_vectors.append({
                "chunk_id": chunk.chunk_id,
                "user_id": user_id,  # 用户隔离：Milvus 向量也绑定 user_id
                "content": chunk.content,
                "chunk_level": chunk.chunk_level.value,
                "parent_id": chunk.parent_id,
                "metadata": self._metadata_with_user(chunk.metadata, user_id),
                "dense_vector": vectors["dense"],
                "sparse_vector": vectors["sparse"],
            })

        # 批量插入到 Milvus
        self.retriever.collection.upsert(l3_vectors)

        # 用户隔离：保存对应用户的词表
        self.embedding_service.save_vocab(user_id=user_id)

        return {
            "l1_count": len(chunks["l1_chunks"]),
            "l2_count": len(chunks["l2_chunks"]),
            "l3_count": len(chunks["l3_chunks"]),
        }
    
    async def ingest_multiple_chunks(
        self,
        all_chunks: Dict[str, List],
        user_id: str,
    ) -> Dict[str, int]:
        """
        批量入库多个文档的分块结果

        与 ingest_chunks 类似，但用于批量处理多个文档的分块。
        适合在批量导入文档时调用。

        Args:
            all_chunks: 合并后的分块结果字典，格式为：
                       {
                           "l1_chunks": [HierarchicalChunk, ...],
                           "l2_chunks": [HierarchicalChunk, ...],
                           "l3_chunks": [DocumentChunk, ...]
                       }
            user_id: 用户隔离字段，所有文档块归属该用户

        Returns:
            入库统计：
            {
                "l1_count": L1 块总数,
                "l2_count": L2 块总数,
                "l3_count": L3 块总数
            }

        注意：
        - 该方法不会创建数据库表，需要确保表已存在
        - 批量处理效率更高，但占用更多内存
        - 所有文档块和词表均按 user_id 隔离
        """
        db_chunks = []

        # 将 L1 块转换为 ORM 模型（绑定 user_id）
        for chunk in all_chunks["l1_chunks"]:
            db_chunk = DocumentChunkModel(
                chunk_id=chunk.chunk_id,
                user_id=user_id,  # 用户隔离：文档块绑定 user_id
                content=chunk.content,
                chunk_level=chunk.chunk_level.value,
                parent_id=None,
                child_ids=chunk.child_ids,
                extra_data=self._metadata_with_user(chunk.metadata, user_id),
                created_at=datetime.now(),
            )
            db_chunks.append(db_chunk)

        # 将 L2 块转换为 ORM 模型（绑定 user_id）
        for chunk in all_chunks["l2_chunks"]:
            db_chunk = DocumentChunkModel(
                chunk_id=chunk.chunk_id,
                user_id=user_id,  # 用户隔离：文档块绑定 user_id
                content=chunk.content,
                chunk_level=chunk.chunk_level.value,
                parent_id=chunk.parent_id,
                child_ids=chunk.child_ids,
                extra_data=self._metadata_with_user(chunk.metadata, user_id),
                created_at=datetime.now(),
            )
            db_chunks.append(db_chunk)

        # 批量保存 L1/L2 块到 PostgreSQL
        await self.chat_store.save_document_chunks(db_chunks)

        # 处理 L3 块：先更新词表，再生成向量并存储到 Milvus
        l3_vectors = []
        l3_contents = []

        # 先收集所有 L3 内容
        for chunk in all_chunks["l3_chunks"]:
            l3_contents.append(chunk.content)

        # 用户隔离：先更新对应用户的 BM25 词表（确保生成向量时词表已包含这些词）
        for content in l3_contents:
            self.embedding_service.add_document_to_vocab(content, user_id=user_id)

        # 再生成 Dense 和 Sparse 向量（使用对应用户的词表）
        for chunk in all_chunks["l3_chunks"]:
            vectors = self.embedding_service.get_document_vectors(chunk.content, user_id=user_id)

            l3_vectors.append({
                "chunk_id": chunk.chunk_id,
                "user_id": user_id,  # 用户隔离：Milvus 向量也绑定 user_id
                "content": chunk.content,
                "chunk_level": chunk.chunk_level.value,
                "parent_id": chunk.parent_id,
                "metadata": self._metadata_with_user(chunk.metadata, user_id),
                "dense_vector": vectors["dense"],
                "sparse_vector": vectors["sparse"],
            })

        # 批量插入到 Milvus
        self.retriever.collection.upsert(l3_vectors)

        # 用户隔离：保存对应用户的词表
        self.embedding_service.save_vocab(user_id=user_id)

        return {
            "l1_count": len(all_chunks["l1_chunks"]),
            "l2_count": len(all_chunks["l2_chunks"]),
            "l3_count": len(all_chunks["l3_chunks"]),
        }
    
    async def delete_document(self, user_id: str, document_id: str):
        """
        删除文档（从所有存储中移除）

        从 Milvus、PostgreSQL 和 BM25 词表中删除指定文档的所有分块。
        通过 document_id 元数据字段查找相关分块。

        Args:
            user_id: 用户隔离字段，只删除该用户的文档
            document_id: 要删除的文档 ID

        注意：
        - 该方法会先查询 Milvus 找到所有相关的 L3 块（按 user_id 过滤）
        - 然后删除对应的父块（L1/L2）
        - 最后更新对应用户的 BM25 词表
        - 如果文档不存在，方法会静默返回
        """
        # 用户隔离：从 Milvus 查询所有属于该用户且属于该文档的 L3 块
        escaped_user_id = self._escape_expr_value(user_id)
        escaped_document_id = self._escape_expr_value(document_id)
        l3_chunks = self.retriever.collection.query(
            expr=f'user_id == "{escaped_user_id}" && metadata["document_id"] == "{escaped_document_id}"',
            output_fields=["chunk_id", "content", "parent_id", "metadata", "user_id"],
        )

        # 如果没有找到相关分块，直接返回
        if not l3_chunks:
            return

        # 用户隔离：删除 Milvus 中的 L3 块（同时按 user_id 和 chunk_id 过滤）
        l3_ids = [chunk["chunk_id"] for chunk in l3_chunks]
        delete_expr = f'user_id == "{escaped_user_id}" && chunk_id in {l3_ids}'
        self.retriever.collection.delete(delete_expr)

        # 用户隔离：从对应用户的 BM25 词表中删除文档内容
        for chunk in l3_chunks:
            self.embedding_service.remove_document_from_vocab(chunk["content"], user_id=user_id)
        self.embedding_service.save_vocab(user_id=user_id)

        # 收集所有父块 ID（L2）
        parent_ids = set()
        for chunk in l3_chunks:
            if chunk.get("parent_id"):
                parent_ids.add(chunk["parent_id"])
            metadata = chunk.get("metadata") or {}
            if metadata.get("parent_l1_id"):
                parent_ids.add(metadata["parent_l1_id"])

        # 用户隔离：从 PostgreSQL 删除该用户的父块
        if parent_ids:
            await self.chat_store.delete_document_chunks(user_id, list(parent_ids))
    
    async def clear_collection(self):
        """
        清空集合（用于重新测试或重置系统）
        
        清空所有存储中的数据：
        1. 删除 Milvus 集合并重新创建
        2. 重置 BM25 词表
        3. 清空 PostgreSQL 中的所有数据
        
        注意：
        - 该操作不可逆，会删除所有数据
        - 主要用于测试环境重置
        - 会重新创建 Milvus 集合和数据库表
        """
        # 删除 Milvus 集合并重新创建
        if utility.has_collection(self.retriever.collection_name):
            utility.drop_collection(self.retriever.collection_name, using="default")
        
        self.retriever.collection = self.retriever._get_or_create_collection()
        self.retriever.collection.load()
        
        # 重置 BM25 词表
        self.embedding_service.vocab_manager.reset()
        
        # 重新创建数据库表
        await self.chat_store.create_tables()
        
        # 清空 PostgreSQL 中的所有数据
        async with self.chat_store.async_session() as session:
            from sqlalchemy import text
            await session.execute(text("DELETE FROM document_chunks"))
            await session.execute(text("DELETE FROM memories"))
            await session.execute(text("DELETE FROM chat_messages"))
            await session.execute(text("DELETE FROM chat_sessions"))
            await session.commit()

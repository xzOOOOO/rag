from typing import List, Dict
from datetime import datetime
from pymilvus import utility
from src.config import settings
from src.models import DocumentChunk, HierarchicalChunk
from src.retriever import Retriever
from src.embedding_service import EmbeddingService
from src.chat_store import ChatStore, DocumentChunkModel


class DocumentIngestor:
    """文档入库器"""
    
    def __init__(self):
        self.retriever = Retriever()
        self.embedding_service = EmbeddingService()
        self.chat_store = ChatStore()
        self.chat_store.init_engine()
    
    async def ingest_chunks(
        self,
        chunks: Dict[str, List],
    ) -> Dict[str, int]:
        """
        入库分块结果（直接接收 process_document 的返回）
        """
        await self.chat_store.create_tables()
        
        db_chunks = []
        
        for chunk in chunks["l1_chunks"]:
            db_chunk = DocumentChunkModel(
                chunk_id=chunk.chunk_id,
                content=chunk.content,
                chunk_level=chunk.chunk_level.value,
                parent_id=None,
                child_ids=chunk.child_ids,
                extra_data=chunk.metadata,
                created_at=datetime.now(),
            )
            db_chunks.append(db_chunk)
        
        for chunk in chunks["l2_chunks"]:
            db_chunk = DocumentChunkModel(
                chunk_id=chunk.chunk_id,
                content=chunk.content,
                chunk_level=chunk.chunk_level.value,
                parent_id=chunk.parent_id,
                child_ids=chunk.child_ids,
                extra_data=chunk.metadata,
                created_at=datetime.now(),
            )
            db_chunks.append(db_chunk)
        
        await self.chat_store.save_document_chunks(db_chunks)
        
        l3_vectors = []
        l3_contents = []
        
        for chunk in chunks["l3_chunks"]:
            vectors = self.embedding_service.get_vectors(chunk.content)
            
            l3_vectors.append({
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "chunk_level": chunk.chunk_level.value,
                "parent_id": chunk.parent_id,
                "metadata": chunk.metadata,
                "dense_vector": vectors["dense"],
                "sparse_vector": vectors["sparse"],
            })
            l3_contents.append(chunk.content)
        
        self.retriever.collection.upsert(l3_vectors)
        
        for content in l3_contents:
            self.embedding_service.add_document_to_vocab(content)
        self.embedding_service.save_vocab()
        
        return {
            "l1_count": len(chunks["l1_chunks"]),
            "l2_count": len(chunks["l2_chunks"]),
            "l3_count": len(chunks["l3_chunks"]),
        }
    
    async def ingest_multiple_chunks(
        self,
        all_chunks: Dict[str, List],
    ) -> Dict[str, int]:
        """
        批量入库分块结果
        """
        db_chunks = []
        
        for chunk in all_chunks["l1_chunks"]:
            db_chunk = DocumentChunkModel(
                chunk_id=chunk.chunk_id,
                content=chunk.content,
                chunk_level=chunk.chunk_level.value,
                parent_id=None,
                child_ids=chunk.child_ids,
                extra_data=chunk.metadata,
                created_at=datetime.now(),
            )
            db_chunks.append(db_chunk)
        
        for chunk in all_chunks["l2_chunks"]:
            db_chunk = DocumentChunkModel(
                chunk_id=chunk.chunk_id,
                content=chunk.content,
                chunk_level=chunk.chunk_level.value,
                parent_id=chunk.parent_id,
                child_ids=chunk.child_ids,
                extra_data=chunk.metadata,
                created_at=datetime.now(),
            )
            db_chunks.append(db_chunk)
        
        await self.chat_store.save_document_chunks(db_chunks)
        
        l3_vectors = []
        l3_contents = []
        
        for chunk in all_chunks["l3_chunks"]:
            vectors = self.embedding_service.get_vectors(chunk.content)
            
            l3_vectors.append({
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "chunk_level": chunk.chunk_level.value,
                "parent_id": chunk.parent_id,
                "metadata": chunk.metadata,
                "dense_vector": vectors["dense"],
                "sparse_vector": vectors["sparse"],
            })
            l3_contents.append(chunk.content)
        
        self.retriever.collection.upsert(l3_vectors)
        
        for content in l3_contents:
            self.embedding_service.add_document_to_vocab(content)
        self.embedding_service.save_vocab()
        
        return {
            "l1_count": len(all_chunks["l1_chunks"]),
            "l2_count": len(all_chunks["l2_chunks"]),
            "l3_count": len(all_chunks["l3_chunks"]),
        }
    
    async def delete_document(self, document_id: str):
        """
        删除文档（从 Milvus、PostgreSQL、词表）
        """
        l3_chunks = self.retriever.collection.query(
            expr=f"metadata['document_id'] == '{document_id}'",
            output_fields=["chunk_id", "content", "parent_id", "metadata"],
        )
        
        if not l3_chunks:
            return
        
        l3_ids = [chunk["chunk_id"] for chunk in l3_chunks]
        delete_expr = f"chunk_id in {l3_ids}"
        self.retriever.collection.delete(delete_expr)
        
        for chunk in l3_chunks:
            self.embedding_service.remove_document_from_vocab(chunk["content"])
        self.embedding_service.save_vocab()
        
        parent_ids = set()
        for chunk in l3_chunks:
            if chunk.get("parent_id"):
                parent_ids.add(chunk["parent_id"])
        
        if parent_ids:
            await self.chat_store.delete_document_chunks(list(parent_ids))
    
    async def clear_collection(self):
        """
        清空集合（用于重新测试）
        """
        if utility.has_collection(self.retriever.collection_name):
            utility.drop_collection(self.retriever.collection_name, using="default")
        
        self.retriever.collection = self.retriever._get_or_create_collection()
        self.retriever.collection.load()
        
        self.embedding_service.vocab_manager.reset()
        
        await self.chat_store.create_tables()
        
        async with self.chat_store.async_session() as session:
            from sqlalchemy import text
            await session.execute(text("DELETE FROM document_chunks"))
            await session.execute(text("DELETE FROM chat_messages"))
            await session.execute(text("DELETE FROM chat_sessions"))
            await session.commit()
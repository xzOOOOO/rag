"""
检索结果融合模块

负责检索结果的处理和融合：
- 初次和二次检索结果的去重合并
- 从数据库获取父块并转换为 Pydantic 模型
"""
from typing import List, Dict

from src.models import RetrievalResult, HierarchicalChunk, ChunkLevel
from src.chat_store import ChatStore
from src.logger import setup_logger

logger = setup_logger("rag.merger")


def merge_retrieval_results(
    initial_results: List[RetrievalResult],
    expanded_results: List[RetrievalResult],
) -> List[RetrievalResult]:
    """
    合并两次检索的结果
    按 chunk_id 去重，同 ID 取更高 score，最终按 score 降序排列。
    """
    seen: Dict[str, RetrievalResult] = {}
    for result in initial_results:
        if result.chunk_id not in seen:
            seen[result.chunk_id] = result
    
    for result in expanded_results:
        if result.chunk_id in seen:
            existing = seen[result.chunk_id]
            if result.score > existing.score:
                seen[result.chunk_id] = result
        else:
            seen[result.chunk_id] = result
    
    merged = sorted(seen.values(), key=lambda r: r.score, reverse=True)
    return merged


async def get_parent_chunks(chat_store: ChatStore, user_id: str, chunk_ids: List[str]) -> Dict[str, HierarchicalChunk]:
    """
    从数据库获取父块并转换为 HierarchicalChunk
    将 ORM 模型转换为 Pydantic 模型，供 Auto-merger 使用。
    """
    if not chunk_ids:
        return {}
    
    orm_chunks = await chat_store.get_parent_chunks(user_id, chunk_ids)
    
    pydantic_chunks = {}
    for chunk_id, orm_chunk in orm_chunks.items():
        pydantic_chunks[chunk_id] = HierarchicalChunk(
            chunk_id=orm_chunk.chunk_id,
            content=orm_chunk.content,
            chunk_level=ChunkLevel(orm_chunk.chunk_level),
            parent_id=orm_chunk.parent_id,
            child_ids=orm_chunk.child_ids or [],
            metadata=orm_chunk.extra_data or {},
        )
    
    return pydantic_chunks

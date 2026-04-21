"""
文档处理器模块

本模块负责文档的分层分块处理，实现三层分块策略：
- L1: 大块（父块），用于提供完整上下文
- L2: 中块（父块），用于 auto-merging 逻辑
- L3: 小块（叶子块），用于向量检索

使用 LangChain 的 RecursiveCharacterTextSplitter 进行递归字符分块
"""
import uuid
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.models import DocumentChunk, ChunkLevel, HierarchicalChunk
from src.config import settings


class DocumentProcessor:
    """
    文档处理器：分层分块 L1 -> L2 -> L3
    
    实现三层分块策略，将文档递归地分为不同粒度的块：
    - L1: 大块（2000 字符），提供完整上下文
    - L2: 中块（1000 字符），用于 auto-merging
    - L3: 小块（500 字符），用于向量检索
    
    分块特点：
    - 使用不同的分隔符优先级，尽量在语义完整处切分
    - L1/L2/L3 使用不同的 chunk_size 和 chunk_overlap
    - 维护父子关系，支持后续的 auto-merging 操作
    """
    
    def __init__(self):
        """
        初始化 DocumentProcessor
        
        创建三个层级的文本分割器，每个层级配置不同的：
        - chunk_size: 块大小（字符数）
        - chunk_overlap: 块重叠大小（字符数）
        - separators: 分隔符优先级列表（从粗到细）
        
        注意：
        - 分隔符列表按优先级排序，优先在高级别分隔符处切分
        - L1 使用更粗的分隔符（\n\n\n），L3 使用更细的分隔符（\n）
        """
        self.splitters = {
            "l1": RecursiveCharacterTextSplitter(
                chunk_size=settings.CHUNK_SIZES["l1"]["chunk_size"],
                chunk_overlap=settings.CHUNK_SIZES["l1"]["chunk_overlap"],
                separators=["\n\n\n", "\n\n", "\n", "。", "！", "？", "；", "，", " "],
            ),
            "l2": RecursiveCharacterTextSplitter(
                chunk_size=settings.CHUNK_SIZES["l2"]["chunk_size"],
                chunk_overlap=settings.CHUNK_SIZES["l2"]["chunk_overlap"],
                separators=["\n\n", "\n", "。", "！", "？", "；", "，", " "],
            ),
            "l3": RecursiveCharacterTextSplitter(
                chunk_size=settings.CHUNK_SIZES["l3"]["chunk_size"],
                chunk_overlap=settings.CHUNK_SIZES["l3"]["chunk_overlap"],
                separators=["\n", "。", "！", "？", "；", "，", " "],
            ),
        }
    
    def process_document(self, text: str, metadata: Dict[str, Any] = None) -> Dict[str, List]:
        """
        处理单个文档，生成三层分块结构
        
        将文档递归地分为 L1 -> L2 -> L3 三层，并维护父子关系。
        分块流程：
        1. 将文档分为 L1 大块
        2. 将每个 L1 块分为 L2 中块
        3. 将每个 L2 块分为 L3 小块
        
        Args:
            text: 文档完整文本内容
            metadata: 文档元数据，如文件名、文档 ID 等
        
        Returns:
            字典，包含三层分块结果：
            {
                "l1_chunks": [HierarchicalChunk, ...],  # L1 父块列表
                "l2_chunks": [HierarchicalChunk, ...],  # L2 父块列表
                "l3_chunks": [DocumentChunk, ...]       # L3 叶子块列表
            }
        
        注意：
        - 每个块都有唯一的 chunk_id（UUID）
        - L2 的 parent_id 指向 L1，L3 的 parent_id 指向 L2
        - L1/L2 块维护 child_ids 列表，用于追踪子块
        """
        metadata = metadata or {}
        
        # 第一层：L1 大块
        l1_docs = self.splitters["l1"].split_text(text)
        l1_chunks = []
        l2_chunks = []
        l3_chunks = []
        
        for l1_doc in l1_docs:
            l1_id = str(uuid.uuid4())
            l1_meta = {**metadata, "chunk_level": "l1"}
            
            l1_chunk = HierarchicalChunk(
                chunk_id=l1_id,
                content=l1_doc,
                chunk_level=ChunkLevel.L1,
                parent_id=None,
                child_ids=[],
                metadata=l1_meta,
            )
            l1_chunks.append(l1_chunk)
            
            # 第二层：L2 中块（从 L1 分割）
            l2_docs = self.splitters["l2"].split_text(l1_doc)
            for l2_doc in l2_docs:
                l2_id = str(uuid.uuid4())
                l2_meta = {**metadata, "chunk_level": "l2"}
                
                l2_chunk = HierarchicalChunk(
                    chunk_id=l2_id,
                    content=l2_doc,
                    chunk_level=ChunkLevel.L2,
                    parent_id=l1_id,
                    child_ids=[],
                    metadata=l2_meta,
                )
                l2_chunks.append(l2_chunk)
                l1_chunk.child_ids.append(l2_id)
                
                # 第三层：L3 小块（从 L2 分割）
                l3_docs = self.splitters["l3"].split_text(l2_doc)
                for l3_doc in l3_docs:
                    l3_id = str(uuid.uuid4())
                    l3_meta = {**metadata, "chunk_level": "l3", "parent_l2_id": l2_id, "parent_l1_id": l1_id}
                    
                    l3_chunk = DocumentChunk(
                        chunk_id=l3_id,
                        content=l3_doc,
                        chunk_level=ChunkLevel.L3,
                        parent_id=l2_id,
                        metadata=l3_meta,
                    )
                    l3_chunks.append(l3_chunk)
                    l2_chunk.child_ids.append(l3_id)
        
        return {
            "l1_chunks": l1_chunks,
            "l2_chunks": l2_chunks,
            "l3_chunks": l3_chunks,
        }
    
    def process_multiple_documents(self, documents: List[Dict[str, Any]]) -> Dict[str, List]:
        """
        处理多个文档
        
        批量处理多个文档，合并所有文档的三层分块结果。
        适合在批量入库时调用。
        
        Args:
            documents: 文档列表，每个元素格式为：
                      {"text": "文档内容", "metadata": {"filename": "...", ...}}
        
        Returns:
            合并后的三层分块结果：
            {
                "l1_chunks": [HierarchicalChunk, ...],  # 所有文档的 L1 块
                "l2_chunks": [HierarchicalChunk, ...],  # 所有文档的 L2 块
                "l3_chunks": [DocumentChunk, ...]       # 所有文档的 L3 块
            }
        
        注意：
        - 每个文档独立处理，块 ID 不会冲突
        - 返回的列表是所有文档分块的简单合并
        """
        all_l1 = []
        all_l2 = []
        all_l3 = []
        
        for doc in documents:
            result = self.process_document(doc["text"], doc.get("metadata", {}))
            all_l1.extend(result["l1_chunks"])
            all_l2.extend(result["l2_chunks"])
            all_l3.extend(result["l3_chunks"])
        
        return {
            "l1_chunks": all_l1,
            "l2_chunks": all_l2,
            "l3_chunks": all_l3,
        }
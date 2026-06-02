"""
文档处理器模块

本模块负责文档的分层分块处理，实现三层分块策略：
- L1: 大块（父块），用于提供完整上下文
- L2: 中块（父块），用于 auto-merging 逻辑
- L3: 小块（叶子块），用于向量检索

使用 LangChain 的 RecursiveCharacterTextSplitter 进行递归字符分块
"""
import hashlib
import os
from pathlib import Path
from typing import List, Dict, Any, Union
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, UnstructuredPDFLoader, UnstructuredWordDocumentLoader, UnstructuredMarkdownLoader
from langchain_core.documents import Document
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
    
    def _generate_doc_id(self, file_path: Union[str, Path]) -> str:
        file_path = Path(file_path)
        stem = file_path.stem
        return hashlib.md5(stem.encode("utf-8")).hexdigest()[:12]
    
    def load(self, file_path: Union[str, Path]) -> List[Document]:
        """
        从文件加载文档内容
        
        支持的文件格式：
        - .txt: 纯文本文件
        - .pdf: PDF 文档
        - .docx: Word 文档
        - .md: Markdown 文件
        
        Args:
            file_path: 文件路径（字符串或 Path 对象）
        
        Returns:
            Document 对象列表（来自 langchain_core.documents）
        
        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 不支持的文件格式
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在：{file_path}")
        
        file_ext = file_path.suffix.lower()
        
        if file_ext == ".txt":
            return TextLoader(
                file_path,
                encoding="utf8"
            ).load()
        elif file_ext == ".pdf":
            return UnstructuredPDFLoader(
                file_path,
                mode="elements",  # 元素模式
                strategy="hi_res",  # 高分辨率策略
                # strategy="fast",
                languages=["eng", "chi_sim"],  # 支持的语言：英文和简体中文
            ).load()
        elif file_ext == ".docx":
            return UnstructuredWordDocumentLoader(
                file_path,
            ).load()
        elif file_ext == ".md":
            return UnstructuredMarkdownLoader(
                file_path,
            ).load()
        else:
            raise ValueError(f"不支持的文件格式：{file_ext}，支持的格式：.txt, .pdf, .docx, .md")
    
    
    def process_document(self, file_path: Union[str, Path], metadata: Dict[str, Any] = None) -> Dict[str, List]:
        """
        处理单个文档，生成三层分块结构
        
        将文档递归地分为 L1 -> L2 -> L3 三层，并维护父子关系。
        分块流程：
        1. 将文档分为 L1 大块
        2. 将每个 L1 块分为 L2 中块
        3. 将每个 L2 块分为 L3 小块
        
        Args:
            file_path: 文档文件路径（字符串或 Path 对象）
            metadata: 文档元数据，如文件名、文档 ID 等
        
        Returns:
            字典，包含三层分块结果：
            {
                "l1_chunks": [HierarchicalChunk, ...],  # L1 父块列表
                "l2_chunks": [HierarchicalChunk, ...],  # L2 父块列表
                "l3_chunks": [DocumentChunk, ...]       # L3 叶子块列表
            }
        
        注意：
        - chunk_id 格式：{doc_id}_L1_{n} / {doc_id}_L1_{n}_L2_{m} / {doc_id}_L1_{n}_L2_{m}_L3_{k}
        - doc_id 由文件名生成（MD5 前 12 位）
        - L2 的 parent_id 指向 L1，L3 的 parent_id 指向 L2
        - L1/L2 块维护 child_ids 列表，用于追踪子块
        """
        # 从文件加载文档
        docs = self.load(file_path)
        
        # 合并所有文档内容为完整文本
        text = "\n\n".join([doc.page_content for doc in docs])
        
        # 如果没有提供元数据，从文件路径中提取
        if metadata is None:
            metadata = {"filename": Path(file_path).name}
        else:
            metadata = dict(metadata)
        
        # 生成文档 ID；上传接口会传入随机 document_id，避免不同用户或同名文件冲突。
        doc_id = metadata.get("document_id") or metadata.get("doc_id") or self._generate_doc_id(file_path)
        metadata.pop("doc_id", None)
        metadata = {**metadata, "document_id": doc_id}
        
        # 第一层：L1 大块
        l1_docs = self.splitters["l1"].split_text(text)
        l1_chunks = []
        l2_chunks = []
        l3_chunks = []
        
        for l1_idx, l1_doc in enumerate(l1_docs, start=1):
            l1_id = f"{doc_id}_L1_{l1_idx}"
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
            for l2_idx, l2_doc in enumerate(l2_docs, start=1):
                l2_id = f"{doc_id}_L1_{l1_idx}_L2_{l2_idx}"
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
                for l3_idx, l3_doc in enumerate(l3_docs, start=1):
                    l3_id = f"{doc_id}_L1_{l1_idx}_L2_{l2_idx}_L3_{l3_idx}"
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
    
    def process_multiple_documents(self, file_paths: List[Union[str, Path]], metadata_list: List[Dict[str, Any]] = None) -> Dict[str, List]:
        """
        处理多个文档
        
        批量处理多个文档，合并所有文档的三层分块结果。
        适合在批量入库时调用。
        
        Args:
            file_paths: 文档文件路径列表
            metadata_list: 文档元数据列表（可选），每个元素对应一个文件的元数据
        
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
        
        for i, file_path in enumerate(file_paths):
            metadata = metadata_list[i] if metadata_list else None
            result = self.process_document(file_path, metadata)
            all_l1.extend(result["l1_chunks"])
            all_l2.extend(result["l2_chunks"])
            all_l3.extend(result["l3_chunks"])
        
        return {
            "l1_chunks": all_l1,
            "l2_chunks": all_l2,
            "l3_chunks": all_l3,
        }

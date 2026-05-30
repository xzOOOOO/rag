"""
Embedding 和 BM25 向量服务模块

本模块提供文本向量化功能，包括：
- Dense 向量（语义向量）：使用 OpenAI 兼容的 Embedding API
- Sparse 向量（关键词向量）：使用 BM25 算法

支持单条和批量处理，用于 Milvus 向量数据库的混合检索
"""
import os
from typing import List, Dict, Optional
from openai import OpenAI
from src.config import settings
from src.vocab import VocabManager


class EmbeddingService:
    """
    Embedding 和 BM25 服务类
    
    提供文本向量化功能，支持：
    - Dense 向量生成（语义向量，使用 OpenAI 兼容 API）
    - Sparse 向量生成（关键词向量，使用 BM25 算法）
    - 批量处理功能
    - BM25 词表管理
    
    注意：
    - Dense 向量用于语义相似度检索
    - Sparse 向量用于关键词匹配检索
    - 两者结合实现混合检索（Hybrid Search）
    """
    
    def __init__(self):
        """
        初始化 EmbeddingService
        
        创建 Embedding 客户端和 BM25 词表管理器
        使用 DashScope API 密钥和配置的 Embedding 服务 URL
        """
        self.embedding_client = OpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=settings.EMBEDDING_BASE_URL
        )
        self.vocab_manager = VocabManager()
    
    def get_dense_embedding(self, text: str) -> List[float]:
        """
        获取单条文本的 Dense 向量（语义向量）
        
        使用 OpenAI 兼容的 Embedding API 将文本转换为固定维度的密集向量。
        该向量捕捉文本的语义信息，用于语义相似度检索。
        
        Args:
            text: 输入文本字符串
        
        Returns:
            向量列表，维度由 EMBEDDING_DIMENSION 配置决定
        
        注意：
        - 该方法是同步调用，会阻塞直到 API 返回
        - 对于长文本，自动截断到 API 允许的最大长度
        """
        if len(text) > 2048:
            text = text[:2048]
        response = self.embedding_client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=text,
            dimensions=settings.EMBEDDING_DIMENSION,
            encoding_format="float"
        )
        return response.data[0].embedding
    
    def get_dense_embeddings(self, texts: List[str], batch_size: int = 10) -> List[List[float]]:
        """
        批量获取多条文本的 Dense 向量
        
        一次性处理多个文本，提高 API 调用效率。
        适合在文档入库时批量处理。
        
        Args:
            texts: 文本字符串列表
            batch_size: 每批处理的文本数量，默认为 10
        
        Returns:
            向量列表的列表，每个元素对应一个输入文本的向量
        
        注意：
        - 批量处理比逐个调用更高效
        - 注意 API 的批量调用限制和 token 限制
        """
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.embedding_client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=batch,
                dimensions=settings.EMBEDDING_DIMENSION,
                encoding_format="float"
            )
            all_embeddings.extend([item.embedding for item in response.data])
        return all_embeddings
    
    def get_sparse_vector(self, text: str) -> Dict[str, float]:
        """
        获取文本的 BM25 稀疏向量（关键词向量）
        
        使用 BM25 算法计算文本中每个词的权重，生成稀疏向量。
        该向量捕捉文本的关键词信息，用于关键词匹配检索。
        
        Args:
            text: 输入文本字符串
        
        Returns:
            字典格式 {词: BM25分数, ...}，只包含文本中出现的词
        
        注意：
        - 稀疏向量只包含非零元素，节省存储空间
        - BM25 分数综合考虑词频和逆文档频率
        """
        return self.vocab_manager.get_sparse_vector(text)
    
    def add_document_to_vocab(self, text: str):
        """
        添加单条文档内容到 BM25 词表
        
        更新词表的文档频率（DF）和文档长度统计，用于后续 BM25 计算。
        在文档入库时调用此方法。
        
        Args:
            text: 文档内容字符串
        """
        self.vocab_manager.add_document(text)
    
    def add_documents_to_vocab(self, texts: List[str]):
        """
        批量添加多条文档内容到词表
        
        适合在批量入库时调用，提高效率。
        
        Args:
            texts: 文档内容字符串列表
        """
        for text in texts:
            self.vocab_manager.add_document(text)
    
    def remove_document_from_vocab(self, text: str):
        """
        从词表中删除文档
        
        更新词表的文档频率和文档长度统计。
        在文档删除时调用，保持词表准确性。
        
        Args:
            text: 要删除的文档内容
        """
        self.vocab_manager.remove_document(text)
    
    def save_vocab(self):
        """
        保存词表到文件
        
        将当前词表状态（词汇、文档频率、文档长度等）持久化到 JSON 文件。
        在文档入库或删除后调用，确保词表不丢失。
        """
        self.vocab_manager.save_vocab()
    
    def load_vocab(self):
        """
        从文件加载词表
        
        从 JSON 文件恢复词表状态。
        在服务启动时调用，避免重新构建词表。
        """
        self.vocab_manager._load_vocab()
    
    def get_vectors(self, text: str) -> Dict:
        """
        同时获取文本的 Dense 和 Sparse 向量
        
        便捷方法，一次性生成两种向量，用于混合检索。
        
        Args:
            text: 输入文本字符串
        
        Returns:
            字典 {"dense": [...], "sparse": {...}}
            - dense: Dense 向量列表
            - sparse: Milvus 兼容的 Sparse 向量字典（整数索引 -> 分数）
        """
        return {
            "dense": self.get_dense_embedding(text),
            "sparse": self.vocab_manager.get_milvus_sparse_vector(text),
        }
    
    def get_vectors_batch(self, texts: List[str]) -> List[Dict]:
        """
        批量获取多条文本的 Dense + Sparse 向量
        
        适合在文档入库时批量处理，提高效率。
        
        Args:
            texts: 文本字符串列表
        
        Returns:
            字典列表 [{"dense": [...], "sparse": {...}}, ...]
            每个元素对应一个输入文本的向量对
        """
        dense_vectors = self.get_dense_embeddings(texts)
        sparse_vectors = [self.get_sparse_vector(text) for text in texts]
        
        return [
            {"dense": d, "sparse": s}
            for d, s in zip(dense_vectors, sparse_vectors)
        ]
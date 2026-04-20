import os
from typing import List, Dict, Optional
from openai import OpenAI
from src.config import settings
from src.vocab import VocabManager


class EmbeddingService:
    """Embedding 和 BM25 服务"""
    
    def __init__(self):
        self.embedding_client = OpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=settings.EMBEDDING_BASE_URL
        )
        self.vocab_manager = VocabManager()
    
    def get_dense_embedding(self, text: str) -> List[float]:
        """
        获取 Dense 向量（OpenAI Embedding）
        
        Args:
            text: 输入文本
        
        Returns:
            向量列表
        """
        response = self.embedding_client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=text,
            dimensions=settings.EMBEDDING_DIMENSION,
            encoding_format="float"
        )
        return response.data[0].embedding
    
    def get_dense_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        批量获取 Dense 向量
        
        Args:
            texts: 文本列表
        
        Returns:
            向量列表的列表
        """
        response = self.embedding_client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=texts,
            dimensions=settings.EMBEDDING_DIMENSION,
            encoding_format="float"
        )
        return [item.embedding for item in response.data]
    
    def get_sparse_vector(self, text: str) -> Dict[str, float]:
        """
        获取 BM25 稀疏向量
        
        Args:
            text: 输入文本
        
        Returns:
            {词: BM25分数, ...}
        """
        return self.vocab_manager.get_sparse_vector(text)
    
    def add_document_to_vocab(self, text: str):
        """
        添加文档到 BM25 词表
        
        Args:
            text: 文档内容
        """
        self.vocab_manager.add_document(text)
    
    def add_documents_to_vocab(self, texts: List[str]):
        """批量添加文档到词表"""
        for text in texts:
            self.vocab_manager.add_document(text)
    
    def remove_document_from_vocab(self, text: str):
        """从词表删除文档"""
        self.vocab_manager.remove_document(text)
    
    def save_vocab(self):
        """保存词表"""
        self.vocab_manager.save_vocab()
    
    def load_vocab(self):
        """加载词表"""
        self.vocab_manager._load_vocab()
    
    def get_vectors(self, text: str) -> Dict:
        """
        同时获取 Dense 和 Sparse 向量
        
        Args:
            text: 输入文本
        
        Returns:
            {"dense": [...], "sparse": {...}}
        """
        return {
            "dense": self.get_dense_embedding(text),
            "sparse": self.vocab_manager.get_milvus_sparse_vector(text),
        }
    
    def get_vectors_batch(self, texts: List[str]) -> List[Dict]:
        """
        批量获取 Dense + Sparse 向量
        
        Args:
            texts: 文本列表
        
        Returns:
            [{"dense": [...], "sparse": {...}}, ...]
        """
        dense_vectors = self.get_dense_embeddings(texts)
        sparse_vectors = [self.get_sparse_vector(text) for text in texts]
        
        return [
            {"dense": d, "sparse": s}
            for d, s in zip(dense_vectors, sparse_vectors)
        ]
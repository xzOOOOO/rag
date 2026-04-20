import os
import jieba
import json
import math
from typing import List, Dict, Optional
from collections import defaultdict
from src.config import settings


class VocabManager:
    """BM25 词表管理器"""
    
    def __init__(self):
        self.vocab_path = settings.VOCAB_PATH
        self.vocab: Dict[str, int] = {}  # 词 -> 文档频率 (DF)
        self.total_docs: int = 0
        self.avgdl: float = 0.0  # 平均文档长度
        self.doc_lengths: List[int] = []
        self._load_vocab()
    
    def _load_vocab(self):
        """加载词表"""
        try:
            with open(self.vocab_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.vocab = data.get("vocab", {})
                self.total_docs = data.get("total_docs", 0)
                self.doc_lengths = data.get("doc_lengths", [])
                self.avgdl = data.get("avgdl", 0.0)
        except FileNotFoundError:
            self.vocab = {}
            self.total_docs = 0
            self.doc_lengths = []
            self.avgdl = 0.0
    
    def save_vocab(self):
        """保存词表"""
        data = {
            "vocab": self.vocab,
            "total_docs": self.total_docs,
            "doc_lengths": self.doc_lengths,
            "avgdl": self.avgdl,
        }
        os.makedirs(os.path.dirname(self.vocab_path), exist_ok=True)
        with open(self.vocab_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def tokenize(self, text: str) -> List[str]:
        """分词"""
        return list(jieba.cut_for_search(text))
    
    def add_document(self, text: str):
        """
        添加文档到词表，更新 DF 和文档长度
        
        Args:
            text: 文档内容
        """
        tokens = self.tokenize(text)
        self.doc_lengths.append(len(tokens))
        
        unique_tokens = set(tokens)
        for token in unique_tokens:
            self.vocab[token] = self.vocab.get(token, 0) + 1
        
        self.total_docs += 1
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
    
    def add_documents(self, texts: List[str]):
        """批量添加文档"""
        for text in texts:
            self.add_document(text)
    
    def remove_document(self, text: str, index: Optional[int] = None):
        """
        从词表中删除文档，更新 DF 和文档长度
        
        Args:
            text: 文档内容
            index: 文档在 doc_lengths 中的索引（如果已知）
        """
        tokens = self.tokenize(text)
        unique_tokens = set(tokens)
        
        for token in unique_tokens:
            if token in self.vocab:
                self.vocab[token] -= 1
                if self.vocab[token] <= 0:
                    del self.vocab[token]
        
        if index is not None and 0 <= index < len(self.doc_lengths):
            self.doc_lengths.pop(index)
        elif self.doc_lengths:
            self.doc_lengths.pop()
        
        self.total_docs = max(0, self.total_docs - 1)
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
    
    def remove_documents(self, texts: List[str], indices: Optional[List[int]] = None):
        """批量删除文档"""
        if indices is None:
            indices = list(range(len(texts)))
        
        for text in texts:
            self.remove_document(text)
    
    def get_sparse_vector(self, text: str) -> Dict[str, float]:
        """
        计算文本的 BM25 稀疏向量
        
        Returns:
            {词: BM25分数, ...}
        """
        tokens = self.tokenize(text)
        token_freq = defaultdict(int)
        for token in tokens:
            token_freq[token] += 1
        
        k1 = 1.2
        b = 0.75
        sparse_vector = {}
        
        doc_len = len(tokens)
        
        if self.avgdl == 0:
            avgdl = 1.0
        else:
            avgdl = self.avgdl
        
        for token, freq in token_freq.items():
            df = self.vocab.get(token, 0)
            idf = math.log(1 + (self.total_docs - df + 0.5) / (df + 0.5))
            
            tf_part = (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * doc_len / avgdl))
            
            sparse_vector[token] = idf * tf_part
        
        return sparse_vector
    
    def get_milvus_sparse_vector(self, text: str) -> Dict[int, float]:
        """
        计算 Milvus 兼容的 BM25 稀疏向量（整数索引 -> 分数）
        
        Returns:
            {词索引: BM25分数, ...}
        """
        str_sparse = self.get_sparse_vector(text)
        
        vocab_to_index = {token: idx for idx, token in enumerate(self.vocab.keys())}
        
        milvus_sparse = {}
        for token, score in str_sparse.items():
            if token in vocab_to_index:
                milvus_sparse[vocab_to_index[token]] = score
        
        return milvus_sparse
    
    def get_vocab_size(self) -> int:
        """获取词表大小"""
        return len(self.vocab)
    
    def get_top_k_words(self, k: int = 100) -> List[tuple]:
        """获取最高频的 K 个词"""
        sorted_vocab = sorted(self.vocab.items(), key=lambda x: x[1], reverse=True)
        return sorted_vocab[:k]
    
    def reset(self):
        """重置词表"""
        self.vocab = {}
        self.total_docs = 0
        self.doc_lengths = []
        self.avgdl = 0.0
        self.save_vocab()
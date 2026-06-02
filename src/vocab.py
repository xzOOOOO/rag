"""
BM25 词表管理器模块

本模块实现 BM25 算法所需的词表管理功能，包括：
- 文档分词（使用 jieba）
- 词频统计和文档频率计算
- BM25 稀疏向量计算
- 词表持久化（JSON 文件）

用于支持 Milvus 的 Sparse Vector 检索
"""
import os
import jieba
import json
import math
import re
from pathlib import Path
from typing import List, Dict, Optional
from collections import defaultdict, Counter
from src.config import settings


class VocabManager:
    """
    BM25 词表管理器
    
    管理 BM25 算法所需的词表和统计信息，包括：
    - 词汇表（词 -> 文档频率）
    - 文档总数
    - 文档长度列表
    - 平均文档长度
    
    支持文档的添加、删除和 BM25 向量计算。
    词表可以持久化到 JSON 文件。
    """
    
    def __init__(self, user_id: Optional[str] = None, vocab_path: Optional[str] = None):
        """
        初始化 VocabManager

        Args:
            user_id: 用户隔离字段，每个用户有独立的词表文件
            vocab_path: 自定义词表路径（可选）

        注意：
        - 默认词表路径按用户生成，如 data/vocab/alice.json
        - 默认用户会同时尝试加载旧版全局词表（兼容升级）
        """
        self.user_id = user_id or settings.DEFAULT_USER_ID
        # 用户隔离：按用户生成独立的词表文件路径
        self.vocab_path = vocab_path or self._resolve_vocab_path(self.user_id)
        self.legacy_vocab_path = settings.VOCAB_PATH
        self.vocab: Dict[str, int] = {}  # 词 -> 文档频率 (DF) 每个词在多少文档中出现
        self.total_docs: int = 0
        self.avgdl: float = 0.0  # 平均文档长度
        self.doc_lengths: List[int] = []
        self.doc_tokens: List[List[str]] = []  # 保存每个文档的分词结果，用于构建索引时计算 BM25
        self._load_vocab()

    @staticmethod
    def safe_user_id(user_id: Optional[str]) -> str:
        """将 user_id 转为可安全用于文件名的形式（替换非法字符为下划线，限制长度 128）。"""
        raw = (user_id or settings.DEFAULT_USER_ID).strip()
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", raw)
        return (safe[:128] or settings.DEFAULT_USER_ID)

    @classmethod
    def _resolve_vocab_path(cls, user_id: str) -> str:
        """
        用户隔离：按用户生成独立的词表文件路径。

        例如：
        - VOCAB_PATH=data/vocab.json → 用户词表保存到 data/vocab/{user}.json
        - VOCAB_PATH 指向目录 → 直接保存到该目录下 {user}.json
        """
        base = Path(settings.VOCAB_PATH)
        vocab_dir = base.with_suffix("") if base.suffix else base
        return str(vocab_dir / f"{cls.safe_user_id(user_id)}.json")
    
    def _load_vocab(self):
        """
        从文件加载词表

        尝试从 JSON 文件加载词表数据。
        如果文件不存在，初始化为空词表。

        注意：
        - 该方法在初始化时自动调用
        - 文件不存在时不会报错，而是初始化为空状态
        - 默认用户会同时尝试加载旧版全局词表（兼容升级）
        """
        load_paths = [self.vocab_path]
        # 用户隔离：默认用户同时尝试加载旧版全局词表（兼容升级）
        if self.user_id == settings.DEFAULT_USER_ID and self.legacy_vocab_path != self.vocab_path:
            load_paths.append(self.legacy_vocab_path)

        for path in load_paths:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.vocab = data.get("vocab", {})
                    self.total_docs = data.get("total_docs", 0)
                    self.doc_lengths = data.get("doc_lengths", [])
                    self.avgdl = data.get("avgdl", 0.0)
                    self.doc_tokens = data.get("doc_tokens", [])
                    return
            except FileNotFoundError:
                continue

        self.vocab = {}
        self.total_docs = 0
        self.doc_lengths = []
        self.avgdl = 0.0
        self.doc_tokens = []
    
    def save_vocab(self):
        """
        保存词表到文件
        
        将当前词表状态持久化到 JSON 文件。
        包括词汇、文档总数、文档长度列表和平均文档长度。
        
        注意：
        - 会自动创建目录（如果不存在）
        - 使用 UTF-8 编码和格式化输出
        """
        data = {
            "vocab": self.vocab,
            "total_docs": self.total_docs,
            "doc_lengths": self.doc_lengths,
            "avgdl": self.avgdl,
            "doc_tokens": self.doc_tokens,
        }
        os.makedirs(os.path.dirname(self.vocab_path), exist_ok=True)
        with open(self.vocab_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def tokenize(self, text: str) -> List[str]:
        """
        对文本进行分词
        
        使用 jieba 的搜索模式分词，适合 BM25 检索。
        搜索模式会生成更多的词，提高召回率。
        
        Args:
            text: 待分词的文本
        
        Returns:
            分词后的词列表
        """
        return list(jieba.cut_for_search(text))
    
    def add_document(self, text: str):
        """
        添加文档到词表，更新 DF 和文档长度
        
        对文档分词后，更新词表中每个词的文档频率，
        并更新文档长度统计。
        
        Args:
            text: 文档内容
        
        注意：
        - 只统计唯一词的出现（使用 set 去重）
        - 会自动更新平均文档长度
        - 保存文档分词结果用于后续构建索引时计算 BM25
        """
        tokens = self.tokenize(text)
        self.doc_lengths.append(len(tokens))
        self.doc_tokens.append(tokens)
        
        unique_tokens = set(tokens)
        for token in unique_tokens:
            self.vocab[token] = self.vocab.get(token, 0) + 1
        
        self.total_docs += 1
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
    
    def add_documents(self, texts: List[str]):
        """
        批量添加文档到词表
        
        Args:
            texts: 文档内容列表
        """
        for text in texts:
            self.add_document(text)
    
    def remove_document(self, text: str, index: Optional[int] = None):
        """
        从词表中删除文档，更新 DF 和文档长度
        
        对文档分词后，减少词表中对应词的文档频率，
        并更新文档长度统计。
        
        Args:
            text: 文档内容
            index: 文档在 doc_lengths 中的索引（如果已知）
        
        注意：
        - 如果词的 DF 降为 0，会从词表中删除该词
        - 如果未提供 index，默认删除最后一个文档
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
            self.doc_tokens.pop(index)
        elif self.doc_lengths:
            self.doc_lengths.pop()
            self.doc_tokens.pop()
        
        self.total_docs = max(0, self.total_docs - 1)
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
    
    def remove_documents(self, texts: List[str], indices: Optional[List[int]] = None):
        """
        批量删除文档
        
        Args:
            texts: 文档内容列表
            indices: 文档索引列表（可选）
        """
        if indices is None:
            indices = list(range(len(texts)))
        
        for text in texts:
            self.remove_document(text)
    
    def _compute_idf(self, token: str) -> float:
        """计算单个词的 IDF 值"""
        df = self.vocab.get(token, 0)
        return math.log(1 + (self.total_docs - df + 0.5) / (df + 0.5))
    
    def get_doc_sparse_vector(self, tokens: List[str], doc_len: int) -> Dict[str, float]:
        """
        计算文档的 BM25 稀疏向量（用于构建索引）
        
        使用 BM25 公式计算文档中每个词的权重：
        BM25 = IDF * (TF * (k1 + 1)) / (TF + k1 * (1 - b + b * doc_len / avgdl))
        
        Args:
            tokens: 文档分词结果
            doc_len: 该文档的长度
        
        Returns:
            BM25 稀疏向量字典 {词: BM25分数, ...}
        """
        token_freq = Counter(tokens)
        k1 = 1.2
        b = 0.75
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        
        sparse_vector = {}
        for token, freq in token_freq.items():
            idf = self._compute_idf(token)
            tf_part = (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * doc_len / avgdl))
            sparse_vector[token] = idf * tf_part
        
        return sparse_vector
    
    def get_query_sparse_vector(self, text: str) -> Dict[str, float]:
        """
        计算查询的 BM25 稀疏向量（用于召回检索）
        
        查询通常不做长度归一化，直接用 IDF * TF。
        
        Args:
            text: 查询文本
        
        Returns:
            BM25 稀疏向量字典 {词: BM25分数, ...}
        """
        tokens = self.tokenize(text)
        token_freq = Counter(tokens)
        
        sparse_vector = {}
        for token, freq in token_freq.items():
            idf = self._compute_idf(token)
            sparse_vector[token] = idf * freq
        
        return sparse_vector
    
    def get_sparse_vector(self, text: str) -> Dict[str, float]:
        """
        计算文本的 BM25 稀疏向量（兼容旧接口，默认按查询方式计算）
        
        建议新代码明确使用 get_doc_sparse_vector 或 get_query_sparse_vector。
        
        Args:
            text: 输入文本
        
        Returns:
            BM25 稀疏向量字典 {词: BM25分数, ...}
        """
        return self.get_query_sparse_vector(text)
    
    def get_doc_milvus_sparse_vector(self, tokens: List[str], doc_len: int) -> Dict[int, float]:
        """
        计算 Milvus 兼容的文档 BM25 稀疏向量（整数索引 -> 分数）
        
        Args:
            tokens: 文档分词结果
            doc_len: 该文档的长度
        
        Returns:
            Milvus 兼容的稀疏向量字典 {词索引: BM25分数, ...}
        """
        str_sparse = self.get_doc_sparse_vector(tokens, doc_len)
        vocab_to_index = {token: idx for idx, token in enumerate(self.vocab.keys())}
        
        milvus_sparse = {}
        for token, score in str_sparse.items():
            if token in vocab_to_index:
                milvus_sparse[vocab_to_index[token]] = score
        
        return milvus_sparse
    
    def get_query_milvus_sparse_vector(self, text: str) -> Dict[int, float]:
        """
        计算 Milvus 兼容的查询 BM25 稀疏向量（整数索引 -> 分数）
        
        Args:
            text: 查询文本
        
        Returns:
            Milvus 兼容的稀疏向量字典 {词索引: BM25分数, ...}
        """
        str_sparse = self.get_query_sparse_vector(text)
        vocab_to_index = {token: idx for idx, token in enumerate(self.vocab.keys())}
        
        milvus_sparse = {}
        for token, score in str_sparse.items():
            if token in vocab_to_index:
                milvus_sparse[vocab_to_index[token]] = score
        
        return milvus_sparse
    
    def get_milvus_sparse_vector(self, text: str) -> Dict[int, float]:
        """
        计算 Milvus 兼容的 BM25 稀疏向量（整数索引 -> 分数）
        
        兼容旧接口，默认按查询方式计算。
        建议新代码明确使用 get_doc_milvus_sparse_vector 或 get_query_milvus_sparse_vector。
        
        Args:
            text: 输入文本
        
        Returns:
            Milvus 兼容的稀疏向量字典 {词索引: BM25分数, ...}
        """
        return self.get_query_milvus_sparse_vector(text)
    
    def get_vocab_size(self) -> int:
        """
        获取词表大小
        
        Returns:
            词表中唯一词的数量
        """
        return len(self.vocab)
    
    def get_top_k_words(self, k: int = 100) -> List[tuple]:
        """
        获取最高频的 K 个词
        
        按文档频率降序返回词表中的词。
        
        Args:
            k: 返回的词数量，默认 100
        
        Returns:
            词列表 [(词, DF), ...]，按 DF 降序排列
        """
        sorted_vocab = sorted(self.vocab.items(), key=lambda x: x[1], reverse=True)
        return sorted_vocab[:k]
    
    def reset(self):
        """
        重置词表
        
        清空所有词表数据和统计信息，并保存空词表到文件。
        用于重新构建词表或测试环境重置。
        """
        self.vocab = {}
        self.total_docs = 0
        self.doc_lengths = []
        self.doc_tokens = []
        self.avgdl = 0.0
        self.save_vocab()

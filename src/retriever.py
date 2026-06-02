"""
检索器模块

本模块实现文档检索功能，包括：
- Milvus 向量数据库连接和集合管理
- 混合检索（Dense + Sparse 向量）
- RRF（Reciprocal Rank Fusion）结果融合
- DashScope Rerank 重排序

提供完整的检索流程：向量检索 -> RRF 融合 -> Rerank 精排
"""
import dashscope
from http import HTTPStatus
from typing import List, Dict, Optional
from pymilvus import connections, Collection, utility, FieldSchema, CollectionSchema, DataType
from pymilvus.client.abstract import AnnSearchRequest, RRFRanker
from src.config import settings
from src.models import RetrievalResult, ChunkLevel
from src.vocab import VocabManager
from src.observability import elapsed_ms, record_span, start_timer


class Retriever:
    """
    检索器：Milvus Hybrid 检索 + RRF + DashScope Rerank
    
    实现完整的文档检索流程：
    1. 连接 Milvus 向量数据库
    2. 执行混合检索（Dense 语义向量 + Sparse 关键词向量）
    3. 使用 RRF 融合两种检索结果
    4. 使用 DashScope Rerank 模型进行重排序
    
    注意：
    - 该类在初始化时就会连接 Milvus 并加载集合
    - 集合如果不存在会自动创建
    """
    
    def __init__(self):
        """
        初始化 Retriever
        
        设置集合名称，创建词表管理器，连接 Milvus 并加载集合。
        如果集合不存在，会自动创建。
        """
        self.collection_name = settings.MILVUS_COLLECTION
        self.vocab_manager = VocabManager()
        self._connect_milvus()
        self.collection = self._get_or_create_collection()
        self.collection.load()

    @staticmethod
    def _escape_expr_value(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')
    
    def _connect_milvus(self):
        """
        连接 Milvus 向量数据库
        
        使用配置中的 URI 连接到 Milvus 服务。
        连接别名设置为 "default"。
        
        注意：
        - 该方法在初始化时调用
        - 如果连接失败，会抛出异常
        """
        connections.connect(
            alias="default",
            uri=settings.MILVUS_URI,
        )
    
    def _get_or_create_collection(self) -> Collection:
        """
        获取或创建 Milvus 集合

        检查集合是否存在：
        - 如果存在，检查向量维度是否匹配、是否包含 user_id 字段，不匹配则提示重置
        - 如果不存在，创建新集合

        Returns:
            Milvus Collection 对象

        注意：
        - 维度不匹配或旧集合缺少 user_id 字段时会拒绝使用
        - 这是为了适应不同 Embedding 模型的维度变化，以及用户隔离升级
        """
        if utility.has_collection(self.collection_name):
            collection = Collection(self.collection_name)
            collection.load()
            fields = {field.name: field for field in collection.schema.fields}
            # 用户隔离：检查是否包含 user_id 字段（旧集合可能缺少）
            missing_fields = {"user_id", "dense_vector", "sparse_vector"} - set(fields)
            dim_mismatch = (
                "dense_vector" in fields
                and fields["dense_vector"].params.get("dim", settings.EMBEDDING_DIMENSION) != settings.EMBEDDING_DIMENSION
            )

            if missing_fields or dim_mismatch:
                reason = []
                if missing_fields:
                    reason.append(f"missing fields: {sorted(missing_fields)}")
                if dim_mismatch:
                    reason.append("dense_vector dimension mismatch")

                raise RuntimeError(
                    f"Milvus collection '{self.collection_name}' schema is incompatible "
                    f"({'; '.join(reason)}). Run `python scripts/reset_storage.py --yes` "
                    "or use a new MILVUS_COLLECTION name and re-ingest documents."
                )
            else:
                return collection

        return self._create_collection()
    
    def _create_collection(self) -> Collection:
        """
        创建 Milvus 集合

        创建包含以下字段的集合：
        - chunk_id: 主键，字符串类型
        - user_id: 用户隔离字段，标识文档归属的用户
        - content: 文档内容，长字符串
        - chunk_level: 分块层级
        - parent_id: 父块 ID
        - metadata: JSON 格式元数据
        - dense_vector: 密集向量（FLOAT_VECTOR）
        - sparse_vector: 稀疏向量（SPARSE_FLOAT_VECTOR）

        同时创建两个索引：
        - dense_vector: AUTOINDEX（L2 距离）
        - sparse_vector: SPARSE_INVERTED_INDEX（IP 内积）

        Returns:
            新创建的 Milvus Collection 对象
        """
        fields = [
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=255, is_primary=True),
            FieldSchema(name="user_id", dtype=DataType.VARCHAR, max_length=255),  # 用户隔离：新增 user_id 字段
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="chunk_level", dtype=DataType.VARCHAR, max_length=10),
            FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="metadata", dtype=DataType.JSON),
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=settings.EMBEDDING_DIMENSION),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
        ]

        schema = CollectionSchema(fields, description="RAG document collection")
        collection = Collection(self.collection_name, schema)

        # 创建 Dense 向量索引
        index_params = {
            "index_type": "AUTOINDEX",
            "metric_type": "L2",
            "params": {},
        }
        collection.create_index("dense_vector", index_params)

        # 创建 Sparse 向量索引
        sparse_index_params = {
            "index_type": "SPARSE_INVERTED_INDEX",
            "metric_type": "IP",
            "params": {"drop_ratio_build": "0.2"},
        }
        collection.create_index("sparse_vector", sparse_index_params)

        return collection
    
    def get_sparse_vector(self, text: str, user_id: Optional[str] = None) -> Dict[str, float]:
        """
        获取文本的 BM25 稀疏向量

        使用词表管理器计算文本的稀疏向量，用于关键词匹配检索。

        Args:
            text: 输入文本字符串
            user_id: 用户隔离字段，使用对应用户的 BM25 词表

        Returns:
            BM25 稀疏向量字典 {词: 分数, ...}

        注意：
        - 每个用户有独立的词表文件，按 user_id 隔离
        """
        return VocabManager(user_id or settings.DEFAULT_USER_ID).get_milvus_sparse_vector(text)
    
    def hybrid_search(
        self,
        user_id: str,
        query_dense_vector: List[float],
        query_sparse_vector: Dict[int, float],
        top_k: int,
    ) -> List[Dict]:
        """
        Milvus 混合检索（Dense + Sparse + RRF 融合）

        同时使用 Dense 向量（语义相似度）和 Sparse 向量（关键词匹配）进行检索，
        然后使用 RRF（Reciprocal Rank Fusion）算法融合两种检索结果。

        Args:
            user_id: 用户隔离字段，只检索该用户的文档
            query_dense_vector: 查询的 Dense 向量
            query_sparse_vector: 查询的 Sparse 向量（整数索引 -> 分数）
            top_k: 返回的 top K 结果数量

        Returns:
            检索结果列表，每个结果包含 chunk_id, content, parent_id, metadata 等字段

        注意：
        - Dense 检索使用 L2 距离
        - Sparse 检索使用 IP（内积）
        - RRF 融合会自动处理两种结果的排名
        - 两个 AnnSearchRequest 都带 user_id 过滤，确保只检索当前用户文档
        """
        # Dense 向量检索参数
        search_params = {
            "metric_type": "L2",
            "params": {"nprobe": 16},
        }

        # Sparse 向量检索参数
        sparse_search_params = {
            "metric_type": "IP",
            "params": {},
        }
        # 用户隔离：构建 user_id 过滤表达式，防止检索到其他用户文档
        user_filter = f'user_id == "{self._escape_expr_value(user_id)}"'

        # 创建 Dense 向量检索请求（带用户隔离过滤）
        dense_req = AnnSearchRequest(
            data=[query_dense_vector],
            anns_field="dense_vector",
            param=search_params,
            limit=top_k,
            expr=user_filter,  # 用户隔离：Dense 检索按 user_id 过滤
        )

        # 创建 Sparse 向量检索请求（带用户隔离过滤）
        sparse_req = AnnSearchRequest(
            data=[query_sparse_vector],
            anns_field="sparse_vector",
            param=sparse_search_params,
            limit=top_k,
            expr=user_filter,  # 用户隔离：Sparse 检索按 user_id 过滤
        )

        # 执行混合检索，使用 RRF 融合
        results = self.collection.hybrid_search(
            reqs=[dense_req, sparse_req],
            limit=top_k,
            rerank=RRFRanker(),
            output_fields=["chunk_id", "user_id", "content", "parent_id", "metadata"],
        )

        return self._parse_results(results)
    
    def rerank_with_dashscope(self, query: str, documents: List[str], top_n: int) -> List[Dict]:
        """
        使用 DashScope qwen3-rerank 模型进行重排序
        
        调用 DashScope 的 Rerank API 对检索结果进行精排。
        该模型会评估查询与文档的相关性，并返回排序后的结果。
        
        Args:
            query: 用户查询问题
            documents: 待重排序的文档列表
            top_n: 返回的 top N 结果数量
        
        Returns:
            重排序后的结果列表，每个结果包含 index 和 relevance_score
        
        注意：
        - 该方法会设置全局的 dashscope.api_key
        - 如果 API 调用失败，会抛出异常
        - RERANK_INSTRUCTION 用于指导模型如何进行排序
        """
        dashscope.api_key = settings.DASHSCOPE_API_KEY
        
        resp = dashscope.TextReRank.call(
            model=settings.DASHSCOPE_RERANK_MODEL,
            query=query,
            documents=documents,
            top_n=top_n,
            return_documents=True,
            instruct=settings.RERANK_INSTRUCTION,
        )
        
        if resp.status_code == HTTPStatus.OK:
            reranked_results = []
            for item in resp.output.results:
                reranked_results.append({
                    "index": item.index,
                    "relevance_score": item.relevance_score,
                })
            return reranked_results
        else:
            raise Exception(f"DashScope Rerank failed: {resp.code} - {resp.message}")
    
    def retrieve_documents(
        self,
        query: str,
        query_dense_vector: List[float],
        query_sparse_vector: Optional[Dict[str, float]] = None,
        user_id: Optional[str] = None,
        top_k: Optional[int] = None,
        rerank_top_n: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        完整检索流程：混合检索 + RRF 融合 + Rerank 精排

        这是检索器的主要入口方法，执行完整的检索流程：
        1. 使用 Milvus 进行混合检索（Dense + Sparse + RRF，带 user_id 过滤）
        2. 使用 DashScope Rerank 模型对结果进行精排
        3. 返回排序后的检索结果

        Args:
            query: 用户查询问题
            query_dense_vector: 查询的 Dense 向量
            query_sparse_vector: 查询的 Sparse 向量（可选，如果为 None 则自动计算）
            user_id: 用户隔离字段，只检索该用户的文档
            top_k: 初次检索返回的 top K 结果数量（默认使用配置）
            rerank_top_n: Rerank 后保留的 top N 结果数量（默认使用配置）

        Returns:
            检索结果列表，每个结果包含 chunk_id, content, score, chunk_level 等字段

        注意：
        - 如果未提供 sparse_vector，会自动使用对应用户的词表计算
        - top_k 和 rerank_top_n 可以使用默认配置或自定义
        - 整个检索流程按 user_id 隔离，不会返回其他用户文档
        """
        top_k = top_k or settings.RETRIEVAL_CONFIG["initial_top_k"]
        rerank_top_n = rerank_top_n or settings.RETRIEVAL_CONFIG["rerank_top_n"]
        user_id = user_id or settings.DEFAULT_USER_ID
        # 启动总计时器，记录整个检索流程的耗时
        request_started_at = start_timer()
        
        # 如果未提供 sparse_vector，自动计算
        if query_sparse_vector is None:
            query_sparse_vector = self.get_sparse_vector(query, user_id=user_id)
        
        # 第一步：Milvus 混合检索（Dense + Sparse + RRF 融合）
        hybrid_started_at = start_timer()
        hybrid_results = self.hybrid_search(user_id, query_dense_vector, query_sparse_vector, top_k)
        # 记录混合检索的耗时和结果数量
        record_span(
            "retriever.hybrid_search",
            elapsed_ms(hybrid_started_at),
            top_k=top_k,
            results_count=len(hybrid_results),
            user_id=user_id,
        )

        if not hybrid_results:
            record_span(
                "retriever.retrieve_documents",
                elapsed_ms(request_started_at),
                query_preview=query[:80],
                top_k=top_k,
                rerank_top_n=rerank_top_n,
                results_count=0,
                user_id=user_id,
            )
            return []
        
        # 第二步：DashScope Rerank 精排
        documents = [r["content"] for r in hybrid_results]
        rerank_started_at = start_timer()
        try:
            reranked_results = self.rerank_with_dashscope(query, documents, rerank_top_n)
            # 记录 Rerank 成功时的耗时和结果数量
            record_span(
                "retriever.rerank",
                elapsed_ms(rerank_started_at),
                model=settings.DASHSCOPE_RERANK_MODEL,
                input_docs=len(documents),
                top_n=rerank_top_n,
                results_count=len(reranked_results),
            )
        except Exception as e:
            # 记录 Rerank 失败时的错误信息
            record_span(
                "retriever.rerank",
                elapsed_ms(rerank_started_at),
                status="error",  # 标记为错误状态
                model=settings.DASHSCOPE_RERANK_MODEL,
                input_docs=len(documents),
                top_n=rerank_top_n,
                error=str(e),
            )
            raise
        
        # 第三步：组装最终结果，把 Rerank 的分数和原始结果合并
        final_results = []
        for rerank_item in reranked_results:
            original_result = hybrid_results[rerank_item["index"]]
            final_results.append(RetrievalResult(
                chunk_id=original_result["chunk_id"],
                content=original_result["content"],
                score=rerank_item["relevance_score"],
                chunk_level=ChunkLevel.L3,
                parent_id=original_result.get("parent_id"),
                metadata=original_result.get("metadata", {}),
            ))
        
        # 记录整个检索流程的总耗时和最终结果数量
        record_span(
            "retriever.retrieve_documents",
            elapsed_ms(request_started_at),
            query_preview=query[:80],
            top_k=top_k,
            rerank_top_n=rerank_top_n,
            results_count=len(final_results),
            user_id=user_id,
        )

        return final_results
    
    def _parse_results(self, search_results) -> List[Dict]:
        """
        解析 Milvus 搜索结果
        
        将 Milvus 返回的原始搜索结果转换为字典格式。
        
        Args:
            search_results: Milvus 搜索结果对象
        
        Returns:
            解析后的结果列表，每个结果包含 chunk_id, content, parent_id, metadata, distance
        """
        results = []
        if not search_results:
            return results
        
        for hit in search_results[0]:
            results.append({
                "chunk_id": hit.entity.get("chunk_id"),
                "user_id": hit.entity.get("user_id"),
                "content": hit.entity.get("content"),
                "parent_id": hit.entity.get("parent_id"),
                "metadata": hit.entity.get("metadata", {}),
                "distance": hit.distance,
            })
        return results

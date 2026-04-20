import dashscope
from http import HTTPStatus
from typing import List, Dict, Optional
from pymilvus import connections, Collection, utility, FieldSchema, CollectionSchema, DataType
from pymilvus.client.abstract import AnnSearchRequest, RRFRanker
from src.config import settings
from src.models import RetrievalResult, ChunkLevel
from src.vocab import VocabManager


class Retriever:
    """检索器：Milvus Hybrid 检索 + RRF + DashScope Rerank"""
    
    def __init__(self):
        self.collection_name = settings.MILVUS_COLLECTION
        self.vocab_manager = VocabManager()
        self._connect_milvus()
        self.collection = self._get_or_create_collection()
        self.collection.load()
    
    def _connect_milvus(self):
        """连接 Milvus"""
        connections.connect(
            alias="default",
            uri=settings.MILVUS_URI,
        )
    
    def _get_or_create_collection(self) -> Collection:
        """获取或创建集合"""
        if utility.has_collection(self.collection_name):
            collection = Collection(self.collection_name)
            collection.load()
            dim = collection.schema.fields
            for field in dim:
                if field.name == "dense_vector":
                    if field.params.get("dim", settings.EMBEDDING_DIMENSION) != settings.EMBEDDING_DIMENSION:
                        utility.drop_collection(self.collection_name, using="default")
                        break
            else:
                return collection
        
        return self._create_collection()
    
    def _create_collection(self) -> Collection:
        """创建集合"""
        fields = [
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=255, is_primary=True),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="chunk_level", dtype=DataType.VARCHAR, max_length=10),
            FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="metadata", dtype=DataType.JSON),
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=settings.EMBEDDING_DIMENSION),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
        ]
        
        schema = CollectionSchema(fields, description="RAG document collection")
        collection = Collection(self.collection_name, schema)
        
        index_params = {
            "index_type": "AUTOINDEX",
            "metric_type": "L2",
            "params": {},
        }
        collection.create_index("dense_vector", index_params)
        
        sparse_index_params = {
            "index_type": "SPARSE_INVERTED_INDEX",
            "metric_type": "IP",
            "params": {"drop_ratio_build": "0.2"},
        }
        collection.create_index("sparse_vector", sparse_index_params)
        
        return collection
    
    def get_sparse_vector(self, text: str) -> Dict[str, float]:
        """获取 BM25 稀疏向量"""
        return self.vocab_manager.get_sparse_vector(text)
    
    def hybrid_search(self, query_dense_vector: List[float], query_sparse_vector: Dict[int, float], top_k: int) -> List[Dict]:
        """
        Milvus Hybrid 检索（自带 RRF 融合）
        """
        search_params = {
            "metric_type": "L2",
            "params": {"nprobe": 16},
        }
        
        sparse_search_params = {
            "metric_type": "IP",
            "params": {},
        }
        
        dense_req = AnnSearchRequest(
            data=[query_dense_vector],
            anns_field="dense_vector",
            param=search_params,
            limit=top_k,
        )
        
        sparse_req = AnnSearchRequest(
            data=[query_sparse_vector],
            anns_field="sparse_vector",
            param=sparse_search_params,
            limit=top_k,
        )
        
        results = self.collection.hybrid_search(
            reqs=[dense_req, sparse_req],
            limit=top_k,
            rerank=RRFRanker(),
            output_fields=["chunk_id", "content", "parent_id", "metadata"],
        )
        
        return self._parse_results(results)
    
    def rerank_with_dashscope(self, query: str, documents: List[str], top_n: int) -> List[Dict]:
        """
        使用 DashScope qwen3-rerank 进行重排序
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
        top_k: Optional[int] = None,
        rerank_top_n: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        完整检索流程：
        1. Milvus Hybrid 检索 (Dense + Sparse + RRF)
        2. DashScope Rerank 精排
        """
        top_k = top_k or settings.RETRIEVAL_CONFIG["initial_top_k"]
        rerank_top_n = rerank_top_n or settings.RETRIEVAL_CONFIG["rerank_top_n"]
        
        if query_sparse_vector is None:
            query_sparse_vector = self.get_sparse_vector(query)
        
        hybrid_results = self.hybrid_search(query_dense_vector, query_sparse_vector, top_k)
        
        documents = [r["content"] for r in hybrid_results]
        reranked_results = self.rerank_with_dashscope(query, documents, rerank_top_n)
        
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
        
        return final_results
    
    def _parse_results(self, search_results) -> List[Dict]:
        """解析 Milvus 搜索结果"""
        results = []
        if not search_results:
            return results
        
        for hit in search_results[0]:
            results.append({
                "chunk_id": hit.entity.get("chunk_id"),
                "content": hit.entity.get("content"),
                "parent_id": hit.entity.get("parent_id"),
                "metadata": hit.entity.get("metadata", {}),
                "distance": hit.distance,
            })
        return results
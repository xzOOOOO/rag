"""
实验变体模块

通过子类继承生产代码的 RAGWorkflow 和 Retriever，
在不修改生产代码的前提下，覆盖特定方法实现不同的实验配置。

所有变体只覆盖需要改变的方法，其余逻辑继承原版。
"""
from src.workflow import RAGWorkflow
from src.retriever import Retriever
from src.models import RetrievalResult, ChunkLevel, GradeResponse
from src.query_rewriter import _rewrite_hyde, _rewrite_step_back
from src.config import settings
from src.auto_merge import merge as auto_merge
from src.result_merger import get_parent_chunks


class RAGWorkflowNoRewrite(RAGWorkflow):
    """
    对比实验：去掉查询重写

    打分不通过时也直接生成答案，不触发 rewrite 和二次检索。
    覆盖 route_after_grading，永远走 generate 分支。
    """

    def route_after_grading(self, state):
        return "generate"


class RAGWorkflowHyDEOnly(RAGWorkflow):
    """
    对比实验：固定使用 HyDE 重写策略

    不走动态策略选择，强制使用 HyDE（假设文档嵌入）。
    覆盖 rewrite_question，直接调用 _rewrite_hyde。
    """

    def rewrite_question(self, state):
        question = state["question"]
        feedback = state.get("grade_feedback", "")
        return _rewrite_hyde(self.llm, question, feedback)


class RAGWorkflowStepBackOnly(RAGWorkflow):
    """
    对比实验：固定使用 Step-back 重写策略

    不走动态策略选择，强制使用 Step-back（上位问题）。
    覆盖 rewrite_question，直接调用 _rewrite_step_back。
    """

    def rewrite_question(self, state):
        question = state["question"]
        feedback = state.get("grade_feedback", "")
        return _rewrite_step_back(self.llm, question, feedback)


class RAGWorkflowNoGrading(RAGWorkflow):
    """
    对比实验：去掉文档相关性打分

    检索后直接生成答案，不做相关性判断。
    覆盖 grade_documents，直接返回"相关"。
    """

    def grade_documents(self, state):
        return {
            "grade_result": GradeResponse(
                relevance="yes", confidence=1.0, reason="跳过打分"
            ),
            "grade_feedback": "",
        }


class RetrieverNoRerank(Retriever):
    """
    对比实验：去掉 Rerank 精排

    只使用 Milvus 混合检索 + RRF 融合，跳过 DashScope Rerank。
    覆盖 retrieve_documents，不调用 rerank_with_dashscope。
    """

    def retrieve_documents(
        self,
        query,
        query_dense_vector,
        query_sparse_vector=None,
        user_id=None,
        top_k=None,
        rerank_top_n=None,
    ):
        top_k = top_k or settings.RETRIEVAL_CONFIG["initial_top_k"]
        rerank_top_n = rerank_top_n or settings.RETRIEVAL_CONFIG["rerank_top_n"]
        user_id = user_id or settings.DEFAULT_USER_ID

        if query_sparse_vector is None:
            query_sparse_vector = self.get_sparse_vector(query, user_id=user_id)

        hybrid_results = self.hybrid_search(
            user_id, query_dense_vector, query_sparse_vector, top_k
        )

        final_results = []
        for r in hybrid_results[:rerank_top_n]:
            final_results.append(
                RetrievalResult(
                    chunk_id=r["chunk_id"],
                    content=r["content"],
                    score=0.0,
                    chunk_level=ChunkLevel.L3,
                    parent_id=r.get("parent_id"),
                    metadata=r.get("metadata", {}),
                )
            )
        return final_results


class RAGWorkflowNoRerank(RAGWorkflow):
    """
    对比实验：去掉 Rerank 精排

    替换 self.retriever 为 RetrieverNoRerank，
    初次检索和二次检索都不走 Rerank。
    """

    def __init__(self):
        super().__init__()
        self.retriever = RetrieverNoRerank()


VARIANTS = {
    "baseline": RAGWorkflow,
    "no-rewrite": RAGWorkflowNoRewrite,
    "hyde-only": RAGWorkflowHyDEOnly,
    "step-back-only": RAGWorkflowStepBackOnly,
    "no-grading": RAGWorkflowNoGrading,
    "no-rerank": RAGWorkflowNoRerank,
}

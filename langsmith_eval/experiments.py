"""
实验配置模块

定义所有对比实验的配置，每个实验指定：
- variant: 使用的 Workflow 变体类
- description: 实验描述（用于 experiment_prefix 和日志）

使用方式：
    from langsmith_eval.experiments import EXPERIMENTS
    exp = EXPERIMENTS["no-rewrite"]
"""
from langsmith_eval.variants import (
    RAGWorkflow,
    RAGWorkflowNoRewrite,
    RAGWorkflowHyDEOnly,
    RAGWorkflowStepBackOnly,
    RAGWorkflowNoGrading,
    RAGWorkflowNoRerank,
)

EXPERIMENTS = {
    "baseline": {
        "variant": RAGWorkflow,
        "description": "基线：完整 RAG 流程",
    },
    "no-rewrite": {
        "variant": RAGWorkflowNoRewrite,
        "description": "去掉查询重写，打分不通过也直接生成",
    },
    "hyde-only": {
        "variant": RAGWorkflowHyDEOnly,
        "description": "固定使用 HyDE 重写策略",
    },
    "step-back-only": {
        "variant": RAGWorkflowStepBackOnly,
        "description": "固定使用 Step-back 重写策略",
    },
    "no-grading": {
        "variant": RAGWorkflowNoGrading,
        "description": "去掉文档相关性打分，检索后直接生成",
    },
    "no-rerank": {
        "variant": RAGWorkflowNoRerank,
        "description": "去掉 Rerank 精排，只用 RRF 融合",
    },
}

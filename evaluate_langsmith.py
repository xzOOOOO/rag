"""
LangSmith RAG 评估脚本

使用 LangSmith 的 aevaluate + 自定义评估函数，对 RAG 系统进行评估。

数据集格式：
  inputs:  {"question": str, "contexts": list[str]}
  outputs: {"answer": str, "ground_truth": str}

评估指标：
- correctness：       答案正确性（对比 ground_truth）
- faithfulness：      答案忠实度（是否基于 RAG 实际检索上下文，无幻觉）
- relevance：         答案相关性（是否切题）
- context_relevance： 检索上下文相关性（数据集 contexts vs 问题）

使用方式：
1. 确保 LangSmith 上已有对应数据集
2. 设置环境变量 LANGSMITH_API_KEY
3. 运行：python evaluate_langsmith.py --dataset <数据集名称>
"""
import os
import sys
import json
import asyncio
import argparse
from typing import Optional

from dotenv import load_dotenv
from langsmith import Client, aevaluate

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))

from src.config import settings
from src.workflow import RAGWorkflow


DATASET_NAME = "中国通史"


def _get_eval_llm():
    return ChatOpenAI(
        model=settings.OPENAI_MODEL,
        openai_api_key=settings.OPENAI_API_KEY,
        openai_api_base=settings.OPENAI_BASE_URL,
        temperature=0,
        extra_body={"enable_thinking": False},
    )


def _llm_judge(system_prompt: str, user_prompt: str) -> dict:
    llm = _get_eval_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    try:
        response = llm.invoke(messages)
        result = json.loads(response.content)
        return {
            "score": float(result.get("score", 0)),
            "comment": result.get("reason", ""),
        }
    except Exception as e:
        return {"score": 0.0, "comment": f"LLM 评估失败: {str(e)}"}


SCORE_PROMPT = """评分标准：
- 1.0：完全满足要求
- 0.7：大部分满足，有少量不足
- 0.4：部分满足，有明显不足
- 0.0：完全不满足

请以 JSON 格式返回：
{"score": 分数, "reason": "评分理由"}"""


async def rag_target(inputs: dict) -> dict:
    """
    目标函数：接收数据集的 inputs，调用 RAG 系统，返回输出

    数据集 inputs 格式：{"question": str, "contexts": list[str]}
    - question: 传给 RAG 系统生成答案
    - contexts: 数据集标注的参考上下文，不传给 RAG

    返回格式：
    - answer: RAG 生成的答案
    - context: RAG 实际检索到的上下文（用于 faithfulness 评估）
    """
    question = inputs["question"]
    print(f"  🔍 正在处理: {question[:50]}...")

    workflow = RAGWorkflow()
    result = await workflow.invoke(question)

    if result.get("is_chitchat"):
        answer = result.get("chitchat_answer", "")
        context = ""
    else:
        answer = result.get("answer", "")
        context = result.get("context", "")

    return {
        "answer": answer,
        "context": context,
    }


def correctness(outputs: dict, reference_outputs: dict) -> dict:
    """
    正确性评估：对比模型答案和 ground_truth

    SDK 参数名注入：
    - outputs: rag_target 的返回值 {"answer": ..., "context": ...}
    - reference_outputs: 数据集的 outputs {"answer": ..., "ground_truth": ...}
    """
    predicted = outputs.get("answer", "")
    if not predicted:
        return {"key": "correctness", "score": 0.0, "comment": "模型未返回答案"}

    ground_truth = reference_outputs.get("ground_truth", "")
    ref_answer = reference_outputs.get("answer", "")
    target = ground_truth if ground_truth else ref_answer

    if not target:
        return {"key": "correctness", "score": None, "comment": "无参考答案，跳过"}

    result = _llm_judge(
        system_prompt=f"你是一个答案质量评估专家。请评估模型答案与标准答案的一致性。\n\n{SCORE_PROMPT}",
        user_prompt=f"标准答案：{target}\n\n模型答案：{predicted}\n\n请评估模型答案的正确性，以JSON格式返回。",
    )
    return {"key": "correctness", **result}


def faithfulness(outputs: dict) -> dict:
    """
    忠实度评估：答案是否基于 RAG 实际检索的上下文，有没有幻觉

    SDK 参数名注入：
    - outputs: rag_target 的返回值，包含 answer 和 context

    只需要 outputs，因为忠实度看的是"答案是否忠于实际检索的上下文"
    """
    answer = outputs.get("answer", "")
    if not answer:
        return {"key": "faithfulness", "score": 0.0, "comment": "模型未返回答案"}

    context = outputs.get("context", "")
    if not context:
        return {"key": "faithfulness", "score": None, "comment": "RAG 系统未返回检索上下文，跳过"}

    result = _llm_judge(
        system_prompt=f"你是一个幻觉检测专家。请判断模型答案是否完全基于给定的检索上下文，有没有编造上下文中不存在的内容。\n\n{SCORE_PROMPT}",
        user_prompt=f"检索上下文：\n{context}\n\n模型答案：\n{answer}\n\n请评估答案的忠实度，以JSON格式返回。",
    )
    return {"key": "faithfulness", **result}


def relevance(inputs: dict, outputs: dict) -> dict:
    """
    相关性评估：答案是否切题，有没有答非所问

    SDK 参数名注入：
    - inputs: 数据集的 inputs {"question": ..., "contexts": ...}
    - outputs: rag_target 的返回值 {"answer": ..., "context": ...}
    """
    question = inputs.get("question", "")
    answer = outputs.get("answer", "")

    if not answer:
        return {"key": "relevance", "score": 0.0, "comment": "模型未返回答案"}
    if not question:
        return {"key": "relevance", "score": None, "comment": "无问题，跳过"}

    result = _llm_judge(
        system_prompt=f"你是一个答案相关性评估专家。请判断模型答案是否切题，是否直接回应了用户的问题。\n\n{SCORE_PROMPT}",
        user_prompt=f"用户问题：{question}\n\n模型答案：{answer}\n\n请评估答案的相关性，以JSON格式返回。",
    )
    return {"key": "relevance", **result}


def context_relevance(inputs: dict) -> dict:
    """
    上下文相关性评估：数据集中标注的上下文是否与问题相关

    SDK 参数名注入：
    - inputs: 数据集的 inputs {"question": ..., "contexts": [...]}

    只需要 inputs，评估的是数据集标注质量
    """
    question = inputs.get("question", "")
    contexts = inputs.get("contexts", [])

    if not contexts:
        return {"key": "context_relevance", "score": 0.0, "comment": "无参考上下文"}
    if not question:
        return {"key": "context_relevance", "score": None, "comment": "无问题，跳过"}

    context_text = "\n".join(contexts)

    result = _llm_judge(
        system_prompt=f"你是一个检索质量评估专家。请判断检索到的上下文是否与用户问题相关，是否包含回答问题所需的信息。\n\n{SCORE_PROMPT}",
        user_prompt=f"用户问题：{question}\n\n检索上下文：\n{context_text}\n\n请评估上下文的相关性，以JSON格式返回。",
    )
    return {"key": "context_relevance", **result}


async def run_evaluation(dataset_name: str, max_examples: Optional[int] = None):
    load_dotenv()

    if not os.getenv("LANGSMITH_API_KEY"):
        print("❌ 请设置环境变量 LANGSMITH_API_KEY")
        sys.exit(1)

    os.environ["LANGSMITH_TRACING"] = "true"

    client = Client()
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
        print(f"✅ 数据集 '{dataset_name}' 已存在，共 {dataset.example_count} 条数据")
    except Exception:
        print(f"❌ 数据集 '{dataset_name}' 不存在，请先在 LangSmith 上创建")
        sys.exit(1)

    if max_examples:
        examples = list(client.list_examples(dataset_id=dataset.id))[:max_examples]
        data = examples
        print(f"   限制评估前 {len(examples)} 条数据")
    else:
        data = dataset_name

    print(f"\n🚀 开始评估，数据集: {dataset_name}")
    print(f"   评估指标: correctness, faithfulness, relevance, context_relevance")

    experiment_results = await aevaluate(
        rag_target,
        data=data,
        evaluators=[
            correctness,
            faithfulness,
            relevance,
            context_relevance,
        ],
        max_concurrency=2,
        experiment_prefix=f"{dataset_name} experiment",
    )

    print(f"\n✅ 评估完成！")
    print(f"   实验名称: {experiment_results.experiment_name}")
    print(f"   请在 LangSmith 平台查看详细结果：")
    print(f"   https://smith.langchain.com/o/default/evaluations")

    return experiment_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LangSmith RAG 评估")
    parser.add_argument(
        "--dataset",
        type=str,
        default=DATASET_NAME,
        help=f"LangSmith 数据集名称（默认: {DATASET_NAME}）",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="最多评估多少条数据（默认: 全部）",
    )
    args = parser.parse_args()

    asyncio.run(run_evaluation(args.dataset, args.max_examples))

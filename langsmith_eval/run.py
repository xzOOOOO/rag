"""
LangSmith 对比评估入口脚本

使用方式：
    # 跑所有实验
    python -m langsmith_eval.run --dataset rag-eval-dataset

    # 跑指定实验
    python -m langsmith_eval.run --dataset rag-eval-dataset --experiments baseline no-rewrite

    # 限制每条实验的数据量
    python -m langsmith_eval.run --dataset rag-eval-dataset --max-examples 10

    # 列出所有可用实验
    python -m langsmith_eval.run --list
"""
import os
import sys
import asyncio
import argparse
from typing import Optional

from dotenv import load_dotenv
from langsmith import Client, aevaluate

from langsmith_eval.experiments import EXPERIMENTS
from langsmith_eval.evaluators import ALL_EVALUATORS


def make_target(workflow_cls):
    async def target(inputs: dict) -> dict:
        question = inputs["question"]
        print(f"  🔍 正在处理: {question[:50]}...")

        workflow = workflow_cls()
        result = await workflow.invoke(question)

        if result.get("is_chitchat"):
            answer = result.get("chitchat_answer", "")
            context = ""
        else:
            answer = result.get("answer", "")
            context = result.get("context", "")

        return {"answer": answer, "context": context}

    return target


def check_dataset(client: Client, dataset_name: str):
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
        print(f"✅ 数据集 '{dataset_name}' 已存在，共 {dataset.example_count} 条数据")
        return dataset
    except Exception:
        print(f"❌ 数据集 '{dataset_name}' 不存在，请先在 LangSmith 平台上创建")
        sys.exit(1)


async def run_experiments(dataset_name: str, experiment_names: list, max_examples: Optional[int] = None):
    load_dotenv()

    if not os.getenv("LANGSMITH_API_KEY"):
        print("❌ 请设置环境变量 LANGSMITH_API_KEY")
        sys.exit(1)

    os.environ["LANGSMITH_TRACING"] = "true"

    client = Client()
    dataset = check_dataset(client, dataset_name)

    selected = {}
    for name in experiment_names:
        if name not in EXPERIMENTS:
            print(f"⚠️ 未知实验: {name}，跳过")
            continue
        selected[name] = EXPERIMENTS[name]

    if not selected:
        print("❌ 没有有效的实验可运行")
        sys.exit(1)

    print(f"\n🚀 将运行 {len(selected)} 个实验：")
    for name, config in selected.items():
        print(f"   - {name}: {config['description']}")
    print()

    if max_examples:
        examples = list(client.list_examples(dataset_id=dataset.id))[:max_examples]
        data = examples
        print(f"   限制评估前 {len(examples)} 条数据")
    else:
        data = dataset_name

    results = {}
    for name, config in selected.items():
        print(f"{'='*60}")
        print(f"📊 运行实验: {name} — {config['description']}")
        print(f"{'='*60}")

        target = make_target(config["variant"])
        experiment_results = await aevaluate(
            target,
            data=data,
            evaluators=ALL_EVALUATORS,
            max_concurrency=2,
            experiment_prefix=f"rag-{name}",
        )

        results[name] = experiment_results
        print(f"✅ 实验 '{name}' 完成: {experiment_results.experiment_name}\n")

    print(f"\n{'='*60}")
    print(f"🎉 所有实验完成！共 {len(results)} 个")
    print(f"   请在 LangSmith 平台对比结果：")
    print(f"   https://smith.langchain.com/o/default/evaluations")
    print(f"{'='*60}")

    return results


def main():
    parser = argparse.ArgumentParser(description="LangSmith RAG 对比评估")
    parser.add_argument(
        "--dataset",
        type=str,
        default="rag-eval-dataset",
        help="LangSmith 数据集名称（默认: rag-eval-dataset）",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=list(EXPERIMENTS.keys()),
        help="要运行的实验名称，空格分隔（默认: 全部）",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="每个实验最多评估多少条数据（默认: 全部）",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="列出所有可用实验并退出",
    )
    args = parser.parse_args()

    if args.list:
        print("可用实验：")
        for name, config in EXPERIMENTS.items():
            print(f"  {name:20s} — {config['description']}")
        return

    asyncio.run(run_experiments(args.dataset, args.experiments, args.max_examples))


if __name__ == "__main__":
    main()

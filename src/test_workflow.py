import asyncio
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import settings
from src.document_processor import DocumentProcessor
from src.ingest import DocumentIngestor
from src.workflow import RAGWorkflow
from src.chat_store import ChatStore


async def test_ingest():
    """测试文档入库"""
    print("=" * 50)
    print("测试：文档入库")
    print("=" * 50)
    
    processor = DocumentProcessor()
    ingestor = DocumentIngestor()
    
    print("\n0. 清空旧数据...")
    await ingestor.clear_collection()
    print("   已清空 Milvus、词表和 PostgreSQL")
    
    test_text = """
    人工智能（Artificial Intelligence，简称 AI）是计算机科学的一个分支，致力于开发能够模拟、延伸和扩展人类智能的理论、方法、技术及应用系统。
    
    人工智能的研究包括多个方向，如机器学习、自然语言处理、计算机视觉、语音识别、专家系统等。其中，机器学习是人工智能的核心领域之一，它使计算机能够从数据中学习并改进性能，而无需显式编程。
    
    深度学习是机器学习的一个子领域，主要使用神经网络来处理复杂的数据模式。近年来，深度学习在图像识别、语音识别、自然语言处理等任务中取得了突破性进展。
    
    大语言模型（Large Language Models，LLMs）是深度学习在自然语言处理领域的重要应用。这些模型通过在海量文本数据上进行预训练，学习到了丰富的语言知识和世界知识。代表性的大语言模型包括 GPT 系列、BERT、LLaMA 等。
    
    检索增强生成（Retrieval-Augmented Generation，RAG）是一种结合信息检索和文本生成的技术。RAG 系统首先从知识库中检索与用户问题相关的文档片段，然后基于这些检索到的上下文生成回答。这种方法可以有效减少大语言模型的幻觉问题，提高回答的准确性和可追溯性。
    """
    
    print("\n1. 处理文档...")
    chunks = processor.process_document(test_text, metadata={"filename": "test_ai_intro.txt", "document_id": "test_doc_001"})
    print(f"   L1 块数: {len(chunks['l1_chunks'])}")
    print(f"   L2 块数: {len(chunks['l2_chunks'])}")
    print(f"   L3 块数: {len(chunks['l3_chunks'])}")
    
    print("\n2. 入库...")
    result = await ingestor.ingest_chunks(chunks)
    print(f"   入库结果: {result}")
    
    print("\n✅ 文档入库测试完成！")


async def test_rag_workflow():
    """测试 RAG 工作流"""
    print("\n" + "=" * 50)
    print("测试：RAG 问答工作流")
    print("=" * 50)
    
    workflow = RAGWorkflow()
    
    test_questions = [
        "什么是人工智能？",
        "RAG 技术是什么？",
        "你好，今天天气怎么样？",
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'─' * 50}")
        print(f"问题 {i}: {question}")
        print(f"{'─' * 50}")
        
        result = await workflow.invoke(question)
        
        if result.get("is_chitchat"):
            print(f"\n[闲聊] 回答: {result.get('chitchat_answer')}")
        else:
            print(f"\n[答案]: {result.get('answer')}")
            print(f"\n[初次召回结果数]: {len(result.get('initial_results', []))}")
            print(f"[二次召回结果数]: {len(result.get('expanded_results', []))}")
            print(f"[重写策略]: {result.get('rewrite_strategy')}")
    
    print("\n\n✅ RAG 工作流测试完成！")


async def test_chitchat():
    """测试闲聊处理"""
    print("\n" + "=" * 50)
    print("测试：闲聊处理")
    print("=" * 50)
    
    workflow = RAGWorkflow()
    
    chitchat_questions = [
        "你好！",
        "你今天过得怎么样？",
        "讲个笑话听听",
    ]
    
    for question in chitchat_questions:
        print(f"\n用户: {question}")
        result = await workflow.invoke(question)
        print(f"助手: {result.get('chitchat_answer')}")
    
    print("\n\n✅ 闲聊测试完成！")


async def main():
    """主测试函数"""
    print("\n🚀 开始测试 RAG 系统")
    print(f"OpenAI 模型: {settings.OPENAI_MODEL}")
    print(f"Embedding 模型: {settings.EMBEDDING_MODEL}")
    print(f"Rerank 模型: {settings.DASHSCOPE_RERANK_MODEL}")
    print(f"Milvus URI: {settings.MILVUS_URI}")
    print(f"PostgreSQL: {settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}")
    print()
    
    try:
        await test_ingest()
        # await test_rag_workflow()
        # await test_chitchat()
        
        print("\n" + "=" * 50)
        print("🎉 所有测试完成！")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
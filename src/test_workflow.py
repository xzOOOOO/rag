"""
RAG 系统测试模块

本模块提供完整的 RAG 系统测试功能，包括：
- 文档入库测试
- RAG 工作流测试
- 闲聊处理测试

测试流程：
1. 清空旧数据（Milvus、词表、PostgreSQL）
2. 处理测试文档并入库
3. 执行 RAG 问答测试
4. 执行闲聊测试
"""
import asyncio
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import settings
from src.document_processor import DocumentProcessor
from src.ingest import DocumentIngestor
from src.workflow import RAGWorkflow
from src.chat_store import ChatStore


async def test_ingest(clear_old_data: bool = True):
    """
    测试文档入库
    
    测试文档处理、分块和入库的完整流程。
    可选择是否清空旧数据。
    
    Args:
        clear_old_data: 是否清空旧数据，默认 True
    
    测试内容：
    - 文档分块（L1/L2/L3 三级层次）
    - Milvus 向量入库
    - PostgreSQL 文档块存储
    - BM25 词表更新
    """
    print("=" * 50)
    print("测试：文档入库")
    print("=" * 50)
    
    processor = DocumentProcessor()
    ingestor = DocumentIngestor()
    
    if clear_old_data:
        print("\n0. 清空旧数据...")
        await ingestor.clear_collection()
        print("   已清空 Milvus、词表和 PostgreSQL")
    else:
        print("\n0. 跳过清空旧数据，使用现有数据")
    
    print("\n1. 处理文档...")
    chunks = processor.process_document('../test/knowledge_base/sample.md', metadata={"filename": "test_ai_intro.txt", "document_id": "test_doc_001"})
    print(f"   L1 块数: {len(chunks['l1_chunks'])}")
    print(f"   L2 块数: {len(chunks['l2_chunks'])}")
    print(f"   L3 块数: {len(chunks['l3_chunks'])}")
    
    print("\n2. 入库...")
    result = await ingestor.ingest_chunks(chunks, user_id="test-user")
    print(f"   入库结果: {result}")
    
    print("\n✅ 文档入库测试完成！")


async def test_rag_workflow():
    """
    测试 RAG 工作流
    
    测试完整的 RAG 问答流程，包括：
    - 意图分类
    - 初次检索
    - 文档打分
    - 查询重写（如果需要）
    - 二次检索
    - 答案生成
    
    测试问题包括：
    - 需要检索的专业问题
    - 闲聊类问题
    
    注意：
    - 需要先运行 test_ingest() 确保有数据
    - 会打印详细的检索统计信息
    """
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


async def test_rag_workflow_with_trace():
    """
    测试 RAG 工作流（带节点执行轨迹输出）
    
    使用 invoke_with_trace 方法实时展示工作流每个节点的执行过程。
    适合在前端或终端展示工作流的调用流程。
    """
    print("\n" + "=" * 50)
    print("测试：RAG 工作流（带执行轨迹）")
    print("=" * 50)
    
    workflow = RAGWorkflow()
    
    test_questions = [
        "命令行是什么？",
        "你好，今天天气怎么样？",
    ]
    
    node_name_map = {
        "classify_intent": "意图分类",
        "chitchat": "闲聊处理",
        "retrieve_initial": "初次检索",
        "grade_documents": "文档打分",
        "rewrite_question": "查询重写",
        "retrieve_expanded": "二次检索",
        "generate_answer": "答案生成",
    }
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'─' * 50}")
        print(f"问题 {i}: {question}")
        print(f"{'─' * 50}")
        
        async for event in workflow.invoke_with_trace(question):
            if event["type"] == "node_end":
                node_name = event["node"]
                node_display = node_name_map.get(node_name, node_name)
                data = event["data"]
                
                print(f"\n✅ [{node_display}] 完成")
                
                if node_name == "classify_intent":
                    print(f"   意图: {'闲聊' if data.get('is_chitchat') else 'RAG问答'}")
                
                elif node_name == "retrieve_initial":
                    print(f"   检索到 {data.get('results_count', 0)} 条结果")
                
                elif node_name == "grade_documents":
                    print(f"   相关性: {data.get('relevance', 'unknown')}")
                    print(f"   置信度: {data.get('confidence', 0)}")
                    print(f"   理由: {data.get('reason', '')}")
                
                elif node_name == "rewrite_question":
                    print(f"   策略: {data.get('strategy')}")
                    print(f"   重写后: {data.get('rewritten_query', '')}")
                
                elif node_name == "retrieve_expanded":
                    print(f"   检索到 {data.get('results_count', 0)} 条结果")
                
                elif node_name == "chitchat":
                    print(f"   回答预览: {data.get('answer_preview', '')}")
            
            elif event["type"] == "final_result":
                print(f"\n{'=' * 50}")
                print(f"最终答案: {event['answer']}")
                print(f"{'=' * 50}")
    
    print("\n\n✅ 带执行轨迹的 RAG 工作流测试完成！")


async def test_chitchat():
    """
    测试闲聊处理
    
    测试系统的闲聊处理能力。
    验证意图分类是否正确识别闲聊问题，
    以及 LLM 是否能生成友好的闲聊回复。
    
    注意：
    - 闲聊问题不会触发检索
    - 直接使用 LLM 生成回复
    """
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


async def test_conversation_memory():
    """
    测试对话记忆功能
    
    验证系统能否在多轮对话中：
    1. 理解代词指代（它、这个、那个）
    2. 保持话题连贯性
    3. 正确处理话题切换
    """
    print("\n" + "=" * 50)
    print("测试：对话记忆增强")
    print("=" * 50)
    
    workflow = RAGWorkflow()
    
    session_id = None
    
    conversation_sequence = [
        {
            "question": "什么是人工智能？",
            "description": "第一轮：基础问题"
        },
        {
            "question": "它有哪些应用领域？",
            "description": "第二轮：使用代词'它'指代人工智能"
        },
        {
            "question": "这些技术会取代人类吗？",
            "description": "第三轮：延续话题，使用'这些技术'"
        },
        {
            "question": "那机器学习呢？",
            "description": "第四轮：相关话题切换"
        },
    ]
    
    for i, turn in enumerate(conversation_sequence, 1):
        print(f"\n{'─' * 50}")
        print(f"第 {i} 轮对话 - {turn['description']}")
        print(f"{'─' * 50}")
        print(f"用户: {turn['question']}")
        
        result = await workflow.invoke(turn['question'], session_id=session_id)
        
        if session_id is None:
            session_id = result.get('session_id')
            print(f"[会话ID: {session_id}]")
        
        if result.get("is_chitchat"):
            print(f"助手: {result.get('chitchat_answer')}")
        else:
            answer = result.get('answer', '')
            print(f"助手: {answer}")
            
            metadata = result.get('metadata', {})
            has_memories = metadata.get('has_structured_memories', False)
            print(f"\n[记忆状态] {'✅ 使用结构化记忆' if has_memories else '⭕ 无记忆记录'}")
        
        print(f"\n[初次召回结果数]: {len(result.get('initial_results', []))}")
        print(f"[二次召回结果数]: {len(result.get('expanded_results', []))}")
    
    print("\n\n✅ 对话记忆测试完成！")


async def test_conversation_memory_with_trace():
    """
    测试对话记忆功能（带执行轨迹）
    """
    print("\n" + "=" * 50)
    print("测试：对话记忆增强（带执行轨迹）")
    print("=" * 50)
    
    workflow = RAGWorkflow()
    
    await workflow.chat_store.create_tables()
    session_id = await workflow.chat_store.create_session("test-user", title="测试对话")
    print(f"\n[创建会话ID: {session_id}]")
    
    conversation_sequence = [
        {
            "question": "什么是命令行？",
            "description": "第一轮：询问命令行定义"
        },
        {
            "question": "它有什么优势？",
            "description": "第二轮：使用代词'它'"
        },
        {
            "question": "如何使用命令行？",
            "description": "第三轮：深入使用方法"
        },
    ]
    
    node_name_map = {
        "classify_intent": "意图分类",
        "chitchat": "闲聊处理",
        "retrieve_initial": "初次检索",
        "grade_documents": "文档打分",
        "rewrite_question": "查询重写",
        "retrieve_expanded": "二次检索",
        "generate_answer": "答案生成",
    }
    
    for i, turn in enumerate(conversation_sequence, 1):
        print(f"\n{'=' * 50}")
        print(f"第 {i} 轮对话 - {turn['description']}")
        print(f"{'=' * 50}")
        print(f"用户: {turn['question']}")
        print(f"[使用会话ID: {session_id}]")
        
        async for event in workflow.invoke_with_trace(turn['question'], user_id="test-user", session_id=session_id):
            if event["type"] == "node_end":
                node_name = event["node"]
                node_display = node_name_map.get(node_name, node_name)
                data = event["data"]
                
                print(f"\n✅ [{node_display}] 完成")
                
                if node_name == "classify_intent":
                    print(f"   意图: {'闲聊' if data.get('is_chitchat') else 'RAG问答'}")
                
                elif node_name == "retrieve_initial":
                    print(f"   检索到 {data.get('results_count', 0)} 条结果")
                
                elif node_name == "grade_documents":
                    print(f"   相关性: {data.get('relevance', 'unknown')}")
                    print(f"   置信度: {data.get('confidence', 0)}")
            
            elif event["type"] == "final_result":
                print(f"\n{'─' * 50}")
                print(f"最终答案: {event['answer']}")
                print(f"{'─' * 50}")
                
                metadata = event['full_result']
                has_memories = metadata.get('has_structured_memories', False)
                print(f"\n[记忆状态] {'✅ 使用结构化记忆' if has_memories else '⭕ 无记忆记录'}")
    
    print("\n\n✅ 带执行轨迹的对话记忆测试完成！")


async def main():
    """
    主测试函数
    
    协调所有测试的执行顺序。
    运行时可以选择是否清空旧数据并重新入库。
    
    注意：
    - 会打印系统配置信息
    - 使用 try-except 捕获异常
    - 失败时打印详细堆栈信息
    """
    print("\n🚀 开始测试 RAG 系统")
    print(f"OpenAI 模型: {settings.OPENAI_MODEL}")
    print(f"Embedding 模型: {settings.EMBEDDING_MODEL}")
    print(f"Rerank 模型: {settings.DASHSCOPE_RERANK_MODEL}")
    print(f"Milvus URI: {settings.MILVUS_URI}")
    print(f"PostgreSQL: {settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}")
    print(f"结构化记忆: {'✅ 已启用' if settings.STRUCTURED_MEMORY_CONFIG['enabled'] else '⭕ 未启用'}")
    
    print("\n" + "=" * 50)
    print("请选择数据模式：")
    print("  [1] 清空旧数据 + 重新处理文档入库")
    print("  [2] 使用当前已有数据（跳过入库）")
    print("=" * 50)
    
    choice = input("请输入选项 (1/2，默认 2): ").strip()
    
    if choice == "1":
        should_reingest = True
    else:
        should_reingest = False
    
    print()
    
    try:
        if should_reingest:
            await test_ingest(clear_old_data=True)
        else:
            print("⏩ 跳过文档入库，使用现有数据\n")
        
        # await test_rag_workflow_with_trace()
        await test_conversation_memory_with_trace()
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

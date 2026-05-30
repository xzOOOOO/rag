"""
对话历史管理模块

负责对话历史的构建和管理：
- 从数据库获取历史消息
- 混合记忆策略（最近消息完整保留，早期消息生成摘要）
- 结构化记忆系统（事实提取、分层存储、向量检索）
- 消息格式化
"""
from typing import List, Optional, Dict

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from src.config import settings
from src.chat_store import ChatStore
from src.memory import StructuredMemoryManager
from src.logger import setup_logger

logger = setup_logger("rag.history")


def format_messages(messages: List) -> str:
    """格式化消息列表为可读文本，将消息对象转换为 '角色: 内容' 的格式"""
    formatted_lines = []
    for msg in messages:
        role_label = "用户" if msg.role == "user" else "助手"
        formatted_lines.append(f"{role_label}: {msg.content}")
    return "\n".join(formatted_lines)


async def generate_conversation_summary(llm: ChatOpenAI, messages: List) -> str:
    """
    生成对话摘要
    使用 LLM 将早期对话历史压缩成简洁的摘要，保留关键信息。
    如果摘要生成失败，降级返回最近 4 条消息。
    """
    formatted_conversation = format_messages(messages)

    messages_for_summary = [
        SystemMessage(content="你是一个对话摘要专家。请将以下对话历史压缩成简洁的摘要，保留关键信息。"),
        HumanMessage(content=f"对话历史：\n{formatted_conversation}\n\n请生成对话摘要："),
    ]

    try:
        response = await llm.ainvoke(messages_for_summary)
        summary = response.content
        logger.info("生成对话摘要，长度: %d 字符", len(summary))
        return summary
    except Exception as e:
        logger.warning("生成对话摘要失败: %s", str(e))
        return format_messages(messages[-4:])


async def build_history_context(chat_store: ChatStore, llm: ChatOpenAI, session_id: str) -> Optional[str]:
    """
    构建对话历史上下文（旧版摘要模式，作为降级方案保留）

    从数据库获取历史消息，并根据配置决定是否生成摘要。
    使用混合记忆策略：最近消息完整保留，早期消息生成摘要。
    """
    if not settings.MEMORY_CONFIG["enabled"]:
        return None

    max_history = settings.MEMORY_CONFIG["max_history_messages"]
    recent_count = settings.MEMORY_CONFIG["recent_messages"]
    use_summary = settings.MEMORY_CONFIG["use_summary"]

    messages = await chat_store.get_session_messages(session_id, limit=max_history)

    logger.info("获取到 %d 条历史消息（session_id: %s）", len(messages) if messages else 0, session_id[:8])

    if not messages or len(messages) <= 1:
        logger.info("历史消息不足，跳过对话记忆")
        return None
    
    # 排除当前轮次的用户消息（最后一条）
    messages = messages[:-1]

    if len(messages) <= recent_count:
        return format_messages(messages)

    recent_messages = messages[-recent_count:]
    older_messages = messages[:-recent_count]

    history_context = ""

    if use_summary and len(older_messages) >= settings.MEMORY_CONFIG["summary_threshold"]:
        summary = await generate_conversation_summary(llm, older_messages)
        history_context += f"[早期对话摘要]\n{summary}\n\n"
    else:
        history_context += "[早期对话]\n"
        history_context += format_messages(older_messages)
        history_context += "\n\n"

    history_context += "[最近对话]\n"
    history_context += format_messages(recent_messages)

    logger.info("构建对话历史上下文，消息数: %d", len(messages))

    return history_context


async def process_conversation_to_memory(
    memory_manager: StructuredMemoryManager,
    session_id: str,
    messages: List,
    source_message_ids: Optional[List[str]] = None,
):
    """
    将对话处理为结构化记忆（写入路径）

    在每轮对话结束后调用，将对话内容提取为结构化事实并存储。

    Args:
        memory_manager: 结构化记忆管理器
        session_id: 会话ID
        messages: 消息列表
        source_message_ids: 来源消息ID列表
    """
    if not settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
        return

    min_messages = settings.STRUCTURED_MEMORY_CONFIG["extraction_min_messages"]
    if len(messages) < min_messages:
        logger.debug("消息数不足 %d，跳过记忆提取", min_messages)
        return

    conversation = format_messages(messages)

    await memory_manager.process_conversation(
        session_id=session_id,
        conversation=conversation,
        source_message_ids=source_message_ids,
    )


async def build_structured_memory_context(
    memory_manager: StructuredMemoryManager,
    session_id: str,
    query: str,
) -> Optional[Dict[str, str]]:
    """
    构建结构化记忆上下文（读取路径）

    用向量检索相关记忆，按类型分组返回。
    在生成答案时调用，替代简单的"拼全部历史"。

    Args:
        memory_manager: 结构化记忆管理器
        session_id: 会话ID
        query: 当前用户问题

    Returns:
        按类型分组的记忆文本字典，或 None（如果未启用）
    """
    if not settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
        return None

    return await memory_manager.retrieve_memories(session_id, query)

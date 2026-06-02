"""
对话记忆管理模块

负责结构化记忆系统的写入和读取：
- 消息格式化
- 将对话处理为结构化记忆（写入路径）
- 构建结构化记忆上下文（读取路径）
"""
from typing import List, Optional, Dict

from src.config import settings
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


async def process_conversation_to_memory(
    memory_manager: StructuredMemoryManager,
    user_id: str,
    session_id: str,
    messages: List,
    source_message_ids: Optional[List[str]] = None,
):
    """
    将对话处理为结构化记忆（写入路径）

    在每轮对话结束后调用，将对话内容提取为结构化事实并存储。

    Args:
        memory_manager: 结构化记忆管理器
        user_id: 用户ID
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
        user_id=user_id,
        session_id=session_id,
        conversation=conversation,
        source_message_ids=source_message_ids,
    )


async def build_structured_memory_context(
    memory_manager: StructuredMemoryManager,
    user_id: str,
    session_id: str,
    query: str,
) -> Optional[Dict[str, str]]:
    """
    构建结构化记忆上下文（读取路径）

    用向量检索相关记忆，按类型分组返回。
    在生成答案时调用。

    Args:
        memory_manager: 结构化记忆管理器
        session_id: 会话ID
        query: 当前用户问题

    Returns:
        按类型分组的记忆文本字典，或 None（如果未启用）
    """
    if not settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
        return None

    return await memory_manager.retrieve_memories(user_id, session_id, query)

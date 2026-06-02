"""
结构化记忆系统模块（参考 Mem0 架构）

四大核心组件：
- FactExtractor：从对话中提取结构化事实（用户偏好/关键事实/实体关系）
- MemoryMerger：新旧记忆冲突时自动合并/更新/去重
- MemoryStore：三层记忆存储（语义记忆、情景记忆、工作记忆）
- MemoryRetriever：用向量检索相关记忆，而不是简单拼接到 prompt

数据流：
  用户消息 → FactExtractor(LLM提取事实) → MemoryMerger(去重合并) → MemoryStore(分层存储)
  生成答案时 → MemoryRetriever(向量检索) → 按类型组装 → 注入 Prompt
"""
import uuid
import json
import numpy as np
from datetime import datetime
from typing import List, Optional, Dict, Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from pymilvus import connections, Collection, utility, FieldSchema, CollectionSchema, DataType

from src.config import settings
from src.models import (
    MemoryType,
    ExtractedFact,
    FactExtractionResult,
    Memory,
    MemoryMergeDecision,
    MemoryMergeResult,
    MemoryMergeLLMResponse,
)
from src.chat_store import ChatStore
from src.embedding_service import EmbeddingService
from src.prompts import FACT_EXTRACTION_PROMPT, MEMORY_MERGE_PROMPT
from src.logger import setup_logger

logger = setup_logger("rag.memory")


class FactExtractor:
    """
    事实提取器：从对话中提取结构化事实

    不是存原始对话，而是提取"用户偏好/关键事实/实体关系"。
    使用 LLM 对对话内容进行结构化分析，输出分类好的事实列表。

    三种记忆类型：
    - semantic（语义记忆）：用户偏好、习惯、身份、长期知识
    - episodic（情景记忆）：具体对话事件、时间点相关的事情
    - working（工作记忆）：当前对话的临时上下文、指代关系
    """

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    async def extract(self, conversation: str) -> FactExtractionResult:
        """
        从对话文本中提取结构化事实

        Args:
            conversation: 格式化后的对话文本（"用户: xxx\n助手: xxx"）

        Returns:
            FactExtractionResult，包含提取出的事实列表

        流程：
        1. 用 FACT_EXTRACTION_PROMPT 让 LLM 分析对话
        2. 解析 LLM 返回的 JSON
        3. 如果解析失败，返回空结果（降级处理）
        """
        if not conversation or len(conversation.strip()) < 10:
            logger.debug("对话内容过短，跳过事实提取")
            return FactExtractionResult()

        messages = FACT_EXTRACTION_PROMPT.format_messages(conversation=conversation)
        structured_llm = self.llm.with_structured_output(FactExtractionResult, method="json_mode")

        try:
            result = structured_llm.invoke(messages)
            logger.info("从对话中提取了 %d 条事实", len(result.facts))
            return result

        except Exception as e:
            logger.warning("事实提取结构化输出失败: %s", str(e))
            return FactExtractionResult()


class MemoryMerger:
    """
    记忆合并器：新记忆和旧记忆冲突时，自动合并/更新

    核心思路：
    1. 新事实向量化后，和已有记忆做向量相似度比对
    2. 相似度高于阈值 → 说明说的是同一件事 → 用 LLM 判断是更新还是跳过
    3. 相似度低于阈值 → 全新信息 → 直接新增

    三种决策：
    - ADD：新事实是全新的，直接添加
    - UPDATE：新事实更新了已有记忆，合并内容
    - SKIP：已有记忆已覆盖，跳过
    """

    def __init__(self, llm: ChatOpenAI, embedding_service: EmbeddingService):
        self.llm = llm
        self.embedding_service = embedding_service

    def _cosine_similarity(self, vec_a: List[float], vec_b: List[float]) -> float:
        """
        计算两个向量的余弦相似度

        余弦相似度衡量两个向量方向的接近程度，范围 [-1, 1]。
        值越接近 1，说明两个向量越相似。

        公式：cos(A, B) = (A·B) / (|A| × |B|)
        """
        a = np.array(vec_a)
        b = np.array(vec_b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    async def decide(
        self,
        new_fact: ExtractedFact,
        existing_memories: List[Memory],
        similarity_threshold: float = 0.85,
    ) -> MemoryMergeResult:
        """
        对新事实做出合并决策

        Args:
            new_fact: 新提取的事实
            existing_memories: 同类型的已有记忆列表
            similarity_threshold: 相似度阈值，高于此值认为说的是同一件事

        Returns:
            MemoryMergeResult，包含决策和可能的更新内容

        流程：
        1. 新事实向量化
        2. 逐个和已有记忆比较向量相似度
        3. 找到最相似的已有记忆
        4. 如果相似度 > 阈值 → 用 LLM 判断是 UPDATE 还是 SKIP
        5. 如果没有相似的 → ADD
        """
        if not existing_memories:
            return MemoryMergeResult(decision=MemoryMergeDecision.ADD)

        new_vector = self.embedding_service.get_dense_embedding(new_fact.content)

        best_similarity = -1.0
        best_memory = None

        for memory in existing_memories:
            if memory.dense_vector is None:
                continue
            sim = self._cosine_similarity(new_vector, memory.dense_vector)
            if sim > best_similarity:
                best_similarity = sim
                best_memory = memory

        if best_similarity < similarity_threshold or best_memory is None:
            logger.debug(
                "新事实无相似记忆（最高相似度: %.3f），决策: ADD",
                best_similarity,
            )
            return MemoryMergeResult(decision=MemoryMergeDecision.ADD)

        logger.debug(
            "新事实与已有记忆相似度: %.3f（阈值: %.3f），交由 LLM 判断",
            best_similarity,
            similarity_threshold,
        )

        messages = MEMORY_MERGE_PROMPT.format_messages(
            existing_memory=best_memory.content,
            new_fact=new_fact.content,
        )
        structured_llm = self.llm.with_structured_output(MemoryMergeLLMResponse, method="json_mode")

        try:
            llm_result = await structured_llm.ainvoke(messages)

            if llm_result.decision == MemoryMergeDecision.UPDATE:
                return MemoryMergeResult(
                    decision=MemoryMergeDecision.UPDATE,
                    existing_memory_id=best_memory.memory_id,
                    updated_content=llm_result.updated_content or new_fact.content,
                )
            elif llm_result.decision == MemoryMergeDecision.SKIP:
                return MemoryMergeResult(decision=MemoryMergeDecision.SKIP)
            else:
                return MemoryMergeResult(decision=MemoryMergeDecision.ADD)

        except Exception as e:
            logger.warning("合并决策结构化输出失败，默认 ADD: %s", str(e))
            return MemoryMergeResult(decision=MemoryMergeDecision.ADD)


class MemoryStore:
    """
    记忆存储器：三层记忆存储 + Milvus 向量索引

    三层记忆：
    - semantic（语义记忆）：用户偏好、长期知识 → 持久化，跨会话保留
    - episodic（情景记忆）：具体事件、对话场景 → 中期保留
    - working（工作记忆）：当前对话上下文 → 短期，会话结束可清理

    存储双写：
    - PostgreSQL：存结构化数据（内容、类型、实体、来源消息ID等）
    - Milvus：存向量，用于相似度检索
    """

    def __init__(self, chat_store: ChatStore, embedding_service: EmbeddingService):
        self.chat_store = chat_store
        self.embedding_service = embedding_service
        self._milvus_collection: Optional[Collection] = None

    @staticmethod
    def _escape_expr_value(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')

    def _get_or_create_milvus_collection(self) -> Collection:
        """
        获取或创建 Milvus 记忆集合

        集合字段：
        - memory_id: 主键
        - user_id: 用户隔离字段，标识记忆归属的用户
        - session_id: 会话ID
        - content: 记忆内容
        - memory_type: 记忆类型
        - dense_vector: Dense 向量（用于语义相似度检索）
        """
        collection_name = settings.STRUCTURED_MEMORY_CONFIG["milvus_collection"]

        if utility.has_collection(collection_name):
            collection = Collection(collection_name)
            fields = {field.name: field for field in collection.schema.fields}
            # 用户隔离：检查是否包含 user_id 字段（旧集合可能缺少）
            missing_fields = {"user_id", "session_id", "dense_vector"} - set(fields)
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
                    f"Memory Milvus collection '{collection_name}' schema is incompatible "
                    f"({'; '.join(reason)}). Run `python scripts/reset_storage.py --yes` "
                    "or use a new MEMORY_MILVUS_COLLECTION name."
                )
            else:
                return collection

        fields = [
            FieldSchema(name="memory_id", dtype=DataType.VARCHAR, max_length=255, is_primary=True),
            FieldSchema(name="user_id", dtype=DataType.VARCHAR, max_length=255),  # 用户隔离：新增 user_id 字段
            FieldSchema(name="session_id", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="memory_type", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=settings.EMBEDDING_DIMENSION),
        ]

        schema = CollectionSchema(fields, description="Structured memory collection")
        collection = Collection(collection_name, schema)

        index_params = {
            "index_type": "AUTOINDEX",
            "metric_type": "L2",
            "params": {},
        }
        collection.create_index("dense_vector", index_params)

        return collection

    def _ensure_milvus(self) -> Collection:
        if self._milvus_collection is None:
            try:
                connections.connect(alias="memory", uri=settings.MILVUS_URI)
            except Exception:
                pass
            self._milvus_collection = self._get_or_create_milvus_collection()
            self._milvus_collection.load()
        return self._milvus_collection

    async def add_memory(
        self,
        user_id: str,
        session_id: str,
        fact: ExtractedFact,
        source_message_ids: Optional[List[str]] = None,
    ) -> Memory:
        """
        添加一条新记忆

        双写流程：
        1. 生成 Dense 向量
        2. 写入 PostgreSQL（结构化数据，绑定 user_id）
        3. 写入 Milvus（向量索引，绑定 user_id）

        Args:
            user_id: 用户隔离字段，记忆归属的用户
            session_id: 会话 ID
            fact: 提取的事实
            source_message_ids: 来源消息 ID 列表
        """
        dense_vector = self.embedding_service.get_dense_embedding(fact.content)

        # 用户隔离：写入 PostgreSQL 时传入 user_id
        memory_id = await self.chat_store.add_memory(
            user_id=user_id,
            session_id=session_id,
            content=fact.content,
            memory_type=fact.memory_type.value,
            entity=fact.entity,
            source_message_ids=source_message_ids,
        )

        now = datetime.now()
        memory = Memory(
            memory_id=memory_id,
            session_id=session_id,
            content=fact.content,
            memory_type=fact.memory_type,
            entity=fact.entity,
            dense_vector=dense_vector,
            source_message_ids=source_message_ids or [],
            merged_count=1,
            created_at=now.isoformat(),
            updated_at=now.isoformat(),
        )

        try:
            collection = self._ensure_milvus()
            # 用户隔离：Milvus 向量索引也绑定 user_id
            collection.insert([{
                "memory_id": memory_id,
                "user_id": user_id,
                "session_id": session_id,
                "content": fact.content,
                "memory_type": fact.memory_type.value,
                "dense_vector": dense_vector,
            }])
        except Exception as e:
            logger.warning("记忆写入 Milvus 失败: %s", str(e))

        logger.info("添加记忆 [%s]: %s", fact.memory_type.value, fact.content[:50])
        return memory

    async def update_memory(self, user_id: str, memory_id: str, updated_content: str, current_merged_count: int):
        """
        更新已有记忆的内容

        同时更新 PostgreSQL 和 Milvus，均按 user_id 隔离。

        Args:
            user_id: 用户隔离字段，只更新该用户的记忆
            memory_id: 记忆 ID
            updated_content: 新内容
            current_merged_count: 当前合并次数
        """
        # 用户隔离：更新 PostgreSQL 时传入 user_id
        await self.chat_store.update_memory(user_id, memory_id, updated_content, current_merged_count + 1)
        stored_memory = await self.chat_store.get_memory(user_id, memory_id)

        new_vector = self.embedding_service.get_dense_embedding(updated_content)

        try:
            collection = self._ensure_milvus()
            # 用户隔离：删除和插入都按 user_id 过滤，防止越权操作
            escaped_user_id = self._escape_expr_value(user_id)
            escaped_memory_id = self._escape_expr_value(memory_id)
            collection.delete(expr=f'user_id == "{escaped_user_id}" && memory_id == "{escaped_memory_id}"')
            collection.insert([{
                "memory_id": memory_id,
                "user_id": user_id,  # 用户隔离：重新插入时绑定 user_id
                "session_id": stored_memory.session_id if stored_memory else "",
                "content": updated_content,
                "memory_type": stored_memory.memory_type if stored_memory else "",
                "dense_vector": new_vector,
            }])
        except Exception as e:
            logger.warning("记忆更新 Milvus 失败: %s", str(e))

        logger.info("更新记忆 [%s]: %s", memory_id, updated_content[:50])

    async def get_session_memories(
        self,
        user_id: str,
        session_id: str,
        memory_type: Optional[MemoryType] = None,
        include_user_memories: bool = False,
    ) -> List[Memory]:
        """
        获取会话的所有记忆（或指定类型的记忆）

        从 PostgreSQL 读取，同时附带向量（用于合并判断）。

        Args:
            user_id: 用户隔离字段，只查询该用户的记忆
            session_id: 会话 ID
            memory_type: 记忆类型过滤
            include_user_memories: 是否包含该用户跨会话的语义/情景记忆

        注意：
        - 查询条件包含 user_id，防止越权读取其他用户记忆
        - working 记忆只查当前会话，semantic/episodic 可跨会话
        """
        rows = await self.chat_store.get_session_memories(
            user_id=user_id,
            session_id=session_id,
            memory_type=memory_type.value if memory_type else None,
            limit=settings.STRUCTURED_MEMORY_CONFIG["max_memories_per_session"],
            include_user_memories=include_user_memories,
        )

        memories = []
        for row in rows:
            memories.append(Memory(
                memory_id=row.memory_id,
                session_id=row.session_id,
                content=row.content,
                memory_type=MemoryType(row.memory_type),
                entity=row.entity,
                dense_vector=None,
                source_message_ids=row.source_message_ids or [],
                merged_count=int(row.merged_count or "1"),
                created_at=row.created_at.isoformat(),
                updated_at=row.updated_at.isoformat(),
            ))

        return memories

    async def cleanup_working_memories(self, user_id: str, session_id: str):
        """
        清理工作记忆

        工作记忆是短期的，会话结束后可以清理。
        在新会话开始时调用，避免旧的工作记忆干扰新对话。

        Args:
            user_id: 用户隔离字段，只清理该用户的工作记忆
            session_id: 会话 ID

        注意：
        - 只删除该用户、该会话的 working 记忆，不影响其他用户
        """
        rows = await self.chat_store.get_session_memories(
            user_id=user_id,
            session_id=session_id,
            memory_type=MemoryType.WORKING.value,
        )

        for row in rows:
            # 用户隔离：删除时传入 user_id，确保只删除当前用户的记忆
            await self.chat_store.delete_memory(user_id, row.memory_id)

        if rows:
            logger.info("清理了 %d 条工作记忆（session: %s）", len(rows), session_id[:8])


class MemoryRetriever:
    """
    记忆检索器：用向量检索相关记忆

    核心思路：
    不是把所有记忆拼接到 prompt，而是：
    1. 把当前问题向量化
    2. 在 Milvus 中检索语义最相关的记忆
    3. 按类型分组，组装成结构化的上下文

    这样做的好处：
    - Token 效率高：只注入相关记忆，不是全部
    - 语义匹配：基于向量相似度，比关键词匹配更准
    - 结构化：按类型分组，LLM 更好理解
    """

    def __init__(self, embedding_service: EmbeddingService, memory_store: MemoryStore):
        self.embedding_service = embedding_service
        self.memory_store = memory_store

    async def retrieve(
        self,
        user_id: str,
        session_id: str,
        query: str,
        top_k: Optional[int] = None,
    ) -> Dict[str, List[str]]:
        """
        检索与当前问题相关的记忆

        Args:
            user_id: 用户隔离字段，只检索该用户的记忆
            session_id: 会话ID
            query: 当前用户问题
            top_k: 返回的最大记忆数量

        Returns:
            按类型分组的记忆字典：
            {
                "semantic": ["用户是Python开发者", ...],
                "episodic": ["用户上周问了RAG问题", ...],
                "working": ["'它'指的是Milvus", ...],
            }

        流程：
        1. 从 Milvus 向量检索 top_k 条相关记忆（按 user_id 过滤）
        2. 如果 Milvus 不可用，降级为从 PostgreSQL 全量读取（按 user_id 过滤）
        3. 按记忆类型分组返回
        """
        if top_k is None:
            top_k = settings.STRUCTURED_MEMORY_CONFIG["retrieval_top_k"]

        # 用户隔离：向量检索时传入 user_id，只搜当前用户的记忆
        memory_ids = self._vector_search(user_id, session_id, query, top_k)

        if memory_ids:
            all_memories = await self.memory_store.get_session_memories(
                user_id, session_id, include_user_memories=True
            )
            memories = [m for m in all_memories if m.memory_id in memory_ids]
        else:
            memories = await self.memory_store.get_session_memories(
                user_id, session_id, include_user_memories=True
            )
            memories = memories[:top_k]

        grouped: Dict[str, List[str]] = {
            "semantic": [],
            "episodic": [],
            "working": [],
        }

        for memory in memories:
            type_key = memory.memory_type.value
            if type_key in grouped:
                grouped[type_key].append(memory.content)

        total = sum(len(v) for v in grouped.values())
        logger.info("检索到 %d 条相关记忆（semantic=%d, episodic=%d, working=%d）",
                     total, len(grouped["semantic"]), len(grouped["episodic"]), len(grouped["working"]))

        return grouped

    def _vector_search(self, user_id: str, session_id: str, query: str, top_k: int) -> List[str]:
        """
        在 Milvus 中做向量检索

        返回匹配的 memory_id 列表。
        如果 Milvus 不可用，返回空列表（降级处理）。

        Args:
            user_id: 用户隔离字段，只检索该用户的记忆
            session_id: 会话 ID
            query: 查询文本
            top_k: 返回的最大数量

        注意：
        - 检索表达式包含 user_id 过滤，确保不返回其他用户记忆
        - working 记忆只查当前会话，semantic/episodic 可跨会话
        """
        try:
            collection = self.memory_store._ensure_milvus()

            query_vector = self.embedding_service.get_dense_embedding(query)

            search_params = {"metric_type": "L2", "params": {"nprobe": 16}}
            escaped_user_id = self.memory_store._escape_expr_value(user_id)
            escaped_session_id = self.memory_store._escape_expr_value(session_id)

            # 用户隔离：检索表达式按 user_id 过滤，working 记忆限制在当前会话
            results = collection.search(
                data=[query_vector],
                anns_field="dense_vector",
                param=search_params,
                limit=top_k,
                expr=(
                    f'user_id == "{escaped_user_id}" && '
                    f'(memory_type != "working" || session_id == "{escaped_session_id}")'
                ),
                output_fields=["memory_id"],
            )

            memory_ids = []
            for hits in results:
                for hit in hits:
                    memory_ids.append(hit.entity.get("memory_id"))

            return memory_ids

        except Exception as e:
            logger.warning("记忆向量检索失败，降级为全量读取: %s", str(e))
            return []

    def format_memories_for_prompt(self, grouped_memories: Dict[str, List[str]]) -> Dict[str, str]:
        """
        将分组记忆格式化为 Prompt 可用的文本

        每种类型的记忆用换行分隔，每条记忆前加 "- "。
        如果某类型没有记忆，显示"（无）"。
        """
        semantic = "\n".join(f"- {m}" for m in grouped_memories.get("semantic", [])) or "（无）"
        episodic = "\n".join(f"- {m}" for m in grouped_memories.get("episodic", [])) or "（无）"
        working = "\n".join(f"- {m}" for m in grouped_memories.get("working", [])) or "（无）"

        return {
            "semantic_memories": semantic,
            "episodic_memories": episodic,
            "working_memories": working,
        }


class StructuredMemoryManager:
    """
    结构化记忆管理器：整合四大组件的统一入口

    对外提供两个核心方法：
    1. process_conversation()：处理一轮对话，提取事实并存储
    2. retrieve_memories()：检索相关记忆，用于生成答案

    内部流程：
    process_conversation:
      对话文本 → FactExtractor.extract() → 逐条 MemoryMerger.decide()
      → ADD: MemoryStore.add_memory()
      → UPDATE: MemoryStore.update_memory()
      → SKIP: 跳过

    retrieve_memories:
      当前问题 → MemoryRetriever.retrieve() → format_memories_for_prompt()
    """

    def __init__(self, llm: ChatOpenAI, chat_store: ChatStore):
        self.llm = llm
        self.embedding_service = EmbeddingService()

        self.fact_extractor = FactExtractor(llm)
        self.memory_merger = MemoryMerger(llm, self.embedding_service)
        self.memory_store = MemoryStore(chat_store, self.embedding_service)
        self.memory_retriever = MemoryRetriever(self.embedding_service, self.memory_store)

    async def process_conversation(
        self,
        user_id: str,
        session_id: str,
        conversation: str,
        source_message_ids: Optional[List[str]] = None,
    ):
        """
        处理一轮对话：提取事实 → 去重合并 → 存储

        这是记忆写入的主入口，在每轮对话结束后调用。

        Args:
            session_id: 会话ID
            conversation: 格式化后的对话文本
            source_message_ids: 来源消息ID列表（用于溯源）
        """
        if not settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
            return

        extraction_result = await self.fact_extractor.extract(conversation)

        if not extraction_result.facts:
            logger.debug("未提取到有价值的事实，跳过记忆存储")
            return

        existing_memories = await self.memory_store.get_session_memories(
            user_id, session_id, include_user_memories=True
        )

        similarity_threshold = settings.STRUCTURED_MEMORY_CONFIG["similarity_threshold"]

        for fact in extraction_result.facts:
            same_type_memories = [
                m for m in existing_memories if m.memory_type == fact.memory_type
            ]

            merge_result = await self.memory_merger.decide(
                new_fact=fact,
                existing_memories=same_type_memories,
                similarity_threshold=similarity_threshold,
            )

            if merge_result.decision == MemoryMergeDecision.ADD:
                new_memory = await self.memory_store.add_memory(
                    user_id=user_id,
                    session_id=session_id,
                    fact=fact,
                    source_message_ids=source_message_ids,
                )
                existing_memories.append(new_memory)

            elif merge_result.decision == MemoryMergeDecision.UPDATE:
                if merge_result.existing_memory_id and merge_result.updated_content:
                    target = next(
                        (m for m in existing_memories if m.memory_id == merge_result.existing_memory_id),
                        None,
                    )
                    current_count = target.merged_count if target else 1
                    await self.memory_store.update_memory(
                        user_id=user_id,
                        memory_id=merge_result.existing_memory_id,
                        updated_content=merge_result.updated_content,
                        current_merged_count=current_count,
                    )
                    if target:
                        target.content = merge_result.updated_content
                        target.merged_count = current_count + 1

            elif merge_result.decision == MemoryMergeDecision.SKIP:
                logger.debug("跳过重复事实: %s", fact.content[:30])

    async def retrieve_memories(
        self,
        user_id: str,
        session_id: str,
        query: str,
    ) -> Dict[str, str]:
        """
        检索相关记忆并格式化为 Prompt 文本

        这是记忆读取的主入口，在生成答案时调用。

        Args:
            session_id: 会话ID
            query: 当前用户问题

        Returns:
            格式化后的记忆文本字典，可直接注入 Prompt：
            {
                "semantic_memories": "- 用户是Python开发者\n- ...",
                "episodic_memories": "- 用户上周问了RAG问题\n- ...",
                "working_memories": "- '它'指的是Milvus\n- ...",
            }
        """
        if not settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
            return {
                "semantic_memories": "（未启用）",
                "episodic_memories": "（未启用）",
                "working_memories": "（未启用）",
            }

        grouped = await self.memory_retriever.retrieve(user_id, session_id, query)
        return self.memory_retriever.format_memories_for_prompt(grouped)

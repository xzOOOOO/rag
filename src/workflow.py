"""
RAG 工作流模块

本模块实现基于 LangGraph 的 RAG（检索增强生成）工作流，包括：
- 意图分类（闲聊 vs RAG 问答）
- 初次检索和文档合并
- 文档相关性打分
- 查询重写（委托给 query_rewriter）
- 二次检索和文档合并
- 答案生成

工作流图结构：
classify_intent -> [chitchat | retrieve_initial] -> grade_documents -> [generate | rewrite] -> retrieve_expanded -> generate_answer
"""
from typing import TypedDict, List, Optional, Literal, AsyncGenerator, Dict
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import json
import asyncio

from src.config import settings
from src.models import RetrievalResult, GradeResponse, HierarchicalChunk, ChunkLevel, IntentClassifyResponse, CoreferenceResolutionResult
from src.retriever import Retriever
from src.auto_merge import merge as auto_merge
from src.embedding_service import EmbeddingService
from src.chat_store import ChatStore
from src.query_rewriter import rewrite as rewrite_query
from src.history_manager import process_conversation_to_memory, build_structured_memory_context, format_messages
from src.memory import StructuredMemoryManager
from src.result_merger import merge_retrieval_results, get_parent_chunks
from src.prompts import (
    GRADE_PROMPT,
    GENERATE_ANSWER_PROMPT,
    MEMORY_CONTEXT_PROMPT,
    COREFERENCE_RESOLUTION_PROMPT,
)
from src.logger import setup_logger, get_logger

logger = setup_logger("rag.workflow")


class GraphState(TypedDict):
    question: str
    session_id: Optional[str]
    resolved_question: Optional[str]
    
    rewrite_query: Optional[str]
    step_back_question: Optional[str]
    hypothetical_doc: Optional[str]
    
    initial_results: Optional[List[RetrievalResult]]
    expanded_results: Optional[List[RetrievalResult]]
    
    grade_result: Optional[GradeResponse]
    grade_feedback: Optional[str]
    
    context: Optional[str]
    structured_memories: Optional[Dict]
    answer: Optional[str]
    
    rewrite_strategy: Optional[str]
    
    is_chitchat: bool
    chitchat_answer: Optional[str]


class RAGWorkflow:
    
    def __init__(self):
        self.retriever = Retriever()
        self.embedding_service = EmbeddingService()
        self.chat_store = ChatStore()
        self.chat_store.init_engine()
        
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL,
            temperature=0,
        )

        self.memory_manager = StructuredMemoryManager(self.llm, self.chat_store)

        self.app = self._build_graph()
        logger.info("RAGWorkflow 初始化成功")
    
    def _build_graph(self):
        workflow = StateGraph(GraphState)
        
        workflow.add_node("classify_intent", self.classify_intent)
        workflow.add_node("chitchat", self.chitchat)
        workflow.add_node("retrieve_initial", self.retrieve_initial)
        workflow.add_node("grade_documents", self.grade_documents)
        workflow.add_node("rewrite_question", self.rewrite_question)
        workflow.add_node("retrieve_expanded", self.retrieve_expanded)
        workflow.add_node("generate_answer", self.generate_answer)
        
        workflow.set_entry_point("classify_intent")
        
        workflow.add_conditional_edges(
            "classify_intent",
            self.route_intent,
            {
                "chitchat": "chitchat",
                "rag": "retrieve_initial",
            },
        )
        
        workflow.add_edge("chitchat", END)
        
        workflow.add_edge("retrieve_initial", "grade_documents")
        
        workflow.add_conditional_edges(
            "grade_documents",
            self.route_after_grading,
            {
                "generate": "generate_answer",
                "rewrite": "rewrite_question",
            },
        )
        
        workflow.add_edge("rewrite_question", "retrieve_expanded")
        workflow.add_edge("retrieve_expanded", "generate_answer")
        workflow.add_edge("generate_answer", END)
        
        return workflow.compile()
    
    async def classify_intent(self, state: GraphState) -> dict:
        question = state["question"]
        logger.info("正在分类意图，问题: %s", question[:50])
        
        structured_llm = self.llm.with_structured_output(IntentClassifyResponse, method="json_mode")
        
        messages = [
            SystemMessage(content=(
                "你是一个意图分类专家。判断用户的问题是闲聊还是需要检索文档回答的专业问题。\n"
                "你必须返回一个包含以下字段的JSON对象：\n"
                "- is_chitchat: 布尔值，true表示闲聊，false表示需要检索文档的专业问题\n"
                "- reason: 字符串，简短说明分类理由\n"
                "示例输出：{\"is_chitchat\": true, \"reason\": \"用户在打招呼\"}"
            )),
            HumanMessage(content=f"用户问题：{question}\n\n请判断这是闲聊还是专业问题，返回包含is_chitchat和reason字段的JSON。"),
        ]
        
        try:
            result = await structured_llm.ainvoke(messages)
            is_chitchat = result.is_chitchat
            logger.info("意图分类结果: 闲聊=%s, 理由=%s", is_chitchat, result.reason)
        except Exception as e:
            is_chitchat = False
            logger.warning("意图分类结构化输出失败: %s，默认为 RAG 问题", str(e))
        
        return {"is_chitchat": is_chitchat}
    
    def route_intent(self, state: GraphState) -> Literal["chitchat", "rag"]:
        if state["is_chitchat"]:
            return "chitchat"
        return "rag"
    
    async def chitchat(self, state: GraphState) -> dict:
        question = state["question"]
        logger.info("处理闲聊问题: %s", question[:50])
        
        messages = [
            SystemMessage(content="你是一个友好的助手。用户正在和你闲聊，请自然、友好地回应。"),
            HumanMessage(content=question),
        ]
        
        response = await self.llm.ainvoke(messages)
        logger.info("闲聊回复生成完成")
        
        return {"chitchat_answer": response.content}
    
    async def _resolve_coreference(self, question: str, session_id: str) -> str:
        COREF_INDICATORS = [
            "它", "他", "她", "它们", "他们", "她们",
            "这个", "那个", "这些", "那些","刚刚",
            "上面", "刚才", "之前", "前面", "上文",
            "前者", "后者", "该", "此",
        ]

        if not any(w in question for w in COREF_INDICATORS):
            logger.debug("问题中无指代词，跳过指代消解")
            return question

        messages = await self.chat_store.get_session_messages(session_id, limit=6)
        if not messages:
            logger.debug("无对话历史，跳过指代消解")
            return question

        conversation_history = format_messages(messages)

        prompt_messages = COREFERENCE_RESOLUTION_PROMPT.format_messages(
            conversation_history=conversation_history,
            question=question,
        )

        structured_llm = self.llm.with_structured_output(
            CoreferenceResolutionResult, method="json_mode"
        )

        try:
            result = await structured_llm.ainvoke(prompt_messages)
            if result.needs_resolution and result.resolved_query:
                logger.info(
                    "指代消解: '%s' → '%s' (实体: %s)",
                    question[:50],
                    result.resolved_query[:50],
                    result.resolved_entities,
                )
                return result.resolved_query
            else:
                logger.debug("LLM判断无需指代消解")
                return question
        except Exception as e:
            logger.warning("指代消解失败，使用原始问题: %s", str(e))
            return question
    
    async def retrieve_initial(self, state: GraphState) -> dict:
        question = state["question"]
        session_id = state.get("session_id")

        search_query = await self._resolve_coreference(question, session_id) if session_id else question

        logger.info("初次检索，原始问题: %s, 检索查询: %s", question[:50], search_query[:50])

        query_vectors = await asyncio.to_thread(self.embedding_service.get_vectors, search_query)

        results = await asyncio.to_thread(
            self.retriever.retrieve_documents,
            query=search_query,
            query_dense_vector=query_vectors["dense"],
            query_sparse_vector=query_vectors["sparse"],
        )

        logger.info("初次检索返回 %d 条结果", len(results) if results else 0)

        if not results:
            logger.warning("未找到初次检索结果")
            return {
                "initial_results": results,
                "context": "",
                "resolved_question": search_query,
            }

        parent_ids = set()
        for result in results:
            if result.parent_id:
                parent_ids.add(result.parent_id)

        logger.debug("正在获取 %d 个父块", len(parent_ids))
        parent_chunks = await get_parent_chunks(self.chat_store, list(parent_ids))

        merged_chunks = auto_merge(results, parent_chunks)
        logger.info("合并为 %d 个块", len(merged_chunks))

        context = "\n\n".join([chunk.content for chunk in merged_chunks])
        logger.info("构建上下文，长度: %d 字符", len(context))

        return {
            "initial_results": results,
            "context": context,
            "resolved_question": search_query,
        }
    
    async def grade_documents(self, state: GraphState) -> dict:
        question = state.get("resolved_question") or state["question"]
        context = state["context"]
        logger.info("正在对文档进行相关性打分，问题: %s", question[:50])

        if not context or not context.strip():
            logger.warning("上下文为空，默认判定为不相关")
            grade_result = GradeResponse(relevance="no", confidence=0.0, reason="检索结果为空")
            return {"grade_result": grade_result, "grade_feedback": "检索结果为空"}

        messages = GRADE_PROMPT.format_messages(
            question=question,
            document=context,
        )

        try:
            structured_llm = self.llm.with_structured_output(GradeResponse, method="json_mode")
            grade_result = await structured_llm.ainvoke(messages)
        except Exception as e:
            logger.warning("结构化输出失败: %s，回退到手动解析", e)
            raw_response = (await self.llm.ainvoke(messages)).content
            grade_result = self._parse_grade_response(raw_response)

        logger.info("打分结果: 相关性=%s, 置信度=%s", grade_result.relevance, grade_result.confidence)

        grade_feedback = ""
        if grade_result.relevance == "no":
            grade_feedback = grade_result.reason
            logger.info("打分反馈: %s", grade_feedback)

        return {"grade_result": grade_result, "grade_feedback": grade_feedback}

    def _parse_grade_response(self, raw: str) -> GradeResponse:
        import re
        try:
            match = re.search(r'\{[^{}]*\}', raw, re.DOTALL)
            if match:
                data = json.loads(match.group())
                return GradeResponse(**data)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning("手动解析也失败: %s，默认判定为不相关", e)
        return GradeResponse(relevance="no", confidence=0.0, reason="LLM 输出解析失败")
    
    def route_after_grading(self, state: GraphState) -> Literal["generate", "rewrite"]:
        if state["grade_result"].relevance == "yes":
            return "generate"
        else:
            return "rewrite"
    
    async def rewrite_question(self, state: GraphState) -> dict:
        question = state.get("resolved_question") or state["question"]
        feedback = state.get("grade_feedback", "")
        return await asyncio.to_thread(rewrite_query, self.llm, question, feedback)
    
    async def retrieve_expanded(self, state: GraphState) -> dict:
        logger.info("开始二次检索，策略: %s", state.get("rewrite_strategy"))
        
        # 根据策略选择查询
        if state["rewrite_strategy"] == "hyde" and state.get("hypothetical_doc"):
            query = state["hypothetical_doc"]
        elif state["rewrite_strategy"] == "step_back" and state.get("step_back_question"):
            query = state["step_back_question"]
        elif state.get("rewrite_query"):
            query = state["rewrite_query"]
        else:
            query = state.get("resolved_question") or state["question"]
        
        logger.debug("二次检索查询: %s", query[:50])
        query_vectors = await asyncio.to_thread(self.embedding_service.get_vectors, query)
        
        results = await asyncio.to_thread(
            self.retriever.retrieve_documents,
            query=query,
            query_dense_vector=query_vectors["dense"],
            query_sparse_vector=query_vectors["sparse"],
            top_k=settings.RETRIEVAL_CONFIG["expanded_top_k"],
        )
        
        logger.info("二次检索返回 %d 条结果", len(results) if results else 0)
        
        # 融合初次和二次检索结果
        initial_results = state.get("initial_results") or []
        merged_results = merge_retrieval_results(initial_results, results or [])
        logger.info("融合初次 %d 条 + 二次 %d 条 = 去重后 %d 条",
                     len(initial_results), len(results or []), len(merged_results))
        
        if not merged_results:
            logger.warning("融合后无检索结果")
            return {
                "expanded_results": [],
                "context": "",
            }
        
        # 获取父块用于 Auto-merging
        parent_ids = set()
        for result in merged_results:
            if result.parent_id:
                parent_ids.add(result.parent_id)
        
        logger.debug("正在获取 %d 个父块（融合检索）", len(parent_ids))
        parent_chunks = await get_parent_chunks(self.chat_store, list(parent_ids))
        
        merged_chunks = auto_merge(merged_results, parent_chunks)
        logger.info("融合结果合并为 %d 个块", len(merged_chunks))
        
        # 截取最终上下文
        final_top_k = settings.RETRIEVAL_CONFIG["final_context_docs"]
        selected_chunks = merged_chunks[:final_top_k]
        
        context = "\n\n".join([chunk.content for chunk in selected_chunks])
        
        return {
            "expanded_results": selected_chunks,
            "context": context,
        }
    
    async def generate_answer(self, state: GraphState) -> dict:
        question = state.get("resolved_question") or state["question"]
        context = state["context"]
        structured_memories = state.get("structured_memories")

        logger.info("正在生成答案，问题: %s", question[:50])
        logger.debug("上下文长度: %d 字符", len(context) if context else 0)

        if structured_memories and settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
            logger.debug("使用结构化记忆上下文")
            messages = MEMORY_CONTEXT_PROMPT.format_messages(
                semantic_memories=structured_memories.get("semantic_memories", "（无）"),
                episodic_memories=structured_memories.get("episodic_memories", "（无）"),
                working_memories=structured_memories.get("working_memories", "（无）"),
                context=context,
                question=question,
            )
        else:
            messages = GENERATE_ANSWER_PROMPT.format_messages(
                context=context,
                question=question,
            )

        response = await self.llm.ainvoke(messages)
        logger.info("答案生成完成，长度: %d 字符", len(response.content))

        return {"answer": response.content}
    
    async def invoke(self, question: str, session_id: Optional[str] = None) -> dict:
        logger.info("工作流被调用，问题: %s", question[:50])

        await self.chat_store.create_tables()

        if not session_id:
            session_id = await self.chat_store.create_session(title=question[:30])
            logger.info("创建新会话: %s", session_id)

        await self.chat_store.add_message(
            session_id=session_id,
            role="user",
            content=question,
        )

        structured_memories = None
        if settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
            structured_memories = await build_structured_memory_context(
                self.memory_manager, session_id, question,
            )

        initial_state = {
            "question": question,
            "session_id": session_id,
            "structured_memories": structured_memories,
        }

        result = await self.app.ainvoke(initial_state)

        if result.get("is_chitchat"):
            answer = result.get("chitchat_answer", "")
            logger.info("闲聊工作流执行完成")
        else:
            answer = result.get("answer", "")
            logger.info("RAG 工作流执行完成，答案长度: %d", len(answer) if answer else 0)

        assistant_msg_id = await self.chat_store.add_message(
            session_id=session_id,
            role="assistant",
            content=answer,
            metadata={
                "is_chitchat": result.get("is_chitchat", False),
                "initial_results": len(result.get("initial_results", [])),
                "expanded_results": len(result.get("expanded_results", [])),
                "rewrite_strategy": result.get("rewrite_strategy"),
                "has_structured_memories": structured_memories is not None,
            },
        )

        if settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
            messages = await self.chat_store.get_session_messages(session_id, limit=4)
            msg_ids = [m.message_id for m in messages]
            asyncio.create_task(
                process_conversation_to_memory(
                    self.memory_manager, session_id, messages, msg_ids,
                )
            )

        return result
    
    async def invoke_with_trace(
        self, question: str, session_id: Optional[str] = None
    ) -> AsyncGenerator[Dict, None]:
        logger.info("工作流被调用（带追踪），问题: %s", question[:50])

        await self.chat_store.create_tables()

        if not session_id:
            session_id = await self.chat_store.create_session(title=question[:30])
            logger.info("为追踪创建新会话: %s", session_id)

        await self.chat_store.add_message(
            session_id=session_id,
            role="user",
            content=question,
        )

        structured_memories = None
        if settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
            structured_memories = await build_structured_memory_context(
                self.memory_manager, session_id, question,
            )

        initial_state = {
            "question": question,
            "session_id": session_id,
            "structured_memories": structured_memories,
        }

        final_result = None
        merged_state = {}
        async for chunk in self.app.astream(initial_state):
            for node_name, node_output in chunk.items():
                logger.debug("节点执行完成: %s", node_name)
                yield {
                    "type": "node_end",
                    "node": node_name,
                    "data": self._extract_node_summary(node_name, node_output),
                }
                merged_state.update(node_output)
                final_result = chunk

        if final_result:
            if merged_state.get("is_chitchat"):
                answer = merged_state.get("chitchat_answer", "")
                logger.info("闲聊工作流执行完成（带追踪），答案长度: %d", len(answer) if answer else 0)
            else:
                answer = merged_state.get("answer", "")
                logger.info("RAG 工作流执行完成（带追踪），答案长度: %d", len(answer) if answer else 0)

            merged_state["session_id"] = session_id

            await self.chat_store.add_message(
                session_id=session_id,
                role="assistant",
                content=answer,
                metadata={
                    "is_chitchat": merged_state.get("is_chitchat", False),
                    "initial_results": len(merged_state.get("initial_results", [])),
                    "expanded_results": len(merged_state.get("expanded_results", [])),
                    "rewrite_strategy": merged_state.get("rewrite_strategy"),
                    "has_structured_memories": structured_memories is not None,
                },
            )

            if settings.STRUCTURED_MEMORY_CONFIG["enabled"]:
                messages = await self.chat_store.get_session_messages(session_id, limit=4)
                msg_ids = [m.message_id for m in messages]
                asyncio.create_task(
                    process_conversation_to_memory(
                        self.memory_manager, session_id, messages, msg_ids,
                    )
                )

            yield {
                "type": "final_result",
                "answer": answer,
                "full_result": merged_state,
            }
    
    def _extract_node_summary(self, node_name: str, node_output: Dict) -> Dict:
        """提取节点输出的摘要信息，用于前端展示"""
        if node_name == "classify_intent":
            return {
                "is_chitchat": node_output.get("is_chitchat", False),
            }
        
        elif node_name == "chitchat":
            return {
                "answer_preview": (node_output.get("chitchat_answer", "") or "")[:100],
            }
        
        elif node_name == "retrieve_initial":
            results = node_output.get("initial_results", [])
            return {
                "results_count": len(results) if results else 0,
                "context_length": len(node_output.get("context", "")),
            }
        
        elif node_name == "grade_documents":
            grade = node_output.get("grade_result")
            if grade:
                return {
                    "relevance": getattr(grade, "relevance", "unknown"),
                    "confidence": getattr(grade, "confidence", 0),
                    "reason": getattr(grade, "reason", ""),
                    "has_feedback": bool(node_output.get("grade_feedback")),
                }
            return {"relevance": "unknown"}
        
        elif node_name == "rewrite_question":
            return {
                "strategy": node_output.get("rewrite_strategy"),
                "rewritten_query": (node_output.get("rewrite_query") or 
                                   node_output.get("step_back_question") or
                                   node_output.get("hypothetical_doc", "")[:100])[:100],
            }
        
        elif node_name == "retrieve_expanded":
            results = node_output.get("expanded_results", [])
            return {
                "results_count": len(results) if results else 0,
                "context_length": len(node_output.get("context", "")),
            }
        
        elif node_name == "generate_answer":
            return {
                "answer_preview": (node_output.get("answer", "") or "")[:100],
            }
        
        return node_output

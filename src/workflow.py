"""
RAG 工作流模块

本模块实现基于 LangGraph 的 RAG（检索增强生成）工作流，包括：
- 意图分类（闲聊 vs RAG 问答）
- 初次检索和文档合并
- 文档相关性打分
- 查询重写（Step-back、HyDE、复杂查询重写）
- 二次检索和文档合并
- 答案生成

工作流图结构：
classify_intent -> [chitchat | retrieve_initial] -> grade_documents -> [generate | rewrite] -> retrieve_expanded -> generate_answer
"""
from typing import TypedDict, List, Optional, Literal, AsyncGenerator,Dict
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import json

from src.config import settings
from src.models import RetrievalResult, RewriteResult, RewriteStrategy, GradeResponse, HierarchicalChunk, ChunkLevel
from src.retriever import Retriever
from src.auto_merge import AutoMerger
from src.embedding_service import EmbeddingService
from src.chat_store import ChatStore
from src.prompts import (
    GRADE_PROMPT,
    STEP_BACK_PROMPT,
    HYDE_PROMPT,
    COMPLEX_REWRITE_PROMPT,
    GENERATE_ANSWER_PROMPT,
    GRADE_ANSWER_PROMPT,
)


class GraphState(TypedDict):
    """
    LangGraph 图状态定义
    
    属性说明：
    - question: 用户问题
    - session_id: 会话 ID（可选）
    - rewrite_query: 重写后的查询
    - step_back_question: Step-back 策略生成的更抽象的问题
    - hypothetical_doc: HyDE 策略生成的假设文档
    - initial_results: 初次检索结果
    - expanded_results: 二次检索结果
    - grade_result: 文档相关性打分结果
    - context: 构建的上下文
    - answer: 生成的答案
    - rewrite_strategy: 使用的重写策略
    - is_chitchat: 是否为闲聊
    - chitchat_answer: 闲聊回答
    """
    question: str
    session_id: Optional[str]
    
    rewrite_query: Optional[str]
    step_back_question: Optional[str]
    hypothetical_doc: Optional[str]
    
    initial_results: Optional[List[RetrievalResult]]
    expanded_results: Optional[List[RetrievalResult]]
    
    grade_result: Optional[GradeResponse]
    
    context: Optional[str]
    answer: Optional[str]
    
    rewrite_strategy: Optional[str]
    
    is_chitchat: bool
    chitchat_answer: Optional[str]


class RAGWorkflow:
    """
    RAG LangGraph 工作流
    
    实现完整的 RAG 问答流程，包括：
    - 意图分类：区分闲聊和需要检索的专业问题
    - 初次检索：使用混合检索（Dense + Sparse）
    - 文档合并：Auto-merging 策略
    - 相关性打分：判断检索到的文档是否相关
    - 查询重写：支持 Step-back、HyDE、复杂查询重写
    - 二次检索：使用重写后的查询再次检索
    - 答案生成：基于检索到的上下文生成答案
    
    注意：
    - 工作流使用 LangGraph 构建
    - 支持异步操作
    - 自动保存聊天历史到数据库
    """
    
    def __init__(self):
        """
        初始化 RAGWorkflow
        
        初始化所有依赖组件：
        - Retriever: 检索器
        - AutoMerger: 文档合并器
        - EmbeddingService: 嵌入服务
        - ChatStore: 聊天历史存储
        - LLM: 大语言模型
        """
        self.retriever = Retriever()
        self.auto_merger = AutoMerger()
        self.embedding_service = EmbeddingService()
        self.chat_store = ChatStore()
        self.chat_store.init_engine()
        
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL,
            temperature=0,
        )
        
        self.app = self._build_graph()
    
    def _build_graph(self):
        """
        构建 LangGraph 图
        
        构建完整的 RAG 工作流图，包括以下节点：
        1. classify_intent: 意图分类
        2. chitchat: 闲聊处理
        3. retrieve_initial: 初次检索
        4. grade_documents: 文档打分
        5. rewrite_question: 查询重写
        6. retrieve_expanded: 二次检索
        7. generate_answer: 答案生成
        
        流程：
        - classify_intent -> [chitchat | retrieve_initial]
        - chitchat -> END
        - retrieve_initial -> grade_documents
        - grade_documents -> [generate | rewrite]
        - rewrite -> retrieve_expanded -> generate_answer -> END
        
        Returns:
            编译后的 LangGraph 图
        """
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
    
    def classify_intent(self, state: GraphState) -> dict:
        """
        意图分类：判断是闲聊还是需要检索的 RAG 问题
        
        使用 LLM 分析用户问题，返回 JSON 格式的意图判断结果。
        
        Args:
            state: 当前图状态，包含 question
        
        Returns:
            {"is_chitchat": bool}
        
        注意：
        - 如果 JSON 解析失败，默认为 RAG 问题
        - 使用零温度以确保一致性
        """
        question = state["question"]
        
        messages = [
            SystemMessage(content="你是一个意图分类专家。判断用户的问题是闲聊还是需要检索文档回答的专业问题。返回 JSON：{\"is_chitchat\": true/false, \"reason\": \"理由\"}"),
            HumanMessage(content=f"用户问题：{question}\n\n请判断意图类型。"),
        ]
        
        response = self.llm.invoke(messages)
        
        try:
            result = json.loads(response.content)
            is_chitchat = result.get("is_chitchat", False)
        except:
            is_chitchat = False
        
        return {"is_chitchat": is_chitchat}
    
    def route_intent(self, state: GraphState) -> Literal["chitchat", "rag"]:
        """
        路由：根据意图分类结果选择路径
        
        Args:
            state: 当前图状态，包含 is_chitchat
        
        Returns:
            "chitchat" 或 "rag"
        """
        if state["is_chitchat"]:
            return "chitchat"
        return "rag"
    
    def chitchat(self, state: GraphState) -> dict:
        """
        闲聊处理
        
        对于闲聊类问题，直接使用 LLM 生成友好回复。
        
        Args:
            state: 当前图状态，包含 question
        
        Returns:
            {"chitchat_answer": str}
        """
        question = state["question"]
        
        messages = [
            SystemMessage(content="你是一个友好的助手。用户正在和你闲聊，请自然、友好地回应。"),
            HumanMessage(content=question),
        ]
        
        response = self.llm.invoke(messages)
        
        return {"chitchat_answer": response.content}
    
    async def retrieve_initial(self, state: GraphState) -> dict:
        """
        初次召回节点
        
        使用混合检索（Dense + Sparse）获取相关文档，
        然后通过 Auto-merging 策略合并相关块。
        
        Args:
            state: 当前图状态，包含 question
        
        Returns:
            {"initial_results": List[RetrievalResult], "context": str}
        
        注意：
        - 如果没有检索结果，返回空上下文
        - 会从数据库获取父块用于合并
        """
        query = state["question"]
        
        # 获取查询的向量表示（Dense + Sparse）
        query_vectors = self.embedding_service.get_vectors(query)
        
        # 执行混合检索
        results = self.retriever.retrieve_documents(
            query=query,
            query_dense_vector=query_vectors["dense"],
            query_sparse_vector=query_vectors["sparse"],
        )
        
        if not results:
            return {
                "initial_results": results,
                "context": "",
            }
        
        # 收集所有父块 ID
        parent_ids = set()
        for result in results:
            if result.parent_id:
                parent_ids.add(result.parent_id)
        
        # 从数据库获取父块
        parent_chunks = await self._get_parent_chunks_from_db(list(parent_ids))
        
        # 执行自动合并
        merged_chunks = self.auto_merger.merge(results, parent_chunks)
        
        # 构建上下文
        context = "\n\n".join([chunk.content for chunk in merged_chunks])
        
        return {
            "initial_results": results,
            "context": context,
        }
    
    def grade_documents(self, state: GraphState) -> dict:
        """
        相关性打分节点
        
        使用 LLM 对检索到的文档进行相关性打分，
        判断文档是否与问题相关。
        
        Args:
            state: 当前图状态，包含 question 和 context
        
        Returns:
            {"grade_result": GradeResponse}
        
        注意：
        - 使用结构化输出确保返回格式一致
        - 打分结果用于决定是生成答案还是重写查询
        """
        question = state["question"]
        context = state["context"]
        
        # 使用结构化输出确保返回格式一致
        structured_llm = self.llm.with_structured_output(GradeResponse)
        
        messages = GRADE_PROMPT.format_messages(
            question=question,
            document=context,
        )
        
        grade_result = structured_llm.invoke(messages)
        
        return {"grade_result": grade_result}
    
    def route_after_grading(self, state: GraphState) -> Literal["generate", "rewrite"]:
        """
        打分后路由
        
        根据文档相关性打分结果决定下一步：
        - 相关：直接生成答案
        - 不相关：重写查询后再次检索
        
        Args:
            state: 当前图状态，包含 grade_result
        
        Returns:
            "generate" 或 "rewrite"
        """
        if state["grade_result"].relevance == "yes":
            return "generate"
        else:
            return "rewrite"
    
    def rewrite_question(self, state: GraphState) -> dict:
        """
        查询重写节点
        
        根据配置的重写策略，使用 LLM 重写查询以提高检索效果。
        支持三种策略：
        - step_back: 生成更抽象的问题
        - hyde: 生成假设文档
        - complex: 复杂查询重写（默认）
        
        Args:
            state: 当前图状态，包含 question
        
        Returns:
            根据策略返回不同的重写结果
        
        注意：
        - 策略在配置文件中设置
        - 每种策略返回的字段不同
        """
        question = state["question"]
        strategy = settings.REWRITE_CONFIG["default_strategy"]
        
        if strategy == "step_back":
            # Step-back: 生成更抽象的问题
            messages = STEP_BACK_PROMPT.format_messages(question=question)
            response = self.llm.invoke(messages)
            return {
                "step_back_question": response.content,
                "rewrite_strategy": "step_back",
            }
        
        elif strategy == "hyde":
            # HyDE: 生成假设文档
            messages = HYDE_PROMPT.format_messages(question=question)
            response = self.llm.invoke(messages)
            return {
                "hypothetical_doc": response.content,
                "rewrite_strategy": "hyde",
            }
        
        else:
            # Complex: 复杂查询重写
            messages = COMPLEX_REWRITE_PROMPT.format_messages(question=question)
            response = self.llm.invoke(messages)
            return {
                "rewrite_query": response.content,
                "rewrite_strategy": "complex",
            }
    
    async def retrieve_expanded(self, state: GraphState) -> dict:
        """
        二次召回节点
        
        使用重写后的查询再次检索，获取更相关的文档。
        然后执行 Auto-merging 并选择最终的上下文。
        
        Args:
            state: 当前图状态，包含重写结果
        
        Returns:
            {"expanded_results": List[HierarchicalChunk], "context": str}
        
        注意：
        - 根据重写策略使用不同的查询
        - 最终上下文大小在配置中设置
        """
        # 根据重写策略选择查询
        if state["rewrite_strategy"] == "hyde" and state.get("hypothetical_doc"):
            query = state["hypothetical_doc"]
        elif state["rewrite_strategy"] == "step_back" and state.get("step_back_question"):
            query = state["step_back_question"]
        elif state.get("rewrite_query"):
            query = state["rewrite_query"]
        else:
            query = state["question"]
        
        # 获取查询向量
        query_vectors = self.embedding_service.get_vectors(query)
        
        # 执行二次检索
        results = self.retriever.retrieve_documents(
            query=query,
            query_dense_vector=query_vectors["dense"],
            query_sparse_vector=query_vectors["sparse"],
            top_k=settings.RETRIEVAL_CONFIG["expanded_top_k"],
        )
        
        if not results:
            return {
                "expanded_results": [],
                "context": "",
            }
        
        # 收集父块 ID
        parent_ids = set()
        for result in results:
            if result.parent_id:
                parent_ids.add(result.parent_id)
        
        # 获取父块
        parent_chunks = await self._get_parent_chunks_from_db(list(parent_ids))
        
        # 执行自动合并
        merged_chunks = self.auto_merger.merge(results, parent_chunks)
        
        # 选择最终的上下文
        final_top_k = settings.RETRIEVAL_CONFIG["final_context_docs"]
        selected_chunks = merged_chunks[:final_top_k]
        
        context = "\n\n".join([chunk.content for chunk in selected_chunks])
        
        return {
            "expanded_results": selected_chunks,
            "context": context,
        }
    
    def generate_answer(self, state: GraphState) -> dict:
        """
        答案生成节点
        
        使用 LLM 基于检索到的上下文生成答案。
        
        Args:
            state: 当前图状态，包含 question 和 context
        
        Returns:
            {"answer": str}
        """
        question = state["question"]
        context = state["context"]
        
        messages = GENERATE_ANSWER_PROMPT.format_messages(
            context=context,
            question=question,
        )
        
        response = self.llm.invoke(messages)
        
        return {"answer": response.content}
    
    async def _get_parent_chunks_from_db(self, chunk_ids: List[str]) -> dict:
        """
        从数据库获取父块并转换为 HierarchicalChunk
        
        将 ORM 模型转换为 Pydantic 模型，供 Auto-merger 使用。
        
        Args:
            chunk_ids: 父块 ID 列表
        
        Returns:
            {chunk_id: HierarchicalChunk} 字典
        
        注意：
        - 如果 chunk_ids 为空，直接返回空字典
        - 会自动处理空值和默认值
        """
        if not chunk_ids:
            return {}
        
        orm_chunks = await self.chat_store.get_parent_chunks(chunk_ids)
        
        pydantic_chunks = {}
        for chunk_id, orm_chunk in orm_chunks.items():
            pydantic_chunks[chunk_id] = HierarchicalChunk(
                chunk_id=orm_chunk.chunk_id,
                content=orm_chunk.content,
                chunk_level=ChunkLevel(orm_chunk.chunk_level),
                parent_id=orm_chunk.parent_id,
                child_ids=orm_chunk.child_ids or [],
                metadata=orm_chunk.extra_data or {},
            )
        
        return pydantic_chunks
    
    async def invoke(self, question: str, session_id: Optional[str] = None) -> dict:
        """
        调用工作流
        
        完整的 RAG 问答流程入口。
        自动处理会话管理、消息存储和结果返回。
        
        Args:
            question: 用户问题
            session_id: 会话 ID（可选，如果不提供会创建新会话）
        
        Returns:
            {"answer": "...", "context": "...", ...}
        
        注意：
        - 会自动创建数据库表
        - 用户问题和答案都会保存到数据库
        - 答案的元数据包含检索统计信息
        """
        # 确保表已创建
        await self.chat_store.create_tables()
        
        # 创建或使用现有会话
        if not session_id:
            session_id = await self.chat_store.create_session(title=question[:30])
        
        # 保存用户问题
        await self.chat_store.add_message(
            session_id=session_id,
            role="user",
            content=question,
        )
        
        # 初始化工作流状态
        initial_state = {
            "question": question,
            "session_id": session_id,
        }
        
        # 执行工作流
        result = await self.app.ainvoke(initial_state)
        
        # 提取答案
        if result.get("is_chitchat"):
            answer = result.get("chitchat_answer", "")
        else:
            answer = result.get("answer", "")
        
        # 保存助手答案到数据库
        await self.chat_store.add_message(
            session_id=session_id,
            role="assistant",
            content=answer,
            metadata={
                "is_chitchat": result.get("is_chitchat", False),
                "initial_results": len(result.get("initial_results", [])),
                "expanded_results": len(result.get("expanded_results", [])),
                "rewrite_strategy": result.get("rewrite_strategy"),
            },
        )
        
        return result
    
    async def invoke_with_trace(
        self, question: str, session_id: Optional[str] = None
    ) -> AsyncGenerator[Dict, None]:
        """
        调用工作流并实时流式输出节点执行轨迹
        
        使用 LangGraph 的 astream API，在每个节点执行完成后 yield 状态更新。
        适合在前端展示工作流的实时执行过程。
        
        Args:
            question: 用户问题
            session_id: 会话 ID（可选，如果不提供会创建新会话）
        
        Yields:
            字典，包含以下字段：
            - type: "node_start" | "node_end" | "final_result"
            - node: 节点名称
            - data: 节点输出数据
            - answer: 最终答案（仅 final_result 类型）
        
        示例输出：
            {"type": "node_start", "node": "classify_intent"}
            {"type": "node_end", "node": "classify_intent", "data": {"is_chitchat": false}}
            {"type": "node_start", "node": "retrieve_initial"}
            {"type": "node_end", "node": "retrieve_initial", "data": {"initial_results": [...]}}
            ...
            {"type": "final_result", "answer": "...", "full_result": {...}}
        """
        # 确保表已创建
        await self.chat_store.create_tables()
        
        # 创建或使用现有会话
        if not session_id:
            session_id = await self.chat_store.create_session(title=question[:30])
        
        # 保存用户问题
        await self.chat_store.add_message(
            session_id=session_id,
            role="user",
            content=question,
        )
        
        # 初始化工作流状态
        initial_state = {
            "question": question,
            "session_id": session_id,
        }
        
        # 使用 astream 流式执行工作流
        final_result = None
        async for chunk in self.app.astream(initial_state):
            # astream 返回的是 {node_name: node_output} 格式的字典
            for node_name, node_output in chunk.items():
                yield {
                    "type": "node_end",
                    "node": node_name,
                    "data": self._extract_node_summary(node_name, node_output),
                }
                final_result = chunk
        
        # 合并最终结果
        if final_result:
            merged_state = {}
            for chunk_data in [final_result]:
                merged_state.update(chunk_data)
            
            # 提取答案
            if merged_state.get("is_chitchat"):
                answer = merged_state.get("chitchat_answer", "")
            else:
                answer = merged_state.get("answer", "")
            
            # 保存助手答案到数据库
            await self.chat_store.add_message(
                session_id=session_id,
                role="assistant",
                content=answer,
                metadata={
                    "is_chitchat": merged_state.get("is_chitchat", False),
                    "initial_results": len(merged_state.get("initial_results", [])),
                    "expanded_results": len(merged_state.get("expanded_results", [])),
                    "rewrite_strategy": merged_state.get("rewrite_strategy"),
                },
            )
            
            yield {
                "type": "final_result",
                "answer": answer,
                "full_result": merged_state,
            }
    
    def _extract_node_summary(self, node_name: str, node_output: Dict) -> Dict:
        """
        提取节点输出的摘要信息，用于前端展示
        
        根据不同节点类型，提取关键信息，避免返回大量原始数据。
        
        Args:
            node_name: 节点名称
            node_output: 节点输出数据
        
        Returns:
            摘要字典
        """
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
                }
            return {"relevance": "unknown"}
        
        elif node_name == "rewrite_question":
            return {
                "strategy": node_output.get("rewrite_strategy"),
                "rewritten_query": (node_output.get("rewrite_query") or 
                                   node_output.get("step_back_question") or "")[:100],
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